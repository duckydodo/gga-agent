"""Mock SSE server unit tests for Tier 1 FastActor and production Agent."""
from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DATA_RAW = _REPO_ROOT / "data" / "raw"
for _p in (_REPO_ROOT, _DATA_RAW):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from gga.protocol import Observation, tools as gga_tools  # noqa: E402
from src.actor_tier1 import FastActor  # noqa: E402
from src.agent_main import Agent  # noqa: E402
from src.perception import CanvasCropper, FrameTelemetry  # noqa: E402


def _encode_jpg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    assert ok
    return buf.tobytes()


def _letterboxed_obs(elapsed_s: float = 0.2, program_left_s: float = 0.0, last_action=None) -> tuple[Observation, np.ndarray]:
    # 1600x1000 black canvas with 800x600 playfield centered at (400, 200)
    img = np.zeros((1000, 1600, 3), dtype=np.uint8)
    img[200:800, 400:1200] = (50, 150, 80)
    obs = Observation(
        image=_encode_jpg(img),
        elapsed_s=elapsed_s,
        info={
            "width": 1600,
            "height": 1000,
            "description": "Test game description.",
            "controls": "Click targets or press Space.",
        },
        program_left_s=program_left_s,
        last_action={} if last_action is None else last_action,
    )
    return obs, img


class _MockState:
    def __init__(self) -> None:
        self.mode = "click"
        self.requests = 0
        self.last_body: dict = {}


def _start_mock_server(state: _MockState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            state.requests += 1
            state.last_body = json.loads(raw.decode("utf-8"))

            if state.mode == "slow":
                time.sleep(1.5)
                self.send_response(200)
                self.end_headers()
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            if state.mode == "click":
                chunks = [
                    '{"tool":"click",',
                    '"params":{"x":500,"y":500}}',
                    " trailing garbage ignored",
                ]
            elif state.mode == "sequence":
                chunks = [
                    '{"tool":"sequence","params":{"steps":[{"x":0,"y":0,"buttons":["left"],"duration_ms":100},{"x":999,"y":999,"duration_ms":100}]}}',
                ]
            else:
                chunks = ["not json at all"]

            for ch in chunks:
                ev = {"choices": [{"delta": {"content": ch}}]}
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/v1/chat/completions"


def test_fast_actor_prefix_stability_and_coord_remap() -> None:
    state = _MockState()
    server, url = _start_mock_server(state)
    try:
        actor = FastActor(url=url, model="mock-vlm", timeout_s=2.0)
        cropper = CanvasCropper()
        tel = FrameTelemetry()
        tools = gga_tools(1600, 1000)

        obs1, img1 = _letterboxed_obs(elapsed_s=0.2)
        cropper.detect_crop(img1)
        tel.update(obs1, img1)
        a1 = actor.act(obs1, tools, img1, cropper, tel)
        p1 = actor.last_prefix
        assert a1.tool == "click"
        # Normalized (500, 500) over (400, 200, 800, 600) -> ~(800, 500)
        assert abs(a1.params["x"] - 800) <= 1
        assert abs(a1.params["y"] - 500) <= 1

        # Verify request payload keys
        assert state.last_body["stream"] is True
        assert state.last_body["temperature"] == 0.0
        assert state.last_body["chat_template_kwargs"] == {"enable_thinking": False}

        # Second turn with sequence action
        state.mode = "sequence"
        obs2, img2 = _letterboxed_obs(elapsed_s=0.6)
        tel.update(obs2, img2)
        a2 = actor.act(obs2, tools, img2, cropper, tel)
        assert actor.last_prefix == p1  # Byte-identical prefix for KV cache reuse
        assert a2.tool == "sequence"
        assert a2.params["steps"][0]["x"] == 400
        assert a2.params["steps"][0]["y"] == 200
        assert a2.params["steps"][1]["x"] == 1199
        assert a2.params["steps"][1]["y"] == 799
    finally:
        server.shutdown()


def test_fast_actor_timeout_malformed_and_skip_short_circuit() -> None:
    state = _MockState()
    server, url = _start_mock_server(state)
    try:
        actor = FastActor(url=url, model="mock-vlm", timeout_s=0.3)
        agent = Agent(actor=actor)
        tools = gga_tools(1600, 1000)

        # Active program_left_s > 0.18 short-circuits with 0 HTTP calls
        obs_active, _ = _letterboxed_obs(elapsed_s=20.0, program_left_s=0.5)
        a_skip = agent.step(obs_active, tools)
        assert a_skip.tool == "skip"
        assert state.requests == 0

        # Malformed JSON falls back cleanly without raising
        state.mode = "malformed"
        obs_bad, _ = _letterboxed_obs(elapsed_s=20.2)
        a_bad = agent.step(obs_bad, tools)
        assert a_bad.tool == "skip"
        assert actor.fallbacks >= 1

        # Timeout falls back cleanly without raising
        state.mode = "slow"
        obs_slow, _ = _letterboxed_obs(elapsed_s=20.4)
        a_slow = agent.step(obs_slow, tools)
        assert a_slow.tool == "skip"
        assert actor.fallbacks >= 2

        # New-game reset clears counters cleanly
        obs_reset, _ = _letterboxed_obs(elapsed_s=0.0, last_action={})
        state.mode = "click"
        a_new = agent.step(obs_reset, tools)
        assert a_new.tool == "click"
        assert actor.calls == 1
        assert actor.fallbacks == 0
    finally:
        server.shutdown()
