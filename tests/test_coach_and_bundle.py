"""Tests for AsyncCoach integration in Agent and the offline Kaggle bundler."""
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
from scripts.bundle_kaggle_agent import build_bundle  # noqa: E402
from src.actor_tier1 import FastActor  # noqa: E402
from src.agent_main import Agent  # noqa: E402
from src.coach_tier2 import AsyncCoach  # noqa: E402


def _make_obs(elapsed_s: float = 20.0, static: bool = False) -> Observation:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    if not static:
        img[100:200, 100:200] = (int(elapsed_s * 10) % 255, 180, 90)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    assert ok
    return Observation(
        image=buf.tobytes(),
        elapsed_s=elapsed_s,
        info={"width": 640, "height": 480, "description": "Test", "controls": "Space"},
        last_action={"ok": True},
    )


def test_async_coach_installs_controller_and_drops_stale() -> None:
    counts = {"coach": 0, "actor": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            is_coach = body.get("stream") is False
            if is_coach:
                counts["coach"] += 1
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                code = "```python\ndef act(state):\n    return {'tool': 'press_key', 'params': {'key': 'Space'}}\n```"
                resp = {"choices": [{"message": {"content": code}}]}
                self.wfile.write(json.dumps(resp).encode("utf-8"))
            else:
                counts["actor"] += 1
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                ev = {"choices": [{"delta": {"content": '{"tool":"skip","params":{}}'}}]}
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        # GGA_ENABLE_COACH=0 makes zero Coach calls
        actor_off = FastActor(url=url, timeout_s=2.0)
        coach_off = AsyncCoach(url=url, timeout_s=2.0)
        agent_off = Agent(actor=actor_off, coach=coach_off, enable_coach=False)
        agent_off.step(_make_obs(elapsed_s=20.0), gga_tools(640, 480))
        assert counts["coach"] == 0

        # GGA_ENABLE_COACH=1 dispatches Coach, installs controller, runs with 0 Actor calls
        counts["coach"] = 0
        counts["actor"] = 0
        actor_on = FastActor(url=url, timeout_s=2.0)
        coach_on = AsyncCoach(url=url, timeout_s=2.0, max_coach_age_s=12.0)
        agent_on = Agent(actor=actor_on, coach=coach_on, enable_coach=True)
        tools = gga_tools(640, 480)
        agent_on.step(_make_obs(elapsed_s=20.0), tools)
        assert counts["coach"] == 1
        # Wait briefly for background thread to finish
        for _ in range(30):
            if not coach_on.in_flight:
                break
            time.sleep(0.05)

        actor_calls_before = counts["actor"]
        a_ctrl = agent_on.step(_make_obs(elapsed_s=21.0), tools)
        assert a_ctrl.tool == "press_key"
        assert a_ctrl.params["key"] == "Space"
        assert counts["actor"] == actor_calls_before  # 0 new Actor calls!

        # Stale Coach reply (>12s) is dropped
        coach_stale = AsyncCoach(url=url, timeout_s=2.0, max_coach_age_s=12.0)
        coach_stale.dispatch(_make_obs(elapsed_s=10.0), None, agent_on._cropper, agent_on._telemetry, 2400, "test")
        for _ in range(30):
            if not coach_stale.in_flight:
                break
            time.sleep(0.05)
        assert coach_stale.poll(current_elapsed_s=25.0) is None
        assert coach_stale.dropped_stale == 1
    finally:
        server.shutdown()


def test_bundle_kaggle_agent_builds_and_imports() -> None:
    out = build_bundle()
    assert out.exists()
    assert out.stat().st_size > 1000
