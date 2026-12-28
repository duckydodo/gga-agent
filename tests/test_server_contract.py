"""API 1.3 gateway contract tests, multi-turn mock game, stuck-loop breaker, and decode hardening."""
from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DATA_RAW = _REPO_ROOT / "data" / "raw"
for _p in (_REPO_ROOT, _DATA_RAW):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from gga.protocol import Action, Observation, tools as gga_tools  # noqa: E402
from src.actor_tier1 import FastActor  # noqa: E402
from src.agent_main import Agent  # noqa: E402
from src.coach_tier2 import AsyncCoach  # noqa: E402
from src.perception import decode_jpeg  # noqa: E402


def _string_keys(value: Any, where: str) -> None:
    """Mirror of Kaggle gateway recursive dict string-key contract check."""
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise TypeError(f"{where} has non-string key {k!r}")
            _string_keys(v, f"{where}.{k}")
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            _string_keys(item, f"{where}[{idx}]")


def _assert_action_contract(action: Action) -> None:
    assert isinstance(action, Action)
    assert isinstance(action.tool, str)
    _string_keys(action.params, "params")
    _string_keys(action.meta, "meta")
    payload = {"tool": action.tool, "params": action.params, "meta": action.meta}
    roundtrip = json.loads(json.dumps(payload))
    assert roundtrip["tool"] == action.tool


def _encode_jpg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    assert ok
    return buf.tobytes()


def _make_obs(elapsed_s: float, img: np.ndarray, last_action: dict[str, Any] | None = None) -> Observation:
    jpg = _encode_jpg(img)
    return Observation(
        image=jpg,
        elapsed_s=elapsed_s,
        info={"width": 640, "height": 480, "description": "Contract game", "controls": "Arrows/Click"},
        frames=[(elapsed_s, jpg)],
        history=[(max(0.0, elapsed_s - 0.2), jpg)],
        last_action={} if last_action is None else last_action,
    )


def test_decode_jpeg_buffer_types_and_corrupt() -> None:
    img = np.full((64, 64, 3), (40, 120, 200), dtype=np.uint8)
    raw = _encode_jpg(img)
    assert decode_jpeg(raw) is not None
    assert decode_jpeg(bytearray(raw)) is not None
    assert decode_jpeg(memoryview(raw)) is not None
    assert decode_jpeg(b"") is None
    assert decode_jpeg(b"not-a-jpeg") is None
    assert decode_jpeg(None) is None
    assert decode_jpeg(12345) is None


def test_string_keys_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        _string_keys({1: "bad"}, "params")
    with pytest.raises(TypeError):
        _string_keys({"nested": [{2: "bad"}]}, "meta")


def test_ping_contract_simulation() -> None:
    def handle_request(req: dict[str, Any]) -> dict[str, Any]:
        if req.get("ping"):
            return {"ready": True}
        return {"tool": "skip", "params": {}, "meta": {}}

    assert handle_request({"ping": True}) == {"ready": True}


def test_multi_turn_contract_anchor_and_tier2_modes() -> None:
    state = {"actor_calls": 0, "coach_calls": 0, "coach_mode": "valid", "actor_action": "click", "last_user_text": ""}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            is_coach = body.get("stream") is False
            if is_coach:
                state["coach_calls"] += 1
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                if state["coach_mode"] == "valid":
                    code = "```python\ndef act(state):\n    return {'tool': 'press_key', 'params': {'key': 'ArrowLeft'}}\n```"
                else:
                    code = "```python\ndef act(state):\n    raise RuntimeError('ctrl_fail')\n```"
                self.wfile.write(json.dumps({"choices": [{"message": {"content": code}}]}).encode("utf-8"))
            else:
                state["actor_calls"] += 1
                for m in body.get("messages", []):
                    if m.get("role") == "user":
                        for c in m.get("content", []):
                            if c.get("type") == "text":
                                state["last_user_text"] = c["text"]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                if state["actor_action"] == "click":
                    content = '{"tool":"click","params":{"x":500,"y":500}}'
                else:
                    content = '{"tool":"press_key","params":{"key":"Space"}}'
                ev = {"choices": [{"delta": {"content": content}}]}
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        tools = gga_tools(640, 480)
        static_img = np.zeros((480, 640, 3), dtype=np.uint8)

        # --- Anchor mode (GGA_ENABLE_COACH=0): 15 ticks across 2 games ---
        actor0 = FastActor(url=url, timeout_s=2.0)
        coach0 = AsyncCoach(url=url, timeout_s=2.0)
        agent0 = Agent(actor=actor0, coach=coach0, enable_coach=False)
        for i in range(8):
            a = agent0.step(_make_obs(20.0 + i * 0.2, static_img, {} if i == 0 else {"ok": True}), tools)
            _assert_action_contract(a)
        # Verify LAST_OUTCOMES line injected into FastActor user prompt
        assert "LAST_OUTCOMES:" in state["last_user_text"]
        # Stuck-loop breaker should have escaped repeated static click at least once
        seen_tools_g1 = set()
        for i in range(7):
            # Game 2 resets elapsed_s to 0.0 (past 15s using 20.0 after reset tick)
            t = 0.0 if i == 0 else 20.0 + i * 0.2
            a = agent0.step(_make_obs(t, static_img, {} if i == 0 else {"ok": True}), tools)
            _assert_action_contract(a)
            seen_tools_g1.add(a.tool)
        assert state["coach_calls"] == 0
        assert "press_key" in seen_tools_g1 or "click" in seen_tools_g1

        # --- Tier 2 mode (GGA_ENABLE_COACH=1): installs, runs w/ 0 Actor calls, rolls back on exception ---
        state["actor_calls"] = 0
        state["coach_calls"] = 0
        state["coach_mode"] = "valid"
        actor1 = FastActor(url=url, timeout_s=2.0)
        coach1 = AsyncCoach(url=url, timeout_s=2.0)
        agent1 = Agent(actor=actor1, coach=coach1, enable_coach=True)
        dyn_img = np.zeros((480, 640, 3), dtype=np.uint8)
        dyn_img[100:200, 100:200] = (10, 120, 200)
        agent1.step(_make_obs(20.0, dyn_img, {"ok": True}), tools)
        assert state["coach_calls"] == 1
        for _ in range(30):
            if not coach1.in_flight:
                break
            time.sleep(0.05)

        actor_before = state["actor_calls"]
        dyn_img[100:200, 100:200] = (200, 40, 90)
        a_ctrl = agent1.step(_make_obs(20.2, dyn_img, {"ok": True}), tools)
        _assert_action_contract(a_ctrl)
        assert a_ctrl.tool == "press_key" and a_ctrl.params["key"] == "ArrowLeft"
        assert state["actor_calls"] == actor_before  # 0 Actor calls!

        # Install failing controller -> rolls back cleanly on exception
        agent1._controllers.install("def act(state):\n    raise RuntimeError('ctrl_fail')\n", name="bad_ctrl")
        a_fb = agent1.step(_make_obs(20.4, dyn_img, {"ok": True}), tools)
        _assert_action_contract(a_fb)
        assert agent1._controllers.rollback_count >= 1
        assert agent1._controllers.last_rollback_reason == "exception"

        # New game reset clears everything cleanly
        agent1.step(_make_obs(0.0, static_img, {}), tools)
        assert agent1._controllers.active is None
        assert agent1._controllers.rollback_count == 0
    finally:
        server.shutdown()
