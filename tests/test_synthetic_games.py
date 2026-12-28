"""End-to-end synthetic game tests: Coach repair loop, keyboard-only filtering, and title-screen transition."""
from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DATA_RAW = _REPO_ROOT / "data" / "raw"
for _p in (_REPO_ROOT, _DATA_RAW):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.eval_synthetic_games import MenuStartPuzzleEnv, PaddleDodgeEnv, TargetClickerEnv  # noqa: E402
from src.actor_tier1 import FastActor  # noqa: E402
from src.agent_main import Agent  # noqa: E402
from src.coach_tier2 import AsyncCoach  # noqa: E402


def _wait_coach(coach: AsyncCoach) -> None:
    for _ in range(40):
        if not coach.in_flight:
            return
        time.sleep(0.05)


def test_target_clicker_coach_repair_loop() -> None:
    state = {"coach_calls": 0, "actor_calls": 0, "saw_traceback": False, "saw_schema": False}

    buggy_code = """```python
def act(state):
    raise KeyError('missing_target_key')
```"""
    repaired_code = """```python
def act(state):
    bgr = state["bgr"]
    red = (bgr[:, :, 2] > 200) & (bgr[:, :, 0] < 80)
    ys, xs = np.where(red)
    if xs.size == 0:
        return None
    xn = int(999 * float(np.mean(xs)) / max(1, state["w"] - 1))
    yn = int(999 * float(np.mean(ys)) / max(1, state["h"] - 1))
    return {"tool": "click", "params": {"x": xn, "y": yn}, "normalized": True}
```"""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            is_coach = body.get("stream") is False
            if is_coach:
                state["coach_calls"] += 1
                full_text = json.dumps(body.get("messages", []))
                if "CONTROLLER_STATE_SCHEMA" in full_text:
                    state["saw_schema"] = True
                if "missing_target_key" in full_text and "REPAIR_CONTEXT" in full_text:
                    state["saw_traceback"] = True
                code = buggy_code if state["coach_calls"] == 1 else repaired_code
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"choices": [{"message": {"content": code}}]}).encode("utf-8"))
            else:
                state["actor_calls"] += 1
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
        env = TargetClickerEnv()
        actor = FastActor(url=url, timeout_s=2.0)
        coach = AsyncCoach(url=url, timeout_s=2.0)
        agent = Agent(actor=actor, coach=coach, enable_coach=True)
        tools = env.tools()

        # Tick 1: dispatches Coach -> returns buggy controller
        agent.step(env.observe(20.0, {"ok": True}), tools)
        _wait_coach(coach)
        assert state["saw_schema"] is True

        # Tick 2: installs buggy controller, executes it, hits KeyError -> rollback + repair dispatch
        env.step(agent.step(env.observe(20.2, {"ok": True}), tools))
        _wait_coach(coach)
        assert agent._controllers.rollback_count >= 1
        assert state["saw_traceback"] is True

        # Tick 3+: installs repaired controller, runs with 0 Actor HTTP calls and scores positive points!
        actor_before = state["actor_calls"]
        for i in range(6):
            obs = env.observe(20.4 + i * 0.2, {"ok": True})
            a = agent.step(obs, tools)
            env.step(a)
        assert env.score >= 3
        assert state["actor_calls"] == actor_before
    finally:
        server.shutdown()


def test_paddle_dodge_keyboard_only_never_emits_click() -> None:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            # Intentionally emit a disallowed click tool to verify strict filtering
            ev = {"choices": [{"delta": {"content": '{"tool":"click","params":{"x":500,"y":500}}'}}]}
            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        env = PaddleDodgeEnv()
        actor = FastActor(url=url, timeout_s=2.0)
        agent = Agent(actor=actor, enable_coach=False)
        tools = env.tools()
        for i in range(10):
            a = agent.step(env.observe(20.0 + i * 0.2, {"ok": True}), tools)
            assert a.tool != "click"
            env.step(a)
        # Verify stuck-loop escape on keyboard-only tools never emits click
        escape = agent._stuck_escape_action(env.observe(25.0), tools)
        assert escape.tool in ("press_key", "skip")
    finally:
        server.shutdown()


def test_menu_start_puzzle_leaves_title_and_expands_crop() -> None:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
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
        env = MenuStartPuzzleEnv()
        actor = FastActor(url=url, timeout_s=2.0)
        agent = Agent(actor=actor, enable_coach=False)
        tools = env.tools()
        for i in range(6):
            a = agent.step(env.observe(0.2 * i, {} if i == 0 else {"ok": True}), tools)
            env.step(a)
        assert env.started is True
        assert agent._cropper.is_cropped is False
    finally:
        server.shutdown()
