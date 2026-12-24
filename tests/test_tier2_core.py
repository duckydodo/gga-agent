"""Unit tests for Tier 2 deterministic core: ControllerManager sandbox and APCSupervisor."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DATA_RAW = _REPO_ROOT / "data" / "raw"
for _p in (_REPO_ROOT, _DATA_RAW):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from gga.protocol import Observation, tools as gga_tools  # noqa: E402
from src.apc_supervisor import APCSupervisor  # noqa: E402
from src.controller_sandbox import ControllerManager, SandboxViolation, validate_controller_ast  # noqa: E402
from src.perception import CanvasCropper, FrameTelemetry  # noqa: E402


def _obs(elapsed_s: float = 1.0) -> Observation:
    return Observation(image=b"", elapsed_s=elapsed_s, info={"width": 640, "height": 480})


def test_ast_sandbox_rejects_banned_code() -> None:
    bad_snippets = [
        "import os\ndef act(state): return None",
        "def act(state): return open('/etc/passwd')",
        "def act(state): return __import__('os')",
        "def act(state): return eval('1+1')",
        "def act(state): return getattr(state, '__class__')",
        "def helper(): pass",  # missing act()
    ]
    for code in bad_snippets:
        with pytest.raises(SandboxViolation):
            validate_controller_ast(code)


def test_controller_timeout_and_valid_numpy_controller() -> None:
    obs = _obs(elapsed_s=1.0)
    tools = gga_tools(640, 480)
    cropper = CanvasCropper()
    tel = FrameTelemetry()
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[100:200, 300:400] = (255, 255, 255)

    # Valid NumPy/OpenCV controller executes fast and returns sanitized Action
    mgr = ControllerManager(per_tick_timeout_s=0.08, max_timeouts=2)
    valid_code = """
def act(state):
    arr = state["img"]
    mean_val = float(np.mean(arr))
    if mean_val > 0:
        return {"tool": "click", "params": {"x": 500, "y": 500}, "normalized": True}
    return None
"""
    mgr.install(valid_code, name="bright_click")
    t0 = time.perf_counter()
    action = mgr.step(obs, tools, img, cropper, tel)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert action is not None and action.tool == "click"
    assert dt_ms < 50.0

    # Infinite loop is caught cleanly by per-tick timeout and rolled back on 2nd timeout
    hang_code = "def act(state):\n    while True: pass\n"
    mgr.install(hang_code, name="hang")
    assert mgr.step(obs, tools, img, cropper, tel) is None
    assert mgr.active.name == "hang"
    assert mgr.step(obs, tools, img, cropper, tel) is None
    assert mgr.active is not None and mgr.active.name == "bright_click"
    assert mgr.last_rollback_reason == "timeout"


def test_controller_rollback_on_exception_and_static_stall() -> None:
    obs = _obs(elapsed_s=2.0)
    tools = gga_tools(640, 480)
    cropper = CanvasCropper()
    tel = FrameTelemetry()
    img = np.zeros((480, 640, 3), dtype=np.uint8)

    mgr = ControllerManager(max_static_ticks=8)
    good_code = "def act(state): return {'tool': 'press_key', 'params': {'key': 'Space'}}"
    bad_code = "def act(state): raise ValueError('boom_ctrl')"
    mgr.install(good_code, name="good")
    mgr.install(bad_code, name="bad")

    assert mgr.step(obs, tools, img, cropper, tel) is None
    assert mgr.active is not None and mgr.active.name == "good"
    assert mgr.last_rollback_reason == "exception"
    assert mgr.last_error is not None and "boom_ctrl" in mgr.last_error

    # Auto-demote on >= 8 consecutive static ticks
    tel.is_static = True
    for _ in range(8):
        mgr.step(obs, tools, img, cropper, tel)
    assert mgr.active is None
    assert mgr.last_rollback_reason == "static_stall"


def test_apc_supervisor_floors_priority_staleness_and_silence() -> None:
    apc = APCSupervisor()

    # Discovery thinking floor >= 2400 even if lower requested
    d = apc.update(elapsed_s=5.0, requested_thinking_tokens=500)
    assert d.coach_thinking_budget >= 2400

    # Cruise thinking floor >= 1200 during steady play
    d2 = apc.update(elapsed_s=100.0, requested_thinking_tokens=100)
    assert d2.coach_thinking_budget >= 1200

    # Normal climbing stays silent (emit_coach_alert=False)
    d_silent = apc.update(elapsed_s=105.0, actor_p95_ms=200.0, consecutive_static_ticks=0)
    assert d_silent.emit_coach_alert is False
    assert d_silent.allow_coach_dispatch is False

    # Actor priority gate blocks Coach when latency spikes or in-flight
    assert apc.update(elapsed_s=150.0, actor_p95_ms=750.0).allow_coach_dispatch is False
    assert apc.update(elapsed_s=150.0, actor_in_flight=True).allow_coach_dispatch is False

    # Fault (rollback) triggers Coach alert
    d_fault = apc.update(elapsed_s=151.0, actor_p95_ms=100.0, rollback_count=1)
    assert d_fault.allow_coach_dispatch is True
    assert d_fault.emit_coach_alert is True

    # Stale reply (> 12s) dropped
    assert apc.is_coach_reply_fresh(dispatched_elapsed_s=10.0, current_elapsed_s=20.0) is True
    assert apc.is_coach_reply_fresh(dispatched_elapsed_s=10.0, current_elapsed_s=25.0) is False


def test_no_hardcoded_paths_in_src() -> None:
    src_dir = _REPO_ROOT / "src"
    for py in src_dir.glob("*.py"):
        text = py.read_text(encoding="utf-8")
        assert "/home/" not in text, f"Hardcoded /home/ found in {py}"
        assert "/kaggle/input" not in text, f"Hardcoded /kaggle/input found in {py}"
