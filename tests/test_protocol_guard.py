"""Comprehensive unit tests for src/protocol_guard.py."""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DATA_RAW = _REPO_ROOT / "data" / "raw"
for _p in (_REPO_ROOT, _DATA_RAW):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from gga.protocol import Action, Observation, tools as gga_tools  # noqa: E402
from src.protocol_guard import (  # noqa: E402
    WatchdogRunner,
    detect_new_game,
    safe_step,
    sanitize_action,
)


def _make_obs(elapsed_s: float = 0.2, width: int = 640, height: int = 480, last_action=None) -> Observation:
    return Observation(
        image=b"",
        elapsed_s=elapsed_s,
        info={"width": width, "height": height, "remaining_s": 60.0},
        last_action={} if last_action is None else last_action,
    )


def test_coordinate_clamping_and_invalid_values() -> None:
    obs = _make_obs(width=640, height=480)
    t = gga_tools(640, 480)

    # Out of bounds & negative & float
    a = sanitize_action(Action("click", {"x": -10, "y": 999.7}), obs, t)
    assert a.tool == "click"
    assert a.params == {"x": 0, "y": 479}

    # String numbers
    a = sanitize_action(Action("move", {"x": "100.4", "y": "200.6"}), obs, t)
    assert a.tool == "move"
    assert a.params == {"x": 100, "y": 201}

    # NaN / inf / None -> skip
    for bad_x in (math.nan, math.inf, -math.inf, None, "abc"):
        a = sanitize_action(Action("click", {"x": bad_x, "y": 10}), obs, t)
        assert a.tool == "skip"


def test_drag_clamping() -> None:
    obs = _make_obs(width=640, height=480)
    t = gga_tools(640, 480)
    a = sanitize_action(
        Action("drag", {"x": -5, "y": 500, "x2": 1000, "y2": -1, "hold_ms": 999999}),
        obs,
        t,
    )
    assert a.tool == "drag"
    assert a.params["x"] == 0
    assert a.params["y"] == 479
    assert a.params["x2"] == 639
    assert a.params["y2"] == 0
    assert a.params["hold_ms"] == 10_000


def test_key_validation_and_normalization() -> None:
    obs = _make_obs()
    t = gga_tools(640, 480)

    for raw, expected in [
        ("Digit1", "1"),
        ("ArrowLeft", "ArrowLeft"),
        ("Space", "Space"),
        ("Enter", "Enter"),
        ("space", "Space"),
        ("esc", "Escape"),
        ("KeyW", "w"),
        ("a", "a"),
    ]:
        a = sanitize_action(Action("press_key", {"key": raw}), obs, t)
        assert a.tool == "press_key", f"failed for {raw!r}"
        assert a.params["key"] == expected

    # Invalid keys cleanly fall back to skip without raising
    for bad in ("", "NotARealKey", None, 123, "\x00"):
        a = sanitize_action(Action("press_key", {"key": bad}), obs, t)
        assert a.tool == "skip"


def test_sequence_truncation_micro_wait_and_release_hygiene() -> None:
    obs = _make_obs(width=640, height=480)
    t = gga_tools(640, 480)

    # Repeated same-key taps should get a 35 ms wait between them, plus final release step
    seq = Action(
        "sequence",
        {
            "steps": [
                {"keys": ["ArrowLeft"], "duration_ms": 100},
                {"keys": ["ArrowLeft"], "duration_ms": 100},
            ]
        },
    )
    a = sanitize_action(seq, obs, t, max_seq_ms=2500, max_seq_steps=60)
    assert a.tool == "sequence"
    steps = a.params["steps"]
    assert len(steps) == 4  # tap, 35ms wait, tap, 0ms release
    assert steps[1] == {"keys": [], "duration_ms": 35}
    assert steps[-1] == {"keys": [], "buttons": [], "duration_ms": 0}

    # Truncation over step cap and duration cap
    many = Action(
        "sequence",
        {"steps": [{"keys": ["a"], "duration_ms": 500} for _ in range(50)]},
    )
    a2 = sanitize_action(many, obs, t, max_seq_ms=1000, max_seq_steps=5)
    assert a2.tool == "sequence"
    total_ms = sum(s.get("duration_ms", 0) for s in a2.params["steps"])
    assert total_ms <= 1000
    assert len(a2.params["steps"]) <= 5


def test_malformed_tool_and_inner_exception() -> None:
    obs = _make_obs()
    t = gga_tools(640, 480)

    assert sanitize_action(Action("nonexistent_tool", {}), obs, t).tool == "skip"
    assert sanitize_action("not an action", obs, t).tool == "skip"
    assert sanitize_action(Action("click", {}), obs, t).tool == "skip"

    def boom(_obs, _tools):
        raise RuntimeError("kaboom")

    a = safe_step(boom, obs, t, timeout_s=1.0)
    assert a.tool == "skip"


def test_watchdog_timeout() -> None:
    obs = _make_obs()
    t = gga_tools(640, 480)

    def slow(_obs, _tools):
        time.sleep(1.0)
        return Action("click", {"x": 10, "y": 10})

    t0 = time.monotonic()
    a = WatchdogRunner(timeout_s=0.15).run(slow, obs, t)
    dt = time.monotonic() - t0
    assert a.tool == "skip"
    assert dt < 0.35


def test_detect_new_game() -> None:
    assert detect_new_game(_make_obs(elapsed_s=0.0, last_action={}), None) is True
    assert detect_new_game(_make_obs(elapsed_s=0.4, last_action={"tool": "skip"}), 0.2) is False
    # Elapsed jumped backwards -> new game
    assert detect_new_game(_make_obs(elapsed_s=0.2, last_action={"tool": "skip"}), 12.4) is True
    # Near 0 with empty last_action -> new game
    assert detect_new_game(_make_obs(elapsed_s=0.2, last_action={}), 0.2) is True
