"""Deterministic real-time control guards for GGA."""
from __future__ import annotations

from typing import Any

from gga.protocol import Action, Observation

from src.perception import FrameTelemetry


def should_skip_active_program(
    obs: Observation,
    telemetry: FrameTelemetry,
    min_remaining_s: float = 0.18,
) -> bool:
    """Return True to keep the currently running sequence intact without interruption."""
    if telemetry.restart_detected:
        return False
    left = getattr(obs, "program_left_s", 0.0)
    try:
        left_f = float(left)
    except (TypeError, ValueError):
        return False
    return left_f > float(min_remaining_s)


def early_start_probe(
    obs: Observation,
    telemetry: FrameTelemetry,
    max_elapsed_s: float = 15.0,
) -> Action | None:
    """Cycle safe title-screen start inputs when the screen stays static early in a game.
    Never emits Escape. Returns None after `max_elapsed_s` or once the screen moves.
    """
    try:
        elapsed = float(obs.elapsed_s)
    except (TypeError, ValueError):
        return None
    if elapsed > float(max_elapsed_s):
        return None
    if telemetry.consecutive_static_ticks < 3:
        return None

    info = obs.info if isinstance(obs.info, dict) else {}
    w = int(info.get("width", 1600))
    h = int(info.get("height", 1000))
    cx = max(0, min(w - 1, w // 2))
    cy = max(0, min(h - 1, h // 2))

    # Cycle safely: center click -> Enter -> Space (never Escape)
    phase = (telemetry.consecutive_static_ticks - 3) % 3
    if phase == 0:
        return Action(tool="click", params={"x": cx, "y": cy})
    if phase == 1:
        return Action(tool="press_key", params={"key": "Enter", "hold_ms": 100})
    return Action(tool="press_key", params={"key": "Space", "hold_ms": 100})


def clear_dangling_holds(obs: Observation) -> Action | None:
    """If no program is running (`program_left_s <= 0`) and keys/buttons remain held,
    return a clean release action. Otherwise return None.
    """
    try:
        left = float(getattr(obs, "program_left_s", 0.0))
    except (TypeError, ValueError):
        left = 0.0
    if left > 0.0:
        return None

    held: Any = getattr(obs, "held", None)
    if not isinstance(held, dict):
        return None

    keys = held.get("keys") or []
    buttons = held.get("buttons") or []
    if not keys and not buttons:
        return None

    return Action(tool="sequence", params={"steps": [{"keys": [], "buttons": [], "duration_ms": 0}]})


def game_over_retry_probe(
    obs: Observation,
    telemetry: FrameTelemetry,
    saw_big_jump: bool,
    allowed_tools: set[str] | None = None,
    min_elapsed_s: float = 15.0,
    min_static_ticks: int = 2,
) -> Action | None:
    """Detect Game Over / Try Again overlay (sharp scene jump MAD>=0.18 followed by >=2 static ticks)
    and return a deterministic retry action filtered through `allowed_tools`.
    """
    if not saw_big_jump:
        return None
    try:
        elapsed = float(obs.elapsed_s)
    except (TypeError, ValueError):
        return None
    if elapsed <= float(min_elapsed_s):
        return None
    if telemetry.consecutive_static_ticks < int(min_static_ticks):
        return None

    info = obs.info if isinstance(obs.info, dict) else {}
    w = int(info.get("width", 1600))
    h = int(info.get("height", 1000))
    cx = max(0, min(w - 1, w // 2))
    cy = max(0, min(h - 1, h // 2))

    candidates: list[Action] = []
    if not allowed_tools or "click" in allowed_tools:
        candidates.append(Action(tool="click", params={"x": cx, "y": cy}))
    if not allowed_tools or "press_key" in allowed_tools:
        candidates.append(Action(tool="press_key", params={"key": "Space", "hold_ms": 100}))
        candidates.append(Action(tool="press_key", params={"key": "Enter", "hold_ms": 100}))
    if not candidates:
        return None
    idx = (telemetry.consecutive_static_ticks - int(min_static_ticks)) % len(candidates)
    return candidates[idx]
