"""Defensive action sanitization, reset detection, and watchdog runner for GGA."""
from __future__ import annotations

import logging
import math
import threading
from typing import Any, Callable, Iterable

from gga.protocol import (
    BUTTONS,
    MAX_HOLD_MS,
    MAX_KEYS,
    MAX_STEPS,
    NAMED_KEYS,
    Action,
    Observation,
    ToolSpec,
    normalize_key,
    valid_key,
)

logger = logging.getLogger(__name__)

DEFAULT_WATCHDOG_S = 65.0
REPEAT_TAP_WAIT_MS = 35
_MS_PER_FRAME = 50.0  # 20 fps


def _skip(meta: dict[str, Any] | None = None) -> Action:
    return Action(tool="skip", params={}, meta=dict(meta) if isinstance(meta, dict) else {})


def _viewport_from_obs(obs: Observation) -> tuple[int, int]:
    info = getattr(obs, "info", None)
    if isinstance(info, dict):
        w = info.get("width", 1600)
        h = info.get("height", 1000)
    else:
        w, h = 1600, 1000
    try:
        wi = int(w)
        hi = int(h)
    except (TypeError, ValueError):
        return (1600, 1000)
    return (max(1, wi), max(1, hi))


def _clamp_int(val: Any, lo: int, hi: int, default: int = 0) -> int | None:
    """Safely cast val to int and clamp to [lo, hi]. Returns None for non-finite/None."""
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    iv = int(round(f))
    if iv < lo:
        return lo
    if iv > hi:
        return hi
    return iv


def _sanitize_key(raw: Any) -> str | None:
    """Validate and normalize a key name against gga.protocol.NAMED_KEYS and ASCII."""
    if not isinstance(raw, str):
        return None
    if not raw:
        return None
    # Preserve Digit1 -> "1" / KeyA -> "a" normalization via gga.protocol.normalize_key
    norm = normalize_key(raw)
    if not norm:
        return None
    if (len(norm) == 1 and " " <= norm <= "~") or norm in NAMED_KEYS:
        if valid_key(norm):
            return norm
    return None


def _sanitize_button(raw: Any) -> str:
    if isinstance(raw, str) and raw in BUTTONS:
        return raw
    return "left"


def _step_duration_ms(step: dict[str, Any]) -> float:
    if "duration_ms" in step and step["duration_ms"] is not None:
        return float(step["duration_ms"])
    if "duration_frames" in step and step["duration_frames"] is not None:
        return float(step["duration_frames"]) * _MS_PER_FRAME
    return 0.0


def _sanitize_sequence(
    raw_steps: Any,
    width: int,
    height: int,
    max_seq_ms: int,
    max_seq_steps: int,
) -> dict[str, Any] | None:
    if not isinstance(raw_steps, (list, tuple)) or not raw_steps:
        return None

    step_cap = max(1, min(int(max_seq_steps), MAX_STEPS))
    ms_cap = max(0, int(max_seq_ms))

    cleaned: list[dict[str, Any]] = []
    total_ms = 0.0
    prev_keys: tuple[str, ...] = ()

    for raw in raw_steps:
        if len(cleaned) >= step_cap:
            break
        if not isinstance(raw, dict):
            continue

        step: dict[str, Any] = {}

        # Keys
        raw_keys = raw.get("keys")
        if raw_keys is not None:
            if not isinstance(raw_keys, (list, tuple)):
                continue
            keys_out: list[str] = []
            seen: set[str] = set()
            for rk in raw_keys:
                sk = _sanitize_key(rk)
                if sk is not None and sk not in seen:
                    seen.add(sk)
                    keys_out.append(sk)
                if len(keys_out) >= MAX_KEYS:
                    break
            step["keys"] = keys_out

        # Buttons
        raw_buttons = raw.get("buttons")
        if raw_buttons is not None:
            if isinstance(raw_buttons, (list, tuple)):
                btns: list[str] = []
                for rb in raw_buttons:
                    if isinstance(rb, str) and rb in BUTTONS and rb not in btns:
                        btns.append(rb)
                    if len(btns) >= len(BUTTONS):
                        break
                step["buttons"] = btns

        # Coordinates (both or neither)
        if "x" in raw and "y" in raw and raw["x"] is not None and raw["y"] is not None:
            cx = _clamp_int(raw["x"], 0, width - 1)
            cy = _clamp_int(raw["y"], 0, height - 1)
            if cx is not None and cy is not None:
                step["x"] = cx
                step["y"] = cy

        # Duration: exactly one of duration_ms or duration_frames
        if "duration_frames" in raw and raw["duration_frames"] is not None and (
            "duration_ms" not in raw or raw["duration_ms"] is None
        ):
            df = _clamp_int(raw["duration_frames"], 0, MAX_STEPS)
            if df is None:
                df = 0
            step["duration_frames"] = df
        else:
            dm = _clamp_int(raw.get("duration_ms"), 0, MAX_HOLD_MS)
            if dm is None:
                dm = 0
            step["duration_ms"] = dm

        cur_keys = tuple(step.get("keys", ()))
        # Insert a 35 ms release/wait between consecutive identical key taps
        if (
            cur_keys
            and cur_keys == prev_keys
            and len(cleaned) + 1 < step_cap
            and total_ms + REPEAT_TAP_WAIT_MS <= ms_cap
        ):
            cleaned.append({"keys": [], "duration_ms": REPEAT_TAP_WAIT_MS})
            total_ms += REPEAT_TAP_WAIT_MS

        dur_ms = _step_duration_ms(step)
        if total_ms + dur_ms > ms_cap:
            remaining = max(0, int(round(ms_cap - total_ms)))
            if remaining == 0 and cleaned:
                break
            step.pop("duration_frames", None)
            step["duration_ms"] = remaining
            dur_ms = float(remaining)

        cleaned.append(step)
        total_ms += dur_ms
        prev_keys = cur_keys

        if total_ms >= ms_cap:
            break

    if not cleaned:
        return None

    # Release hygiene: if the final step leaves keys or buttons held and we have room,
    # append an explicit release step (duration_ms=0).
    last = cleaned[-1]
    if (last.get("keys") or last.get("buttons")) and len(cleaned) < step_cap:
        cleaned.append({"keys": [], "buttons": [], "duration_ms": 0})

    return {"steps": cleaned}


def sanitize_action(
    action: Any,
    obs: Observation,
    tools: Iterable[ToolSpec],
    max_seq_ms: int = 2500,
    max_seq_steps: int = 60,
) -> Action:
    """Validate and sanitize an Action against obs viewport and active tools."""
    if not isinstance(action, Action):
        return _skip()

    meta = dict(action.meta) if isinstance(action.meta, dict) else {}
    tool_names = {t.name for t in tools if hasattr(t, "name")}
    tool = action.tool
    if not isinstance(tool, str) or (tool_names and tool not in tool_names):
        return _skip(meta)

    if tool == "skip":
        return Action(tool="skip", params={}, meta=meta)

    params = action.params if isinstance(action.params, dict) else {}
    width, height = _viewport_from_obs(obs)

    if tool == "click":
        x = _clamp_int(params.get("x"), 0, width - 1)
        y = _clamp_int(params.get("y"), 0, height - 1)
        if x is None or y is None:
            return _skip(meta)
        out: dict[str, Any] = {"x": x, "y": y}
        if "button" in params and params["button"] is not None:
            out["button"] = _sanitize_button(params["button"])
        return Action(tool="click", params=out, meta=meta)

    if tool == "move":
        x = _clamp_int(params.get("x"), 0, width - 1)
        y = _clamp_int(params.get("y"), 0, height - 1)
        if x is None or y is None:
            return _skip(meta)
        return Action(tool="move", params={"x": x, "y": y}, meta=meta)

    if tool == "drag":
        x = _clamp_int(params.get("x"), 0, width - 1)
        y = _clamp_int(params.get("y"), 0, height - 1)
        x2 = _clamp_int(params.get("x2"), 0, width - 1)
        y2 = _clamp_int(params.get("y2"), 0, height - 1)
        if None in (x, y, x2, y2):
            return _skip(meta)
        out = {"x": x, "y": y, "x2": x2, "y2": y2}
        if "hold_ms" in params and params["hold_ms"] is not None:
            hm = _clamp_int(params["hold_ms"], 1, MAX_HOLD_MS)
            if hm is not None:
                out["hold_ms"] = hm
        if "button" in params and params["button"] is not None:
            out["button"] = _sanitize_button(params["button"])
        return Action(tool="drag", params=out, meta=meta)

    if tool == "scroll":
        x = _clamp_int(params.get("x"), 0, width - 1)
        y = _clamp_int(params.get("y"), 0, height - 1)
        dy = _clamp_int(params.get("dy"), -3000, 3000)
        dx = _clamp_int(params.get("dx"), -3000, 3000) if params.get("dx") is not None else 0
        if x is None or y is None or dy is None:
            return _skip(meta)
        if dx is None:
            dx = 0
        if dx == 0 and dy == 0:
            return _skip(meta)
        return Action(tool="scroll", params={"x": x, "y": y, "dx": dx, "dy": dy}, meta=meta)

    if tool == "press_key":
        key = _sanitize_key(params.get("key"))
        if key is None:
            return _skip(meta)
        out = {"key": key}
        if "hold_ms" in params and params["hold_ms"] is not None:
            hm = _clamp_int(params["hold_ms"], 1, MAX_HOLD_MS)
            if hm is not None:
                out["hold_ms"] = hm
        return Action(tool="press_key", params=out, meta=meta)

    if tool == "hold_keys":
        raw_keys = params.get("keys")
        if not isinstance(raw_keys, (list, tuple)):
            return _skip(meta)
        keys_out: list[str] = []
        for rk in raw_keys:
            sk = _sanitize_key(rk)
            if sk is not None and sk not in keys_out:
                keys_out.append(sk)
            if len(keys_out) >= MAX_KEYS:
                break
        dm = _clamp_int(params.get("duration_ms"), 1, MAX_HOLD_MS)
        if not keys_out or dm is None:
            return _skip(meta)
        return Action(tool="hold_keys", params={"keys": keys_out, "duration_ms": dm}, meta=meta)

    if tool in ("key_down", "key_up"):
        key = _sanitize_key(params.get("key"))
        if key is None:
            return _skip(meta)
        return Action(tool=tool, params={"key": key}, meta=meta)

    if tool == "wait":
        dm = _clamp_int(params.get("duration_ms"), 1, MAX_HOLD_MS)
        if dm is None:
            return _skip(meta)
        out = {"duration_ms": dm}
        if isinstance(params.get("release_inputs"), bool):
            out["release_inputs"] = params["release_inputs"]
        return Action(tool="wait", params=out, meta=meta)

    if tool == "sequence":
        seq = _sanitize_sequence(
            params.get("steps"),
            width=width,
            height=height,
            max_seq_ms=max_seq_ms,
            max_seq_steps=max_seq_steps,
        )
        if seq is None:
            return _skip(meta)
        return Action(tool="sequence", params=seq, meta=meta)

    return _skip(meta)


def detect_new_game(obs: Observation, prev_elapsed_s: float | None) -> bool:
    """Detect whether `obs` is the first frame of a new game episode.

    Per `gga/protocol.py`, `obs.elapsed_s` resets near 0 on a new game, and
    `obs.last_action` is `{}` before the first action of a game.
    """
    if prev_elapsed_s is None:
        return True
    try:
        elapsed = float(obs.elapsed_s)
    except (TypeError, ValueError):
        return False
    if elapsed < float(prev_elapsed_s):
        return True
    last_action = getattr(obs, "last_action", None)
    if isinstance(last_action, dict) and not last_action and elapsed <= 0.5:
        return True
    return False


class WatchdogRunner:
    """Executes step_fn in a daemon thread with a hard outer timeout."""

    def __init__(self, timeout_s: float = DEFAULT_WATCHDOG_S) -> None:
        self.timeout_s = float(timeout_s)

    def run(
        self,
        step_fn: Callable[[Observation, list[ToolSpec]], Action],
        obs: Observation,
        tools: list[ToolSpec],
    ) -> Action:
        result_box: list[Action] = []
        error_box: list[BaseException] = []
        done = threading.Event()

        def _worker() -> None:
            try:
                result_box.append(step_fn(obs, tools))
            except BaseException as exc:  # noqa: BLE001
                error_box.append(exc)
            finally:
                done.set()

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

        if not done.wait(self.timeout_s):
            logger.warning("step watchdog timeout after %.2fs; returning skip", self.timeout_s)
            return _skip({"guard": "timeout"})

        if error_box:
            logger.warning("step raised %s: %s; returning skip", type(error_box[0]).__name__, error_box[0])
            return _skip({"guard": "exception"})

        if not result_box:
            return _skip({"guard": "empty"})

        return sanitize_action(result_box[0], obs, tools)


def safe_step(
    step_fn: Callable[[Observation, list[ToolSpec]], Action],
    obs: Observation,
    tools: list[ToolSpec],
    timeout_s: float = DEFAULT_WATCHDOG_S,
) -> Action:
    """Convenience wrapper around WatchdogRunner."""
    return WatchdogRunner(timeout_s=timeout_s).run(step_fn, obs, tools)
