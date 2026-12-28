"""Sandboxed Python pixel controller executor with AST validation, timeout, and KPI rollback."""
from __future__ import annotations

import ast
import logging
import math
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from gga.protocol import Action, Observation, ToolSpec

from src.perception import CanvasCropper, FrameTelemetry, MotionExtractor
from src.protocol_guard import sanitize_action

logger = logging.getLogger(__name__)

CONTROLLER_STATE_SCHEMA = """CONTROLLER_STATE_SCHEMA:
state dict passed to `def act(state: dict) -> dict | None`:
- bgr: np.ndarray (H, W, 3) uint8 BGR cropped playfield (alias: img)
- prev_bgr: np.ndarray | None, previous cropped BGR frame
- elapsed_s: float, game seconds since episode start
- w, h: int, cropped playfield width and height
- width, height: int, raw viewport width and height
- crop_box: tuple[int, int, int, int] | None (x0, y0, wc, hc)
- blobs: list[dict], moving blobs [{cx, cy, area, vx, vy}] in cropped px
- flow_dx, flow_dy: float, sparse PLK mean velocity
- mad: float, mean absolute diff [0, 1] vs previous frame
- is_static: bool, True when mad < 0.004
- last_action: dict, previous reply outcome from harness
- held: dict, currently held keys/buttons/pointer
- mem: dict, persistent per-controller scratchpad across ticks
Return: {"tool": "<allowed_tool>", "params": {...}, "normalized": True|False} or None."""

CONTROLLER_FEW_SHOT = """EXAMPLES:
# 1) Moving-target clicker using blobs
def act(state):
    blobs = state["blobs"]
    if not blobs: return None
    b = max(blobs, key=lambda x: x["area"])
    xn = int(999 * b["cx"] / max(1, state["w"] - 1))
    yn = int(999 * b["cy"] / max(1, state["h"] - 1))
    return {"tool": "click", "params": {"x": xn, "y": yn}, "normalized": True}

# 2) Paddle/dodge keyboard controller using bgr + mem
def act(state):
    bgr = state["bgr"]
    h, w = bgr.shape[:2]
    ball_ys, ball_xs = np.where(np.min(bgr[:int(h*0.75)], axis=2) > 200)
    if ball_xs.size == 0: return None
    bx = float(np.mean(ball_xs))
    last = state["mem"].get("px", w * 0.5)
    key = "ArrowRight" if bx > last else "ArrowLeft"
    state["mem"]["px"] = bx
    return {"tool": "press_key", "params": {"key": key, "hold_ms": 100}}"""

BANNED_MODULES = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "shutil",
        "pathlib",
        "urllib",
        "http",
        "ftplib",
        "ctypes",
        "importlib",
        "pickle",
        "marshal",
        "tempfile",
        "glob",
        "io",
    }
)
BANNED_CALLS = frozenset({"open", "eval", "exec", "__import__", "compile", "input", "breakpoint", "globals", "locals", "vars"})

SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "Exception": Exception,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "RuntimeError": RuntimeError,
    "True": True,
    "False": False,
    "None": None,
}


class SandboxViolation(ValueError):
    """Raised when Coach-generated controller code fails AST safety checks."""


def validate_controller_ast(code: str) -> ast.Module:
    """Parse and validate controller code against strict sandbox rules."""
    if not isinstance(code, str) or not code.strip():
        raise SandboxViolation("controller code must be a non-empty string")
    try:
        tree = ast.parse(code, filename="<controller>", mode="exec")
    except SyntaxError as exc:
        raise SandboxViolation(f"syntax error: {exc}") from exc

    has_act = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in BANNED_MODULES or root not in {"math"}:
                    raise SandboxViolation(f"banned import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in BANNED_MODULES or root not in {"math"}:
                raise SandboxViolation(f"banned import-from: {node.module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
                raise SandboxViolation(f"banned call: {node.func.id}")
            if isinstance(node.func, ast.Name) and node.func.id in ("getattr", "setattr", "delattr"):
                if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                    if node.args[1].value.startswith("__"):
                        raise SandboxViolation(f"banned dunder {node.func.id}: {node.args[1].value}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            raise SandboxViolation(f"banned dunder attribute: {node.attr}")
        elif isinstance(node, ast.FunctionDef) and node.name == "act":
            has_act = True

    if not has_act:
        raise SandboxViolation("controller code must define `def act(state: dict) -> dict | None:`")
    return tree


@dataclass
class CompiledController:
    name: str
    code: str
    fn: Any
    installed_at: float = field(default_factory=time.monotonic)
    ttl_s: float = 60.0
    timeout_count: int = 0
    static_streak: int = 0
    restart_times: deque[float] = field(default_factory=lambda: deque(maxlen=8))
    mem: dict[str, Any] = field(default_factory=dict)
    prev_bgr: np.ndarray | None = None


def compile_controller(code: str, name: str = "ctrl", ttl_s: float = 60.0) -> CompiledController:
    """Validate AST and compile controller code into a restricted globals namespace."""
    tree = validate_controller_ast(code)
    compiled = compile(tree, "<controller>", "exec")
    restricted_globals: dict[str, Any] = {
        "__builtins__": SAFE_BUILTINS,
        "np": np,
        "cv2": cv2,
        "math": math,
        "detect_moving_blobs": MotionExtractor.detect_moving_blobs,
        "track_sparse_plk": MotionExtractor.track_sparse_plk,
    }
    exec(compiled, restricted_globals, restricted_globals)  # noqa: S102
    act_fn = restricted_globals.get("act")
    if not callable(act_fn):
        raise SandboxViolation("`act` must be callable")
    return CompiledController(name=name, code=code, fn=act_fn, ttl_s=float(ttl_s))


class ControllerManager:
    """Manages active + previous known-good Python controllers with live rollback."""

    def __init__(
        self,
        per_tick_timeout_s: float = 0.08,
        ttl_s: float = 60.0,
        max_timeouts: int = 2,
        max_static_ticks: int = 8,
        restart_window_s: float = 15.0,
        max_restarts_in_window: int = 2,
    ) -> None:
        self.per_tick_timeout_s = float(per_tick_timeout_s)
        self.ttl_s = float(ttl_s)
        self.max_timeouts = int(max_timeouts)
        self.max_static_ticks = int(max_static_ticks)
        self.restart_window_s = float(restart_window_s)
        self.max_restarts_in_window = int(max_restarts_in_window)

        self.active: CompiledController | None = None
        self.previous: CompiledController | None = None
        self.last_error: str | None = None
        self.last_rollback_reason: str | None = None
        self.last_repair_context: dict[str, Any] | None = None
        self.rollback_count: int = 0

    def reset(self) -> None:
        self.active = None
        self.previous = None
        self.last_error = None
        self.last_rollback_reason = None
        self.last_repair_context = None
        self.rollback_count = 0

    def install(self, code: str, name: str = "ctrl", ttl_s: float | None = None) -> CompiledController:
        """Validate, compile, and promote a new controller (demoting current to previous)."""
        ctrl = compile_controller(code, name=name, ttl_s=self.ttl_s if ttl_s is None else ttl_s)
        if self.active is not None:
            self.previous = self.active
        self.active = ctrl
        self.last_error = None
        return ctrl

    def _rollback(self, reason: str, error: str | None = None, state_keys: list[str] | None = None) -> None:
        self.rollback_count += 1
        self.last_rollback_reason = reason
        if error is not None:
            self.last_error = error
        excerpt = self.active.code[:600] if self.active is not None else ""
        self.last_repair_context = {
            "reason": reason,
            "failed_code_excerpt": excerpt,
            "traceback": error or "",
            "state_keys": list(state_keys or []),
        }
        logger.warning("ControllerManager rollback (%s): %s", reason, error or "")
        if self.previous is not None:
            self.active = self.previous
            self.previous = None
            self.active.timeout_count = 0
            self.active.static_streak = 0
            self.active.restart_times.clear()
        else:
            self.active = None

    def _run_with_timeout(self, fn: Any, state: dict[str, Any]) -> tuple[bool, Any, str | None]:
        out: list[Any] = []
        err: list[str] = []
        done = threading.Event()

        def _worker() -> None:
            try:
                out.append(fn(state))
            except BaseException:  # noqa: BLE001
                err.append(traceback.format_exc(limit=4))
            finally:
                done.set()

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        if not done.wait(self.per_tick_timeout_s):
            return (False, None, f"timeout>{self.per_tick_timeout_s * 1000:.0f}ms")
        if err:
            return (False, None, err[0])
        return (True, out[0] if out else None, None)

    def step(
        self,
        obs: Observation,
        tools: list[ToolSpec],
        img_bgr: np.ndarray | None,
        cropper: CanvasCropper,
        telemetry: FrameTelemetry,
    ) -> Action | None:
        """Execute active controller for one tick. Returns sanitized Action or None."""
        ctrl = self.active
        if ctrl is None:
            return None

        now_mono = time.monotonic()
        if now_mono - ctrl.installed_at > ctrl.ttl_s:
            self._rollback("ttl_expired")
            return None

        # Restart window check
        if telemetry.restart_detected:
            ctrl.restart_times.append(float(obs.elapsed_s))
            cutoff = float(obs.elapsed_s) - self.restart_window_s
            while ctrl.restart_times and ctrl.restart_times[0] < cutoff:
                ctrl.restart_times.popleft()
            if len(ctrl.restart_times) >= self.max_restarts_in_window:
                self._rollback("restart_loop")
                return None

        # Static/zero-diff stall check
        if telemetry.is_static:
            ctrl.static_streak += 1
        else:
            ctrl.static_streak = 0
        if ctrl.static_streak >= self.max_static_ticks:
            self._rollback("static_stall")
            return None

        info = obs.info if isinstance(obs.info, dict) else {}
        raw_w = int(info.get("width", 1600))
        raw_h = int(info.get("height", 1000))

        # Crop playfield for bgr / w / h
        cropped: np.ndarray | None = None
        if img_bgr is not None:
            if cropper.crop_box is not None and cropper.raw_size == (raw_w, raw_h):
                x0, y0, wc, hc = cropper.crop_box
                cropped = img_bgr[y0 : y0 + hc, x0 : x0 + wc]
            else:
                cropped = img_bgr
        cw = int(cropped.shape[1]) if cropped is not None else raw_w
        ch = int(cropped.shape[0]) if cropped is not None else raw_h

        blobs: list[dict[str, float]] = []
        flow_dx = 0.0
        flow_dy = 0.0
        if cropped is not None and ctrl.prev_bgr is not None and ctrl.prev_bgr.shape[:2] == cropped.shape[:2]:
            blobs = MotionExtractor.detect_moving_blobs(ctrl.prev_bgr, cropped)
            prev_g = cv2.cvtColor(ctrl.prev_bgr, cv2.COLOR_BGR2GRAY)
            curr_g = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
            flow_dx, flow_dy, _cnt = MotionExtractor.track_sparse_plk(prev_g, curr_g, max_corners=32)

        state: dict[str, Any] = {
            "bgr": cropped,
            "img": cropped if cropped is not None else img_bgr,
            "prev_bgr": ctrl.prev_bgr,
            "elapsed_s": float(obs.elapsed_s),
            "w": cw,
            "h": ch,
            "width": raw_w,
            "height": raw_h,
            "crop_box": cropper.crop_box,
            "blobs": blobs,
            "flow_dx": float(flow_dx),
            "flow_dy": float(flow_dy),
            "mad": float(telemetry.last_mad),
            "is_static": bool(telemetry.is_static),
            "last_action": dict(obs.last_action) if isinstance(obs.last_action, dict) else {},
            "held": dict(obs.held) if isinstance(obs.held, dict) else {},
            "mem": ctrl.mem,
        }
        state_keys = sorted(state.keys())

        ok, result, err = self._run_with_timeout(ctrl.fn, state)
        if cropped is not None:
            ctrl.prev_bgr = cropped
        if not ok:
            if err and err.startswith("timeout>"):
                ctrl.timeout_count += 1
                self.last_error = err
                if ctrl.timeout_count >= self.max_timeouts:
                    self._rollback("timeout", err, state_keys=state_keys)
                return None
            self._rollback("exception", err, state_keys=state_keys)
            return None

        if result is None:
            return None
        if not isinstance(result, dict) or not isinstance(result.get("tool"), str):
            self._rollback(
                "bad_return",
                f"expected dict with 'tool', got {type(result).__name__}",
                state_keys=state_keys,
            )
            return None

        tool = result["tool"]
        allowed = {t.name for t in tools if hasattr(t, "name")}
        if allowed and tool not in allowed:
            self._rollback(
                "disallowed_tool",
                f"tool {tool!r} not in allowed tools {sorted(allowed)}",
                state_keys=state_keys,
            )
            return None

        params = dict(result.get("params")) if isinstance(result.get("params"), dict) else {}
        if result.get("normalized"):
            if "x" in params and "y" in params:
                params["x"], params["y"] = cropper.norm_to_viewport(params["x"], params["y"], raw_w, raw_h)
            if tool == "drag" and "x2" in params and "y2" in params:
                params["x2"], params["y2"] = cropper.norm_to_viewport(params["x2"], params["y2"], raw_w, raw_h)

        return sanitize_action(Action(tool=tool, params=params), obs, tools)
