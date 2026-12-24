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
        self.rollback_count: int = 0

    def reset(self) -> None:
        self.active = None
        self.previous = None
        self.last_error = None
        self.last_rollback_reason = None
        self.rollback_count = 0

    def install(self, code: str, name: str = "ctrl", ttl_s: float | None = None) -> CompiledController:
        """Validate, compile, and promote a new controller (demoting current to previous)."""
        ctrl = compile_controller(code, name=name, ttl_s=self.ttl_s if ttl_s is None else ttl_s)
        if self.active is not None:
            self.previous = self.active
        self.active = ctrl
        self.last_error = None
        return ctrl

    def _rollback(self, reason: str, error: str | None = None) -> None:
        self.rollback_count += 1
        self.last_rollback_reason = reason
        if error is not None:
            self.last_error = error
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
        state: dict[str, Any] = {
            "img": img_bgr,
            "elapsed_s": float(obs.elapsed_s),
            "width": raw_w,
            "height": raw_h,
            "crop_box": cropper.crop_box,
            "mad": float(telemetry.last_mad),
            "is_static": bool(telemetry.is_static),
            "held": dict(obs.held) if isinstance(obs.held, dict) else {},
        }

        ok, result, err = self._run_with_timeout(ctrl.fn, state)
        if not ok:
            if err and err.startswith("timeout>"):
                ctrl.timeout_count += 1
                self.last_error = err
                if ctrl.timeout_count >= self.max_timeouts:
                    self._rollback("timeout", err)
                return None
            self._rollback("exception", err)
            return None

        if result is None:
            return None
        if not isinstance(result, dict) or not isinstance(result.get("tool"), str):
            self._rollback("bad_return", f"expected dict with 'tool', got {type(result).__name__}")
            return None

        tool = result["tool"]
        params = dict(result.get("params")) if isinstance(result.get("params"), dict) else {}
        if result.get("normalized"):
            if "x" in params and "y" in params:
                params["x"], params["y"] = cropper.norm_to_viewport(params["x"], params["y"], raw_w, raw_h)
            if tool == "drag" and "x2" in params and "y2" in params:
                params["x2"], params["y2"] = cropper.norm_to_viewport(params["x2"], params["y2"], raw_w, raw_h)

        return sanitize_action(Action(tool=tool, params=params), obs, tools)
