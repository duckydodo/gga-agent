"""Production GGA Agent entrypoint combining Tier 0 guards, Tier 1 FastActor, and optional Tier 2 Coach."""
from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from gga.protocol import Action, Observation, ToolSpec  # noqa: E402
from src.actor_tier1 import FastActor  # noqa: E402
from src.apc_supervisor import APCSupervisor  # noqa: E402
from src.coach_tier2 import AsyncCoach  # noqa: E402
from src.control_loop import (  # noqa: E402
    clear_dangling_holds,
    early_start_probe,
    game_over_retry_probe,
    should_skip_active_program,
)
from src.controller_sandbox import ControllerManager, SandboxViolation  # noqa: E402
from src.perception import CanvasCropper, FrameTelemetry  # noqa: E402
from src.protocol_guard import WatchdogRunner, detect_new_game, sanitize_action  # noqa: E402
from src.telemetry import GameTelemetry, debug_enabled  # noqa: E402

logger = logging.getLogger(__name__)


class Agent:
    """Production GGA Agent compatible with gga.game and Kaggle GGAInferenceServer."""

    def __init__(
        self,
        actor: FastActor | None = None,
        coach: AsyncCoach | None = None,
        enable_coach: bool | None = None,
        enable_unstick: bool | None = None,
        enable_gameover_retry: bool | None = None,
        watchdog_s: float = 65.0,
    ) -> None:
        if enable_coach is None:
            enable_coach = os.environ.get("GGA_ENABLE_COACH", "0") == "1"
        if enable_unstick is None:
            enable_unstick = os.environ.get("GGA_ENABLE_UNSTICK", "0") == "1"
        if enable_gameover_retry is None:
            enable_gameover_retry = os.environ.get("GGA_ENABLE_GAMEOVER_RETRY", "0") == "1"
        self.enable_coach: bool = bool(enable_coach)
        self.enable_unstick: bool = bool(enable_unstick)
        self.enable_gameover_retry: bool = bool(enable_gameover_retry)
        self._watchdog = WatchdogRunner(timeout_s=watchdog_s)
        self._cropper = CanvasCropper()
        self._telemetry = FrameTelemetry()
        self._game_telem = GameTelemetry()
        self._actor = actor if actor is not None else FastActor()
        self._coach = coach if coach is not None else AsyncCoach()
        self._controllers = ControllerManager()
        self._apc = APCSupervisor()
        self._playbook: str | None = None
        self._prev_elapsed_s: float | None = None
        self._game_idx: int = 0
        self._ticks: int = 0
        self._skips: int = 0
        self._actor_ms: list[float] = []
        self._actor_in_flight: bool = False
        self._last_action_sig: str | None = None
        self._repeat_static_count: int = 0
        self._escape_idx: int = 0
        self._prev_img_bgr = None
        self._saw_big_jump: bool = False

    def flush_telemetry(self) -> str | None:
        """Emit the current game's single-line `[GGA_TELEM] {...}` summary. Never raises."""
        try:
            self._game_telem.parse_fallbacks = self._actor.fallbacks
            return self._game_telem.emit(force=True)
        except Exception:  # noqa: BLE001
            return None

    def _actor_p95_ms(self) -> float:
        if not self._actor_ms:
            return 0.0
        s = sorted(self._actor_ms[-50:])
        return s[min(len(s) - 1, int(0.95 * len(s)))]

    def _log_game_summary(self) -> None:
        if self._game_idx == 0:
            return
        try:
            self._game_telem.parse_fallbacks = self._actor.fallbacks
            self._game_telem.emit()
        except Exception:  # noqa: BLE001
            pass
        if debug_enabled():
            if self._actor_ms:
                s = sorted(self._actor_ms)
                p50 = s[len(s) // 2]
                p95 = s[min(len(s) - 1, int(0.95 * len(s)))]
            else:
                p50 = p95 = 0.0
            logger.info(
                "game #%d summary: ticks=%d vlm_calls=%d skips=%d fallbacks=%d "
                "coach_dispatches=%d rollbacks=%d actor_p50_ms=%.1f actor_p95_ms=%.1f",
                self._game_idx,
                self._ticks,
                self._actor.calls,
                self._skips,
                self._actor.fallbacks,
                self._coach.dispatches,
                self._controllers.rollback_count,
                p50,
                p95,
            )

    def _reset_game(self, obs: Observation) -> None:
        self._log_game_summary()
        self._game_idx += 1
        info = obs.info if isinstance(obs.info, dict) else {}
        game_id = str(info.get("game_id") or "hidden")
        self._game_telem.start_game(self._game_idx, game_id)
        self._ticks = 0
        self._skips = 0
        self._actor_ms.clear()
        self._actor_in_flight = False
        self._last_action_sig = None
        self._repeat_static_count = 0
        self._escape_idx = 0
        self._prev_img_bgr = None
        self._saw_big_jump = False
        self._playbook = None
        self._cropper.reset()
        self._telemetry.reset()
        self._actor.reset()
        self._coach.reset()
        self._controllers.reset()
        self._apc.reset()

    def _action_signature(self, action: Action) -> str:
        params = action.params if isinstance(action.params, dict) else {}
        return f"{action.tool}:{sorted(params.items())}"

    def _stuck_escape_action(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        """Deterministic exploratory action to break static repeat loops, respecting allowed tools."""
        allowed = {t.name for t in tools if hasattr(t, "name")}
        info = obs.info if isinstance(obs.info, dict) else {}
        raw_w = int(info.get("width", 1600))
        raw_h = int(info.get("height", 1000))
        candidates: list[Action] = []
        if not allowed or "press_key" in allowed:
            candidates.extend(
                [
                    Action(tool="press_key", params={"key": "ArrowRight", "hold_ms": 150}),
                    Action(tool="press_key", params={"key": "Enter", "hold_ms": 100}),
                    Action(tool="press_key", params={"key": "ArrowDown", "hold_ms": 150}),
                    Action(tool="press_key", params={"key": "ArrowLeft", "hold_ms": 150}),
                ]
            )
        if not allowed or "click" in allowed:
            candidates.extend(
                [
                    Action(tool="click", params={"x": int(raw_w * 0.35), "y": int(raw_h * 0.65)}),
                    Action(tool="click", params={"x": int(raw_w * 0.65), "y": int(raw_h * 0.35)}),
                ]
            )
        if not candidates:
            return Action(tool="skip", params={})
        action = candidates[self._escape_idx % len(candidates)]
        self._escape_idx += 1
        return action

    def _track_and_maybe_escape(self, action: Action, obs: Observation, tools: list[ToolSpec]) -> Action:
        if not self.enable_unstick or action.tool == "skip":
            return action
        sig = self._action_signature(action)
        if sig == self._last_action_sig and self._telemetry.is_static:
            self._repeat_static_count += 1
        elif sig != self._last_action_sig:
            self._last_action_sig = sig
            self._repeat_static_count = 1 if self._telemetry.is_static else 0
        else:
            self._repeat_static_count = 0

        if self._repeat_static_count >= 4:
            if debug_enabled():
                logger.info("Stuck-loop breaker triggered for %s (streak=%d)", sig, self._repeat_static_count)
            self._repeat_static_count = 0
            escape = self._stuck_escape_action(obs, tools)
            self._last_action_sig = self._action_signature(escape)
            return sanitize_action(escape, obs, tools)
        return action

    def _poll_and_maybe_dispatch_coach(self, obs: Observation, tools: list[ToolSpec], img) -> None:
        res = self._coach.poll(float(obs.elapsed_s))
        if res is not None:
            if res.code:
                try:
                    self._controllers.install(res.code, name=f"coach_{self._coach.dispatches}")
                    self._game_telem.coach_installs += 1
                except SandboxViolation as exc:
                    if debug_enabled():
                        logger.warning("Rejected Coach controller: %s", exc)
            elif res.playbook:
                self._playbook = res.playbook

        decision = self._apc.update(
            elapsed_s=float(obs.elapsed_s),
            actor_p95_ms=self._actor_p95_ms(),
            actor_in_flight=self._actor_in_flight,
            consecutive_static_ticks=self._telemetry.consecutive_static_ticks,
            restart_count=self._telemetry.restart_count,
            rollback_count=self._controllers.rollback_count,
        )
        if decision.allow_coach_dispatch and not self._coach.in_flight:
            allowed_names = sorted(t.name for t in tools if hasattr(t, "name"))
            self._coach.dispatch(
                obs=obs,
                img_bgr=img,
                cropper=self._cropper,
                telemetry=self._telemetry,
                min_thinking_tokens=decision.coach_thinking_budget,
                reason=decision.reason,
                last_error=self._controllers.last_error,
                allowed_tools=allowed_names,
                repair_context=self._controllers.last_repair_context,
            )

    def _inner_step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        info = obs.info if isinstance(obs.info, dict) else {}
        cur_gid = str(info.get("game_id") or "hidden")
        gid_changed = (
            self._game_idx > 0
            and cur_gid != "hidden"
            and self._game_telem.game_id != "hidden"
            and cur_gid != self._game_telem.game_id
        )
        if gid_changed or detect_new_game(obs, self._prev_elapsed_s):
            self._reset_game(obs)
        try:
            self._prev_elapsed_s = float(obs.elapsed_s)
        except (TypeError, ValueError):
            self._prev_elapsed_s = 0.0
        self._ticks += 1
        self._game_telem.record_observation(self._prev_elapsed_s, getattr(obs, "last_action", None))

        prev_img = self._prev_img_bgr
        img = self._telemetry.update(obs)
        if img is not None:
            if self._cropper.crop_box is None:
                self._cropper.detect_crop(img)
            else:
                self._cropper.maybe_revalidate(
                    img,
                    force=(self._ticks <= 20 and self._ticks % 5 == 0),
                    mad=self._telemetry.last_mad,
                )
            self._prev_img_bgr = img

        if self._telemetry.last_mad >= 0.18:
            self._saw_big_jump = True
        elif not self._telemetry.is_static:
            self._saw_big_jump = False

        # Close out the previous Actor turn's action-outcome ring buffer with observed frame MAD
        if self._ticks > 1:
            self._actor.record_last_outcome(self._telemetry.last_mad)

        rel = clear_dangling_holds(obs)
        if rel is not None:
            self._telemetry.record_dispatch(float(obs.elapsed_s), rel)
            return sanitize_action(rel, obs, tools)

        if self.enable_gameover_retry:
            allowed_set = {t.name for t in tools if hasattr(t, "name")}
            retry = game_over_retry_probe(obs, self._telemetry, self._saw_big_jump, allowed_tools=allowed_set)
            if retry is not None:
                retry = sanitize_action(retry, obs, tools)
                if retry.tool != "skip":
                    self._telemetry.record_dispatch(float(obs.elapsed_s), retry)
                    return retry

        probe = early_start_probe(obs, self._telemetry)
        if probe is not None:
            probe = sanitize_action(probe, obs, tools)
            if probe.tool != "skip":
                self._telemetry.record_dispatch(float(obs.elapsed_s), probe)
                return probe

        if should_skip_active_program(obs, self._telemetry):
            self._skips += 1
            return Action(tool="skip", params={})

        if self.enable_coach:
            self._poll_and_maybe_dispatch_coach(obs, tools, img)
            rb_before = self._controllers.rollback_count
            ctrl_action = self._controllers.step(obs, tools, img, self._cropper, self._telemetry)
            if self._controllers.rollback_count > rb_before:
                self._game_telem.coach_crashes += 1
                self._poll_and_maybe_dispatch_coach(obs, tools, img)
            if ctrl_action is not None:
                self._game_telem.coach_steps += 1
                ctrl_action = self._track_and_maybe_escape(ctrl_action, obs, tools)
                self._telemetry.record_dispatch(float(obs.elapsed_s), ctrl_action)
                return sanitize_action(ctrl_action, obs, tools)

        self._actor_in_flight = True
        t0 = time.perf_counter()
        try:
            action = self._actor.act(obs, tools, img, self._cropper, self._telemetry, prev_img_bgr=prev_img)
        finally:
            self._actor_in_flight = False
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self._actor_ms.append(dt_ms)
            self._game_telem.record_llm_ms(dt_ms)
        action = self._track_and_maybe_escape(action, obs, tools)
        self._telemetry.record_dispatch(float(obs.elapsed_s), action)
        return sanitize_action(action, obs, tools)

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        action = self._watchdog.run(self._inner_step, obs, tools)
        try:
            self._game_telem.record_action(action.tool, action.meta)
        except Exception:  # noqa: BLE001
            pass
        return action
