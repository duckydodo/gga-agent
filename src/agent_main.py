"""Production GGA Agent entrypoint combining Tier 0 guards, Tier 1 FastActor, and WatchdogRunner."""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from gga.protocol import Action, Observation, ToolSpec  # noqa: E402
from src.actor_tier1 import FastActor  # noqa: E402
from src.control_loop import (  # noqa: E402
    clear_dangling_holds,
    early_start_probe,
    should_skip_active_program,
)
from src.perception import CanvasCropper, FrameTelemetry  # noqa: E402
from src.protocol_guard import WatchdogRunner, detect_new_game, sanitize_action  # noqa: E402

logger = logging.getLogger(__name__)


class Agent:
    """Production GGA Agent compatible with gga.game and Kaggle GGAInferenceServer."""

    def __init__(self, actor: FastActor | None = None, watchdog_s: float = 65.0) -> None:
        self._watchdog = WatchdogRunner(timeout_s=watchdog_s)
        self._cropper = CanvasCropper()
        self._telemetry = FrameTelemetry()
        self._actor = actor if actor is not None else FastActor()
        self._prev_elapsed_s: float | None = None
        self._game_idx: int = 0
        self._ticks: int = 0
        self._skips: int = 0
        self._actor_ms: list[float] = []

    def _log_game_summary(self) -> None:
        if self._game_idx == 0:
            return
        if self._actor_ms:
            s = sorted(self._actor_ms)
            p50 = s[len(s) // 2]
            p95 = s[min(len(s) - 1, int(0.95 * len(s)))]
        else:
            p50 = p95 = 0.0
        logger.info(
            "game #%d summary: ticks=%d vlm_calls=%d skips=%d fallbacks=%d actor_p50_ms=%.1f actor_p95_ms=%.1f",
            self._game_idx,
            self._ticks,
            self._actor.calls,
            self._skips,
            self._actor.fallbacks,
            p50,
            p95,
        )

    def _reset_game(self) -> None:
        self._log_game_summary()
        self._game_idx += 1
        self._ticks = 0
        self._skips = 0
        self._actor_ms.clear()
        self._cropper.reset()
        self._telemetry.reset()
        self._actor.reset()

    def _inner_step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        if detect_new_game(obs, self._prev_elapsed_s):
            self._reset_game()
        self._prev_elapsed_s = float(obs.elapsed_s)
        self._ticks += 1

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

        if should_skip_active_program(obs, self._telemetry):
            self._skips += 1
            return Action(tool="skip", params={})

        rel = clear_dangling_holds(obs)
        if rel is not None:
            self._telemetry.record_dispatch(float(obs.elapsed_s), rel)
            return sanitize_action(rel, obs, tools)

        probe = early_start_probe(obs, self._telemetry)
        if probe is not None:
            self._telemetry.record_dispatch(float(obs.elapsed_s), probe)
            return sanitize_action(probe, obs, tools)

        t0 = time.perf_counter()
        action = self._actor.act(obs, tools, img, self._cropper, self._telemetry)
        self._actor_ms.append((time.perf_counter() - t0) * 1000.0)
        self._telemetry.record_dispatch(float(obs.elapsed_s), action)
        return sanitize_action(action, obs, tools)

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        return self._watchdog.run(self._inner_step, obs, tools)
