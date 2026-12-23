"""Minimal baseline GGA Agent returning sanitized skip actions through a watchdog."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

# Ensure repo root is importable regardless of CWD (e.g., when run from data/raw).
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from gga.protocol import Action, Observation, ToolSpec  # noqa: E402
from src.protocol_guard import WatchdogRunner, detect_new_game  # noqa: E402

logger = logging.getLogger(__name__)


class Agent:
    """Minimal compliant agent that resets state per game and always skips."""

    def __init__(self, watchdog_s: float = 65.0) -> None:
        self._watchdog = WatchdogRunner(timeout_s=watchdog_s)
        self._prev_elapsed_s: float | None = None
        self._game_idx: int = 0
        self._tick: int = 0

    def _reset_game(self, obs: Observation, tools: list[ToolSpec]) -> None:
        self._game_idx += 1
        self._tick = 0
        info = obs.info if isinstance(obs.info, dict) else {}
        w, h = info.get("width"), info.get("height")
        game_id = info.get("game_id", "unknown")
        desc = str(info.get("description", ""))[:120]
        tool_names = [t.name for t in tools]
        logger.info(
            "new game #%d (%s) viewport=%sx%s tools=%s desc=%r",
            self._game_idx,
            game_id,
            w,
            h,
            tool_names,
            desc,
        )

    def _inner_step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        if detect_new_game(obs, self._prev_elapsed_s):
            self._reset_game(obs, tools)
        self._prev_elapsed_s = float(obs.elapsed_s)
        self._tick += 1
        return Action(tool="skip", params={})

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        return self._watchdog.run(self._inner_step, obs, tools)
