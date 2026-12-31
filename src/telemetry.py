"""Compact, zero-spam per-game telemetry emitting a single [GGA_TELEM] JSON line."""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from typing import Any


def _percentile(values: list[float], pct: float) -> int:
    if not values:
        return 0
    s = sorted(values)
    idx = min(len(s) - 1, int(pct * len(s)))
    return int(round(s[idx]))


class GameTelemetry:
    """In-memory per-game counters flushed as a single `[GGA_TELEM] {...}` JSON line."""

    def __init__(self) -> None:
        self.game_idx: int = 0
        self.game_id: str = "hidden"
        self.steps: int = 0
        self.elapsed_s: float = 0.0
        self.tool_counts: Counter[str] = Counter()
        self.refused_count: int = 0
        self.error_counts: Counter[str] = Counter()
        self.parse_fallbacks: int = 0
        self.guard_exceptions: int = 0
        self.llm_ms: list[float] = []
        self.coach_installs: int = 0
        self.coach_crashes: int = 0
        self.coach_steps: int = 0
        self._flushed: bool = False

    def start_game(self, game_idx: int, game_id: str) -> None:
        self.game_idx = int(game_idx)
        self.game_id = str(game_id or "hidden")
        self.steps = 0
        self.elapsed_s = 0.0
        self.tool_counts.clear()
        self.refused_count = 0
        self.error_counts.clear()
        self.parse_fallbacks = 0
        self.guard_exceptions = 0
        self.llm_ms.clear()
        self.coach_installs = 0
        self.coach_crashes = 0
        self.coach_steps = 0
        self._flushed = False

    def record_observation(self, elapsed_s: float, last_action: Any) -> None:
        self.elapsed_s = float(elapsed_s)
        if isinstance(last_action, dict) and last_action.get("ok") is False:
            self.refused_count += 1
            err = str(last_action.get("error") or "refused").strip()[:120]
            self.error_counts[err] += 1

    def record_action(self, tool: str, meta: dict[str, Any] | None = None) -> None:
        self.steps += 1
        self.tool_counts[str(tool)] += 1
        if isinstance(meta, dict):
            g = meta.get("guard")
            if g in ("exception", "timeout"):
                self.guard_exceptions += 1

    def record_llm_ms(self, ms: float) -> None:
        self.llm_ms.append(float(ms))

    def snapshot(self) -> dict[str, Any]:
        top_errors = [[msg, cnt] for msg, cnt in self.error_counts.most_common(3)]
        return {
            "game_idx": self.game_idx,
            "game_id": self.game_id,
            "steps": self.steps,
            "elapsed_s": round(self.elapsed_s, 2),
            "tool_counts": dict(self.tool_counts),
            "refused_count": self.refused_count,
            "top_errors": top_errors,
            "parse_fallbacks": self.parse_fallbacks,
            "guard_exceptions": self.guard_exceptions,
            "llm_ms_p50": _percentile(self.llm_ms, 0.50),
            "llm_ms_p95": _percentile(self.llm_ms, 0.95),
            "coach_installs": self.coach_installs,
            "coach_crashes": self.coach_crashes,
            "coach_steps": self.coach_steps,
        }

    def emit(self, force: bool = False) -> str | None:
        """Emit ONE single `[GGA_TELEM] <compact json>` line. Returns the emitted line or None."""
        if self.game_idx == 0 and not force:
            return None
        if self.steps == 0 and not force:
            return None
        line = "[GGA_TELEM] " + json.dumps(self.snapshot(), separators=(",", ":"))
        print(line, file=sys.stderr, flush=True)
        self._flushed = True
        return line


def debug_enabled() -> bool:
    return os.environ.get("GGA_DEBUG", "0") == "1"
