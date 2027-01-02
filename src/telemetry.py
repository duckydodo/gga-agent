"""Compact, zero-spam per-game telemetry emitting a single [GGA_TELEM] JSON line."""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter
from typing import Any


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _percentile(values: list[float], pct: float) -> int:
    if not values:
        return 0
    finite = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    if not finite:
        return 0
    s = sorted(finite)
    idx = min(len(s) - 1, max(0, int(pct * len(s))))
    return int(round(s[idx]))


def _extract_last_action(last_action: Any) -> tuple[bool | None, str]:
    """Normalize dict, dataclass, or SimpleNamespace last_action to (ok, error_str)."""
    if last_action is None:
        return (None, "")
    if isinstance(last_action, dict):
        ok = last_action.get("ok")
        err = last_action.get("error")
    elif hasattr(last_action, "ok"):
        ok = getattr(last_action, "ok", None)
        err = getattr(last_action, "error", None)
    else:
        return (None, "")
    if ok is False:
        msg = str(err if err is not None else "refused").strip()[:120] or "refused"
        return (False, msg)
    return (ok if isinstance(ok, bool) else None, "")


class GameTelemetry:
    """In-memory per-game counters flushed as a single `[GGA_TELEM] {...}` JSON line.

    Every public method is exception-safe so telemetry can never crash Agent.step().
    """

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

    def start_game(self, game_idx: int, game_id: Any) -> None:
        try:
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
        except Exception:  # noqa: BLE001
            pass

    def record_observation(self, elapsed_s: Any, last_action: Any) -> None:
        try:
            self.elapsed_s = _safe_float(elapsed_s, self.elapsed_s)
            ok, err = _extract_last_action(last_action)
            if ok is False:
                self.refused_count += 1
                self.error_counts[err] += 1
        except Exception:  # noqa: BLE001
            pass

    def record_action(self, tool: Any, meta: Any = None) -> None:
        try:
            self.steps += 1
            self.tool_counts[str(tool)] += 1
            if isinstance(meta, dict):
                g = meta.get("guard")
                if g in ("exception", "timeout"):
                    self.guard_exceptions += 1
        except Exception:  # noqa: BLE001
            pass

    def record_llm_ms(self, ms: Any) -> None:
        try:
            val = _safe_float(ms, -1.0)
            if val >= 0.0:
                self.llm_ms.append(val)
        except Exception:  # noqa: BLE001
            pass

    def snapshot(self) -> dict[str, Any]:
        top_errors = [[str(msg), int(cnt)] for msg, cnt in self.error_counts.most_common(3)]
        return {
            "game_idx": int(self.game_idx),
            "game_id": str(self.game_id or "hidden"),
            "steps": int(self.steps),
            "elapsed_s": round(_safe_float(self.elapsed_s, 0.0), 2),
            "tool_counts": {str(k): int(v) for k, v in self.tool_counts.items()},
            "refused_count": int(self.refused_count),
            "top_errors": top_errors,
            "parse_fallbacks": int(self.parse_fallbacks),
            "guard_exceptions": int(self.guard_exceptions),
            "llm_ms_p50": _percentile(self.llm_ms, 0.50),
            "llm_ms_p95": _percentile(self.llm_ms, 0.95),
            "coach_installs": int(self.coach_installs),
            "coach_crashes": int(self.coach_crashes),
            "coach_steps": int(self.coach_steps),
        }

    def emit(self, force: bool = False) -> str | None:
        """Emit ONE single `[GGA_TELEM] <compact json>` line. Never raises."""
        try:
            if self.game_idx == 0 and not force:
                return None
            if self.steps == 0 and not force:
                return None
            line = "[GGA_TELEM] " + json.dumps(self.snapshot(), separators=(",", ":"), default=str)
            print(line, file=sys.stderr, flush=True)
            self._flushed = True
            return line
        except Exception:  # noqa: BLE001
            return None


def debug_enabled() -> bool:
    return os.environ.get("GGA_DEBUG", "0") == "1"
