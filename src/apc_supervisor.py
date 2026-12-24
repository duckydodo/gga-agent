"""Game-agnostic two-layer supervisory APC coordinating Tier 1 Actor and Tier 2 Async Coach."""
from __future__ import annotations

from dataclasses import dataclass

DISCOVERY_MIN_TOKENS = 2400
CRUISE_MIN_TOKENS = 1200


@dataclass(frozen=True)
class APCDecision:
    allow_coach_dispatch: bool
    emit_coach_alert: bool
    coach_thinking_budget: int
    reason: str


class APCSupervisor:
    """Sub-millisecond coordinator preventing Tier 1/Tier 2 GPU starvation and prefix busting."""

    def __init__(
        self,
        discovery_min_tokens: int = DISCOVERY_MIN_TOKENS,
        cruise_min_tokens: int = CRUISE_MIN_TOKENS,
        actor_p95_limit_ms: float = 600.0,
        max_coach_age_s: float = 12.0,
        discovery_window_s: float = 45.0,
        periodic_cadence_s: float = 30.0,
    ) -> None:
        self.discovery_min_tokens = max(DISCOVERY_MIN_TOKENS, int(discovery_min_tokens))
        self.cruise_min_tokens = max(CRUISE_MIN_TOKENS, int(cruise_min_tokens))
        self.actor_p95_limit_ms = float(actor_p95_limit_ms)
        self.max_coach_age_s = float(max_coach_age_s)
        self.discovery_window_s = float(discovery_window_s)
        self.periodic_cadence_s = float(periodic_cadence_s)
        self.reset()

    def reset(self) -> None:
        self.last_coach_dispatch_s: float = -1e9
        self.last_rollback_count: int = 0
        self.last_restart_count: int = 0

    def is_coach_reply_fresh(self, dispatched_elapsed_s: float, current_elapsed_s: float) -> bool:
        """Return False if a Coach reply is older than max_coach_age_s of game time."""
        return (float(current_elapsed_s) - float(dispatched_elapsed_s)) <= self.max_coach_age_s

    def clamp_thinking_budget(self, requested: int, is_discovery: bool) -> int:
        floor = self.discovery_min_tokens if is_discovery else self.cruise_min_tokens
        return max(floor, int(requested))

    def update(
        self,
        elapsed_s: float,
        actor_p95_ms: float = 0.0,
        actor_in_flight: bool = False,
        consecutive_static_ticks: int = 0,
        restart_count: int = 0,
        rollback_count: int = 0,
        requested_thinking_tokens: int = 0,
    ) -> APCDecision:
        """Evaluate whether Coach should run, whether to emit an alert, and its thinking floor."""
        now_s = float(elapsed_s)
        new_restart = restart_count > self.last_restart_count
        new_rollback = rollback_count > self.last_rollback_count
        is_stalled = consecutive_static_ticks >= 6
        is_discovery = (now_s <= self.discovery_window_s) or is_stalled or new_rollback or new_restart
        budget = self.clamp_thinking_budget(requested_thinking_tokens, is_discovery=is_discovery)

        # Actor priority gate: never starve the real-time Actor
        if actor_in_flight:
            return APCDecision(
                allow_coach_dispatch=False,
                emit_coach_alert=False,
                coach_thinking_budget=budget,
                reason="actor_in_flight",
            )
        if float(actor_p95_ms) > self.actor_p95_limit_ms:
            return APCDecision(
                allow_coach_dispatch=False,
                emit_coach_alert=False,
                coach_thinking_budget=budget,
                reason="actor_latency_spike",
            )

        # Concrete fault triggers (break silent prefix mode only when needed)
        if new_rollback:
            self.last_rollback_count = rollback_count
            self.last_coach_dispatch_s = now_s
            return APCDecision(True, True, budget, "controller_rollback")
        if new_restart:
            self.last_restart_count = restart_count
            self.last_coach_dispatch_s = now_s
            return APCDecision(True, True, budget, "restart_detected")
        if is_stalled and (now_s - self.last_coach_dispatch_s >= 4.0):
            self.last_coach_dispatch_s = now_s
            return APCDecision(True, True, budget, "static_stall")

        # Periodic discovery cadence
        if now_s - self.last_coach_dispatch_s >= self.periodic_cadence_s:
            self.last_coach_dispatch_s = now_s
            return APCDecision(True, False, budget, "periodic_check")

        # Silent prefix-cache mode during normal climbing
        return APCDecision(False, False, budget, "silent_cruise")
