"""Deterministic safety policy around model-chosen water-recovery actions."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

from .navigation import ModelDecision, NavigationAssessment


class RecoveryDirectiveStatus(str, Enum):
    CONTINUE = "continue"
    EXECUTE = "execute"
    ARRIVED = "arrived"
    UNABLE = "unable"


@dataclass(frozen=True)
class WaterRecoveryState:
    phase: str = "scan"
    scan_budget_remaining: int = 6
    no_progress_count: int = 0
    movement_attempts: int = 0
    last_action: str = ""

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> "WaterRecoveryState":
        if value is not None and not isinstance(value, Mapping):
            raise ValueError("policy_state must be an object")
        data = {} if value is None else dict(value)
        state = cls(
            phase=str(data.get("phase", "scan")),
            scan_budget_remaining=data.get("scan_budget_remaining", 6),
            no_progress_count=data.get("no_progress_count", 0),
            movement_attempts=data.get("movement_attempts", 0),
            last_action=str(data.get("last_action", "")),
        )
        if state.phase not in ("scan", "move"):
            raise ValueError("water-recovery phase must be scan or move")
        for name, maximum in (
            ("scan_budget_remaining", 8),
            ("no_progress_count", 4),
            ("movement_attempts", 16),
        ):
            item = getattr(state, name)
            if type(item) is not int or not 0 <= item <= maximum:
                raise ValueError(f"{name} is outside its recovery bound")
        legal_last = {"", "forward", "jump_forward", "turn_left", "turn_right"}
        if state.last_action not in legal_last:
            raise ValueError("last_action is not a recovery primitive")
        return state

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "scan_budget_remaining": self.scan_budget_remaining,
            "no_progress_count": self.no_progress_count,
            "movement_attempts": self.movement_attempts,
            "last_action": self.last_action,
        }


@dataclass(frozen=True)
class RecoveryDirective:
    status: RecoveryDirectiveStatus
    execute_action: str | None
    reason: str
    state: WaterRecoveryState

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "execute_action": self.execute_action,
            "reason": self.reason,
            "state": self.state.to_dict(),
        }


class WaterRecoveryPolicy:
    """Make uncertainty trigger bounded observation before terminal failure.

    The Decisions model still selects every primitive.  This policy only
    constrains which primitives are offered and decides whether the selected
    primitive is safe enough to execute.
    """

    # The current CUA executor has deterministic character-turn keys. Camera
    # look primitives stay out of this policy until they have an equally
    # deterministic, tested input mapping.
    SCAN_ACTIONS = ("turn_left", "turn_right")
    MOVE_ACTIONS = (
        "forward", "jump_forward",
        "turn_left", "turn_right",
    )
    MOVE_ACTIONS_WITHOUT_SCANS = ("forward", "jump_forward")

    def allowed_actions(self, state: WaterRecoveryState) -> tuple[str, ...]:
        if state.phase == "scan" and state.scan_budget_remaining > 0:
            # Deliberately omit stop: local code can always halt, while the
            # model must choose a non-translational observation primitive.
            return self.SCAN_ACTIONS
        if state.scan_budget_remaining == 0:
            # Once the observation budget is gone, the model must take a
            # safety-gated translation. It may not rotate forever. Local code,
            # rather than the model action vocabulary, owns terminal stopping.
            return self.MOVE_ACTIONS_WITHOUT_SCANS
        return self.MOVE_ACTIONS

    def review(
        self,
        state: WaterRecoveryState,
        decision: ModelDecision,
        assessment: NavigationAssessment,
    ) -> RecoveryDirective:
        if assessment.goal_reached_probability >= 0.85:
            return RecoveryDirective(
                RecoveryDirectiveStatus.ARRIVED, None, "dry-ground goal verified", state
            )

        no_progress = state.no_progress_count
        if state.last_action in ("forward", "jump_forward"):
            if assessment.progress_probability < 0.30:
                no_progress += 1
            elif assessment.progress_probability >= 0.60:
                no_progress = 0
        if no_progress >= 3:
            return RecoveryDirective(
                RecoveryDirectiveStatus.UNABLE,
                None,
                "three translated actions made no visible progress",
                WaterRecoveryState(
                    state.phase, state.scan_budget_remaining, no_progress,
                    state.movement_attempts, state.last_action,
                ),
            )
        if state.movement_attempts >= 12:
            return RecoveryDirective(
                RecoveryDirectiveStatus.UNABLE, None, "movement recovery budget exhausted", state
            )

        action = decision.action
        if state.phase == "scan" and state.scan_budget_remaining > 0:
            if action not in self.SCAN_ACTIONS:
                return RecoveryDirective(
                    RecoveryDirectiveStatus.UNABLE, None, "model returned a translating scan action", state
                )
            next_state = WaterRecoveryState(
                phase="move",
                scan_budget_remaining=max(0, state.scan_budget_remaining - 1),
                no_progress_count=no_progress,
                movement_attempts=state.movement_attempts,
                last_action=action,
            )
            return RecoveryDirective(
                RecoveryDirectiveStatus.EXECUTE, action, "execute bounded observation turn", next_state
            )

        # ``stop`` is a controller-owned fail-closed sentinel. It remains
        # reviewable for compatibility but is never returned by
        # ``allowed_actions`` or offered to the decision model.
        if action == "stop":
            if state.scan_budget_remaining > 0:
                next_state = WaterRecoveryState(
                    phase="scan",
                    scan_budget_remaining=state.scan_budget_remaining,
                    no_progress_count=no_progress,
                    movement_attempts=state.movement_attempts,
                    last_action=state.last_action,
                )
                return RecoveryDirective(
                    RecoveryDirectiveStatus.CONTINUE,
                    None,
                    "uncertain view; exhaust safe scan before unable",
                    next_state,
                )
            return RecoveryDirective(
                RecoveryDirectiveStatus.UNABLE,
                None,
                "local stop after scan budget exhausted",
                state,
            )

        if action == "forward":
            safe = (
                decision.confidence >= 0.55
                and assessment.water_hazard_probability <= 0.30
            )
            if not safe:
                return self._scan_or_unable(state, no_progress, "forward proposal failed safety gate")
        elif action == "jump_forward":
            safe = (
                decision.confidence >= 0.45
                and assessment.climbable_exit_probability >= 0.55
                and assessment.water_hazard_probability <= 0.55
            )
            if not safe:
                return self._scan_or_unable(
                    state, no_progress, "jump-forward proposal failed safety gate"
                )
        elif action in self.SCAN_ACTIONS:
            # A bounded character turn cannot translate the character deeper
            # into water, so low model confidence is a reason to observe—not
            # a reason to terminate the recovery loop.
            pass
        else:
            return RecoveryDirective(
                RecoveryDirectiveStatus.UNABLE, None, "unsupported recovery action", state
            )

        translated = action in ("forward", "jump_forward")
        scanned = action in self.SCAN_ACTIONS
        next_state = WaterRecoveryState(
            phase="move",
            scan_budget_remaining=max(
                0, state.scan_budget_remaining - (1 if scanned else 0)
            ),
            no_progress_count=no_progress,
            movement_attempts=state.movement_attempts + (1 if translated else 0),
            last_action=action,
        )
        return RecoveryDirective(
            RecoveryDirectiveStatus.EXECUTE, action, "action cleared recovery safety gate", next_state
        )

    def _scan_or_unable(
        self, state: WaterRecoveryState, no_progress: int, reason: str
    ) -> RecoveryDirective:
        if state.scan_budget_remaining > 0:
            return RecoveryDirective(
                RecoveryDirectiveStatus.CONTINUE,
                None,
                reason + "; request bounded scan",
                WaterRecoveryState(
                    phase="scan",
                    scan_budget_remaining=state.scan_budget_remaining,
                    no_progress_count=no_progress,
                    movement_attempts=state.movement_attempts,
                    last_action=state.last_action,
                ),
            )
        return RecoveryDirective(RecoveryDirectiveStatus.UNABLE, None, reason, state)


@dataclass(frozen=True)
class StalledAnchor:
    x: float
    y: float
    recorded_at: float
    departed: bool = False


class StallRevisitGuard:
    """Enforce a 3-yard revisit/cycle cutoff and a non-resetting 6-second stall cap.

    Heading changes never reset the outer spatial stall timer; only genuine
    spatial displacement (>= clear_progress_yards) clears the active stall
    window, while prior stalled anchors remain remembered so departing > 3 yd
    and looping back within <= 3 yd triggers an immediate revisit/cycle abort.
    """

    def __init__(
        self,
        *,
        revisit_radius_yards: float = 3.0,
        max_total_stall_seconds: float = 6.0,
        clear_progress_yards: float = 0.75,
        world_yards_per_map_x: float = 1737.5,
        world_yards_per_map_y: float = 1158.3,
    ) -> None:
        self.revisit_radius_yards = float(revisit_radius_yards)
        self.max_total_stall_seconds = float(max_total_stall_seconds)
        self.clear_progress_yards = float(clear_progress_yards)
        self.world_yards_per_map_x = float(world_yards_per_map_x)
        self.world_yards_per_map_y = float(world_yards_per_map_y)
        self._spatial_anchor: tuple[float, float, float] | None = None
        self._stalled_anchors: list[StalledAnchor] = []
        self.revisit_detected: bool = False
        self.stall_cap_exceeded: bool = False
        self.last_stall_state: str = "clear"
        self.total_stall_seconds: float = 0.0

    @property
    def has_recorded_anchors(self) -> bool:
        return bool(self._stalled_anchors)

    @property
    def has_spatial_anchor(self) -> bool:
        return self._spatial_anchor is not None

    @property
    def stalled_anchors(self) -> tuple[StalledAnchor, ...]:
        return tuple(self._stalled_anchors)

    def _yards(self, ax: float, ay: float, bx: float, by: float) -> float:
        import math

        return math.hypot(
            (bx - ax) * self.world_yards_per_map_x,
            (by - ay) * self.world_yards_per_map_y,
        )

    def record_stalled_anchor(self, x: float, y: float, now: float) -> None:
        for existing in self._stalled_anchors:
            if self._yards(existing.x, existing.y, x, y) <= self.revisit_radius_yards:
                return
        self._stalled_anchors.append(StalledAnchor(x=x, y=y, recorded_at=now, departed=False))

    def observe(
        self,
        *,
        x: float,
        y: float,
        now: float,
        facing_radians: float = 0.0,
        is_stalled: bool = False,
    ) -> tuple[bool, str]:
        """Observe pose; return ``(cutoff_triggered, reason)``."""
        _ = facing_radians  # Heading changes deliberately NEVER reset total stall timer.

        # Update departure status on prior stalled anchors and check for revisit cycle.
        updated: list[StalledAnchor] = []
        for anchor in self._stalled_anchors:
            dist = self._yards(anchor.x, anchor.y, x, y)
            if not anchor.departed and dist > self.revisit_radius_yards:
                updated.append(
                    StalledAnchor(
                        x=anchor.x,
                        y=anchor.y,
                        recorded_at=anchor.recorded_at,
                        departed=True,
                    )
                )
            elif anchor.departed and dist <= self.revisit_radius_yards:
                self.revisit_detected = True
                self.last_stall_state = "revisit_cycle_detected"
                updated.append(anchor)
            else:
                updated.append(anchor)
        self._stalled_anchors = updated
        if self.revisit_detected:
            return True, "revisit_cycle_detected"

        # Spatial progress resets the outer non-resetting stall timer; heading turns do not.
        if self._spatial_anchor is None:
            self._spatial_anchor = (x, y, now)
            self.total_stall_seconds = 0.0
        else:
            ax, ay, started = self._spatial_anchor
            if self._yards(ax, ay, x, y) >= self.clear_progress_yards:
                self._spatial_anchor = (x, y, now)
                self.total_stall_seconds = 0.0
                if not is_stalled:
                    self.last_stall_state = "advancing"
            else:
                self.total_stall_seconds = max(0.0, now - started)

        if is_stalled:
            self.record_stalled_anchor(x, y, now)
            self.last_stall_state = "stalled"

        if self.total_stall_seconds >= self.max_total_stall_seconds:
            self.record_stalled_anchor(x, y, now)
            self.stall_cap_exceeded = True
            self.last_stall_state = "stall_timer_expired"
            return True, "total_stall_cap_exceeded"

        return False, self.last_stall_state
