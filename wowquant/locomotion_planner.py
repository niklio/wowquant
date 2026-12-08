"""Weighted destination-to-path planning for the local Qwen locomotion loop.

The planner is deliberately separate from the local visual controller.  The
controller retains a 10 Hz request ceiling while Qwen targets at least 5
accepted decisions per second, sustained after warm-up.  The planner turns a
live map position and a semantic destination (for example ``old town``) into
an inspectable geometric path.  Qwen remains responsible for the six bounded
movement actions needed to follow that path.

Route files are map evidence, not action scripts.  Multiple calibrated route
files on the same map are combined only at shared waypoint IDs or station
labels.  This avoids inventing shortcuts between nearby lanes that may be
separated by a wall.  The live position is projected onto the nearest eligible
segment in each map file and weighted Dijkstra search minimizes expected travel
time, with world-space distance as a stable tie breaker.  A small, ordered set
of nearby projections is retained for each route so a blocked live connector
can fall back without making a farther projection look like a shortcut.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import heapq
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Any, Iterable, Mapping, Sequence


PLAN_SCHEMA = "wowquant.locomotion-plan.v1"
PLAN_VERSION = 1
DEFAULT_SPEED_YARDS_PER_SECOND = 7.0
DEFAULT_MAX_JOIN_DISTANCE = 0.02
DEFAULT_MAX_LIVE_JOIN_CANDIDATES = 4
MAX_LIVE_JOIN_CANDIDATES_LIMIT = 16
DEFAULT_MAX_REPLANS = 3
DEFAULT_REPLAN_COOLDOWN_SECONDS = 2.0
RECORDED_TRACE_COST_MULTIPLIER = 1.0
AUTHORED_ROUTE_COST_MULTIPLIER = 1.35
NATIVE_START_STATION = "planner_start"
NATIVE_DESTINATION_STATION = "planner_destination"
EXACT_SIX_ACTIONS = (
    "forward",
    "jump_forward",
    "turn_left",
    "turn_right",
    "strafe_left",
    "strafe_right",
)
FORBIDDEN_OPERATIONS = ("unstuck", "teleport", "backward", "autorun")
CONTROL_CONTRACT_MISSION_MAX_CHARS = 200
CONTROL_CONTRACT_MIN_CROSS_TRACK_YARDS = 0.5
CONTROL_CONTRACT_MAX_CROSS_TRACK_YARDS = 50.0
DEFAULT_RECOVERY_MAX_ATTEMPTS = 8
DEFAULT_RECOVERY_MAX_SECONDS = 4.0
DEFAULT_DURABLE_RECOVERY_MAX_ATTEMPTS = 16
DEFAULT_DURABLE_RECOVERY_MAX_SECONDS = 10.0
MIN_RECOVERY_MAX_ATTEMPTS = 4
MAX_RECOVERY_MAX_ATTEMPTS = 24
MIN_RECOVERY_MAX_SECONDS = 2.0
MAX_RECOVERY_MAX_SECONDS = 20.0
TIMEOUT_EXPECTED_MULTIPLIER = 6.0
TIMEOUT_STARTUP_ALLOWANCE_SECONDS = 30.0
TIMEOUT_PER_REPLAN_ALLOWANCE_SECONDS = 10.0
TIMEOUT_MINIMUM_SECONDS = 60.0
VALID_REPLAN_REASONS = frozenset({
    "stuck_no_progress",
    "off_path",
    "outside_route_corridor",
    "obstacle",
    "path_invalidated",
    "revisit_cycle_detected",
})
VALID_SURFACE_CLASSES = frozenset({
    "water",
    "dock",
    "ramp",
    "dry_paving",
})
VALID_WATER_POLICIES = frozenset({
    "dry_only",
    "water_exit",
})
WATER_BEARING_MAP_IDS = frozenset({1453})
STORMWIND_MAP_ID = 1453
STORMWIND_CANONICAL_SCALE = (1737.5, 1158.3)
STORMWIND_LEGACY_SCALE = (1564.0, 1000.0)
MAX_RECOVERY_CROSS_TRACK_YARDS = 3.0
STORMWIND_RECOVERY_SOUTHERN_BANK_REJOIN = (
    0.6854700854700855,
    0.9299145299145299,
)
STORMWIND_RECOVERY_SOUTHERN_BANK_REJOIN_MAX_RADIUS = 0.005
STORMWIND_RECOVERY_START_MAX_GAP = 0.002
STORMWIND_RECOVERY_WATER_STEP_MAX_YARDS = 5.0
STORMWIND_RECOVERY_WATER_STEP_MAX_GAP = STORMWIND_RECOVERY_WATER_STEP_MAX_YARDS
STORMWIND_RECOVERY_ALLOWED_CHAIN = (
    "navigation/valley_south_map_plan.json",
    "navigation/valley_map_centerline_stage_revision40_route.json",
    "navigation/stormwind_valley_dry_map_replan_revision44.json",
    "navigation/trade_entry_to_corpse_durable_semantic_plan.json",
)
_SEMANTIC_Z_CLASS_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
_NUMERIC_Z_TOKEN_RE = re.compile(r"^z?_?-?\d+(?:\.\d+)?$")
_WATER_Z_CLASSES = frozenset({"moat_water", "canal_water", "water_basin"})
_ELEVATED_DRY_Z_CLASSES = frozenset({
    "valley_causeway_deck",
    "bridge_deck",
    "canal_bridge_deck",
    "city_paving",
    "valley_south_bank",
})


class PlannerError(ValueError):
    """Raised when no evidence-backed path can be produced."""


def scaled_route_distance(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    scale_x: float,
    scale_y: float,
) -> float:
    """Scale-weighted route-space distance matching native Swift RouteFile/joinedRoutePath."""
    return math.hypot((bx - ax) * scale_x, (by - ay) * scale_y)


def scaled_polyline_join_distance(
    px: float,
    py: float,
    points: Sequence[tuple[float, float]],
    scale_x: float,
    scale_y: float,
) -> tuple[int, float]:
    """Nearest-segment distance in scaled route space, identical to Swift joinedRoutePath."""
    if len(points) < 2:
        return 0, math.inf
    best_segment = 0
    best_distance = math.inf
    for index in range(len(points) - 1):
        ax, ay = points[index]
        bx, by = points[index + 1]
        vx = (bx - ax) * scale_x
        vy = (by - ay) * scale_y
        wx = (px - ax) * scale_x
        wy = (py - ay) * scale_y
        denominator = vx * vx + vy * vy
        t = (
            max(0.0, min(1.0, (wx * vx + wy * vy) / denominator))
            if denominator > 0.0
            else 0.0
        )
        proj_x = ax + (bx - ax) * t
        proj_y = ay + (by - ay) * t
        distance = math.hypot((px - proj_x) * scale_x, (py - proj_y) * scale_y)
        if distance < best_distance:
            best_distance = distance
            best_segment = index
    return best_segment, best_distance


def validate_surface_class(value: Any, field: str = "surface_class") -> str:
    if not isinstance(value, str) or value not in VALID_SURFACE_CLASSES:
        raise PlannerError(
            f"{field} must be one of {sorted(VALID_SURFACE_CLASSES)}; got {value!r}"
        )
    return value


def validate_z_class(value: Any, field: str = "z_class") -> str:
    if isinstance(value, (int, float)) or isinstance(value, bool):
        raise PlannerError(
            f"{field} must be a semantic z_class string, not a fabricated numeric elevation"
        )
    if not isinstance(value, str):
        raise PlannerError(f"{field} must be a semantic string")
    cleaned = value.strip()
    if (
        cleaned != value
        or
        not cleaned
        or not _SEMANTIC_Z_CLASS_RE.match(cleaned)
        or _NUMERIC_Z_TOKEN_RE.match(cleaned)
    ):
        raise PlannerError(
            f"{field} must be a valid semantic z_class identifier (no numeric elevations): {value!r}"
        )
    return cleaned


def validate_water_policy(value: Any, field: str = "water_policy") -> str:
    if not isinstance(value, str) or value not in VALID_WATER_POLICIES:
        raise PlannerError(
            f"{field} must be one of {sorted(VALID_WATER_POLICIES)}; got {value!r}"
        )
    return value


def surface_transition_allowed(
    from_surface: str | None,
    from_z: str | None,
    to_surface: str | None,
    to_z: str | None,
    *,
    require_exact_join_match: bool = False,
    transition_surface: str | None = None,
) -> tuple[bool, str]:
    """Validate semantic topology compatibility across an edge or route join.

    Water-to-dry_paving transitions must go through explicit dock/ramp
    surfaces, and water may never join an overhead bridge/causeway deck.
    """
    if from_surface is None and to_surface is None and from_z is None and to_z is None:
        return True, "untagged_legacy"
    if (from_surface is None) != (to_surface is None) and require_exact_join_match:
        return False, "missing surface_class on join endpoint"
    if (from_z is None) != (to_z is None) and require_exact_join_match:
        return False, "missing z_class on join endpoint"

    if from_surface is not None:
        validate_surface_class(from_surface, "from_surface")
    if to_surface is not None:
        validate_surface_class(to_surface, "to_surface")
    if from_z is not None:
        validate_z_class(from_z, "from_z")
    if to_z is not None:
        validate_z_class(to_z, "to_z")
    if transition_surface is not None:
        validate_surface_class(transition_surface, "transition_surface")

    # Direct water <-> dry_paving transition without dock/ramp is strictly forbidden.
    if {from_surface, to_surface} == {"water", "dry_paving"}:
        if transition_surface in {"dock", "ramp"}:
            return True, f"explicit_{transition_surface}_transition"
        return (
            False,
            "direct water-to-dry_paving transition is forbidden without an explicit dock or ramp join",
        )

    # Water may never join an elevated dry bridge/causeway/city deck directly.
    if (
        (from_surface == "water" or from_z in _WATER_Z_CLASSES)
        and (to_z in _ELEVATED_DRY_Z_CLASSES or to_surface == "dry_paving")
    ) or (
        (to_surface == "water" or to_z in _WATER_Z_CLASSES)
        and (from_z in _ELEVATED_DRY_Z_CLASSES or from_surface == "dry_paving")
    ):
        if transition_surface in {"dock", "ramp"} and to_z not in {
            "valley_causeway_deck",
            "bridge_deck",
            "canal_bridge_deck",
        }:
            return True, f"explicit_{transition_surface}_transition"
        return (
            False,
            f"cannot join water topology ({from_surface}/{from_z}) directly to elevated dry topology ({to_surface}/{to_z})",
        )

    if require_exact_join_match:
        if from_surface != to_surface:
            if transition_surface in {"dock", "ramp"} and (
                from_surface in {"dock", "ramp"} or to_surface in {"dock", "ramp"}
            ):
                return True, f"explicit_{transition_surface}_transition"
            return (
                False,
                f"route join surface_class mismatch: {from_surface!r} != {to_surface!r}",
            )
        if from_z != to_z:
            return (
                False,
                f"route join z_class mismatch: {from_z!r} != {to_z!r}",
            )
    return True, "ok"


def _strict_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PlannerError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise PlannerError(f"{name} must be a finite number")
    return result


def _strict_int(value: Any, name: str) -> int:
    if type(value) is not int:
        raise PlannerError(f"{name} must be an integer")
    return value


@dataclass(frozen=True)
class PlannerControlContract:
    """First-class semantic mission and corridor execution contract.

    Kept strictly separate from ``destination.input`` so canonical destination
    resolution remains independent while the fast controller hydrates the exact
    mission, lateral corridor bound, durability requirement, and bounded local
    obstacle recovery window on every decision tick.
    """

    mission: str
    max_cross_track_yards: float
    durable: bool = False
    recovery_max_attempts: int | None = None
    recovery_max_seconds: float | None = None
    water_policy: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.mission, str):
            raise PlannerError("control_contract.mission must be a string")
        cleaned = self.mission.strip()
        if not cleaned or len(cleaned) > CONTROL_CONTRACT_MISSION_MAX_CHARS:
            raise PlannerError(
                "control_contract.mission must be 1.."
                f"{CONTROL_CONTRACT_MISSION_MAX_CHARS} characters"
            )
        if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
            raise PlannerError(
                "control_contract.mission must not contain control characters"
            )
        object.__setattr__(self, "mission", cleaned)

        max_ct = _strict_finite_float(
            self.max_cross_track_yards, "control_contract.max_cross_track_yards"
        )
        if not (
            CONTROL_CONTRACT_MIN_CROSS_TRACK_YARDS
            <= max_ct
            <= CONTROL_CONTRACT_MAX_CROSS_TRACK_YARDS
        ):
            raise PlannerError(
                "control_contract.max_cross_track_yards must be between "
                f"{CONTROL_CONTRACT_MIN_CROSS_TRACK_YARDS} and "
                f"{CONTROL_CONTRACT_MAX_CROSS_TRACK_YARDS}"
            )
        object.__setattr__(self, "max_cross_track_yards", max_ct)

        if not isinstance(self.durable, bool):
            raise PlannerError("control_contract.durable must be a boolean")

        if self.recovery_max_attempts is not None:
            attempts = _strict_int(
                self.recovery_max_attempts,
                "control_contract.recovery_max_attempts",
            )
            if not (
                MIN_RECOVERY_MAX_ATTEMPTS
                <= attempts
                <= MAX_RECOVERY_MAX_ATTEMPTS
            ):
                raise PlannerError(
                    "control_contract.recovery_max_attempts must be between "
                    f"{MIN_RECOVERY_MAX_ATTEMPTS} and {MAX_RECOVERY_MAX_ATTEMPTS}"
                )
            object.__setattr__(self, "recovery_max_attempts", attempts)

        if self.recovery_max_seconds is not None:
            seconds = _strict_finite_float(
                self.recovery_max_seconds,
                "control_contract.recovery_max_seconds",
            )
            if not (
                MIN_RECOVERY_MAX_SECONDS
                <= seconds
                <= MAX_RECOVERY_MAX_SECONDS
            ):
                raise PlannerError(
                    "control_contract.recovery_max_seconds must be between "
                    f"{MIN_RECOVERY_MAX_SECONDS} and {MAX_RECOVERY_MAX_SECONDS}"
                )
            object.__setattr__(self, "recovery_max_seconds", seconds)

        if self.water_policy is not None:
            object.__setattr__(
                self,
                "water_policy",
                validate_water_policy(
                    self.water_policy, "control_contract.water_policy"
                ),
            )

    @classmethod
    def create(
        cls,
        *,
        mission: str,
        max_cross_track_yards: float,
        durable: bool = False,
        recovery_max_attempts: int | None = None,
        recovery_max_seconds: float | None = None,
        water_policy: str | None = None,
    ) -> "PlannerControlContract":
        if durable:
            if recovery_max_attempts is None:
                recovery_max_attempts = DEFAULT_DURABLE_RECOVERY_MAX_ATTEMPTS
            if recovery_max_seconds is None:
                recovery_max_seconds = DEFAULT_DURABLE_RECOVERY_MAX_SECONDS
        return cls(
            mission=mission,
            max_cross_track_yards=max_cross_track_yards,
            durable=durable,
            recovery_max_attempts=recovery_max_attempts,
            recovery_max_seconds=recovery_max_seconds,
            water_policy=water_policy,
        )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "PlannerControlContract":
        if not isinstance(raw, Mapping):
            raise PlannerError("control_contract must be an object")
        durable = raw.get("durable", False)
        if not isinstance(durable, bool):
            raise PlannerError("control_contract.durable must be a boolean")
        return cls(
            mission=raw.get("mission"),  # type: ignore[arg-type]
            max_cross_track_yards=raw.get("max_cross_track_yards"),  # type: ignore[arg-type]
            durable=durable,
            recovery_max_attempts=raw.get("recovery_max_attempts"),
            recovery_max_seconds=raw.get("recovery_max_seconds"),
            water_policy=raw.get("water_policy"),
        )

    @property
    def effective_recovery_max_attempts(self) -> int:
        if self.recovery_max_attempts is not None:
            return self.recovery_max_attempts
        return DEFAULT_RECOVERY_MAX_ATTEMPTS

    @property
    def effective_recovery_max_seconds(self) -> float:
        if self.recovery_max_seconds is not None:
            return self.recovery_max_seconds
        return DEFAULT_RECOVERY_MAX_SECONDS

    def to_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = {
            "mission": self.mission,
            "max_cross_track_yards": self.max_cross_track_yards,
            "durable": self.durable,
        }
        if self.recovery_max_attempts is not None:
            value["recovery_max_attempts"] = self.recovery_max_attempts
        if self.recovery_max_seconds is not None:
            value["recovery_max_seconds"] = self.recovery_max_seconds
        if self.water_policy is not None:
            value["water_policy"] = self.water_policy
        return value


def coerce_control_contract(
    value: PlannerControlContract | Mapping[str, Any] | None,
) -> PlannerControlContract | None:
    if value is None:
        return None
    if isinstance(value, PlannerControlContract):
        return value
    if isinstance(value, Mapping):
        return PlannerControlContract.from_mapping(value)
    raise PlannerError("control_contract must be an object or PlannerControlContract")


def plan_water_policy(plan: Mapping[str, Any]) -> str | None:
    """Resolve explicit structured water_policy (never inferred from prose)."""
    raw_contract = plan.get("control_contract")
    contract_policy: Any = None
    if isinstance(raw_contract, Mapping) and raw_contract.get("water_policy") is not None:
        contract_policy = validate_water_policy(
            raw_contract.get("water_policy"), "control_contract.water_policy"
        )
    top_policy: Any = None
    if plan.get("water_policy") is not None:
        top_policy = validate_water_policy(plan.get("water_policy"), "water_policy")
    if contract_policy is not None and top_policy is not None and contract_policy != top_policy:
        raise PlannerError(
            f"conflicting water_policy declarations: {top_policy!r} vs {contract_policy!r}"
        )
    return contract_policy or top_policy


def validate_plan_water_policy(plan: Mapping[str, Any]) -> str | None:
    """Fail closed when a dry_only plan/route on a water-bearing map lacks hazards."""
    policy = plan_water_policy(plan)
    if policy is None:
        return None
    current = plan.get("current") if isinstance(plan.get("current"), Mapping) else {}
    map_id = current.get("map_id", plan.get("map_id"))
    geometry = plan.get("geometry") if isinstance(plan.get("geometry"), Mapping) else plan
    raw_buffer = geometry.get("water_buffer", 0.0)
    water_buffer = _strict_finite_float(raw_buffer, "geometry.water_buffer")
    raw_hazards = geometry.get("water_hazards")
    hazards = (
        raw_hazards
        if isinstance(raw_hazards, Sequence) and not isinstance(raw_hazards, (str, bytes))
        else []
    )
    if policy == "dry_only":
        if current.get("in_water") is True or current.get("surface_class") == "water":
            raise PlannerError(
                "dry_only water_policy cannot start with current state in water"
            )
        if map_id in WATER_BEARING_MAP_IDS:
            if water_buffer <= 0.0:
                raise PlannerError(
                    f"dry_only water_policy on map {map_id} requires water_buffer > 0 "
                    f"(got {water_buffer}); fail closed rather than running unguarded near water"
                )
            if len(hazards) == 0:
                raise PlannerError(
                    f"dry_only water_policy on map {map_id} requires non-empty water_hazards; "
                    "no surveyed water polygons are present"
                )
    return policy


def validate_map_scale_contract(
    items: Sequence[Mapping[str, Any] | "MapRoute"],
    *,
    map_id: int,
    tolerance: float = 1e-6,
) -> tuple[float, float, float, float]:
    """Reject mixed map calibrations on map 1453 (e.g. 1564x1000 vs 1737.5x1158.3)."""
    if not items:
        raise PlannerError("map-scale contract validation requires at least one route or stage")
    scales: list[tuple[str, float, float, float, float]] = []
    for index, item in enumerate(items):
        if isinstance(item, MapRoute):
            label = item.route_id
            wx, wy = item.world_yards_per_map_x, item.world_yards_per_map_y
            sx, sy = item.scale_x, item.scale_y
            item_map_id = item.map_id
        else:
            label = str(item.get("route_id") or item.get("plan_id") or f"stage_{index}")
            geom = item.get("geometry") if isinstance(item.get("geometry"), Mapping) else item
            wx = _strict_finite_float(geom.get("world_yards_per_map_x"), f"{label}.world_yards_per_map_x")
            wy = _strict_finite_float(geom.get("world_yards_per_map_y"), f"{label}.world_yards_per_map_y")
            sx = _strict_finite_float(geom.get("scale_x"), f"{label}.scale_x")
            sy = _strict_finite_float(geom.get("scale_y"), f"{label}.scale_y")
            current = item.get("current") if isinstance(item.get("current"), Mapping) else {}
            item_map_id = int(current.get("map_id", item.get("map_id", 0)))
        if item_map_id != map_id:
            raise PlannerError(
                f"map-scale contract mismatch: {label} declares map_id={item_map_id}, expected {map_id}"
            )
        scales.append((label, wx, wy, sx, sy))
    ref_label, ref_wx, ref_wy, ref_sx, ref_sy = scales[0]
    for label, wx, wy, sx, sy in scales[1:]:
        if (
            abs(wx - ref_wx) > tolerance
            or abs(wy - ref_wy) > tolerance
            or abs(sx - ref_sx) > tolerance
            or abs(sy - ref_sy) > tolerance
        ):
            raise PlannerError(
                f"incompatible map {map_id} scale calibration across route chain: "
                f"{ref_label} uses {ref_wx:g}x{ref_wy:g} (scale_x={ref_sx:g}, scale_y={ref_sy:g}) "
                f"while {label} uses {wx:g}x{wy:g} (scale_x={sx:g}, scale_y={sy:g}); "
                "refusing to silently combine mixed calibrations"
            )
    return (ref_wx, ref_wy, ref_sx, ref_sy)


def plan_is_actuation_validated(plan: Mapping[str, Any]) -> bool:
    """Return True iff the plan carries unambiguous actuation-validated evidence.

    Fail closed on explicit ``evidence_limits.actuation_validated == False``,
    on any provisional / non-actuation-validated source or point provenance,
    and on plans that omit validation without explicit recorded provenance.
    """
    evidence_limits = plan.get("evidence_limits")
    explicit_flag: bool | None = None
    if isinstance(evidence_limits, Mapping) and "actuation_validated" in evidence_limits:
        raw_flag = evidence_limits.get("actuation_validated")
        if type(raw_flag) is not bool:
            return False
        explicit_flag = raw_flag
        if explicit_flag is False:
            return False

    planner = plan.get("planner")
    map_sources = (
        planner.get("map_sources")
        if isinstance(planner, Mapping)
        else None
    )
    if isinstance(map_sources, Sequence) and not isinstance(map_sources, (str, bytes)):
        for source in map_sources:
            if not isinstance(source, Mapping):
                return False
            provenance = str(source.get("provenance", "")).casefold()
            if "actuation_validated=false" in provenance or "provisional" in provenance:
                return False

    path = plan.get("path")
    points = path.get("points") if isinstance(path, Mapping) else None
    if isinstance(points, Sequence) and not isinstance(points, (str, bytes)):
        for point in points:
            if not isinstance(point, Mapping):
                return False
            kind = str(point.get("provenance_kind", "")).casefold()
            if "not_actuation_validated" in kind or "unvalidated" in kind:
                return False

    if explicit_flag is True:
        return True

    # Narrow compatibility for pre-existing recorded artifacts on disk (such as
    # stormwind_ah_old_town_continuous_roundtrip.json) that recorded
    # actuation_validated=true in map_sources and recorded point provenance
    # before evidence_limits.actuation_validated was emitted.
    if (
        isinstance(map_sources, Sequence)
        and not isinstance(map_sources, (str, bytes))
        and len(map_sources) > 0
        and all(
            isinstance(source, Mapping)
            and "actuation_validated=true" in str(source.get("provenance", "")).casefold()
            for source in map_sources
        )
        and isinstance(points, Sequence)
        and not isinstance(points, (str, bytes))
        and len(points) >= 2
        and all(
            isinstance(point, Mapping)
            and str(point.get("provenance_kind", "")).casefold()
            in {"recorded_calibrated_actuation_validated", "recorded", "waypoint"}
            for point in points
        )
    ):
        return True
    return False


def plan_handoff_mode(
    plan: Mapping[str, Any] | None,
    *,
    actuating: bool = True,
    in_process_replan: bool = False,
    has_replan_handler: bool = False,
) -> str:
    """Return explicit handoff mode: ``in_process``, ``return_to_caller``, or ``disabled``."""
    if not actuating or not isinstance(plan, Mapping):
        return "disabled"
    replan = plan.get("replan")
    if not isinstance(replan, Mapping):
        return "disabled"
    attempt = replan.get("attempt", 0)
    max_attempts = replan.get("max_attempts", 0)
    if type(attempt) is not int or type(max_attempts) is not int:
        return "disabled"
    if attempt < 0 or max_attempts < 0 or attempt >= max_attempts:
        return "disabled"
    if in_process_replan and has_replan_handler:
        return "in_process"
    return "return_to_caller"


def recommended_plan_timeout(
    plan: Mapping[str, Any],
    *,
    maximum_timeout: float = 3_500.0,
) -> float:
    """Scale overall run timeout from ``path.expected_seconds`` plus startup/recovery allowance."""
    path = plan.get("path")
    raw_expected = path.get("expected_seconds") if isinstance(path, Mapping) else None
    if (
        isinstance(raw_expected, (int, float))
        and not isinstance(raw_expected, bool)
        and math.isfinite(float(raw_expected))
        and float(raw_expected) > 0
    ):
        expected_seconds = float(raw_expected)
    else:
        expected_seconds = TIMEOUT_MINIMUM_SECONDS / TIMEOUT_EXPECTED_MULTIPLIER

    recovery_seconds = DEFAULT_RECOVERY_MAX_SECONDS
    raw_contract = plan.get("control_contract")
    if isinstance(raw_contract, Mapping):
        try:
            contract = PlannerControlContract.from_mapping(raw_contract)
            recovery_seconds = contract.effective_recovery_max_seconds
        except PlannerError:
            pass

    replan_budget = 0
    cooldown_seconds = 0.0
    replan = plan.get("replan")
    if isinstance(replan, Mapping):
        attempt = replan.get("attempt", 0)
        max_attempts = replan.get("max_attempts", 0)
        if type(attempt) is int and type(max_attempts) is int and max_attempts > attempt >= 0:
            replan_budget = max_attempts - attempt
        raw_cooldown = replan.get("cooldown_seconds", 0.0)
        if (
            isinstance(raw_cooldown, (int, float))
            and not isinstance(raw_cooldown, bool)
            and math.isfinite(float(raw_cooldown))
            and float(raw_cooldown) >= 0
        ):
            cooldown_seconds = float(raw_cooldown)

    recovery_allowance = (
        recovery_seconds * max(1, replan_budget + 1)
        + replan_budget * (cooldown_seconds + TIMEOUT_PER_REPLAN_ALLOWANCE_SECONDS)
    )
    scaled = (
        expected_seconds * TIMEOUT_EXPECTED_MULTIPLIER
        + TIMEOUT_STARTUP_ALLOWANCE_SECONDS
        + recovery_allowance
    )
    return float(
        min(maximum_timeout, max(TIMEOUT_MINIMUM_SECONDS, math.ceil(scaled)))
    )


def _normal(value: str) -> str:
    return "_".join(re.findall(r"[a-z0-9]+", value.casefold()))


DESTINATION_ALIASES: dict[str, str] = {
    "ah": "auction_house",
    "auction": "auction_house",
    "auction_house": "auction_house",
    "trade_district_auction_house": "auction_house",
    "mail": "mailbox",
    "mail_box": "mailbox",
    "mailbox": "mailbox",
    "anvil": "old_town_anvil",
    "forge": "old_town_anvil",
    "old_town": "old_town_anvil",
    "old_town_anvil": "old_town_anvil",
    "old_town_forge": "old_town_anvil",
    "old_town_anvil_forge": "old_town_anvil",
}


def resolve_destination(value: str, aliases: Mapping[str, str] | None = None) -> tuple[str, str]:
    normalized = _normal(value)
    if not normalized:
        raise PlannerError("destination must contain a name")
    table = dict(DESTINATION_ALIASES)
    table.update({_normal(key): _normal(target) for key, target in (aliases or {}).items()})
    return table.get(normalized, normalized), normalized


@dataclass(frozen=True)
class MapLocation:
    map_id: int
    x: float
    y: float
    facing_radians: float
    in_water: bool | None = None
    surface_class: str | None = None
    z_class: str | None = None

    def __post_init__(self) -> None:
        if self.map_id <= 0:
            raise PlannerError("map_id must be positive")
        if not all(math.isfinite(value) for value in (self.x, self.y, self.facing_radians)):
            raise PlannerError("location must contain finite coordinates and facing")
        if not 0 <= self.x <= 1 or not 0 <= self.y <= 1:
            raise PlannerError("map coordinates must be normalized to 0...1")
        if self.in_water is not None and not isinstance(self.in_water, bool):
            raise PlannerError("location in_water must be boolean when provided")
        if self.surface_class is not None:
            object.__setattr__(
                self, "surface_class", validate_surface_class(self.surface_class, "current.surface_class")
            )
        if self.z_class is not None:
            object.__setattr__(
                self, "z_class", validate_z_class(self.z_class, "current.z_class")
            )
        if self.in_water is True and self.surface_class == "dry_paving":
            raise PlannerError("current location cannot be both in_water=True and surface_class='dry_paving'")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "MapLocation":
        if value.get("position_valid", True) is not True:
            raise PlannerError("telemetry position is not valid")
        if value.get("facing_valid", True) is not True:
            raise PlannerError("telemetry facing is not valid")
        return cls(
            map_id=int(value["map_id"]),
            x=float(value["x"]),
            y=float(value["y"]),
            facing_radians=float(value.get("facing_radians", value.get("facing", 0))),
            in_water=value.get("in_water"),
            surface_class=value.get("surface_class"),
            z_class=value.get("z_class"),
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "map_id": self.map_id,
            "x": self.x,
            "y": self.y,
            "facing_radians": self.facing_radians,
        }
        if self.in_water is not None:
            result["in_water"] = self.in_water
        if self.surface_class is not None:
            result["surface_class"] = self.surface_class
        if self.z_class is not None:
            result["z_class"] = self.z_class
        return result


@dataclass(frozen=True)
class RouteNode:
    key: str
    waypoint_id: str
    route_id: str
    map_id: int
    x: float
    y: float
    station: str | None = None
    visual_cue: str = ""
    provenance_kind: str = "waypoint"
    must_reach: bool = False
    no_corner_cut: bool = False
    corner_clearance_radius: float | None = None
    surface_class: str | None = None
    z_class: str | None = None


@dataclass(frozen=True)
class RouteEdgeSpec:
    start: str
    end: str
    bidirectional: bool = True
    expected_seconds: float | None = None
    live_join_allowed: bool = True
    transition_surface: str | None = None


@dataclass(frozen=True)
class MapRoute:
    route_id: str
    source: Path
    map_id: int
    nodes: Mapping[str, RouteNode]
    edges: tuple[RouteEdgeSpec, ...]
    provenance: str
    cost_multiplier: float
    scale_x: float
    scale_y: float
    heading_offset_radians: float
    world_yards_per_map_x: float
    world_yards_per_map_y: float
    water_buffer: float
    corridor_radius: float
    connector_radius: float
    arrival_radius: float
    lookahead_distance: float
    live_connector_policy: str
    actuation_validated: bool
    water_hazards: tuple[tuple[tuple[float, float], ...], ...] = ()

    @classmethod
    def load(cls, path: str | Path) -> "MapRoute":
        source = Path(path).expanduser().resolve()
        try:
            raw = json.loads(source.read_text())
        except (OSError, json.JSONDecodeError) as error:
            raise PlannerError(f"cannot load route map {source}: {error}") from error
        if raw.get("calibrated") is not True:
            raise PlannerError(f"route map is not calibrated: {source}")
        try:
            map_id = int(raw["map_id"])
        except (KeyError, TypeError, ValueError) as error:
            raise PlannerError(f"route map has no numeric map_id: {source}") from error
        route_id = source.stem
        route_surface = (
            validate_surface_class(raw["surface_class"], f"{source} surface_class")
            if raw.get("surface_class") is not None
            else None
        )
        route_z = (
            validate_z_class(raw["z_class"], f"{source} z_class")
            if raw.get("z_class") is not None
            else None
        )
        nodes: dict[str, RouteNode] = {}
        for waypoint in raw.get("waypoints", []):
            waypoint_id = str(waypoint.get("id", ""))
            x, y = waypoint.get("x"), waypoint.get("y")
            if not waypoint_id or x is None or y is None:
                raise PlannerError(f"route waypoint is missing id/coordinates: {source}")
            x, y = float(x), float(y)
            if not all(math.isfinite(item) and 0 <= item <= 1 for item in (x, y)):
                raise PlannerError(f"route waypoint is outside normalized map: {waypoint_id}")
            key = f"{route_id}::{waypoint_id}"
            if key in nodes:
                raise PlannerError(f"duplicate waypoint {waypoint_id} in {source}")
            station = waypoint.get("station")
            must_reach = waypoint.get("must_reach", False)
            no_corner_cut = waypoint.get("no_corner_cut", False)
            if not isinstance(must_reach, bool) or not isinstance(no_corner_cut, bool):
                raise PlannerError(
                    f"route waypoint corner flags must be booleans: {waypoint_id}"
                )
            raw_clearance = waypoint.get("corner_clearance_radius")
            corner_clearance_radius: float | None = None
            if raw_clearance is not None:
                corner_clearance_radius = _strict_finite_float(
                    raw_clearance, f"waypoint {waypoint_id} corner_clearance_radius"
                )
                if corner_clearance_radius <= 0:
                    raise PlannerError(
                        f"route waypoint corner_clearance_radius must be positive: {waypoint_id}"
                    )
            if "z" in waypoint and isinstance(waypoint.get("z"), (int, float)):
                raise PlannerError(
                    f"route waypoint {waypoint_id} contains fabricated numeric z; use semantic z_class"
                )
            wp_surface = (
                validate_surface_class(
                    waypoint["surface_class"], f"waypoint {waypoint_id} surface_class"
                )
                if waypoint.get("surface_class") is not None
                else route_surface
            )
            wp_z = (
                validate_z_class(waypoint["z_class"], f"waypoint {waypoint_id} z_class")
                if waypoint.get("z_class") is not None
                else route_z
            )
            nodes[key] = RouteNode(
                key=key,
                waypoint_id=waypoint_id,
                route_id=route_id,
                map_id=map_id,
                x=x,
                y=y,
                station=str(station) if station else None,
                visual_cue=str(waypoint.get("visual_cue", "")),
                must_reach=must_reach,
                no_corner_cut=no_corner_cut,
                corner_clearance_radius=corner_clearance_radius,
                surface_class=wp_surface,
                z_class=wp_z,
            )
        actuation_validated = raw.get("actuation_validated", False)
        if not isinstance(actuation_validated, bool):
            raise PlannerError(
                f"route map actuation_validated must be a boolean: {source}"
            )
        live_connector_policy = str(
            raw.get("live_connector_policy", "disabled")
        )
        if live_connector_policy not in {
            "all_segments", "explicit_segments", "disabled",
        }:
            raise PlannerError(
                f"route map has invalid live_connector_policy: {source}"
            )
        edges: list[RouteEdgeSpec] = []
        for edge in raw.get("edges", []):
            start = f"{route_id}::{edge.get('start', '')}"
            end = f"{route_id}::{edge.get('end', '')}"
            if start not in nodes or end not in nodes:
                raise PlannerError(f"route edge references an unknown waypoint: {source}")
            expected = edge.get("expected_seconds", edge.get("cost_seconds"))
            if expected is not None:
                expected = float(expected)
                if not math.isfinite(expected) or expected <= 0:
                    raise PlannerError("edge expected_seconds must be positive")
            explicit_live_join = edge.get("live_join_allowed")
            if explicit_live_join is not None and not isinstance(
                explicit_live_join, bool
            ):
                raise PlannerError(
                    "edge live_join_allowed must be a boolean"
                )
            if live_connector_policy == "disabled":
                if explicit_live_join is True:
                    raise PlannerError(
                        "disabled live connector policy cannot allow an edge"
                    )
                live_join_allowed = False
            elif live_connector_policy == "explicit_segments":
                live_join_allowed = explicit_live_join is True
            else:
                live_join_allowed = explicit_live_join is not False
            transition_surface = (
                validate_surface_class(
                    edge["transition_surface"], f"edge {start}->{end} transition_surface"
                )
                if edge.get("transition_surface") is not None
                else None
            )
            start_node, end_node = nodes[start], nodes[end]
            allowed_transition, reason = surface_transition_allowed(
                start_node.surface_class,
                start_node.z_class,
                end_node.surface_class,
                end_node.z_class,
                require_exact_join_match=False,
                transition_surface=transition_surface,
            )
            if not allowed_transition:
                raise PlannerError(
                    f"route edge {start}->{end} violates surface/z topology: {reason}"
                )
            edges.append(RouteEdgeSpec(
                start=start,
                end=end,
                bidirectional=bool(edge.get("bidirectional", True)),
                expected_seconds=expected,
                live_join_allowed=live_join_allowed,
                transition_surface=transition_surface,
            ))
        if not nodes or not edges:
            raise PlannerError(f"route map has no usable graph: {source}")
        hazards: list[tuple[tuple[float, float], ...]] = []
        for polygon in raw.get("water_hazards", []):
            values = polygon.get("points", []) if isinstance(polygon, Mapping) else polygon
            points: list[tuple[float, float]] = []
            for item in values:
                if isinstance(item, Mapping):
                    point = (float(item["x"]), float(item["y"]))
                else:
                    point = (float(item[0]), float(item[1]))
                points.append(point)
            if len(points) >= 3:
                hazards.append(tuple(points))
        world_x = float(raw.get("world_yards_per_map_x", 1_000))
        world_y = float(raw.get("world_yards_per_map_y", 1_000))
        provenance = str(raw.get(
            "planner_provenance",
            "recorded_trace" if "recorded" in route_id.casefold() else "authored_calibrated",
        ))
        default_multiplier = (
            RECORDED_TRACE_COST_MULTIPLIER
            if provenance == "recorded_trace"
            else AUTHORED_ROUTE_COST_MULTIPLIER
        )
        cost_multiplier = float(raw.get("planner_cost_multiplier", default_multiplier))
        geometry = {
            "scale_x": float(raw.get("scale_x", 1)),
            "scale_y": float(raw.get("scale_y", 1)),
            "heading_offset_radians": float(raw.get("heading_offset_radians", 0)),
            "world_yards_per_map_x": world_x,
            "world_yards_per_map_y": world_y,
            "water_buffer": float(raw.get("water_buffer", 0)),
            "corridor_radius": float(raw.get("corridor_radius", 0.018)),
            "connector_radius": float(raw.get("connector_radius", 0.035)),
            "arrival_radius": float(raw.get("arrival_radius", 0.0035)),
            "lookahead_distance": float(raw.get("lookahead_distance", 0.008)),
        }
        positive_geometry = (
            geometry["scale_x"], geometry["scale_y"],
            geometry["world_yards_per_map_x"], geometry["world_yards_per_map_y"],
            geometry["corridor_radius"], geometry["connector_radius"],
            geometry["arrival_radius"], geometry["lookahead_distance"],
        )
        if any(not math.isfinite(value) or value <= 0 for value in positive_geometry):
            raise PlannerError(f"route map has invalid geometry: {source}")
        if (
            not math.isfinite(geometry["heading_offset_radians"])
            or not math.isfinite(geometry["water_buffer"])
            or geometry["water_buffer"] < 0
            or not math.isfinite(cost_multiplier)
            or cost_multiplier < 1
        ):
            raise PlannerError(f"route map has invalid planner weighting: {source}")
        return cls(
            route_id=route_id,
            source=source,
            map_id=map_id,
            nodes=nodes,
            edges=tuple(edges),
            provenance=provenance,
            cost_multiplier=cost_multiplier,
            scale_x=geometry["scale_x"],
            scale_y=geometry["scale_y"],
            heading_offset_radians=geometry["heading_offset_radians"],
            world_yards_per_map_x=world_x,
            world_yards_per_map_y=world_y,
            water_buffer=geometry["water_buffer"],
            corridor_radius=geometry["corridor_radius"],
            connector_radius=geometry["connector_radius"],
            arrival_radius=geometry["arrival_radius"],
            lookahead_distance=geometry["lookahead_distance"],
            live_connector_policy=live_connector_policy,
            actuation_validated=actuation_validated,
            water_hazards=tuple(hazards),
        )


@dataclass(frozen=True)
class _Link:
    destination: str
    yards: float
    seconds: float
    cost_seconds: float
    kind: str
    source_routes: tuple[str, ...]
    live_join_rank: int = 0


@dataclass
class _MapGraph:
    map_id: int
    nodes: dict[str, RouteNode] = field(default_factory=dict)
    adjacency: dict[str, list[_Link]] = field(default_factory=dict)
    routes: dict[str, MapRoute] = field(default_factory=dict)
    calibration_route_id: str = ""

    def add_link(
        self, start: str, end: str, yards: float, seconds: float, cost_seconds: float, kind: str,
        source_routes: Iterable[str], *, bidirectional: bool = True,
        live_join_rank: int = 0,
    ) -> None:
        link = _Link(
            end,
            yards,
            seconds,
            cost_seconds,
            kind,
            tuple(sorted(set(source_routes))),
            live_join_rank,
        )
        self.adjacency.setdefault(start, []).append(link)
        if bidirectional:
            reverse = _Link(
                start,
                yards,
                seconds,
                cost_seconds,
                kind,
                link.source_routes,
                live_join_rank,
            )
            self.adjacency.setdefault(end, []).append(reverse)


def _world_distance(a: RouteNode, b: RouteNode, x_scale: float, y_scale: float) -> float:
    return math.hypot((b.x - a.x) * x_scale, (b.y - a.y) * y_scale)


def _projection(
    x: float, y: float, start: RouteNode, end: RouteNode,
) -> tuple[float, float, float, float]:
    dx, dy = end.x - start.x, end.y - start.y
    denominator = dx * dx + dy * dy
    fraction = 0.0 if denominator == 0 else max(
        0.0, min(1.0, ((x - start.x) * dx + (y - start.y) * dy) / denominator)
    )
    px, py = start.x + fraction * dx, start.y + fraction * dy
    return px, py, fraction, math.hypot(x - px, y - py)


def _point_in_polygon(
    point: tuple[float, float], polygon: Sequence[tuple[float, float]],
) -> bool:
    inside = False
    previous = len(polygon) - 1
    for index, current in enumerate(polygon):
        prior = polygon[previous]
        if (current[1] > point[1]) != (prior[1] > point[1]):
            crossing_x = (
                (prior[0] - current[0]) * (point[1] - current[1])
                / (prior[1] - current[1]) + current[0]
            )
            if point[0] < crossing_x:
                inside = not inside
        previous = index
    return inside


def _point_segment_distance(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    dx, dy = end[0] - start[0], end[1] - start[1]
    denominator = dx * dx + dy * dy
    fraction = 0.0 if denominator == 0 else max(
        0.0,
        min(
            1.0,
            ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy)
            / denominator,
        ),
    )
    projected = (start[0] + dx * fraction, start[1] + dy * fraction)
    return math.hypot(point[0] - projected[0], point[1] - projected[1])


def _orientation(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float],
) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    epsilon = 1e-12
    ab_c, ab_d = _orientation(a, b, c), _orientation(a, b, d)
    cd_a, cd_b = _orientation(c, d, a), _orientation(c, d, b)
    if ab_c * ab_d < -epsilon and cd_a * cd_b < -epsilon:
        return True
    if abs(ab_c) <= epsilon and _point_segment_distance(c, a, b) <= epsilon:
        return True
    if abs(ab_d) <= epsilon and _point_segment_distance(d, a, b) <= epsilon:
        return True
    if abs(cd_a) <= epsilon and _point_segment_distance(a, c, d) <= epsilon:
        return True
    return abs(cd_b) <= epsilon and _point_segment_distance(b, c, d) <= epsilon


def _segment_distance(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> float:
    if _segments_intersect(a, b, c, d):
        return 0.0
    return min(
        _point_segment_distance(a, c, d),
        _point_segment_distance(b, c, d),
        _point_segment_distance(c, a, b),
        _point_segment_distance(d, a, b),
    )


def _path_corridor_clear_of_hazards(
    points: Sequence[Mapping[str, Any]],
    hazards: Sequence[tuple[tuple[float, float], ...]],
    *,
    scale_x: float,
    scale_y: float,
    clearance: float,
) -> bool:
    """Validate route-scoped hazards against the selected path corridor."""

    scaled_path = [
        (float(point["x"]) * scale_x, float(point["y"]) * scale_y)
        for point in points
    ]
    for raw_polygon in hazards:
        polygon = tuple((x * scale_x, y * scale_y) for x, y in raw_polygon)
        for start, end in zip(scaled_path, scaled_path[1:]):
            if _point_in_polygon(start, polygon) or _point_in_polygon(end, polygon):
                return False
            for index, edge_start in enumerate(polygon):
                edge_end = polygon[(index + 1) % len(polygon)]
                if _segment_distance(start, end, edge_start, edge_end) <= clearance:
                    return False
    return True


class RouteCatalog:
    """Calibrated route maps indexed by game map ID."""

    def __init__(
        self,
        routes: Sequence[MapRoute],
        *,
        source_directory: Path | None = None,
    ):
        self.routes = tuple(routes)
        if not self.routes:
            raise PlannerError("no calibrated route maps were loaded")
        self.source_directory = source_directory

    @classmethod
    def from_directory(cls, directory: str | Path) -> "RouteCatalog":
        root = Path(directory).expanduser().resolve()
        routes: list[MapRoute] = []
        errors: list[str] = []
        for path in sorted(root.glob("*.json")):
            try:
                raw = json.loads(path.read_text())
                if raw.get("calibrated") is not True:
                    continue
                routes.append(MapRoute.load(path))
            except (OSError, json.JSONDecodeError, PlannerError) as error:
                errors.append(f"{path.name}: {error}")
        if not routes:
            detail = "; ".join(errors) if errors else "directory has no calibrated JSON maps"
            raise PlannerError(f"no calibrated route maps in {root}: {detail}")
        return cls(routes, source_directory=root)

    def for_map(self, map_id: int) -> tuple[MapRoute, ...]:
        matches = tuple(route for route in self.routes if route.map_id == map_id)
        if not matches:
            raise PlannerError(f"no calibrated route map is available for map {map_id}")
        return matches


class LocomotionPlanner:
    """Build stable weighted paths from live telemetry to semantic destinations."""

    def __init__(
        self,
        catalog: RouteCatalog,
        *,
        speed_yards_per_second: float = DEFAULT_SPEED_YARDS_PER_SECOND,
        maximum_join_distance: float = DEFAULT_MAX_JOIN_DISTANCE,
        maximum_live_join_candidates: int = DEFAULT_MAX_LIVE_JOIN_CANDIDATES,
        aliases: Mapping[str, str] | None = None,
        maximum_replans: int = DEFAULT_MAX_REPLANS,
        replan_cooldown_seconds: float = DEFAULT_REPLAN_COOLDOWN_SECONDS,
        recovery_repo_root: str | Path | None = None,
        recovery_stage_paths: Sequence[str | Path] | None = None,
        recovery_joins: Sequence[RouteJoinSpec] | None = None,
        recovery_rejoin_transition_surface: str | None = None,
        recovery_allow_live_connectors: bool = False,
        recovery_allow_direct_corpse_bearing: bool = False,
    ):
        if speed_yards_per_second <= 0 or not math.isfinite(speed_yards_per_second):
            raise PlannerError("planner speed must be positive")
        if maximum_join_distance <= 0 or not math.isfinite(maximum_join_distance):
            raise PlannerError("maximum join distance must be positive")
        if (
            isinstance(maximum_live_join_candidates, bool)
            or not isinstance(maximum_live_join_candidates, int)
            or not 1 <= maximum_live_join_candidates <= MAX_LIVE_JOIN_CANDIDATES_LIMIT
        ):
            raise PlannerError(
                "maximum_live_join_candidates must be between 1 and "
                f"{MAX_LIVE_JOIN_CANDIDATES_LIMIT}"
            )
        if maximum_replans < 1:
            raise PlannerError("maximum_replans must be positive")
        self.catalog = catalog
        self.speed = speed_yards_per_second
        self.maximum_join_distance = maximum_join_distance
        self.maximum_live_join_candidates = maximum_live_join_candidates
        self.aliases = dict(aliases or {})
        self.maximum_replans = maximum_replans
        self.replan_cooldown_seconds = replan_cooldown_seconds
        self.recovery_repo_root = (
            Path(recovery_repo_root).expanduser().resolve()
            if recovery_repo_root is not None
            else None
        )
        self.recovery_stage_paths = (
            tuple(Path(path) for path in recovery_stage_paths)
            if recovery_stage_paths is not None
            else None
        )
        self.recovery_joins = (
            tuple(recovery_joins)
            if recovery_joins is not None
            else None
        )
        self.recovery_rejoin_transition_surface = recovery_rejoin_transition_surface
        self.recovery_allow_live_connectors = recovery_allow_live_connectors
        self.recovery_allow_direct_corpse_bearing = recovery_allow_direct_corpse_bearing

    def _effective_recovery_repo_root(self) -> Path:
        if self.recovery_repo_root is not None:
            return self.recovery_repo_root
        source_dir = self.catalog.source_directory
        if source_dir is not None:
            return source_dir.parent if source_dir.name == "navigation" else source_dir
        return Path(__file__).resolve().parent.parent

    def plan(
        self,
        current: MapLocation,
        destination: str,
        *,
        replan: Mapping[str, Any] | None = None,
        blocked_segment: tuple[str, str] | None = None,
        control_contract: PlannerControlContract | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        contract = coerce_control_contract(control_contract)
        destination_id, alias = resolve_destination(destination, self.aliases)
        if is_stormwind_corpse_recovery(
            destination, current.map_id, control_contract=contract
        ) or is_stormwind_corpse_recovery(
            destination_id, current.map_id, control_contract=contract
        ):
            stages, chain_summary = validate_stormwind_corpse_recovery_boundary(
                current,
                repo_root=self._effective_recovery_repo_root(),
                stage_paths=self.recovery_stage_paths,
                joins=(
                    self.recovery_joins
                    if self.recovery_joins is not None
                    else STORMWIND_RECOVERY_DEFAULT_JOINS
                ),
                rejoin_transition_surface=self.recovery_rejoin_transition_surface,
                allow_live_connectors=self.recovery_allow_live_connectors,
                allow_direct_corpse_bearing=self.recovery_allow_direct_corpse_bearing,
                require_actuation_validated=True,
                control_contract=contract,
            )
            meta = self._replan_metadata(replan)
            return _build_stormwind_recovery_chain_plan(
                stages,
                chain_summary,
                current=current,
                destination_input=destination,
                destination_id=destination_id,
                alias=alias,
                replan=meta,
                speed_yards_per_second=self.speed,
                control_contract=contract,
            )
        graph = self._build_graph(current.map_id)
        self._join_current(graph, current)
        goals = sorted(
            key for key, node in graph.nodes.items()
            if _normal(node.station or "") == destination_id
            or _normal(node.waypoint_id) == destination_id
        )
        if not goals:
            available = sorted({
                _normal(node.station or node.waypoint_id)
                for node in graph.nodes.values() if node.station
            })
            raise PlannerError(
                f"destination {destination!r} is unavailable on map {current.map_id}; "
                f"known stations: {available}"
            )
        keys, links = self._shortest_path(graph, "__current__", goals, blocked_segment)
        if not keys:
            raise PlannerError(f"no safe map path reaches {destination_id}")
        meta = self._replan_metadata(replan)
        artifact = self._artifact(
            graph,
            keys,
            links,
            current,
            destination,
            destination_id,
            alias,
            meta,
            control_contract=contract,
        )
        return artifact

    def replan(
        self,
        current: MapLocation,
        previous_plan: Mapping[str, Any],
        handoff: Mapping[str, Any],
        *,
        control_contract: PlannerControlContract | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if previous_plan.get("schema_version") != PLAN_SCHEMA:
            raise PlannerError("previous plan uses an unsupported schema")
        previous_id = str(previous_plan.get("plan_id", ""))
        handoff_plan_id = handoff.get(
            "previous_plan_id", handoff.get("prior_plan_id", handoff.get("plan_id", ""))
        )
        if not previous_id or str(handoff_plan_id) != previous_id:
            raise PlannerError("replan handoff does not identify the active plan")
        previous_revision = int(previous_plan.get("revision", 0))
        handoff_revision = handoff.get(
            "previous_revision",
            handoff.get(
                "prior_plan_revision",
                handoff.get("plan_revision", handoff.get("revision")),
            ),
        )
        if handoff_revision is None or int(handoff_revision) != previous_revision:
            raise PlannerError("replan handoff does not identify the active plan revision")
        if "map_id" in handoff and int(handoff["map_id"]) != current.map_id:
            raise PlannerError("replan handoff map does not match current telemetry")
        prior = previous_plan.get("replan", {})
        attempt = int(prior.get("attempt", 0)) + 1
        if attempt > self.maximum_replans:
            raise PlannerError("replan budget exhausted")
        reason = str(handoff.get("reason", ""))
        if reason not in VALID_REPLAN_REASONS:
            raise PlannerError("replan reason is not recognized")
        stuck_seconds = float(handoff.get("stuck_seconds", 0))
        progress_delta = float(handoff.get("progress_delta_yards", handoff.get("progress_delta", 0)))
        seconds_since_plan = float(handoff.get("seconds_since_plan", stuck_seconds))
        if reason == "stuck_no_progress" and (
            stuck_seconds < 2.0 or abs(progress_delta) > 1.0
        ):
            raise PlannerError("stuck replan requires at least two seconds of negligible progress")
        if seconds_since_plan < self.replan_cooldown_seconds:
            raise PlannerError("replan cooldown has not elapsed")
        blocked: tuple[str, str] | None = None
        raw_blocked = handoff.get("blocked_segment")
        if raw_blocked is not None:
            if not isinstance(raw_blocked, Sequence) or isinstance(raw_blocked, (str, bytes)) or len(raw_blocked) != 2:
                raise PlannerError("blocked_segment must contain two path node IDs")
            blocked = (str(raw_blocked[0]), str(raw_blocked[1]))
        destination = str(previous_plan.get("destination", {}).get("input", ""))
        if not destination:
            raise PlannerError("previous plan has no destination")
        replan = {
            "attempt": attempt,
            "revision": previous_revision + 1,
            "reason": reason,
            "previous_plan_id": previous_id,
            "max_attempts": self.maximum_replans,
            "cooldown_seconds": self.replan_cooldown_seconds,
            "evidence": {
                "stuck_seconds": stuck_seconds,
                "progress_delta_yards": progress_delta,
                "seconds_since_plan": seconds_since_plan,
                "blocked_segment": list(blocked) if blocked else None,
            },
        }
        prior_contract = coerce_control_contract(
            previous_plan.get("control_contract")
        )
        requested_contract = coerce_control_contract(control_contract)
        if requested_contract is not None and requested_contract != prior_contract:
            raise PlannerError("replan cannot alter control_contract")
        return self.plan(
            current,
            destination,
            replan=replan,
            blocked_segment=blocked,
            control_contract=prior_contract,
        )

    def _build_graph(self, map_id: int) -> _MapGraph:
        routes = tuple(
            route for route in self.catalog.for_map(map_id)
            if route.actuation_validated
        )
        if not routes:
            raise PlannerError(
                f"map {map_id} has no actuation-validated route evidence"
            )
        if map_id == STORMWIND_MAP_ID and len(routes) > 1:
            validate_map_scale_contract(routes, map_id=map_id)
        # One native route has one tracking geometry.  Use a recorded trace as
        # the canonical map calibration when one is available, then apply it
        # consistently to every source route in the graph.  Previously each
        # edge and live connector used its source file's calibration while the
        # emitted native plan used the destination file's calibration.  Mixed
        # routes therefore disagreed about both distance and heading.
        calibration_route = min(
            routes,
            key=lambda route: (
                route.provenance != "recorded_trace",
                route.route_id,
            ),
        )
        graph = _MapGraph(
            map_id=map_id,
            routes={route.route_id: route for route in routes},
            calibration_route_id=calibration_route.route_id,
        )
        for route in routes:
            graph.nodes.update(route.nodes)
            for edge in route.edges:
                start, end = route.nodes[edge.start], route.nodes[edge.end]
                yards = _world_distance(
                    start, end,
                    calibration_route.world_yards_per_map_x,
                    calibration_route.world_yards_per_map_y,
                )
                seconds = edge.expected_seconds or yards / self.speed
                graph.add_link(
                    edge.start, edge.end, yards, seconds,
                    seconds * route.cost_multiplier, "route",
                    (route.route_id,), bidirectional=edge.bidirectional,
                )
        # Route components meet only at a shared semantic landmark.  Physical
        # proximity alone is insufficient because a wall or canal can separate
        # two normalized map points that look close numerically.
        nodes = sorted(graph.nodes.values(), key=lambda item: item.key)
        for index, left in enumerate(nodes):
            for right in nodes[index + 1:]:
                if left.route_id == right.route_id:
                    continue
                same_id = _normal(left.waypoint_id) == _normal(right.waypoint_id)
                same_station = bool(
                    left.station and right.station
                    and _normal(left.station) == _normal(right.station)
                )
                if not same_id and not same_station:
                    continue
                left_route, right_route = graph.routes[left.route_id], graph.routes[right.route_id]
                limit = min(
                    self.maximum_join_distance,
                    left_route.connector_radius,
                    right_route.connector_radius,
                )
                normalized = math.hypot(left.x - right.x, left.y - right.y)
                if normalized > limit:
                    continue
                join_ok, _join_reason = surface_transition_allowed(
                    left.surface_class,
                    left.z_class,
                    right.surface_class,
                    right.z_class,
                    require_exact_join_match=True,
                )
                if not join_ok:
                    continue
                yards = _world_distance(
                    left, right,
                    calibration_route.world_yards_per_map_x,
                    calibration_route.world_yards_per_map_y,
                )
                seconds = yards / self.speed
                graph.add_link(
                    left.key, right.key, yards, seconds,
                    seconds * max(left_route.cost_multiplier, right_route.cost_multiplier),
                    "map_transition",
                    (left.route_id, right.route_id),
                )
        return graph

    def _join_current(self, graph: _MapGraph, current: MapLocation) -> None:
        current_surface = current.surface_class
        if current_surface is None and current.in_water is True:
            current_surface = "water"
        current_node = RouteNode(
            key="__current__", waypoint_id="current", route_id="live_telemetry",
            map_id=current.map_id, x=current.x, y=current.y,
            visual_cue="live telemetry position", provenance_kind="live_position",
            surface_class=current_surface,
            z_class=current.z_class,
        )
        graph.nodes[current_node.key] = current_node
        calibration_route = graph.routes[graph.calibration_route_id]
        joined = 0
        for route in graph.routes.values():
            candidates: list[tuple[float, str, str, RouteEdgeSpec, float, float, float]] = []
            for edge in route.edges:
                if not edge.live_join_allowed:
                    continue
                start, end = route.nodes[edge.start], route.nodes[edge.end]
                # Never live-join across mismatched surface/z topology (for
                # example, from canal/moat water onto an overhead bridge deck).
                edge_surfaces = (start.surface_class, end.surface_class)
                edge_zs = (start.z_class, end.z_class)
                edge_is_topology_tagged = any(
                    val is not None for val in (*edge_surfaces, *edge_zs)
                )
                if edge_is_topology_tagged:
                    # Fail closed when live topology is unknown/incomplete on a
                    # topology-tagged route segment (prevents water-vs-overhead
                    # deck aliasing when live telemetry omits surface/z).
                    if current_surface is None or (
                        any(z is not None for z in edge_zs) and current.z_class is None
                    ):
                        continue
                if current_surface is not None or current.z_class is not None:
                    start_ok, _ = surface_transition_allowed(
                        current_surface,
                        current.z_class,
                        start.surface_class,
                        start.z_class,
                        require_exact_join_match=(
                            start.surface_class is not None or start.z_class is not None
                        ),
                        transition_surface=edge.transition_surface,
                    )
                    end_ok, _ = surface_transition_allowed(
                        current_surface,
                        current.z_class,
                        end.surface_class,
                        end.z_class,
                        require_exact_join_match=(
                            end.surface_class is not None or end.z_class is not None
                        ),
                        transition_surface=edge.transition_surface,
                    )
                    if not (start_ok and end_ok):
                        continue
                elif any(s == "water" for s in edge_surfaces) and current.in_water is False:
                    continue
                elif current.in_water is True and any(
                    z in _ELEVATED_DRY_Z_CLASSES for z in edge_zs if z is not None
                ):
                    continue
                px, py, fraction, normalized = _projection(current.x, current.y, start, end)
                candidates.append(
                    (normalized, edge.start, edge.end, edge, px, py, fraction)
                )
            candidates.sort(key=lambda item: (item[0], item[1], item[2]))
            limit = min(route.connector_radius, self.maximum_join_distance)
            selected: list[
                tuple[float, str, str, RouteEdgeSpec, float, float, float]
            ] = []
            seen_projections: set[tuple[float, float]] = set()
            for candidate in candidates:
                normalized, _, _, _, px, py, _ = candidate
                if normalized > limit:
                    break
                # Adjacent edges often project to their shared endpoint.  It
                # is one physical join, not two independent fallbacks.
                coordinate = (round(px, 12), round(py, 12))
                if coordinate in seen_projections:
                    continue
                seen_projections.add(coordinate)
                selected.append(candidate)
                if len(selected) >= self.maximum_live_join_candidates:
                    break
            for rank, candidate in enumerate(selected):
                _, _, _, edge, px, py, fraction = candidate
                start_id = edge.start.split("::", 1)[1]
                end_id = edge.end.split("::", 1)[1]
                endpoint_epsilon = 1e-12
                if fraction <= endpoint_epsilon:
                    projection_key = edge.start
                    projection = route.nodes[edge.start]
                    projection_is_endpoint = True
                elif fraction >= 1 - endpoint_epsilon:
                    projection_key = edge.end
                    projection = route.nodes[edge.end]
                    projection_is_endpoint = True
                else:
                    projection_is_endpoint = False
                    if rank == 0:
                        # Preserve the historical compact ID for the nearest
                        # interior projection.
                        projection_key = f"__projection__::{route.route_id}"
                    else:
                        projection_key = (
                            f"__projection__::{route.route_id}::fallback-{rank:02d}::"
                            f"{start_id}->{end_id}"
                        )
                    projection = RouteNode(
                        key=projection_key,
                        waypoint_id=f"projection:{start_id}->{end_id}",
                        route_id=route.route_id,
                        map_id=current.map_id,
                        x=px,
                        y=py,
                        visual_cue="live-route connector",
                        provenance_kind="route_projection",
                    )
                    graph.nodes[projection_key] = projection
                connector_yards = _world_distance(
                    current_node, projection,
                    calibration_route.world_yards_per_map_x,
                    calibration_route.world_yards_per_map_y,
                )
                graph.add_link(
                    current_node.key, projection_key,
                    connector_yards, connector_yards / self.speed,
                    connector_yards / self.speed * route.cost_multiplier,
                    "live_connector", (route.route_id,), bidirectional=False,
                    live_join_rank=rank,
                )
                if not projection_is_endpoint:
                    start, end = route.nodes[edge.start], route.nodes[edge.end]
                    whole_yards = _world_distance(
                        start, end,
                        calibration_route.world_yards_per_map_x,
                        calibration_route.world_yards_per_map_y,
                    )
                    whole_seconds = edge.expected_seconds or whole_yards / self.speed
                    if edge.bidirectional:
                        graph.add_link(
                            projection_key, edge.start,
                            whole_yards * fraction, whole_seconds * fraction,
                            whole_seconds * fraction * route.cost_multiplier,
                            "projected_route", (route.route_id,), bidirectional=False,
                        )
                    graph.add_link(
                        projection_key, edge.end,
                        whole_yards * (1 - fraction), whole_seconds * (1 - fraction),
                        whole_seconds * (1 - fraction) * route.cost_multiplier,
                        "projected_route", (route.route_id,), bidirectional=False,
                    )
                joined += 1
        if joined == 0:
            raise PlannerError(
                f"current location ({current.x:.6f}, {current.y:.6f}) is not within "
                f"{self.maximum_join_distance:.3f} of a topologically validated "
                f"live connector on map {current.map_id}"
            )

    def _shortest_path(
        self,
        graph: _MapGraph,
        start: str,
        goals: Sequence[str],
        blocked_segment: tuple[str, str] | None,
    ) -> tuple[list[str], list[_Link]]:
        goal_set = set(goals)
        blocked = {blocked_segment, tuple(reversed(blocked_segment))} if blocked_segment else set()
        # Live join rank is deliberately the first component.  Candidate zero
        # exactly preserves the historical weighted-Dijkstra result; farther
        # projections are considered only when every lower-ranked connector
        # capable of reaching the goal is blocked or otherwise unavailable.
        queue: list[tuple[int, float, float, float, str]] = [
            (0, 0.0, 0.0, 0.0, start)
        ]
        best: dict[str, tuple[int, float, float, float]] = {
            start: (0, 0.0, 0.0, 0.0)
        }
        previous: dict[str, tuple[str, _Link]] = {}
        selected: str | None = None
        while queue:
            live_join_rank, cost_seconds, seconds, yards, node = heapq.heappop(queue)
            if (live_join_rank, cost_seconds, seconds, yards) != best.get(node):
                continue
            if node in goal_set:
                selected = node
                break
            for link in sorted(
                graph.adjacency.get(node, ()),
                key=lambda item: (
                    item.live_join_rank,
                    item.cost_seconds,
                    item.seconds,
                    item.yards,
                    item.destination,
                ),
            ):
                if (node, link.destination) in blocked:
                    continue
                candidate = (
                    live_join_rank + link.live_join_rank,
                    cost_seconds + link.cost_seconds,
                    seconds + link.seconds,
                    yards + link.yards,
                )
                if candidate < best.get(
                    link.destination,
                    (MAX_LIVE_JOIN_CANDIDATES_LIMIT + 1, math.inf, math.inf, math.inf),
                ):
                    best[link.destination] = candidate
                    previous[link.destination] = (node, link)
                    heapq.heappush(queue, (*candidate, link.destination))
        if selected is None:
            return [], []
        keys = [selected]
        links: list[_Link] = []
        while keys[-1] != start:
            parent, link = previous[keys[-1]]
            keys.append(parent)
            links.append(link)
        keys.reverse()
        links.reverse()
        return keys, links

    def _replan_metadata(self, value: Mapping[str, Any] | None) -> dict[str, Any]:
        if value is None:
            return {
                "attempt": 0,
                "reason": "initial",
                "previous_plan_id": None,
                "max_attempts": self.maximum_replans,
                "cooldown_seconds": self.replan_cooldown_seconds,
            }
        result = dict(value)
        result.setdefault("max_attempts", self.maximum_replans)
        result.setdefault("cooldown_seconds", self.replan_cooldown_seconds)
        return result

    def _artifact(
        self,
        graph: _MapGraph,
        keys: Sequence[str],
        links: Sequence[_Link],
        current: MapLocation,
        destination_input: str,
        destination_id: str,
        alias: str,
        replan: Mapping[str, Any],
        *,
        control_contract: PlannerControlContract | None = None,
    ) -> dict[str, Any]:
        total_yards = sum(link.yards for link in links)
        total_seconds = sum(link.seconds for link in links)
        total_cost_seconds = sum(link.cost_seconds for link in links)
        cumulative = 0.0
        points: list[dict[str, Any]] = []
        used_routes: set[str] = set()
        for index, key in enumerate(keys):
            node = graph.nodes[key]
            if node.route_id in graph.routes:
                used_routes.add(node.route_id)
            if index:
                cumulative += links[index - 1].yards
                used_routes.update(links[index - 1].source_routes)
            if index + 1 < len(keys):
                next_node = graph.nodes[keys[index + 1]]
                bearing = math.degrees(math.atan2(next_node.y - node.y, next_node.x - node.x)) % 360
            else:
                bearing = None
            point_entry: dict[str, Any] = {
                "index": index,
                "node_id": node.key,
                "x": node.x,
                "y": node.y,
                "cumulative_yards": cumulative,
                "remaining_yards": max(0.0, total_yards - cumulative),
                "bearing_degrees": bearing,
                "visual_cue": node.visual_cue,
                "source_route": node.route_id,
                "source_waypoint": node.waypoint_id,
                "provenance_kind": node.provenance_kind,
                "incoming_link_kind": links[index - 1].kind if index else None,
                "incoming_source_routes": list(links[index - 1].source_routes) if index else [],
            }
            if node.must_reach:
                point_entry["must_reach"] = True
            if node.no_corner_cut:
                point_entry["no_corner_cut"] = True
            if node.corner_clearance_radius is not None:
                point_entry["corner_clearance_radius"] = node.corner_clearance_radius
            if node.surface_class is not None:
                point_entry["surface_class"] = node.surface_class
            if node.z_class is not None:
                point_entry["z_class"] = node.z_class
            points.append(point_entry)
        route_values = [graph.routes[name] for name in used_routes if name in graph.routes]
        destination_route = graph.routes[graph.nodes[keys[-1]].route_id]
        calibration_route = graph.routes[graph.calibration_route_id]
        connector_yards = links[0].yards if links and links[0].kind == "live_connector" else 0.0
        corridor_radius = min(route.corridor_radius for route in route_values)
        if control_contract is not None:
            max_yards_per_scaled = max(
                calibration_route.world_yards_per_map_x / calibration_route.scale_x,
                calibration_route.world_yards_per_map_y / calibration_route.scale_y,
            )
            contract_corridor_radius = (
                control_contract.max_cross_track_yards / max_yards_per_scaled
            )
            corridor_radius = min(corridor_radius, contract_corridor_radius)
        path = {
            "points": points,
            "total_yards": total_yards,
            "connector_yards": connector_yards,
            "expected_seconds": total_seconds,
            "safety_adjusted_cost_seconds": total_cost_seconds,
            "corridor_radius": corridor_radius,
            "connector_radius": min(route.connector_radius for route in route_values),
            "arrival_radius": destination_route.arrival_radius,
            "lookahead_distance": min(route.lookahead_distance for route in route_values),
        }
        identity: dict[str, Any] = {
            "map_id": current.map_id,
            "current": [round(current.x, 7), round(current.y, 7)],
            "destination": destination_id,
            "path": [
                [point["node_id"], round(point["x"], 7), round(point["y"], 7)]
                for point in points
            ],
            "replan": {
                "attempt": int(replan.get("attempt", 0)),
                "reason": str(replan.get("reason", "initial")),
                "previous_plan_id": replan.get("previous_plan_id"),
            },
        }
        if control_contract is not None:
            identity["control_contract"] = control_contract.to_dict()
        digest = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:16]
        sources = [
            {
                "route_id": route.route_id,
                "path": str(route.source),
                "map_id": route.map_id,
                "provenance": route.provenance,
                "cost_multiplier": route.cost_multiplier,
            }
            for route in sorted(route_values, key=lambda item: item.route_id)
        ]
        # Hazard polygons remain scoped to the route evidence that supplied
        # the selected edges. Some authored Stormwind rectangles encode one
        # known bridge and would incorrectly cover another recorded crossing
        # if treated as map-wide geometry.
        hazards: list[dict[str, Any]] = []
        hazard_polygons: list[tuple[tuple[float, float], ...]] = []
        seen_hazards: set[str] = set()
        for route in sorted(route_values, key=lambda item: item.route_id):
            for polygon in route.water_hazards:
                points_value = [
                    {"x": point[0], "y": point[1]} for point in polygon
                ]
                encoded = json.dumps(points_value, sort_keys=True, separators=(",", ":"))
                if encoded in seen_hazards:
                    continue
                seen_hazards.add(encoded)
                hazards.append({"points": points_value})
                hazard_polygons.append(polygon)
        water_buffer = max(route.water_buffer for route in route_values)
        corridor_radius = path["corridor_radius"]
        if not _path_corridor_clear_of_hazards(
            points,
            hazard_polygons,
            scale_x=calibration_route.scale_x,
            scale_y=calibration_route.scale_y,
            clearance=water_buffer + corridor_radius,
        ):
            raise PlannerError(
                "selected path corridor intersects route-scoped water hazard"
            )
        geometry = {
            # Native tracking accepts one geometry for the whole concrete
            # plan. Use the same canonical map calibration that priced every
            # edge and connector, rather than silently switching calibration
            # at the destination.
            "scale_x": calibration_route.scale_x,
            "scale_y": calibration_route.scale_y,
            "heading_offset_radians": calibration_route.heading_offset_radians,
            "world_yards_per_map_x": calibration_route.world_yards_per_map_x,
            "world_yards_per_map_y": calibration_route.world_yards_per_map_y,
            "water_buffer": water_buffer,
            "water_hazards": hazards,
            "corridor_radius": path["corridor_radius"],
            "connector_radius": path["connector_radius"],
            "arrival_radius": path["arrival_radius"],
            "lookahead_distance": path["lookahead_distance"],
        }
        revision = int(replan.get("revision", replan.get("attempt", 0)))
        artifact: dict[str, Any] = {
            "schema_version": PLAN_SCHEMA,
            "plan_id": f"lp1-{digest}",
            "plan_version": PLAN_VERSION,
            "revision": revision,
            "destination": {
                "input": destination_input,
                "id": destination_id,
                "station": graph.nodes[keys[-1]].station or destination_id,
                "aliases_matched": [alias],
            },
            "current": current.to_dict(),
            "planner": {
                "algorithm": "weighted_dijkstra_safe_time_v1",
                "cost_metric": "safety_adjusted_seconds_then_expected_seconds_then_world_yards",
                "live_join_policy": {
                    "ordering": "normalized_distance_then_edge_id",
                    "selection": "candidate_rank_then_weighted_path_cost",
                    "maximum_candidates_per_route": self.maximum_live_join_candidates,
                    "maximum_radius": self.maximum_join_distance,
                },
                "map_calibration_source": calibration_route.route_id,
                "default_speed_yards_per_second": self.speed,
                "map_sources": sources,
            },
            "geometry": geometry,
            "path": path,
            "native_route": {
                "start_station": NATIVE_START_STATION,
                "destination_station": NATIVE_DESTINATION_STATION,
                "waypoint_id_format": "planner_point_%04d",
            },
            "replan": dict(replan),
            "evidence_limits": {
                "actuation_validated": True,
                "permitted_actions": list(EXACT_SIX_ACTIONS),
                "forbidden_actions": [],
                "forbidden_operations": list(FORBIDDEN_OPERATIONS),
            },
        }
        if control_contract is not None:
            artifact["control_contract"] = control_contract.to_dict()
        validate_plan_water_policy(artifact)
        return artifact


def parse_telemetry_output(output: str) -> MapLocation:
    latest: Mapping[str, Any] | None = None
    for line in output.splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, Mapping) and value.get("event") == "telemetry":
            latest = value
    if latest is None:
        raise PlannerError("locomotion observer returned no telemetry event")
    return MapLocation.from_mapping(latest)


class NativeTelemetryReader:
    """Read one fresh position from the existing non-actuating native observer."""

    def __init__(self, executable: str | Path):
        self.executable = Path(executable).expanduser().resolve()
        if not self.executable.is_file():
            raise PlannerError(f"locomotion observer does not exist: {self.executable}")

    def read(self, *, seconds: float = 0.35) -> MapLocation:
        if not 0.05 <= seconds <= 2:
            raise PlannerError("telemetry observation window must be 0.05...2 seconds")
        try:
            result = subprocess.run(
                [str(self.executable), "observe", "--seconds", str(seconds)],
                check=False,
                text=True,
                capture_output=True,
                timeout=seconds + 12,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise PlannerError(f"cannot read native telemetry: {error}") from error
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()[-400:]
            raise PlannerError(f"native telemetry observer failed: {detail}")
        return parse_telemetry_output(result.stdout)


def plan_to_native_route(
    plan: Mapping[str, Any], *, embed_plan: bool = True,
) -> dict[str, Any]:
    """Materialize a deterministic native ``RouteFile`` from a plan.

    The native decoder ignores the additional ``planner_plan`` member, so the
    artifact can be passed directly to VoxAzeroth while retaining the complete
    inspectable planner contract for logs and controller hydration.
    """
    if plan.get("schema_version") != PLAN_SCHEMA:
        raise PlannerError("cannot materialize an unsupported plan schema")
    geometry = plan.get("geometry")
    path = plan.get("path")
    if not isinstance(geometry, Mapping) or not isinstance(path, Mapping):
        raise PlannerError("plan is missing geometry or path")
    raw_points = path.get("points")
    if (
        not isinstance(raw_points, Sequence)
        or isinstance(raw_points, (str, bytes))
        or len(raw_points) < 2
    ):
        raise PlannerError("native route materialization requires at least two path points")
    waypoints: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_points):
        if not isinstance(raw, Mapping):
            raise PlannerError("plan path contains a non-object point")
        x, y = float(raw["x"]), float(raw["y"])
        if not all(math.isfinite(value) and 0 <= value <= 1 for value in (x, y)):
            raise PlannerError("plan path contains an invalid normalized coordinate")
        waypoint: dict[str, Any] = {
            "id": f"planner_point_{index:04d}",
            "x": x,
            "y": y,
            "planner_node_id": str(raw.get("node_id", "")),
            "planner_source_route": str(raw.get("source_route", "")),
            "planner_source_waypoint": str(raw.get("source_waypoint", "")),
        }
        if index == 0:
            waypoint["station"] = NATIVE_START_STATION
        elif index == len(raw_points) - 1:
            waypoint["station"] = NATIVE_DESTINATION_STATION
        cue = str(raw.get("visual_cue", ""))
        if cue:
            waypoint["visual_cue"] = cue
        if raw.get("must_reach") is True:
            waypoint["must_reach"] = True
        if raw.get("no_corner_cut") is True:
            waypoint["no_corner_cut"] = True
        if raw.get("corner_clearance_radius") is not None:
            clearance = _strict_finite_float(
                raw["corner_clearance_radius"], "corner_clearance_radius"
            )
            if clearance <= 0:
                raise PlannerError("corner_clearance_radius must be positive")
            waypoint["corner_clearance_radius"] = clearance
        if raw.get("surface_class") is not None:
            waypoint["surface_class"] = validate_surface_class(
                raw["surface_class"], f"path.points[{index}].surface_class"
            )
        if raw.get("z_class") is not None:
            waypoint["z_class"] = validate_z_class(
                raw["z_class"], f"path.points[{index}].z_class"
            )
        waypoints.append(waypoint)
    route: dict[str, Any] = {
        "map_id": int(plan.get("current", {}).get("map_id", 0)),
        "calibrated": True,
        "scale_x": _strict_finite_float(geometry["scale_x"], "geometry.scale_x"),
        "scale_y": _strict_finite_float(geometry["scale_y"], "geometry.scale_y"),
        "heading_offset_radians": _strict_finite_float(
            geometry["heading_offset_radians"], "geometry.heading_offset_radians"
        ),
        "world_yards_per_map_x": _strict_finite_float(
            geometry["world_yards_per_map_x"], "geometry.world_yards_per_map_x"
        ),
        "world_yards_per_map_y": _strict_finite_float(
            geometry["world_yards_per_map_y"], "geometry.world_yards_per_map_y"
        ),
        "water_buffer": _strict_finite_float(geometry["water_buffer"], "geometry.water_buffer"),
        "corridor_radius": _strict_finite_float(geometry["corridor_radius"], "geometry.corridor_radius"),
        "connector_radius": _strict_finite_float(geometry["connector_radius"], "geometry.connector_radius"),
        "arrival_radius": _strict_finite_float(geometry["arrival_radius"], "geometry.arrival_radius"),
        "lookahead_distance": _strict_finite_float(geometry["lookahead_distance"], "geometry.lookahead_distance"),
        "waypoints": waypoints,
        "edges": [
            {
                "start": f"planner_point_{index:04d}",
                "end": f"planner_point_{index + 1:04d}",
            }
            for index in range(len(waypoints) - 1)
        ],
        "water_hazards": list(geometry.get("water_hazards", [])),
        "planner_metadata": {
            "schema_version": PLAN_SCHEMA,
            "plan_id": str(plan.get("plan_id", "")),
            "revision": int(plan.get("revision", 0)),
            "start_station": NATIVE_START_STATION,
            "destination_station": NATIVE_DESTINATION_STATION,
        },
    }
    if route["map_id"] <= 0:
        raise PlannerError("plan has no valid map_id")
    if route["water_buffer"] < 0:
        raise PlannerError("plan geometry.water_buffer must be nonnegative")
    for positive_key in (
        "scale_x",
        "scale_y",
        "world_yards_per_map_x",
        "world_yards_per_map_y",
        "corridor_radius",
        "connector_radius",
        "arrival_radius",
        "lookahead_distance",
    ):
        if route[positive_key] <= 0:
            raise PlannerError(
                f"plan geometry.{positive_key} must be positive for native route validation"
            )
    if plan.get("live_connector_policy") == "disabled":
        connector_yards = path.get("connector_yards", 0.0)
        if (
            isinstance(connector_yards, bool)
            or not isinstance(connector_yards, (int, float))
            or not math.isfinite(float(connector_yards))
            or float(connector_yards) > 0.0
        ):
            raise PlannerError(
                "live_connector_policy='disabled' forbids path.connector_yards > 0"
            )
        for index, raw in enumerate(raw_points):
            if isinstance(raw, Mapping) and raw.get("incoming_link_kind") == "live_connector":
                raise PlannerError(
                    f"live_connector_policy='disabled' forbids incoming_link_kind='live_connector' at point[{index}]"
                )
        current = plan.get("current")
        if isinstance(current, Mapping):
            cx = _strict_finite_float(current.get("x"), "current.x")
            cy = _strict_finite_float(current.get("y"), "current.y")
            coords = [(wp["x"], wp["y"]) for wp in waypoints]
            start_scaled = scaled_route_distance(
                cx, cy, coords[0][0], coords[0][1], route["scale_x"], route["scale_y"]
            )
            _, join_scaled = scaled_polyline_join_distance(
                cx, cy, coords, route["scale_x"], route["scale_y"]
            )
            if not (math.isfinite(start_scaled) and start_scaled <= route["connector_radius"]):
                raise PlannerError(
                    f"plan current start scaled distance ({start_scaled:.8f}) exceeds "
                    f"geometry.connector_radius ({route['connector_radius']:.8f})"
                )
            if not (math.isfinite(join_scaled) and join_scaled <= route["connector_radius"]):
                raise PlannerError(
                    f"plan current nearest-segment scaled join distance ({join_scaled:.8f}) exceeds "
                    f"geometry.connector_radius ({route['connector_radius']:.8f})"
                )
            if not (start_scaled <= route["corridor_radius"]):
                raise PlannerError(
                    f"plan current start scaled distance ({start_scaled:.8f}) exceeds "
                    f"geometry.corridor_radius ({route['corridor_radius']:.8f})"
                )
    if embed_plan:
        route["planner_plan"] = dict(plan)
    return route


def dump_plan(plan: Mapping[str, Any], path: str | Path) -> Path:
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    temporary.replace(destination)
    return destination


def dump_native_route(plan: Mapping[str, Any], path: str | Path) -> Path:
    return dump_plan(plan_to_native_route(plan), path)


@dataclass(frozen=True)
class RouteJoinSpec:
    """Explicit validated handoff join between two consecutive stages in a chain."""

    from_stage: str
    from_node_id: str
    to_stage: str
    to_node_id: str
    map_id: int
    max_join_radius: float
    surface_class: str
    z_class: str
    transition_surface: str | None = None

    def __post_init__(self) -> None:
        if not self.from_stage or not self.to_stage:
            raise PlannerError("route join must identify both from_stage and to_stage")
        if not self.from_node_id or not self.to_node_id:
            raise PlannerError("route join must identify both from_node_id and to_node_id")
        if type(self.map_id) is not int or self.map_id <= 0:
            raise PlannerError("route join map_id must be a positive integer")
        radius = _strict_finite_float(self.max_join_radius, "route_join.max_join_radius")
        if radius <= 0:
            raise PlannerError("route join max_join_radius must be positive")
        object.__setattr__(self, "max_join_radius", radius)
        object.__setattr__(
            self, "surface_class", validate_surface_class(self.surface_class, "route_join.surface_class")
        )
        object.__setattr__(
            self, "z_class", validate_z_class(self.z_class, "route_join.z_class")
        )
        if self.transition_surface is not None:
            object.__setattr__(
                self,
                "transition_surface",
                validate_surface_class(self.transition_surface, "route_join.transition_surface"),
            )


@dataclass(frozen=True)
class RecoveryStagePoint:
    node_id: str
    x: float
    y: float
    surface_class: str
    z_class: str


@dataclass(frozen=True)
class RecoveryStageArtifact:
    stage_id: str
    relative_path: str
    map_id: int
    points: tuple[RecoveryStagePoint, ...]
    scale_x: float
    scale_y: float
    world_yards_per_map_x: float
    world_yards_per_map_y: float
    water_buffer: float
    water_hazards: tuple[Any, ...]
    water_policy: str | None
    live_connector_policy: str
    actuation_validated: bool
    corridor_radius: float = 0.0025
    connector_radius: float = 0.002
    arrival_radius: float = 0.0015
    lookahead_distance: float = 0.004

    def node(self, node_id: str) -> RecoveryStagePoint:
        for point in self.points:
            if point.node_id == node_id:
                return point
        raise PlannerError(f"stage {self.stage_id} has no waypoint/node {node_id!r}")


def load_recovery_stage_artifact(
    path: str | Path,
    *,
    repo_root: str | Path | None = None,
) -> RecoveryStageArtifact:
    """Load either a route JSON or locomotion-plan JSON with strict topology validation."""
    resolved = Path(path).expanduser().resolve()
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise PlannerError(f"cannot load recovery stage {resolved}: {error}") from error
    if not isinstance(raw, Mapping):
        raise PlannerError(f"recovery stage must be a JSON object: {resolved}")

    if repo_root is not None:
        root_resolved = Path(repo_root).expanduser().resolve()
        try:
            rel_path = resolved.relative_to(root_resolved).as_posix()
        except ValueError:
            rel_path = resolved.name
    else:
        rel_path = resolved.name

    is_plan = raw.get("schema_version") == PLAN_SCHEMA
    if is_plan:
        current = raw.get("current")
        if not isinstance(current, Mapping):
            raise PlannerError(f"plan stage missing current object: {resolved}")
        map_id = _strict_int(current.get("map_id"), f"{rel_path}.current.map_id")
        geometry = raw.get("geometry")
        if not isinstance(geometry, Mapping):
            raise PlannerError(f"plan stage missing geometry object: {resolved}")
        raw_points = (raw.get("path") or {}).get("points") if isinstance(raw.get("path"), Mapping) else None
        raw_lcp = raw.get("live_connector_policy", "disabled")
        actuation_validated = plan_is_actuation_validated(raw)
        default_surface = raw.get("surface_class")
        default_z = raw.get("z_class")
    else:
        if raw.get("calibrated") is not True:
            raise PlannerError(f"route stage is not calibrated: {resolved}")
        map_id = _strict_int(raw.get("map_id"), f"{rel_path}.map_id")
        geometry = raw
        raw_points = raw.get("waypoints")
        raw_lcp = raw.get("live_connector_policy", "disabled")
        raw_av = raw.get("actuation_validated", False)
        if not isinstance(raw_av, bool):
            raise PlannerError(f"route stage actuation_validated must be boolean: {resolved}")
        actuation_validated = raw_av
        default_surface = raw.get("surface_class")
        default_z = raw.get("z_class")

    live_connector_policy = str(raw_lcp)
    if live_connector_policy not in {"all_segments", "explicit_segments", "disabled"}:
        raise PlannerError(
            f"recovery stage has invalid live_connector_policy {live_connector_policy!r}: {resolved}"
        )

    if (
        not isinstance(raw_points, Sequence)
        or isinstance(raw_points, (str, bytes))
        or len(raw_points) < 2
    ):
        raise PlannerError(f"recovery stage requires at least two points: {resolved}")

    points: list[RecoveryStagePoint] = []
    for index, item in enumerate(raw_points):
        if not isinstance(item, Mapping):
            raise PlannerError(f"recovery stage point[{index}] must be an object: {resolved}")
        if "z" in item and isinstance(item.get("z"), (int, float)):
            raise PlannerError(
                f"recovery stage {rel_path} point[{index}] has numeric z; fabricated elevations are forbidden"
            )
        nid = str(item.get("node_id") or item.get("id") or "")
        if not nid:
            raise PlannerError(f"recovery stage {rel_path} point[{index}] missing id")
        px = _strict_finite_float(item.get("x"), f"{rel_path}.points[{index}].x")
        py = _strict_finite_float(item.get("y"), f"{rel_path}.points[{index}].y")
        if not (0.0 <= px <= 1.0 and 0.0 <= py <= 1.0):
            raise PlannerError(f"recovery stage {rel_path} point {nid} outside 0..1")
        raw_surface = item.get("surface_class", default_surface)
        raw_z = item.get("z_class", default_z)
        if raw_surface is None:
            raise PlannerError(
                f"recovery stage {rel_path} point {nid} omits required surface_class"
            )
        if raw_z is None:
            raise PlannerError(
                f"recovery stage {rel_path} point {nid} omits required z_class"
            )
        points.append(
            RecoveryStagePoint(
                node_id=nid,
                x=px,
                y=py,
                surface_class=validate_surface_class(raw_surface, f"{rel_path}.{nid}.surface_class"),
                z_class=validate_z_class(raw_z, f"{rel_path}.{nid}.z_class"),
            )
        )

    # Validate consecutive edges inside the stage forbid direct water <-> dry_paving.
    for left, right in zip(points, points[1:]):
        ok, reason = surface_transition_allowed(
            left.surface_class,
            left.z_class,
            right.surface_class,
            right.z_class,
            require_exact_join_match=False,
        )
        if not ok:
            raise PlannerError(
                f"recovery stage {rel_path} edge {left.node_id}->{right.node_id}: {reason}"
            )

    scale_x = _strict_finite_float(geometry.get("scale_x"), f"{rel_path}.scale_x")
    scale_y = _strict_finite_float(geometry.get("scale_y"), f"{rel_path}.scale_y")
    wx = _strict_finite_float(geometry.get("world_yards_per_map_x"), f"{rel_path}.world_yards_per_map_x")
    wy = _strict_finite_float(geometry.get("world_yards_per_map_y"), f"{rel_path}.world_yards_per_map_y")
    wb = _strict_finite_float(geometry.get("water_buffer", 0.0), f"{rel_path}.water_buffer")
    corridor_radius = _strict_finite_float(
        geometry.get("corridor_radius", 0.0025), f"{rel_path}.corridor_radius"
    )
    connector_radius = _strict_finite_float(
        geometry.get("connector_radius", 0.002), f"{rel_path}.connector_radius"
    )
    arrival_radius = _strict_finite_float(
        geometry.get("arrival_radius", 0.0015), f"{rel_path}.arrival_radius"
    )
    lookahead_distance = _strict_finite_float(
        geometry.get("lookahead_distance", 0.004), f"{rel_path}.lookahead_distance"
    )
    for label, radius in (
        ("corridor_radius", corridor_radius),
        ("connector_radius", connector_radius),
        ("arrival_radius", arrival_radius),
        ("lookahead_distance", lookahead_distance),
    ):
        if radius <= 0:
            raise PlannerError(
                f"recovery stage {rel_path} {label} must be strictly positive (got {radius})"
            )
    raw_hazards = geometry.get("water_hazards", [])
    if not isinstance(raw_hazards, Sequence) or isinstance(raw_hazards, (str, bytes)):
        raise PlannerError(f"recovery stage {rel_path} water_hazards must be a list")

    water_policy = plan_water_policy(raw)
    return RecoveryStageArtifact(
        stage_id=resolved.stem,
        relative_path=rel_path,
        map_id=map_id,
        points=tuple(points),
        scale_x=scale_x,
        scale_y=scale_y,
        world_yards_per_map_x=wx,
        world_yards_per_map_y=wy,
        water_buffer=wb,
        water_hazards=tuple(raw_hazards),
        water_policy=water_policy,
        live_connector_policy=live_connector_policy,
        actuation_validated=actuation_validated,
        corridor_radius=corridor_radius,
        connector_radius=connector_radius,
        arrival_radius=arrival_radius,
        lookahead_distance=lookahead_distance,
    )


STORMWIND_RECOVERY_DEFAULT_JOINS: tuple[RouteJoinSpec, ...] = (
    RouteJoinSpec(
        from_stage="valley_south_map_plan",
        from_node_id="valley_south",
        to_stage="valley_map_centerline_stage_revision40_route",
        to_node_id="valley_south_ramp_exit",
        map_id=STORMWIND_MAP_ID,
        max_join_radius=0.010,
        surface_class="dry_paving",
        z_class="valley_causeway_deck",
    ),
    RouteJoinSpec(
        from_stage="valley_map_centerline_stage_revision40_route",
        from_node_id="valley_road_center_mid_revision40",
        to_stage="stormwind_valley_dry_map_replan_revision44",
        to_node_id="valley_dry_curve_1_revision44",
        map_id=STORMWIND_MAP_ID,
        max_join_radius=0.005,
        surface_class="dry_paving",
        z_class="valley_causeway_deck",
    ),
    RouteJoinSpec(
        from_stage="stormwind_valley_dry_map_replan_revision44",
        from_node_id="trade_square_south_revision44",
        to_stage="trade_entry_to_corpse_durable_semantic_plan",
        to_node_id="trade_square_south",
        map_id=STORMWIND_MAP_ID,
        max_join_radius=0.003,
        surface_class="dry_paving",
        z_class="city_paving",
    ),
)


def _effective_recovery_radii(
    stages: Sequence[RecoveryStageArtifact],
    *,
    world_x: float,
    world_y: float,
    scale_x: float,
    scale_y: float,
    control_contract: PlannerControlContract | None = None,
) -> tuple[float, float, float, float]:
    """Compute exact native-emitted (corridor, connector, arrival, lookahead) radii."""
    max_yards_per_scaled = max(world_x / scale_x, world_y / scale_y)
    max_ct_yards = (
        min(MAX_RECOVERY_CROSS_TRACK_YARDS, control_contract.max_cross_track_yards)
        if control_contract is not None
        else MAX_RECOVERY_CROSS_TRACK_YARDS
    )
    corridor_radius = max_ct_yards / max_yards_per_scaled
    connector_radius = min(
        corridor_radius,
        *(stage.connector_radius for stage in stages),
    )
    arrival_radius = min(0.0015, *(stage.arrival_radius for stage in stages))
    lookahead_distance = min(0.004, *(stage.lookahead_distance for stage in stages))
    return corridor_radius, connector_radius, arrival_radius, lookahead_distance


def validate_recovery_start_rejoin(
    current: MapLocation,
    rejoin_target: RecoveryStagePoint,
    *,
    transition_surface: str | None = None,
    allow_direct_corpse_bearing: bool = False,
    allow_live_connectors: bool = False,
    stage_points: Sequence[RecoveryStagePoint] | None = None,
    require_continuous_path: bool = False,
    scale_x: float = 1.5,
    scale_y: float = 1.0,
    max_start_scaled_distance: float | None = None,
) -> None:
    """Enforce the strict Stormwind ghost water-to-southern-bank rejoin rule.

    Current (67.3, 89.1) in water may only rejoin the known dry southern bank
    near (68.55, 92.99) via continuous, explicit water -> dock/ramp -> dry_paving
    geometry. Start continuity is validated in exact scale-weighted route space
    (`hypot(dx * scale_x, dy * scale_y)`) against the actual emitted
    `connector_radius`, matching native Swift `RouteFile`/`joinedRoutePath`.
    """
    if allow_direct_corpse_bearing:
        raise PlannerError(
            "direct corpse-bearing steering is forbidden for Stormwind corpse recovery"
        )
    if allow_live_connectors:
        raise PlannerError(
            "live connectors are forbidden for Stormwind corpse recovery; use explicit route joins only"
        )
    if current.map_id != STORMWIND_MAP_ID:
        raise PlannerError(
            f"Stormwind recovery rejoin requires map_id={STORMWIND_MAP_ID}, got {current.map_id}"
        )
    sx = _strict_finite_float(scale_x, "scale_x")
    sy = _strict_finite_float(scale_y, "scale_y")
    if sx <= 0 or sy <= 0:
        raise PlannerError("recovery scale_x and scale_y must be strictly positive")
    start_limit = (
        STORMWIND_RECOVERY_START_MAX_GAP
        if max_start_scaled_distance is None
        else _strict_finite_float(max_start_scaled_distance, "max_start_scaled_distance")
    )
    if start_limit <= 0:
        raise PlannerError("max_start_scaled_distance must be strictly positive")
    current_surface = current.surface_class or ("water" if current.in_water else None)
    if current_surface is None:
        raise PlannerError(
            "recovery start rejoin requires live current surface_class (unknown surface fails closed)"
        )
    if current.z_class is None:
        raise PlannerError(
            "recovery start rejoin requires live current semantic z_class (unknown z_class fails closed)"
        )
    is_water_start = current_surface == "water" or current.in_water is True
    if is_water_start and transition_surface not in {"dock", "ramp"}:
        raise PlannerError(
            "rejoining dry_paving southern bank from water requires an explicit dock or ramp transition"
        )

    bank_x, bank_y = STORMWIND_RECOVERY_SOUTHERN_BANK_REJOIN
    if stage_points is not None:
        if len(stage_points) < 2:
            raise PlannerError("recovery stage 0 requires at least two points")
        first_pt = stage_points[0]
        start_scaled_gap = scaled_route_distance(
            current.x, current.y, first_pt.x, first_pt.y, sx, sy
        )
        _, join_scaled_gap = scaled_polyline_join_distance(
            current.x,
            current.y,
            [(pt.x, pt.y) for pt in stage_points],
            sx,
            sy,
        )
        if require_continuous_path and (
            not math.isfinite(start_scaled_gap)
            or start_scaled_gap > start_limit
            or not math.isfinite(join_scaled_gap)
            or join_scaled_gap > start_limit
        ):
            raise PlannerError(
                f"recovery start ({current.x:.5f}, {current.y:.5f}) is disconnected from "
                f"stage 0 start {first_pt.node_id} ({first_pt.x:.5f}, {first_pt.y:.5f}): "
                f"scaled distance {start_scaled_gap:.6f} (nearest-segment {join_scaled_gap:.6f}) "
                f"> emitted connector_radius {start_limit:.6f} (scale_x={sx}, scale_y={sy}); "
                "continuous route geometry is required because live connectors are disabled"
            )
        if is_water_start:
            if first_pt.surface_class != "water" or first_pt.z_class != current.z_class:
                raise PlannerError(
                    f"water-start recovery requires stage 0 to begin on matching water topology "
                    f"(water/{current.z_class}), got {first_pt.surface_class}/{first_pt.z_class}"
                )
            saw_transition = False
            bank_index: int | None = None
            for idx in range(1, len(stage_points)):
                prev_pt = stage_points[idx - 1]
                pt = stage_points[idx]
                world_x, world_y = STORMWIND_CANONICAL_SCALE
                step_yards = math.hypot(
                    (pt.x - prev_pt.x) * float(world_x),
                    (pt.y - prev_pt.y) * float(world_y),
                )
                if not math.isfinite(step_yards) or step_yards > STORMWIND_RECOVERY_WATER_STEP_MAX_YARDS + 1e-6:
                    raise PlannerError(
                        f"water-to-bank transition step {prev_pt.node_id}->{pt.node_id} has anisotropic "
                        f"world-yard gap {step_yards:.3f} yd (> {STORMWIND_RECOVERY_WATER_STEP_MAX_YARDS:.1f} yd); "
                        "disconnected or unrecorded water transition geometry is forbidden"
                    )
                ok_step, step_reason = surface_transition_allowed(
                    prev_pt.surface_class,
                    prev_pt.z_class,
                    pt.surface_class,
                    pt.z_class,
                    require_exact_join_match=False,
                )
                if not ok_step:
                    raise PlannerError(
                        f"invalid water-to-bank step {prev_pt.node_id}->{pt.node_id}: {step_reason}"
                    )
                if pt.surface_class == transition_surface:
                    saw_transition = True
                    continue
                if pt.surface_class == "dry_paving":
                    if not saw_transition:
                        raise PlannerError(
                            "water-to-dry_paving recovery path must traverse an explicit "
                            f"{transition_surface} waypoint before dry_paving"
                        )
                    if pt.z_class in {"valley_causeway_deck", "bridge_deck", "canal_bridge_deck"}:
                        raise PlannerError(
                            f"bridge-deck rejoin ({pt.z_class}) from water below is forbidden"
                        )
                    target_dist = math.hypot(pt.x - bank_x, pt.y - bank_y)
                    if target_dist > STORMWIND_RECOVERY_SOUTHERN_BANK_REJOIN_MAX_RADIUS:
                        raise PlannerError(
                            f"recovery rejoin target {pt.node_id} ({pt.x:.5f}, {pt.y:.5f}) "
                            f"is {target_dist:.5f} from the only permitted dry southern bank anchor "
                            f"({bank_x:.5f}, {bank_y:.5f}); shortcut or alternate rejoin is forbidden"
                        )
                    bank_index = idx
                    break
                if not saw_transition and pt.surface_class != "water":
                    raise PlannerError(
                        f"water-to-bank transition encountered unexpected surface_class "
                        f"{pt.surface_class!r} before {transition_surface!r}"
                    )
            if bank_index is None:
                raise PlannerError(
                    "continuous water -> dock/ramp -> southern_bank geometry is missing from stage 0; "
                    "merely asserting transition_surface without explicit transition waypoints is forbidden"
                )
            return

    target_dist = math.hypot(rejoin_target.x - bank_x, rejoin_target.y - bank_y)
    if target_dist > STORMWIND_RECOVERY_SOUTHERN_BANK_REJOIN_MAX_RADIUS:
        raise PlannerError(
            f"recovery rejoin target {rejoin_target.node_id} ({rejoin_target.x:.5f}, {rejoin_target.y:.5f}) "
            f"is {target_dist:.5f} from the only permitted dry southern bank anchor "
            f"({bank_x:.5f}, {bank_y:.5f}); shortcut or alternate rejoin is forbidden"
        )
    if rejoin_target.z_class in {"valley_causeway_deck", "bridge_deck", "canal_bridge_deck"}:
        raise PlannerError(
            f"bridge-deck rejoin ({rejoin_target.z_class}) from water below is forbidden"
        )
    ok, reason = surface_transition_allowed(
        current_surface,
        current.z_class,
        rejoin_target.surface_class,
        rejoin_target.z_class,
        require_exact_join_match=False,
        transition_surface=transition_surface,
    )
    if not ok:
        raise PlannerError(f"invalid recovery start rejoin topology: {reason}")


def validate_route_chain(
    stages: Sequence[RecoveryStageArtifact],
    joins: Sequence[RouteJoinSpec],
    *,
    allowed_stage_paths: Sequence[str] | None = STORMWIND_RECOVERY_ALLOWED_CHAIN,
    allow_live_connectors: bool = False,
    allow_direct_corpse_bearing: bool = False,
    enforce_scale_contract: bool = True,
    enforce_water_policy: bool = True,
    require_actuation_validated: bool = False,
) -> dict[str, Any]:
    """Validate an explicit ordered multi-stage route chain fail-closed."""
    if allow_direct_corpse_bearing:
        raise PlannerError("direct corpse-bearing steering is forbidden for route-bound recovery")
    if allow_live_connectors:
        raise PlannerError("live connectors are forbidden for explicit route-chain recovery")
    if not stages:
        raise PlannerError("route chain must contain at least one stage")
    if len(joins) != len(stages) - 1:
        raise PlannerError(
            f"route chain with {len(stages)} stages requires exactly {len(stages) - 1} explicit joins (got {len(joins)})"
        )

    if allowed_stage_paths is not None:
        observed_paths = tuple(stage.relative_path for stage in stages)
        expected_paths = tuple(allowed_stage_paths)
        if observed_paths != expected_paths:
            raise PlannerError(
                f"route chain order/membership violates allowed recovery chain: "
                f"expected {expected_paths}, got {observed_paths}"
            )

    expected_map_id = stages[0].map_id
    for stage in stages:
        if stage.map_id != expected_map_id:
            raise PlannerError(
                f"route chain map_id mismatch in {stage.stage_id}: {stage.map_id} != {expected_map_id}"
            )
        if not allow_live_connectors and stage.live_connector_policy != "disabled":
            raise PlannerError(
                f"route chain forbids live connectors, but {stage.stage_id} declares "
                f"live_connector_policy={stage.live_connector_policy!r}"
            )
        if require_actuation_validated and not stage.actuation_validated:
            raise PlannerError(
                f"provisional route stage {stage.stage_id} has actuation_validated=false; "
                "live actuation is forbidden without recorded validation"
            )

    # Validate every explicit join (radius, map_id, surface_class, z_class).
    validated_joins: list[dict[str, Any]] = []
    for left_stage, right_stage, join in zip(stages, stages[1:], joins):
        if join.from_stage != left_stage.stage_id or join.to_stage != right_stage.stage_id:
            raise PlannerError(
                f"route join stage mismatch: expected {left_stage.stage_id}->{right_stage.stage_id}, "
                f"got {join.from_stage}->{join.to_stage}"
            )
        if join.map_id != left_stage.map_id or join.map_id != right_stage.map_id:
            raise PlannerError(
                f"route join map_id mismatch: join={join.map_id}, "
                f"stages=({left_stage.map_id}, {right_stage.map_id})"
            )
        from_pt = left_stage.node(join.from_node_id)
        to_pt = right_stage.node(join.to_node_id)
        distance = math.hypot(to_pt.x - from_pt.x, to_pt.y - from_pt.y)
        if distance > join.max_join_radius:
            raise PlannerError(
                f"route join {join.from_stage}::{join.from_node_id} -> "
                f"{join.to_stage}::{join.to_node_id} exceeds max_join_radius "
                f"({distance:.6f} > {join.max_join_radius:.6f})"
            )
        if from_pt.surface_class != join.surface_class or to_pt.surface_class != join.surface_class:
            if join.transition_surface not in {"dock", "ramp"}:
                raise PlannerError(
                    f"route join {join.from_stage}->{join.to_stage} surface_class mismatch: "
                    f"from={from_pt.surface_class!r}, to={to_pt.surface_class!r}, "
                    f"expected={join.surface_class!r}"
                )
        if from_pt.z_class != join.z_class or to_pt.z_class != join.z_class:
            if join.transition_surface not in {"dock", "ramp"}:
                raise PlannerError(
                    f"route join {join.from_stage}->{join.to_stage} z_class mismatch: "
                    f"from={from_pt.z_class!r}, to={to_pt.z_class!r}, expected={join.z_class!r}"
                )
        ok, reason = surface_transition_allowed(
            from_pt.surface_class,
            from_pt.z_class,
            to_pt.surface_class,
            to_pt.z_class,
            require_exact_join_match=True,
            transition_surface=join.transition_surface,
        )
        if not ok:
            raise PlannerError(
                f"route join {join.from_stage}->{join.to_stage} rejected: {reason}"
            )
        validated_joins.append({
            "from_stage": join.from_stage,
            "from_node_id": join.from_node_id,
            "to_stage": join.to_stage,
            "to_node_id": join.to_node_id,
            "map_id": join.map_id,
            "distance": distance,
            "max_join_radius": join.max_join_radius,
            "surface_class": join.surface_class,
            "z_class": join.z_class,
        })

    if enforce_water_policy:
        for stage in stages:
            validate_plan_water_policy({
                "map_id": stage.map_id,
                "water_policy": stage.water_policy,
                "geometry": {
                    "water_buffer": stage.water_buffer,
                    "water_hazards": list(stage.water_hazards),
                },
            })

    scale_contract: tuple[float, float, float, float] | None = None
    if enforce_scale_contract:
        scale_contract = validate_map_scale_contract(
            [
                {
                    "route_id": stage.stage_id,
                    "map_id": stage.map_id,
                    "scale_x": stage.scale_x,
                    "scale_y": stage.scale_y,
                    "world_yards_per_map_x": stage.world_yards_per_map_x,
                    "world_yards_per_map_y": stage.world_yards_per_map_y,
                }
                for stage in stages
            ],
            map_id=expected_map_id,
        )

    return {
        "map_id": expected_map_id,
        "stages": [stage.stage_id for stage in stages],
        "joins": validated_joins,
        "scale_contract": scale_contract,
        "live_connectors_allowed": False,
        "direct_corpse_bearing_allowed": False,
    }


STORMWIND_RECOVERY_STAGE_IDS: tuple[str, ...] = tuple(
    Path(rel).stem for rel in STORMWIND_RECOVERY_ALLOWED_CHAIN
)


def is_stormwind_corpse_recovery(
    destination: str | None,
    map_id: int | None,
    *,
    control_contract: PlannerControlContract | Mapping[str, Any] | None = None,
) -> bool:
    """Return True when a request/plan targets the Stormwind corpse-recovery mission."""
    if map_id != STORMWIND_MAP_ID:
        return False
    if isinstance(destination, str) and destination.strip():
        tokens = set(_normal(destination).split("_"))
        if "corpse" in tokens:
            return True
    if control_contract is not None:
        mission = (
            control_contract.mission
            if isinstance(control_contract, PlannerControlContract)
            else control_contract.get("mission")
            if isinstance(control_contract, Mapping)
            else None
        )
        if isinstance(mission, str) and "corpse" in set(_normal(mission).split("_")):
            return True
    return False


def validate_stormwind_corpse_recovery_boundary(
    current: MapLocation,
    *,
    repo_root: str | Path,
    stage_paths: Sequence[str | Path] | None = None,
    joins: Sequence[RouteJoinSpec] = STORMWIND_RECOVERY_DEFAULT_JOINS,
    rejoin_transition_surface: str | None = None,
    allow_live_connectors: bool = False,
    allow_direct_corpse_bearing: bool = False,
    require_actuation_validated: bool = True,
    control_contract: PlannerControlContract | None = None,
) -> tuple[tuple[RecoveryStageArtifact, ...], dict[str, Any]]:
    """Production recovery-boundary validator invoking start-rejoin + 4-stage chain checks.

    Fails closed before any plan artifact, supervisor, native bridge, or
    actuator launch when chain order, rejoin anchor/topology, scaled start-join
    connector_radius, live-connector prohibition, direct corpse-bearing
    prohibition, water hazards, map-1453 scale contract, or actuation
    validation fails.
    """
    if allow_direct_corpse_bearing:
        raise PlannerError(
            "direct corpse-bearing steering is forbidden for Stormwind corpse recovery"
        )
    if allow_live_connectors:
        raise PlannerError(
            "live connectors are forbidden for Stormwind corpse recovery; use explicit route joins only"
        )
    root = Path(repo_root).expanduser().resolve()
    if stage_paths is None:
        resolved_paths = [root / rel for rel in STORMWIND_RECOVERY_ALLOWED_CHAIN]
    else:
        resolved_paths = [
            Path(path) if Path(path).is_absolute() else (root / path)
            for path in stage_paths
        ]
    if not resolved_paths:
        raise PlannerError("Stormwind corpse-recovery stage list cannot be empty")
    stages = tuple(
        load_recovery_stage_artifact(path, repo_root=root)
        for path in resolved_paths
    )
    _, emitted_connector_radius, _, _ = _effective_recovery_radii(
        stages,
        world_x=stages[0].world_yards_per_map_x,
        world_y=stages[0].world_yards_per_map_y,
        scale_x=stages[0].scale_x,
        scale_y=stages[0].scale_y,
        control_contract=control_contract,
    )
    validate_recovery_start_rejoin(
        current,
        stages[0].points[0],
        transition_surface=rejoin_transition_surface,
        allow_direct_corpse_bearing=allow_direct_corpse_bearing,
        allow_live_connectors=allow_live_connectors,
        stage_points=stages[0].points,
        require_continuous_path=True,
        scale_x=stages[0].scale_x,
        scale_y=stages[0].scale_y,
        max_start_scaled_distance=emitted_connector_radius,
    )
    chain_summary = validate_route_chain(
        stages,
        joins,
        allowed_stage_paths=STORMWIND_RECOVERY_ALLOWED_CHAIN,
        allow_live_connectors=allow_live_connectors,
        allow_direct_corpse_bearing=allow_direct_corpse_bearing,
        enforce_scale_contract=True,
        enforce_water_policy=True,
        require_actuation_validated=require_actuation_validated,
    )
    return stages, chain_summary


def validate_stormwind_corpse_recovery_plan_artifact(plan: Mapping[str, Any]) -> None:
    """Reject any Stormwind corpse-recovery plan that enables shortcuts or skips chain proof."""
    if plan.get("live_connector_policy") != "disabled":
        raise PlannerError(
            "Stormwind corpse-recovery plan must declare live_connector_policy='disabled'"
        )
    if plan.get("direct_corpse_bearing_allowed") is not False:
        raise PlannerError(
            "Stormwind corpse-recovery plan must declare direct_corpse_bearing_allowed=false"
        )
    geometry = plan.get("geometry")
    if not isinstance(geometry, Mapping):
        raise PlannerError("Stormwind corpse-recovery plan missing geometry object")
    scale_x = _strict_finite_float(geometry.get("scale_x"), "geometry.scale_x")
    scale_y = _strict_finite_float(geometry.get("scale_y"), "geometry.scale_y")
    if scale_x <= 0 or scale_y <= 0:
        raise PlannerError(
            "Stormwind corpse-recovery plan geometry scale_x and scale_y must be strictly positive"
        )
    radii: dict[str, float] = {}
    for radius_key in ("corridor_radius", "connector_radius", "arrival_radius", "lookahead_distance"):
        radius = _strict_finite_float(geometry.get(radius_key), f"geometry.{radius_key}")
        if radius <= 0:
            raise PlannerError(
                f"Stormwind corpse-recovery plan geometry.{radius_key} must be strictly positive for native validation"
            )
        radii[radius_key] = radius
    path = plan.get("path")
    if not isinstance(path, Mapping):
        raise PlannerError("Stormwind corpse-recovery plan missing path object")
    connector_yards = path.get("connector_yards", 0.0)
    if (
        isinstance(connector_yards, bool)
        or not isinstance(connector_yards, (int, float))
        or not math.isfinite(float(connector_yards))
        or float(connector_yards) > 0.0
    ):
        raise PlannerError(
            "Stormwind corpse-recovery plan cannot include a live connector (connector_yards must be 0)"
        )
    raw_points = path.get("points")
    if (
        not isinstance(raw_points, Sequence)
        or isinstance(raw_points, (str, bytes))
        or len(raw_points) < 2
    ):
        raise PlannerError("Stormwind corpse-recovery plan path requires at least two points")
    coords: list[tuple[float, float]] = []
    for index, point in enumerate(raw_points):
        if isinstance(point, Mapping):
            if point.get("incoming_link_kind") == "live_connector":
                raise PlannerError(
                    f"Stormwind corpse-recovery plan point[{index}] uses forbidden live_connector link"
                )
            coords.append((
                _strict_finite_float(point.get("x"), f"path.points[{index}].x"),
                _strict_finite_float(point.get("y"), f"path.points[{index}].y"),
            ))
    current = plan.get("current")
    if isinstance(current, Mapping) and len(coords) >= 2:
        cx = _strict_finite_float(current.get("x"), "current.x")
        cy = _strict_finite_float(current.get("y"), "current.y")
        start_scaled_gap = scaled_route_distance(
            cx, cy, coords[0][0], coords[0][1], scale_x, scale_y
        )
        _, join_scaled_gap = scaled_polyline_join_distance(
            cx, cy, coords, scale_x, scale_y
        )
        if not (
            math.isfinite(start_scaled_gap)
            and start_scaled_gap <= radii["connector_radius"]
            and math.isfinite(join_scaled_gap)
            and join_scaled_gap <= radii["connector_radius"]
            and start_scaled_gap <= radii["corridor_radius"]
        ):
            raise PlannerError(
                f"Stormwind corpse-recovery plan start is disconnected from path.points[0] "
                f"in scaled route space: start={start_scaled_gap:.6f}, join={join_scaled_gap:.6f} "
                f"> connector_radius={radii['connector_radius']:.6f} / corridor_radius={radii['corridor_radius']:.6f}"
            )
        if current.get("in_water") is True or current.get("surface_class") == "water":
            if raw_points[0].get("surface_class") != "water":
                raise PlannerError(
                    "Stormwind water-start recovery plan must begin path.points[0] in surface_class='water'"
                )
            saw_transition = False
            reached_dry = False
            for point in raw_points[1:]:
                if not isinstance(point, Mapping):
                    continue
                surf = point.get("surface_class")
                if surf in {"dock", "ramp"}:
                    saw_transition = True
                elif surf == "dry_paving":
                    if not saw_transition:
                        raise PlannerError(
                            "Stormwind water-start recovery plan reaches dry_paving without an explicit dock/ramp point"
                        )
                    reached_dry = True
                    break
            if not reached_dry:
                raise PlannerError(
                    "Stormwind water-start recovery plan must include explicit water -> dock/ramp -> dry_paving waypoints"
                )
    chain = plan.get("recovery_chain")
    if not isinstance(chain, Mapping):
        raise PlannerError(
            "Stormwind corpse-recovery plan must carry validated recovery_chain metadata"
        )
    if tuple(chain.get("stages") or ()) != STORMWIND_RECOVERY_STAGE_IDS:
        raise PlannerError(
            "Stormwind corpse-recovery plan recovery_chain.stages does not match the allowed 4-stage chain"
        )
    if chain.get("live_connectors_allowed") is not False:
        raise PlannerError(
            "Stormwind corpse-recovery plan recovery_chain must forbid live connectors"
        )
    if chain.get("direct_corpse_bearing_allowed") is not False:
        raise PlannerError(
            "Stormwind corpse-recovery plan recovery_chain must forbid direct corpse bearing"
        )
    joins = chain.get("joins")
    if not isinstance(joins, Sequence) or isinstance(joins, (str, bytes)) or len(joins) != len(STORMWIND_RECOVERY_STAGE_IDS) - 1:
        raise PlannerError(
            "Stormwind corpse-recovery plan recovery_chain must record all three explicit route joins"
        )


def _build_stormwind_recovery_chain_plan(
    stages: Sequence[RecoveryStageArtifact],
    chain_summary: Mapping[str, Any],
    *,
    current: MapLocation,
    destination_input: str,
    destination_id: str,
    alias: str,
    replan: Mapping[str, Any],
    speed_yards_per_second: float,
    control_contract: PlannerControlContract | None = None,
) -> dict[str, Any]:
    """Emit a route-bound locomotion plan strictly from a fully validated 4-stage chain."""
    scale_contract = chain_summary.get("scale_contract")
    if not isinstance(scale_contract, tuple) or len(scale_contract) != 4:
        raise PlannerError("validated recovery chain is missing scale_contract")
    world_x, world_y, scale_x, scale_y = scale_contract

    raw_points: list[tuple[RecoveryStageArtifact, RecoveryStagePoint, str | None]] = []
    for stage_index, stage in enumerate(stages):
        for pt_index, pt in enumerate(stage.points):
            link_kind: str | None
            if stage_index == 0 and pt_index == 0:
                link_kind = None
            elif pt_index == 0:
                link_kind = "route_join"
            else:
                link_kind = "route"
            raw_points.append((stage, pt, link_kind))

    distances: list[float] = [0.0]
    for (_, left, _), (_, right, _) in zip(raw_points, raw_points[1:]):
        seg = math.hypot((right.x - left.x) * world_x, (right.y - left.y) * world_y)
        distances.append(distances[-1] + seg)
    total_yards = distances[-1]
    total_seconds = total_yards / speed_yards_per_second

    points: list[dict[str, Any]] = []
    for index, (stage, pt, link_kind) in enumerate(raw_points):
        if index + 1 < len(raw_points):
            next_pt = raw_points[index + 1][1]
            raw_bearing = math.degrees(
                math.atan2(next_pt.y - pt.y, next_pt.x - pt.x)
            ) % 360.0
            bearing: float | None = 0.0 if (raw_bearing >= 360.0 or raw_bearing < 0.0) else raw_bearing
        else:
            bearing = None
        points.append({
            "index": index,
            "node_id": f"{stage.stage_id}::{pt.node_id}",
            "x": pt.x,
            "y": pt.y,
            "cumulative_yards": distances[index],
            "remaining_yards": max(0.0, total_yards - distances[index]),
            "bearing_degrees": bearing,
            "visual_cue": f"Follow validated recovery stage {stage.stage_id}",
            "source_route": stage.stage_id,
            "source_waypoint": pt.node_id,
            "provenance_kind": "validated_recovery_chain",
            "incoming_link_kind": link_kind,
            "incoming_source_routes": [stage.stage_id] if link_kind else [],
            "surface_class": pt.surface_class,
            "z_class": pt.z_class,
        })

    hazards: list[Any] = []
    seen_hazards: set[str] = set()
    for stage in stages:
        for hazard in stage.water_hazards:
            encoded = json.dumps(hazard, sort_keys=True, separators=(",", ":"))
            if encoded not in seen_hazards:
                seen_hazards.add(encoded)
                hazards.append(hazard)
    water_buffer = min(stage.water_buffer for stage in stages)
    corridor_radius, connector_radius, arrival_radius, lookahead_distance = (
        _effective_recovery_radii(
            stages,
            world_x=world_x,
            world_y=world_y,
            scale_x=scale_x,
            scale_y=scale_y,
            control_contract=control_contract,
        )
    )

    identity: dict[str, Any] = {
        "map_id": current.map_id,
        "current": [round(current.x, 7), round(current.y, 7)],
        "destination": destination_id,
        "stages": list(chain_summary["stages"]),
        "replan": {
            "attempt": int(replan.get("attempt", 0)),
            "reason": str(replan.get("reason", "initial")),
            "previous_plan_id": replan.get("previous_plan_id"),
        },
    }
    if control_contract is not None:
        identity["control_contract"] = control_contract.to_dict()
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]

    revision = int(replan.get("revision", replan.get("attempt", 0)))
    effective_water_policy = (
        control_contract.water_policy
        if (control_contract is not None and control_contract.water_policy is not None)
        else (
            "water_exit"
            if (current.in_water is True or current.surface_class == "water")
            else "dry_only"
        )
    )
    artifact: dict[str, Any] = {
        "schema_version": PLAN_SCHEMA,
        "plan_id": f"lp1-{digest}",
        "plan_version": PLAN_VERSION,
        "revision": revision,
        "live_connector_policy": "disabled",
        "direct_corpse_bearing_allowed": False,
        "water_policy": effective_water_policy,
        "recovery_chain": dict(chain_summary),
        "destination": {
            "input": destination_input,
            "id": destination_id,
            "station": destination_id,
            "aliases_matched": [alias],
        },
        "current": current.to_dict(),
        "planner": {
            "algorithm": "validated_stormwind_recovery_chain_v1",
            "cost_metric": "explicit_route_chain_only",
            "live_join_policy": {
                "ordering": "disabled",
                "selection": "explicit_route_joins_only",
                "maximum_candidates_per_route": 0,
                "maximum_radius": 0.0,
            },
            "map_calibration_source": stages[-1].stage_id,
            "default_speed_yards_per_second": speed_yards_per_second,
            "map_sources": [
                {
                    "route_id": stage.stage_id,
                    "path": stage.relative_path,
                    "map_id": stage.map_id,
                    "provenance": "validated_recovery_stage",
                    "cost_multiplier": 1.0,
                }
                for stage in stages
            ],
        },
        "geometry": {
            "scale_x": scale_x,
            "scale_y": scale_y,
            "heading_offset_radians": 0.0,
            "world_yards_per_map_x": world_x,
            "world_yards_per_map_y": world_y,
            "water_buffer": water_buffer,
            "water_hazards": hazards,
            "corridor_radius": corridor_radius,
            "connector_radius": connector_radius,
            "arrival_radius": arrival_radius,
            "lookahead_distance": lookahead_distance,
        },
        "path": {
            "points": points,
            "total_yards": total_yards,
            "connector_yards": 0.0,
            "expected_seconds": total_seconds,
            "safety_adjusted_cost_seconds": total_seconds,
            "corridor_radius": corridor_radius,
            "connector_radius": connector_radius,
            "arrival_radius": arrival_radius,
            "lookahead_distance": lookahead_distance,
        },
        "native_route": {
            "start_station": NATIVE_START_STATION,
            "destination_station": NATIVE_DESTINATION_STATION,
            "waypoint_id_format": "planner_point_%04d",
        },
        "replan": dict(replan),
        "evidence_limits": {
            "actuation_validated": all(stage.actuation_validated for stage in stages),
            "permitted_actions": list(EXACT_SIX_ACTIONS),
            "forbidden_actions": [],
            "forbidden_operations": list(FORBIDDEN_OPERATIONS),
        },
    }
    if control_contract is not None:
        artifact["control_contract"] = control_contract.to_dict()
    validate_plan_water_policy(artifact)
    validate_stormwind_corpse_recovery_plan_artifact(artifact)
    return artifact
