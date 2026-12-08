"""Code-enforced bounded survey execution contract and mission translation budget.

This module replaces metadata-only survey fields with strict runtime enforcement:
1. Only ONE whitelisted immutable survey artifact (`stormwind_water_rejoin_survey_plan.json`,
   or a separately reviewed calibrated survey artifact pinned by exact reviewed canonical
   SHA-256) may enter bounded survey mode.
2. Bounded survey mode requires explicit CLI/API opt-in PLUS a non-empty per-launch
   runtime operator approval token (never satisfied by any stored JSON metadata boolean).
3. Flipping `actuation_validated=true` on a survey artifact fails closed in BOTH normal
   mode AND survey mode.
4. Admission ALWAYS requires:
   - pinned `topology_calibration_id` + `topology_calibration_sha256` on the plan,
   - a loaded calibration artifact whose **recomputed** canonical SHA-256 matches,
   - exact reviewed calibrated survey canonical SHA-256 (which is `None` in production),
   - live startup readiness (exact location within connector/corridor radius, `dead=true`,
     `in_combat=false`, exact protocol 9, `raw_provenance="vox_pixel_telemetry_v9"`,
     freshness `<= 500 ms`, valid sequence/frame, and authenticated visual pair resolving
     cleanly via `CalibratedTopologyResolver`) — EVEN when an authority boolean is
     overridden in offline tests.
5. `MissionTranslationBudgetGuard` enforces a non-resetting mission-global 5.0-yard total
   translation cap, atomic pre-publication reservation bound strictly to the last same-tick
   authenticated observation (ignoring forged caller topology), active matching lease on
   commit, nil-freshness fail-closed, independent destination arrival-radius verification,
   and mandatory calibrated resolution (never bypassed by caller-supplied surface/z).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import tempfile
from typing import Any

from wowquant.capture_bundle import STALE_LEGACY_STREAM_PATH
from wowquant.locomotion_planner import (
    EXACT_SIX_ACTIONS,
    FORBIDDEN_OPERATIONS,
    MAX_RECOVERY_CROSS_TRACK_YARDS,
    PLAN_SCHEMA,
    PLAN_VERSION,
    STORMWIND_MAP_ID,
    MapLocation,
    PlannerError,
    coerce_control_contract,
    plan_to_native_route,
    scaled_polyline_join_distance,
    scaled_route_distance,
    validate_plan_water_policy,
)
from wowquant.mlx_vlm_backend import translation_veto_reasons
from wowquant.navigation_recovery import StallRevisitGuard
from wowquant.strict_json import DuplicateJSONKeyError, strict_json_loads
from wowquant.topology_calibration import (
    CALIBRATED_TOPOLOGY_PROVENANCE,
    EXPECTED_INSTANCE_ID,
    EXPECTED_PROTOCOL_VERSION,
    EXPECTED_RAW_PROVENANCE,
    SCALE_TOLERANCE,
    CalibratedTopologyResolver,
    SurfaceTopologyCalibration,
    TopologyCalibrationError,
    load_surface_topology_calibration,
    recompute_calibration_sha256,
)

# Truthful capability separation:
# All production launch gates remain strictly FALSE (zero-launch).
RAW_PIXEL_TOPOLOGY_PROTOCOL_AVAILABLE = True
LIVE_CLASSIC_ERA_API_PROBE_VERIFIED = False
CALIBRATED_XY_TOPOLOGY_ARTIFACT_PINNED = False
SEMANTIC_TOPOLOGY_CALIBRATION_AVAILABLE = False
AUTHORITATIVE_TOPOLOGY_PRODUCER_AVAILABLE = (
    RAW_PIXEL_TOPOLOGY_PROTOCOL_AVAILABLE
    and LIVE_CLASSIC_ERA_API_PROBE_VERIFIED
    and CALIBRATED_XY_TOPOLOGY_ARTIFACT_PINNED
    and SEMANTIC_TOPOLOGY_CALIBRATION_AVAILABLE
)

PINNED_SURVEY_RELATIVE_PATH = Path("navigation/stormwind_water_rejoin_survey_plan.json")
TRANSLATIONAL_ACTIONS = frozenset({"forward", "jump_forward", "strafe_left", "strafe_right"})
TURN_ACTIONS = frozenset({"turn_left", "turn_right"})
SURVEY_ACTION_KEY_MASKS: dict[str, tuple[str, ...]] = {
    "forward": ("forward",),
    "jump_forward": ("forward", "jump"),
    "turn_left": ("turn_left",),
    "turn_right": ("turn_right",),
    "strafe_left": ("strafe_left",),
    "strafe_right": ("strafe_right",),
}
_SURVEY_PUBLICATION_NONCE_RE = re.compile(r"^[A-Za-z0-9_-]{8,128}$")
DEFAULT_TERMINAL_OBSERVATION_WINDOW_SECONDS = 2.0
SAME_TICK_OBSERVATION_MAX_SKEW_SECONDS = 0.05
MAX_SURVEY_PUBLICATION_DURATION_MS = 250
MAX_SURVEY_CONTROL_CADENCE_SECONDS = 0.25

WHITELISTED_SURVEY_PLAN_ID = "lp1-efe339cb95ba5454"
WHITELISTED_SURVEY_DESTINATION_ID = "stormwind_south_water_rejoin_survey_gate_5yd"
WHITELISTED_SURVEY_EXECUTION_POLICY = "bounded_offline_survey_only"
WHITELISTED_SURVEY_MAX_TOTAL_YARDS = 5.0
WHITELISTED_SURVEY_MAX_MOTION_EVENTS = 8
WHITELISTED_SURVEY_MAX_TELEMETRY_AGE_MS = 500.0
WHITELISTED_SURVEY_MIN_APPROVAL_LENGTH = 8
WHITELISTED_SURVEY_MAX_APPROVAL_LENGTH = 200
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_FORBIDDEN_APPROVAL_PLACEHOLDERS = frozenset({
    "true",
    "false",
    "yes",
    "no",
    "1",
    "0",
    "ok",
    "approved",
    "auto",
    "metadata",
})

# Pinned canonical SHA-256 of the untouched uncalibrated file on disk
# (`navigation/stormwind_water_rejoin_survey_plan.json`). Computed identically in
# Python and Swift (`BoundedSurveyContract.canonicalDigest`). Uncalibrated files
# are NEVER admitted for execution.
WHITELISTED_SURVEY_CANONICAL_SHA256 = (
    "dad1983fc1ed4455527a3d87c28be688011b763fae2a964cced9a83eb14b6c1a"
)

# Production whitelist for a separately reviewed calibrated pinned survey plan.
# MUST remain None until a real human-labeled calibration artifact and reviewed
# survey plan are audited and explicitly pinned by the operator.
WHITELISTED_CALIBRATED_SURVEY_CANONICAL_SHA256: str | None = None

_UNSET: Any = object()


class BoundedSurveyError(ValueError):
    """Raised when bounded survey admission, immutability, or runtime safety fails."""


def _fmt_float(value: Any, field: str) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BoundedSurveyError(f"bounded survey field {field} must be numeric")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise BoundedSurveyError(f"bounded survey field {field} must be finite")
    return f"{numeric:.10f}"


def _fmt_bool(value: Any) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    return "null"


def _fmt_str(value: Any) -> str:
    if value is None:
        return "null"
    if not isinstance(value, str):
        raise BoundedSurveyError(f"bounded survey string field has invalid type {type(value).__name__}")
    return value


def _fmt_int(value: Any, field: str) -> str:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BoundedSurveyError(f"bounded survey field {field} must be an integer")
    return str(value)


def _legacy_bounded_survey_canonical_payload(plan: Mapping[str, Any]) -> str:
    """Serialize all immutable survey contract fields into a deterministic canonical string.

    Uses fixed `%.10f` float formatting and explicit field ordering so Python and
    Swift (`BoundedSurveyContract.canonicalPayload`) compute bit-identical SHA-256
    digests independent of JSON key order or whitespace.
    """
    dest = plan.get("destination")
    cur = plan.get("current")
    cc = plan.get("control_contract")
    geom = plan.get("geometry")
    replan = plan.get("replan")
    path = plan.get("path")
    limits = plan.get("evidence_limits")
    if not all(
        isinstance(section, Mapping)
        for section in (dest, cur, cc, geom, replan, path, limits)
    ):
        raise BoundedSurveyError("bounded survey plan is missing required contract objects")
    assert isinstance(dest, Mapping)
    assert isinstance(cur, Mapping)
    assert isinstance(cc, Mapping)
    assert isinstance(geom, Mapping)
    assert isinstance(replan, Mapping)
    assert isinstance(path, Mapping)
    assert isinstance(limits, Mapping)

    raw_hazards = geom.get("water_hazards")
    raw_points = path.get("points")
    if (
        not isinstance(raw_hazards, Sequence)
        or isinstance(raw_hazards, (str, bytes))
        or not isinstance(raw_points, Sequence)
        or isinstance(raw_points, (str, bytes))
    ):
        raise BoundedSurveyError("bounded survey hazards and path points must be sequences")

    permitted = limits.get("permitted_actions")
    forbidden = limits.get("forbidden_actions")
    forbidden_ops = limits.get("forbidden_operations")
    if not all(
        isinstance(seq, Sequence) and not isinstance(seq, (str, bytes))
        for seq in (permitted, forbidden, forbidden_ops)
    ):
        raise BoundedSurveyError("bounded survey action lists must be sequences")
    assert isinstance(permitted, Sequence)
    assert isinstance(forbidden, Sequence)
    assert isinstance(forbidden_ops, Sequence)

    lines = [
        f"schema_version={_fmt_str(plan.get('schema_version'))}",
        f"plan_id={_fmt_str(plan.get('plan_id'))}",
        f"plan_version={_fmt_int(plan.get('plan_version'), 'plan_version')}",
        f"revision={_fmt_int(plan.get('revision'), 'revision')}",
        f"execution_policy={_fmt_str(plan.get('execution_policy'))}",
        f"live_connector_policy={_fmt_str(plan.get('live_connector_policy'))}",
        f"direct_corpse_bearing_allowed={_fmt_bool(plan.get('direct_corpse_bearing_allowed'))}",
        f"water_policy={_fmt_str(plan.get('water_policy'))}",
        f"destination.id={_fmt_str(dest.get('id'))}",
        (
            "current="
            f"{_fmt_int(cur.get('map_id'), 'current.map_id')},"
            f"{_fmt_float(cur.get('x'), 'current.x')},"
            f"{_fmt_float(cur.get('y'), 'current.y')},"
            f"{_fmt_bool(cur.get('in_water'))},"
            f"{_fmt_str(cur.get('surface_class'))},"
            f"{_fmt_str(cur.get('z_class'))}"
        ),
        (
            "control_contract="
            f"{_fmt_str(cc.get('mission'))}|"
            f"{_fmt_float(cc.get('max_cross_track_yards'), 'control_contract.max_cross_track_yards')}|"
            f"{_fmt_bool(cc.get('durable'))}|"
            f"{_fmt_int(cc.get('recovery_max_attempts'), 'control_contract.recovery_max_attempts')}|"
            f"{_fmt_float(cc.get('recovery_max_seconds'), 'control_contract.recovery_max_seconds')}|"
            f"{_fmt_str(cc.get('water_policy'))}"
        ),
        (
            "replan="
            f"{_fmt_int(replan.get('attempt'), 'replan.attempt')},"
            f"{_fmt_int(replan.get('max_attempts'), 'replan.max_attempts')}"
        ),
        (
            "geometry="
            f"{_fmt_float(geom.get('scale_x'), 'geometry.scale_x')},"
            f"{_fmt_float(geom.get('scale_y'), 'geometry.scale_y')},"
            f"{_fmt_float(geom.get('heading_offset_radians'), 'geometry.heading_offset_radians')},"
            f"{_fmt_float(geom.get('world_yards_per_map_x'), 'geometry.world_yards_per_map_x')},"
            f"{_fmt_float(geom.get('world_yards_per_map_y'), 'geometry.world_yards_per_map_y')},"
            f"{_fmt_float(geom.get('water_buffer'), 'geometry.water_buffer')},"
            f"{_fmt_float(geom.get('corridor_radius'), 'geometry.corridor_radius')},"
            f"{_fmt_float(geom.get('connector_radius'), 'geometry.connector_radius')},"
            f"{_fmt_float(geom.get('arrival_radius'), 'geometry.arrival_radius')},"
            f"{_fmt_float(geom.get('lookahead_distance'), 'geometry.lookahead_distance')}"
        ),
    ]
    for hi, hazard in enumerate(raw_hazards):
        if not isinstance(hazard, Mapping):
            raise BoundedSurveyError(f"bounded survey water_hazards[{hi}] must be an object")
        h_pts = hazard.get("points")
        if not isinstance(h_pts, Sequence) or isinstance(h_pts, (str, bytes)):
            raise BoundedSurveyError(f"bounded survey water_hazards[{hi}].points must be a sequence")
        encoded_pts = []
        for pi, pt in enumerate(h_pts):
            if not isinstance(pt, Mapping):
                raise BoundedSurveyError(f"bounded survey hazard[{hi}].points[{pi}] invalid")
            encoded_pts.append(
                f"{_fmt_float(pt.get('x'), f'hazard[{hi}][{pi}].x')},"
                f"{_fmt_float(pt.get('y'), f'hazard[{hi}][{pi}].y')}"
            )
        lines.append(f"hazard[{hi}]={';'.join(encoded_pts)}")

    lines.append(
        "path="
        f"{_fmt_float(path.get('total_yards'), 'path.total_yards')},"
        f"{_fmt_float(path.get('connector_yards'), 'path.connector_yards')}"
    )
    for pi, pt in enumerate(raw_points):
        if not isinstance(pt, Mapping):
            raise BoundedSurveyError(f"bounded survey path.points[{pi}] must be an object")
        lines.append(
            f"point[{_fmt_int(pt.get('index'), f'path.points[{pi}].index')}]="
            f"{_fmt_str(pt.get('node_id'))},"
            f"{_fmt_float(pt.get('x'), f'path.points[{pi}].x')},"
            f"{_fmt_float(pt.get('y'), f'path.points[{pi}].y')},"
            f"{_fmt_str(pt.get('surface_class'))},"
            f"{_fmt_str(pt.get('z_class'))},"
            f"{_fmt_str(pt.get('incoming_link_kind'))}"
        )

    lines.append(
        "evidence_limits="
        f"{_fmt_bool(limits.get('actuation_validated'))}|"
        f"{_fmt_bool(limits.get('mandatory_stop_at_destination'))}|"
        f"{_fmt_int(limits.get('maximum_motion_events'), 'evidence_limits.maximum_motion_events')}|"
        f"{','.join(_fmt_str(a) for a in permitted)}|"
        f"{','.join(_fmt_str(a) for a in forbidden)}|"
        f"{','.join(_fmt_str(a) for a in forbidden_ops)}"
    )
    cal_id = plan.get("topology_calibration_id")
    cal_sha = plan.get("topology_calibration_sha256")
    if cal_id is not None or cal_sha is not None:
        if (
            not isinstance(cal_id, str)
            or not cal_id.strip()
            or not isinstance(cal_sha, str)
            or not _HEX64_RE.match(cal_sha)
        ):
            raise BoundedSurveyError(
                "bounded survey plan must pin both non-empty topology_calibration_id and 64-hex topology_calibration_sha256"
            )
        lines.append(f"topology_calibration={_fmt_str(cal_id)}|{_fmt_str(cal_sha)}")
    return "\n".join(lines) + "\n"


_SURVEY_TOP_LEVEL_KEYS = frozenset({
    "schema_version", "plan_id", "plan_version", "revision", "execution_policy",
    "live_connector_policy", "direct_corpse_bearing_allowed", "water_policy",
    "destination", "current", "control_contract", "planner", "geometry", "replan",
    "path", "native_route", "evidence_limits", "provenance_audit", "activation_gate",
    "graduation_requirements", "topology_calibration_id", "topology_calibration_sha256",
})
_SURVEY_DESTINATION_KEYS = frozenset({"input", "id", "station", "aliases_matched"})
_SURVEY_CURRENT_KEYS = frozenset({
    "map_id", "x", "y", "facing_radians", "in_water", "surface_class", "z_class",
})
_SURVEY_CONTROL_KEYS = frozenset({
    "mission", "max_cross_track_yards", "durable", "recovery_max_attempts",
    "recovery_max_seconds", "water_policy",
})
_SURVEY_PLANNER_KEYS = frozenset({
    "algorithm", "cost_metric", "live_join_policy", "map_calibration_source",
    "default_speed_yards_per_second", "map_sources",
})
_SURVEY_LIVE_JOIN_KEYS = frozenset({
    "ordering", "selection", "maximum_candidates_per_route", "maximum_radius",
})
_SURVEY_MAP_SOURCE_KEYS = frozenset({
    "route_id", "path", "map_id", "provenance", "cost_multiplier",
})
_SURVEY_GEOMETRY_KEYS = frozenset({
    "scale_x", "scale_y", "heading_offset_radians", "world_yards_per_map_x",
    "world_yards_per_map_y", "water_buffer", "water_hazards", "corridor_radius",
    "connector_radius", "arrival_radius", "lookahead_distance",
})
_SURVEY_HAZARD_KEYS = frozenset({"points"})
_SURVEY_POINT_XY_KEYS = frozenset({"x", "y"})
_SURVEY_REPLAN_KEYS = frozenset({
    "attempt", "reason", "previous_plan_id", "max_attempts", "cooldown_seconds",
})
_SURVEY_PATH_KEYS = frozenset({
    "points", "total_yards", "connector_yards", "expected_seconds",
    "safety_adjusted_cost_seconds", "corridor_radius", "connector_radius",
    "arrival_radius", "lookahead_distance",
})
_SURVEY_PATH_POINT_KEYS = frozenset({
    "index", "node_id", "x", "y", "cumulative_yards", "remaining_yards",
    "bearing_degrees", "visual_cue", "source_route", "source_waypoint",
    "provenance_kind", "incoming_link_kind", "incoming_source_routes", "must_reach",
    "no_corner_cut", "corner_clearance_radius", "surface_class", "z_class",
})
_SURVEY_NATIVE_ROUTE_KEYS = frozenset({
    "start_station", "destination_station", "waypoint_id_format",
})
_SURVEY_EVIDENCE_LIMIT_KEYS = frozenset({
    "actuation_validated", "connector_validated", "mandatory_stop_at_destination",
    "maximum_motion_events", "permitted_actions", "forbidden_actions",
    "forbidden_operations",
})
_SURVEY_PROVENANCE_AUDIT_KEYS = frozenset({
    "reported_start_to_nearest_proven_water_anchor_yards",
    "reported_start_to_southern_bank_rejoin_yards", "nearest_proven_water_anchor",
    "known_south_bank_ramp_sequence_reference_only", "why_full_recovery_remains_fail_closed",
})
_SURVEY_NEAREST_ANCHOR_KEYS = frozenset({"path", "x", "y", "in_water"})
_SURVEY_ACTIVATION_GATE_KEYS = frozenset({
    "status", "requires_human_operator_approval",
    "requires_fresh_authenticated_ghost_telemetry", "requires_start_within_normalized_radius",
    "requires_live_in_water_confirmed", "requires_unobstructed_southern_water_visual",
    "requires_per_run_capture_bundle", "abort_immediately_on",
})
_SURVEY_GRADUATION_KEYS = frozenset({
    "target_recovery_chain", "required_live_evidence_outputs",
})
_SURVEY_EVIDENCE_OUTPUT_KEYS = frozenset({"id", "description"})


def _closed_survey_object(value: Any, allowed: frozenset[str], label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise BoundedSurveyError(f"bounded survey {label} must be an object")
    if any(not isinstance(key, str) for key in value):
        raise BoundedSurveyError(f"bounded survey {label} keys must be strings")
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise BoundedSurveyError(
            f"bounded survey {label} contains unknown keys: {', '.join(unknown)}"
        )
    # Normalize every optional schema key as explicit null so omitted and null
    # have one cross-language representation.
    return {key: value.get(key) for key in allowed}


def _closed_survey_array(value: Any, label: str) -> list[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise BoundedSurveyError(f"bounded survey {label} must be an array")
    return list(value)


def _normalized_bounded_survey_tree(plan: Mapping[str, Any]) -> dict[str, Any]:
    root = _closed_survey_object(plan, _SURVEY_TOP_LEVEL_KEYS, "plan")
    root["destination"] = _closed_survey_object(
        root["destination"], _SURVEY_DESTINATION_KEYS, "destination"
    )
    root["current"] = _closed_survey_object(root["current"], _SURVEY_CURRENT_KEYS, "current")
    root["control_contract"] = _closed_survey_object(
        root["control_contract"], _SURVEY_CONTROL_KEYS, "control_contract"
    )

    planner = _closed_survey_object(root["planner"], _SURVEY_PLANNER_KEYS, "planner")
    planner["live_join_policy"] = _closed_survey_object(
        planner["live_join_policy"], _SURVEY_LIVE_JOIN_KEYS, "planner.live_join_policy"
    )
    planner["map_sources"] = [
        _closed_survey_object(item, _SURVEY_MAP_SOURCE_KEYS, f"planner.map_sources[{index}]")
        for index, item in enumerate(_closed_survey_array(planner["map_sources"], "planner.map_sources"))
    ]
    root["planner"] = planner

    geometry = _closed_survey_object(root["geometry"], _SURVEY_GEOMETRY_KEYS, "geometry")
    hazards: list[dict[str, Any]] = []
    for hazard_index, item in enumerate(_closed_survey_array(geometry["water_hazards"], "geometry.water_hazards")):
        hazard = _closed_survey_object(item, _SURVEY_HAZARD_KEYS, f"geometry.water_hazards[{hazard_index}]")
        hazard["points"] = [
            _closed_survey_object(
                point, _SURVEY_POINT_XY_KEYS,
                f"geometry.water_hazards[{hazard_index}].points[{point_index}]",
            )
            for point_index, point in enumerate(
                _closed_survey_array(hazard["points"], f"geometry.water_hazards[{hazard_index}].points")
            )
        ]
        hazards.append(hazard)
    geometry["water_hazards"] = hazards
    root["geometry"] = geometry

    root["replan"] = _closed_survey_object(root["replan"], _SURVEY_REPLAN_KEYS, "replan")
    path = _closed_survey_object(root["path"], _SURVEY_PATH_KEYS, "path")
    normalized_points: list[dict[str, Any]] = []
    for index, item in enumerate(_closed_survey_array(path["points"], "path.points")):
        point = _closed_survey_object(item, _SURVEY_PATH_POINT_KEYS, f"path.points[{index}]")
        point["incoming_source_routes"] = _closed_survey_array(
            point["incoming_source_routes"], f"path.points[{index}].incoming_source_routes"
        )
        normalized_points.append(point)
    path["points"] = normalized_points
    root["path"] = path
    root["native_route"] = _closed_survey_object(
        root["native_route"], _SURVEY_NATIVE_ROUTE_KEYS, "native_route"
    )
    root["evidence_limits"] = _closed_survey_object(
        root["evidence_limits"], _SURVEY_EVIDENCE_LIMIT_KEYS, "evidence_limits"
    )

    audit = _closed_survey_object(
        root["provenance_audit"], _SURVEY_PROVENANCE_AUDIT_KEYS, "provenance_audit"
    )
    audit["nearest_proven_water_anchor"] = _closed_survey_object(
        audit["nearest_proven_water_anchor"], _SURVEY_NEAREST_ANCHOR_KEYS,
        "provenance_audit.nearest_proven_water_anchor",
    )
    root["provenance_audit"] = audit
    root["activation_gate"] = _closed_survey_object(
        root["activation_gate"], _SURVEY_ACTIVATION_GATE_KEYS, "activation_gate"
    )
    graduation = _closed_survey_object(
        root["graduation_requirements"], _SURVEY_GRADUATION_KEYS, "graduation_requirements"
    )
    graduation["required_live_evidence_outputs"] = [
        _closed_survey_object(
            item, _SURVEY_EVIDENCE_OUTPUT_KEYS,
            f"graduation_requirements.required_live_evidence_outputs[{index}]",
        )
        for index, item in enumerate(
            _closed_survey_array(
                graduation["required_live_evidence_outputs"],
                "graduation_requirements.required_live_evidence_outputs",
            )
        )
    ]
    root["graduation_requirements"] = graduation
    return root


def _canonical_path_key(key: str) -> str:
    return base64.urlsafe_b64encode(key.encode("utf-8")).decode("ascii").rstrip("=")


def _canonical_survey_node(value: Any, path: str, output: list[str]) -> None:
    if isinstance(value, Mapping):
        keys = sorted(value, key=lambda key: key.encode("utf-8"))
        output.append(f"O|{path}|{len(keys)}\n")
        for key in keys:
            child = _canonical_path_key(key)
            child_path = f"{path}/{child}" if path else child
            _canonical_survey_node(value[key], child_path, output)
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        output.append(f"A|{path}|{len(value)}\n")
        for index, item in enumerate(value):
            child_path = f"{path}/{index}" if path else str(index)
            _canonical_survey_node(item, child_path, output)
        return
    if value is None:
        output.append(f"N|{path}\n")
        return
    if type(value) is bool:
        output.append(f"B|{path}|{'1' if value else '0'}\n")
        return
    if type(value) is int:
        if not (-(1 << 63) <= value <= (1 << 63) - 1):
            raise BoundedSurveyError(
                f"bounded survey {path} integer is outside signed Int64 range"
            )
        output.append(f"I|{path}|{value}\n")
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise BoundedSurveyError(f"bounded survey {path} float must be finite")
        normalized = 0.0 if value == 0.0 else value
        output.append(f"F|{path}|{struct.pack('>d', normalized).hex()}\n")
        return
    if isinstance(value, str):
        encoded = base64.urlsafe_b64encode(value.encode("utf-8")).decode("ascii").rstrip("=")
        output.append(f"S|{path}|{encoded}\n")
        return
    raise BoundedSurveyError(
        f"bounded survey {path or '<root>'} has unsupported JSON type {type(value).__name__}"
    )


def bounded_survey_canonical_payload(plan: Mapping[str, Any]) -> str:
    """Canonicalize the complete closed-schema survey tree losslessly.

    Every allowed field participates in the digest. Object key order and JSON
    whitespace do not; integer/float types and every binary64 bit do.
    """

    normalized = _normalized_bounded_survey_tree(plan)
    output: list[str] = []
    _canonical_survey_node(normalized, "", output)
    return "".join(output)


def validate_plan_topology_calibration_binding(
    plan: Mapping[str, Any],
    calibrated_topology: SurfaceTopologyCalibration | None,
    *,
    require_pinned: bool = False,
) -> SurfaceTopologyCalibration | None:
    """Enforce strict bidirectional binding between a plan and a recomputed calibration artifact."""
    cal_id = plan.get("topology_calibration_id")
    cal_sha = plan.get("topology_calibration_sha256")
    if (cal_id is None) != (cal_sha is None):
        raise BoundedSurveyError(
            "plan must pin both topology_calibration_id and topology_calibration_sha256 or neither"
        )
    if cal_id is None:
        if calibrated_topology is not None:
            raise BoundedSurveyError(
                "cannot attach calibrated_topology to a plan that does not pin "
                "topology_calibration_id and topology_calibration_sha256"
            )
        if require_pinned:
            raise BoundedSurveyError(
                "bounded survey admission requires a plan pinning topology_calibration_id and topology_calibration_sha256"
            )
        return None
    if (
        not isinstance(cal_id, str)
        or not cal_id.strip()
        or cal_id != cal_id.strip()
        or not isinstance(cal_sha, str)
        or not _HEX64_RE.match(cal_sha)
    ):
        raise BoundedSurveyError(
            "plan topology_calibration_id must be non-empty and topology_calibration_sha256 must be 64 lowercase hex chars"
        )
    if calibrated_topology is None:
        raise BoundedSurveyError(
            f"plan pins topology_calibration {cal_id!r} ({cal_sha}), but no validated calibration artifact was provided"
        )
    recomputed_sha = recompute_calibration_sha256(calibrated_topology)
    if recomputed_sha != calibrated_topology.canonical_sha256:
        raise BoundedSurveyError(
            f"calibrated topology artifact canonical_sha256 tamper detected: "
            f"cached {calibrated_topology.canonical_sha256} != recomputed {recomputed_sha}"
        )
    if calibrated_topology.calibration_id != cal_id:
        raise BoundedSurveyError(
            f"topology_calibration_id mismatch: plan pinned {cal_id!r}, artifact has {calibrated_topology.calibration_id!r}"
        )
    if recomputed_sha != cal_sha:
        raise BoundedSurveyError(
            f"topology_calibration_sha256 mismatch: plan pinned {cal_sha}, recomputed artifact has {recomputed_sha}"
        )
    cur = plan.get("current")
    geom = plan.get("geometry")
    if not isinstance(cur, Mapping) or not isinstance(geom, Mapping):
        raise BoundedSurveyError("plan missing current or geometry for calibration compatibility check")
    if cur.get("map_id") != calibrated_topology.map_id:
        raise BoundedSurveyError(
            f"plan map_id {cur.get('map_id')} mismatches calibration map_id {calibrated_topology.map_id}"
        )
    for field_name, expected in (
        ("scale_x", calibrated_topology.scale_x),
        ("scale_y", calibrated_topology.scale_y),
        ("heading_offset_radians", calibrated_topology.heading_offset_radians),
        ("world_yards_per_map_x", calibrated_topology.world_yards_per_map_x),
        ("world_yards_per_map_y", calibrated_topology.world_yards_per_map_y),
    ):
        actual = geom.get(field_name)
        if (
            isinstance(actual, bool)
            or not isinstance(actual, (int, float))
            or abs(float(actual) - expected) > SCALE_TOLERANCE
        ):
            raise BoundedSurveyError(
                f"plan geometry.{field_name}={actual!r} mismatches calibrated topology {expected!r}"
            )
    return calibrated_topology


def bounded_survey_canonical_digest(plan: Mapping[str, Any]) -> str:
    """Return the 64-character lowercase SHA-256 hex digest of the immutable survey contract."""
    payload = bounded_survey_canonical_payload(plan)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def is_bounded_survey_artifact(plan: Mapping[str, Any]) -> bool:
    """Return True if a plan carries ANY bounded-survey identity or execution policy."""
    if plan.get("execution_policy") == WHITELISTED_SURVEY_EXECUTION_POLICY:
        return True
    if plan.get("plan_id") == WHITELISTED_SURVEY_PLAN_ID:
        return True
    dest = plan.get("destination")
    if isinstance(dest, Mapping) and dest.get("id") == WHITELISTED_SURVEY_DESTINATION_ID:
        return True
    planner = plan.get("planner")
    if isinstance(planner, Mapping) and planner.get("algorithm") == "bounded_water_rejoin_survey_v1":
        return True
    return False


@dataclass(frozen=True)
class BoundedSurveyAuthorization:
    """Real per-launch runtime operator opt-in and approval input (never stored JSON metadata)."""

    opt_in: bool
    operator_approval: str
    expected_digest: str | None = None

    def validate(self, *, expected_reviewed_digest: str | None = None) -> None:
        if self.opt_in is not True:
            raise BoundedSurveyError(
                "bounded survey mode requires explicit CLI/API opt-in (--bounded-survey-opt-in)"
            )
        if not isinstance(self.operator_approval, str):
            raise BoundedSurveyError(
                "bounded survey mode requires a non-empty per-launch runtime operator approval token"
            )
        trimmed = self.operator_approval.strip()
        if (
            trimmed != self.operator_approval
            or len(trimmed) < WHITELISTED_SURVEY_MIN_APPROVAL_LENGTH
            or len(trimmed) > WHITELISTED_SURVEY_MAX_APPROVAL_LENGTH
            or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in trimmed)
        ):
            raise BoundedSurveyError(
                "bounded survey operator approval must be a trimmed runtime token of 8..200 printable characters"
            )
        if trimmed.lower() in _FORBIDDEN_APPROVAL_PLACEHOLDERS:
            raise BoundedSurveyError(
                "bounded survey operator approval cannot be a boolean/placeholder string; supply a real per-launch runtime approval token"
            )
        if self.expected_digest is not None:
            if not isinstance(self.expected_digest, str) or not _HEX64_RE.match(self.expected_digest):
                raise BoundedSurveyError(
                    "bounded survey --bounded-survey-digest must be a 64-character lowercase SHA-256 hex digest"
                )
            if expected_reviewed_digest is not None:
                if self.expected_digest != expected_reviewed_digest:
                    raise BoundedSurveyError(
                        "bounded survey --bounded-survey-digest does not match the reviewed immutable survey SHA-256"
                    )
            else:
                allowed = {WHITELISTED_SURVEY_CANONICAL_SHA256}
                if WHITELISTED_CALIBRATED_SURVEY_CANONICAL_SHA256 is not None:
                    allowed.add(WHITELISTED_CALIBRATED_SURVEY_CANONICAL_SHA256)
                if self.expected_digest not in allowed:
                    raise BoundedSurveyError(
                        "bounded survey --bounded-survey-digest does not match a whitelisted immutable survey SHA-256"
                    )


@dataclass(frozen=True)
class BoundedSurveyLiveReadiness:
    """Authenticated startup telemetry + visual pair readiness required for survey admission."""

    location: MapLocation
    age_ms: float
    dead: bool
    in_combat: bool
    position_valid: bool
    instance_id: int
    instance_id_valid: bool
    protocol_version: int
    raw_provenance: str
    telemetry_frame: int
    telemetry_sequence: int
    visual_assessment: str
    visual_age_ms: float
    visual_frame: int
    visual_captured_at_ns: int
    visual_pair_telemetry_frame: int


@dataclass(frozen=True)
class BoundedSurveyStaticPreflight:
    """Non-authorizing result of immutable plan/calibration validation."""

    digest: str
    calibration_id: str
    calibration_sha256: str


def validate_bounded_survey_static_preflight(
    plan: Mapping[str, Any],
    authorization: BoundedSurveyAuthorization | None,
    *,
    capture_dir_configured: bool,
    allow_replan: bool,
    persistent_artifact_dir: Path | None = None,
    authoritative_topology_producer_available: bool = AUTHORITATIVE_TOPOLOGY_PRODUCER_AVAILABLE,
    calibrated_topology: SurfaceTopologyCalibration | None,
    reviewed_calibrated_survey_sha256: str | None = WHITELISTED_CALIBRATED_SURVEY_CANONICAL_SHA256,
) -> BoundedSurveyStaticPreflight:
    """Validate static authority inputs without authorizing or publishing motion.

    Native startup must subsequently produce a fresh zero-authority
    ``BoundedSurveyLiveReadiness`` and pass ``validate_bounded_survey_plan``.
    This result is deliberately a distinct type, not an execution permit.
    """

    if authorization is None:
        raise BoundedSurveyError(
            "bounded survey static preflight requires explicit opt-in and runtime operator approval"
        )
    authorization.validate(expected_reviewed_digest=reviewed_calibrated_survey_sha256)
    if persistent_artifact_dir is not None:
        validate_persistent_survey_artifact_dir(persistent_artifact_dir)
    if not capture_dir_configured:
        raise BoundedSurveyError("bounded survey static preflight requires an active capture bundle")
    if allow_replan:
        raise BoundedSurveyError("bounded survey static preflight forbids replanning")
    if not authoritative_topology_producer_available:
        raise BoundedSurveyError(
            "bounded survey mode is zero-launch: authoritative topology producer is unavailable"
        )

    # Canonicalization first enforces the complete closed schema and hashes
    # every field, including planner speed, point constraints, and metadata.
    digest = bounded_survey_canonical_digest(plan)
    if plan.get("schema_version") != PLAN_SCHEMA or plan.get("plan_version") != PLAN_VERSION:
        raise BoundedSurveyError("bounded survey plan schema/version is not whitelisted")
    if plan.get("revision") != 0 or plan.get("plan_id") != WHITELISTED_SURVEY_PLAN_ID:
        raise BoundedSurveyError("bounded survey plan identity/revision is not whitelisted")
    if plan.get("execution_policy") != WHITELISTED_SURVEY_EXECUTION_POLICY:
        raise BoundedSurveyError("bounded survey execution_policy is not whitelisted")
    destination = plan.get("destination")
    if not isinstance(destination, Mapping) or destination.get("id") != WHITELISTED_SURVEY_DESTINATION_ID:
        raise BoundedSurveyError("bounded survey destination.id is not whitelisted")
    if (
        plan.get("live_connector_policy") != "disabled"
        or plan.get("direct_corpse_bearing_allowed") is not False
        or plan.get("water_policy") != "water_exit"
    ):
        raise BoundedSurveyError("bounded survey connector/bearing/water policy was altered")

    limits = plan.get("evidence_limits")
    if not isinstance(limits, Mapping):
        raise BoundedSurveyError("bounded survey plan missing evidence_limits")
    maximum_events = limits.get("maximum_motion_events")
    if limits.get("actuation_validated") is not False:
        raise BoundedSurveyError(
            "bounded survey plan must remain actuation_validated=false"
        )
    if (
        limits.get("mandatory_stop_at_destination") is not True
        or type(maximum_events) is not int
        or not (1 <= maximum_events <= WHITELISTED_SURVEY_MAX_MOTION_EVENTS)
    ):
        raise BoundedSurveyError("bounded survey evidence limits were altered")
    permitted = limits.get("permitted_actions")
    forbidden = limits.get("forbidden_actions")
    if (
        not isinstance(permitted, Sequence)
        or isinstance(permitted, (str, bytes))
        or not isinstance(forbidden, Sequence)
        or isinstance(forbidden, (str, bytes))
        or set(permitted) | set(forbidden) != set(EXACT_SIX_ACTIONS)
        or not set(permitted).isdisjoint(set(forbidden))
        or "jump_forward" not in forbidden
        or list(limits.get("forbidden_operations") or ()) != list(FORBIDDEN_OPERATIONS)
    ):
        raise BoundedSurveyError("bounded survey action/operation limits were altered")
    replan = plan.get("replan")
    path = plan.get("path")
    if (
        not isinstance(replan, Mapping)
        or replan.get("attempt") != 0
        or replan.get("max_attempts") != 0
        or not isinstance(path, Mapping)
    ):
        raise BoundedSurveyError("bounded survey replan/path contract is invalid")
    total_yards = path.get("total_yards")
    connector_yards = path.get("connector_yards")
    if (
        isinstance(total_yards, bool)
        or not isinstance(total_yards, (int, float))
        or not math.isfinite(float(total_yards))
        or not (0.0 < float(total_yards) <= WHITELISTED_SURVEY_MAX_TOTAL_YARDS)
        or isinstance(connector_yards, bool)
        or not isinstance(connector_yards, (int, float))
        or float(connector_yards) != 0.0
    ):
        raise BoundedSurveyError("bounded survey path yard limits are invalid")
    try:
        contract = coerce_control_contract(plan.get("control_contract"))
        validate_plan_water_policy(plan)
        plan_to_native_route(plan)
    except PlannerError as error:
        raise BoundedSurveyError(f"bounded survey contract/geometry invalid: {error}") from error
    if contract is None or contract.durable or contract.max_cross_track_yards > MAX_RECOVERY_CROSS_TRACK_YARDS:
        raise BoundedSurveyError("bounded survey control_contract is invalid or mutated")

    verified = validate_plan_topology_calibration_binding(
        plan, calibrated_topology, require_pinned=True
    )
    assert verified is not None
    if (
        reviewed_calibrated_survey_sha256 is None
        or not _HEX64_RE.match(reviewed_calibrated_survey_sha256)
        or digest != reviewed_calibrated_survey_sha256
        or (
            authorization.expected_digest is not None
            and authorization.expected_digest != digest
        )
    ):
        raise BoundedSurveyError(
            "bounded survey static canonical SHA-256 mismatch with reviewed calibrated artifact"
        )
    return BoundedSurveyStaticPreflight(
        digest=digest,
        calibration_id=verified.calibration_id,
        calibration_sha256=verified.canonical_sha256,
    )


def _is_ephemeral_temp_path(candidate: Path) -> bool:
    ephemeral_roots: list[Path] = [
        Path("/tmp"),
        Path("/private/tmp"),
        Path("/var/folders"),
        Path("/private/var/folders"),
    ]
    try:
        sys_tmp = Path(tempfile.gettempdir())
        ephemeral_roots.append(sys_tmp)
        ephemeral_roots.append(sys_tmp.resolve())
    except OSError:
        pass
    checked = [candidate]
    try:
        checked.append(candidate.resolve())
    except OSError:
        pass
    for probe in checked:
        for root in ephemeral_roots:
            try:
                probe.relative_to(root)
                return True
            except ValueError:
                continue
    return False


def validate_persistent_survey_artifact_dir(path: Path | None) -> Path:
    """Require an explicit, non-ephemeral, non-symlink, writable persistent directory."""
    if path is None:
        raise BoundedSurveyError(
            "bounded survey mode requires an explicit persistent --artifact-dir (temporary directories are forbidden)"
        )
    expanded = Path(path).expanduser()
    if not str(expanded).strip():
        raise BoundedSurveyError("bounded survey --artifact-dir must not be empty")
    absolute = expanded.absolute()
    if absolute.is_symlink():
        raise BoundedSurveyError(
            f"bounded survey --artifact-dir must not be a symlink: {absolute}"
        )
    if _is_ephemeral_temp_path(absolute):
        raise BoundedSurveyError(
            f"bounded survey --artifact-dir must be persistent, not an ephemeral temp directory: {absolute}"
        )
    resolved = absolute.resolve()
    if _is_ephemeral_temp_path(resolved):
        raise BoundedSurveyError(
            f"bounded survey --artifact-dir resolves into an ephemeral temp directory: {resolved}"
        )
    stale_resolved = STALE_LEGACY_STREAM_PATH.resolve()
    if resolved == stale_resolved or absolute == STALE_LEGACY_STREAM_PATH:
        raise BoundedSurveyError(
            f"bounded survey --artifact-dir must not alias stale legacy stream: {absolute}"
        )
    if absolute.exists():
        if not absolute.is_dir():
            raise BoundedSurveyError(
                f"bounded survey --artifact-dir exists but is not a directory: {absolute}"
            )
        if not os.access(absolute, os.W_OK | os.X_OK):
            raise BoundedSurveyError(
                f"bounded survey --artifact-dir is not writable: {absolute}"
            )
    else:
        parent = absolute.parent
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        if not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
            raise BoundedSurveyError(
                f"bounded survey --artifact-dir parent is not writable: {absolute}"
            )
    return absolute


def validate_bounded_survey_plan(
    plan: Mapping[str, Any],
    authorization: BoundedSurveyAuthorization | None,
    *,
    live_location: MapLocation | None = None,
    live_age_ms: float | None = None,
    live_dead: bool | None = None,
    live_readiness: BoundedSurveyLiveReadiness | None = None,
    capture_dir_configured: bool = False,
    allow_replan: bool = False,
    persistent_artifact_dir: Path | None = None,
    authoritative_topology_producer_available: bool = AUTHORITATIVE_TOPOLOGY_PRODUCER_AVAILABLE,
    calibrated_topology: SurfaceTopologyCalibration | None = None,
    reviewed_calibrated_survey_sha256: str | None = WHITELISTED_CALIBRATED_SURVEY_CANONICAL_SHA256,
) -> str:
    """Validate bounded survey runtime authorization, immutable calibrated digest, and live readiness.

    Even when `authoritative_topology_producer_available=True` is test-overridden,
    admission ALWAYS requires:
    1. A plan pinning `topology_calibration_id` + `topology_calibration_sha256`,
    2. A validated `calibrated_topology` whose recomputed digest matches the plan pin,
    3. An exact reviewed calibrated survey canonical SHA-256 (`None` in production),
    4. Live startup readiness (`live_readiness` with exact location, dead=true,
       in_combat=false, fresh v9 telemetry, and authenticated visual pair resolving
       cleanly via `CalibratedTopologyResolver`).
    """
    static_preflight = validate_bounded_survey_static_preflight(
        plan,
        authorization,
        capture_dir_configured=capture_dir_configured,
        allow_replan=allow_replan,
        persistent_artifact_dir=persistent_artifact_dir,
        authoritative_topology_producer_available=authoritative_topology_producer_available,
        calibrated_topology=calibrated_topology,
        reviewed_calibrated_survey_sha256=reviewed_calibrated_survey_sha256,
    )
    if authorization is None:
        raise BoundedSurveyError(
            "bounded survey execution is forbidden without explicit opt-in and per-launch runtime operator approval"
        )
    authorization.validate(expected_reviewed_digest=reviewed_calibrated_survey_sha256)
    if persistent_artifact_dir is not None:
        validate_persistent_survey_artifact_dir(persistent_artifact_dir)
    if not capture_dir_configured:
        raise BoundedSurveyError(
            "bounded survey mode requires an active per-run capture bundle (--capture-dir)"
        )
    if allow_replan:
        raise BoundedSurveyError(
            "bounded survey mode forbids replanning or route mutation (must be single-stage immutable)"
        )
    if not authoritative_topology_producer_available:
        raise BoundedSurveyError(
            "bounded survey mode is zero-launch: raw protocol-v9 pixel telemetry exists offline, "
            "but live Classic-Era API probe verification and separately pinned/digested semantic "
            "surface_class/z_class calibration are absent"
        )
    if plan.get("schema_version") != PLAN_SCHEMA:
        raise BoundedSurveyError("bounded survey plan schema_version is not whitelisted")
    if plan.get("plan_version") != PLAN_VERSION:
        raise BoundedSurveyError("bounded survey plan_version must equal 1")
    if plan.get("revision") != 0:
        raise BoundedSurveyError("bounded survey revision must equal 0 (immutable)")
    if plan.get("execution_policy") != WHITELISTED_SURVEY_EXECUTION_POLICY:
        raise BoundedSurveyError("bounded survey execution_policy is not whitelisted")
    if plan.get("plan_id") != WHITELISTED_SURVEY_PLAN_ID:
        raise BoundedSurveyError("bounded survey plan_id is not whitelisted")
    dest = plan.get("destination")
    if not isinstance(dest, Mapping) or dest.get("id") != WHITELISTED_SURVEY_DESTINATION_ID:
        raise BoundedSurveyError("bounded survey destination.id is not whitelisted")
    if plan.get("live_connector_policy") != "disabled":
        raise BoundedSurveyError("bounded survey requires live_connector_policy='disabled'")
    if plan.get("direct_corpse_bearing_allowed") is not False:
        raise BoundedSurveyError("bounded survey requires direct_corpse_bearing_allowed=false")
    if plan.get("water_policy") != "water_exit":
        raise BoundedSurveyError("bounded survey requires water_policy='water_exit'")

    limits = plan.get("evidence_limits")
    if not isinstance(limits, Mapping):
        raise BoundedSurveyError("bounded survey plan missing evidence_limits")
    if limits.get("actuation_validated") is not False:
        raise BoundedSurveyError(
            "bounded survey plan must remain actuation_validated=false; mutating actuation_validated is forbidden"
        )
    if limits.get("mandatory_stop_at_destination") is not True:
        raise BoundedSurveyError("bounded survey plan must require mandatory_stop_at_destination=true")
    max_events = limits.get("maximum_motion_events")
    if (
        isinstance(max_events, bool)
        or not isinstance(max_events, int)
        or not (1 <= max_events <= WHITELISTED_SURVEY_MAX_MOTION_EVENTS)
    ):
        raise BoundedSurveyError(
            f"bounded survey maximum_motion_events must be 1..{WHITELISTED_SURVEY_MAX_MOTION_EVENTS}"
        )
    permitted = limits.get("permitted_actions")
    forbidden = limits.get("forbidden_actions")
    if (
        not isinstance(permitted, Sequence)
        or isinstance(permitted, (str, bytes))
        or not isinstance(forbidden, Sequence)
        or isinstance(forbidden, (str, bytes))
        or set(permitted) | set(forbidden) != set(EXACT_SIX_ACTIONS)
        or not set(permitted).isdisjoint(set(forbidden))
        or "jump_forward" not in forbidden
    ):
        raise BoundedSurveyError(
            "bounded survey actions must partition the exact six actions with jump_forward forbidden"
        )
    if list(limits.get("forbidden_operations") or ()) != list(FORBIDDEN_OPERATIONS):
        raise BoundedSurveyError("bounded survey forbidden_operations were altered")

    replan = plan.get("replan")
    if (
        not isinstance(replan, Mapping)
        or replan.get("attempt") != 0
        or replan.get("max_attempts") != 0
    ):
        raise BoundedSurveyError("bounded survey plan must have replan.attempt=0 and replan.max_attempts=0")

    path = plan.get("path")
    geom = plan.get("geometry")
    if not isinstance(path, Mapping) or not isinstance(geom, Mapping):
        raise BoundedSurveyError("bounded survey plan missing path or geometry")
    total_yards = path.get("total_yards")
    if (
        isinstance(total_yards, bool)
        or not isinstance(total_yards, (int, float))
        or not math.isfinite(float(total_yards))
        or not (0.0 < float(total_yards) <= WHITELISTED_SURVEY_MAX_TOTAL_YARDS)
    ):
        raise BoundedSurveyError(
            f"bounded survey path.total_yards must be <= {WHITELISTED_SURVEY_MAX_TOTAL_YARDS} yards"
        )
    if float(path.get("connector_yards", -1.0)) != 0.0:
        raise BoundedSurveyError("bounded survey path.connector_yards must be 0.0")

    try:
        contract = coerce_control_contract(plan.get("control_contract"))
        validate_plan_water_policy(plan)
        plan_to_native_route(plan)
    except PlannerError as error:
        raise BoundedSurveyError(f"bounded survey contract/geometry invalid: {error}") from error

    if contract is None or contract.durable or contract.max_cross_track_yards > MAX_RECOVERY_CROSS_TRACK_YARDS:
        raise BoundedSurveyError("bounded survey control_contract is invalid or mutated")

    # ALWAYS require pinned calibration ID+SHA + recomputed artifact match,
    # even when authoritative_topology_producer_available is test-overridden!
    verified_cal = validate_plan_topology_calibration_binding(
        plan, calibrated_topology, require_pinned=True
    )
    assert verified_cal is not None

    # Reconciled reviewed calibrated survey whitelist digest check.
    if (
        reviewed_calibrated_survey_sha256 is None
        or not isinstance(reviewed_calibrated_survey_sha256, str)
        or not _HEX64_RE.match(reviewed_calibrated_survey_sha256)
    ):
        raise BoundedSurveyError(
            "bounded survey admission requires an exact reviewed calibrated survey canonical SHA-256 (none pinned)"
        )
    digest = bounded_survey_canonical_digest(plan)
    if digest != static_preflight.digest:
        raise BoundedSurveyError("bounded survey plan changed after static preflight")
    if digest != reviewed_calibrated_survey_sha256:
        raise BoundedSurveyError(
            f"bounded survey canonical SHA-256 mismatch (got {digest}, expected reviewed {reviewed_calibrated_survey_sha256}); "
            "plan/id/geometry/corridor/calibration/contract mutation is forbidden"
        )
    if authorization.expected_digest is not None and authorization.expected_digest != digest:
        raise BoundedSurveyError(
            "bounded survey authorization expected_digest does not match reviewed calibrated survey digest"
        )

    # Live startup readiness MUST be present and authenticated even when authority is test-overridden!
    if live_readiness is None:
        raise BoundedSurveyError(
            "bounded survey admission requires live authenticated v9 + visual startup readiness "
            "(location, dead=true, in_combat=false, freshness<=500ms, visual pair)"
        )
    if live_location is not None and (
        live_location.map_id != live_readiness.location.map_id
        or abs(live_location.x - live_readiness.location.x) > 1e-12
        or abs(live_location.y - live_readiness.location.y) > 1e-12
    ):
        raise BoundedSurveyError("bounded survey live_location contradicts live_readiness.location")
    if live_dead is not None and live_dead is not True:
        raise BoundedSurveyError("bounded survey requires ghost state (dead=true)")
    if live_age_ms is not None and (
        not math.isfinite(live_age_ms)
        or live_age_ms < 0.0
        or live_age_ms > WHITELISTED_SURVEY_MAX_TELEMETRY_AGE_MS
    ):
        raise BoundedSurveyError(
            f"bounded survey requires fresh telemetry (age_ms <= {WHITELISTED_SURVEY_MAX_TELEMETRY_AGE_MS})"
        )

    loc = live_readiness.location
    if loc.map_id != STORMWIND_MAP_ID:
        raise BoundedSurveyError(
            f"bounded survey requires map_id={STORMWIND_MAP_ID}, got {loc.map_id}"
        )
    if live_readiness.dead is not True or live_readiness.in_combat is not False:
        raise BoundedSurveyError("bounded survey requires ghost state (dead=true, in_combat=false)")
    if (
        not math.isfinite(live_readiness.age_ms)
        or live_readiness.age_ms < 0.0
        or live_readiness.age_ms > WHITELISTED_SURVEY_MAX_TELEMETRY_AGE_MS
    ):
        raise BoundedSurveyError(
            f"bounded survey requires fresh telemetry (age_ms <= {WHITELISTED_SURVEY_MAX_TELEMETRY_AGE_MS})"
        )

    startup_resolver = CalibratedTopologyResolver(verified_cal)
    startup_res = startup_resolver.resolve(
        x=loc.x,
        y=loc.y,
        map_id=loc.map_id,
        instance_id=live_readiness.instance_id,
        instance_id_valid=live_readiness.instance_id_valid,
        position_valid=live_readiness.position_valid,
        dead=live_readiness.dead,
        in_combat=live_readiness.in_combat,
        protocol_version=live_readiness.protocol_version,
        raw_provenance=live_readiness.raw_provenance,
        telemetry_age_ms=live_readiness.age_ms,
        telemetry_frame=live_readiness.telemetry_frame,
        telemetry_sequence=live_readiness.telemetry_sequence,
        visual_assessment=live_readiness.visual_assessment,
        visual_age_ms=live_readiness.visual_age_ms,
        visual_frame=live_readiness.visual_frame,
        visual_captured_at_ns=live_readiness.visual_captured_at_ns,
        visual_pair_telemetry_frame=live_readiness.visual_pair_telemetry_frame,
        is_stalled=False,
    )
    if not startup_res.resolved:
        raise BoundedSurveyError(
            f"bounded survey live calibrated topology readiness failed: {startup_res.reason}"
        )
    if (
        startup_res.in_water is not True
        or startup_res.surface_class != "water"
        or startup_res.z_class != "moat_water"
        or startup_res.provenance != CALIBRATED_TOPOLOGY_PROVENANCE
    ):
        raise BoundedSurveyError(
            "bounded survey live calibrated topology must resolve to water/moat_water"
        )
    if (
        (loc.in_water is not None and loc.in_water is not True)
        or (loc.surface_class is not None and loc.surface_class != "water")
        or (loc.z_class is not None and loc.z_class != "moat_water")
    ):
        raise BoundedSurveyError(
            "bounded survey live_location raw semantics contradict calibrated water topology"
        )

    scale_x = float(geom["scale_x"])
    scale_y = float(geom["scale_y"])
    connector_radius = float(geom["connector_radius"])
    corridor_radius = float(geom["corridor_radius"])
    pts = [(float(p["x"]), float(p["y"])) for p in path["points"]]
    start_scaled = scaled_route_distance(
        loc.x, loc.y, pts[0][0], pts[0][1], scale_x, scale_y
    )
    _, join_scaled = scaled_polyline_join_distance(
        loc.x, loc.y, pts, scale_x, scale_y
    )
    if not (
        math.isfinite(start_scaled)
        and start_scaled <= connector_radius
        and math.isfinite(join_scaled)
        and join_scaled <= connector_radius
        and start_scaled <= corridor_radius
    ):
        raise BoundedSurveyError(
            f"bounded survey live start is outside connector_radius ({connector_radius:.6f}): "
            f"scaled start={start_scaled:.6f}, nearest-segment={join_scaled:.6f}"
        )

    return digest


class BoundedSurveyPlanSelector:
    """Built-in pinned survey plan selector under explicit opt-in.

    Loads ONLY the pinned bounded survey artifact AND its pinned validated
    calibration artifact (when provided), rejecting arbitrary plan injection,
    DefaultPlanner substitution, replans, and any non-whitelisted digest or
    missing live readiness before launch.
    """

    def __init__(
        self,
        *,
        repo_root: Path,
        authorization: BoundedSurveyAuthorization,
        persistent_artifact_dir: Path,
        pinned_plan_path: Path | None = None,
        topology_calibration_path: Path | None = None,
        topology_calibration_evidence_root: Path | None = None,
        reviewed_calibrated_survey_sha256: str | None = WHITELISTED_CALIBRATED_SURVEY_CANONICAL_SHA256,
        authoritative_topology_producer_available: bool = AUTHORITATIVE_TOPOLOGY_PRODUCER_AVAILABLE,
    ) -> None:
        authorization.validate(expected_reviewed_digest=reviewed_calibrated_survey_sha256)
        self._authorization = authorization
        self._artifact_dir = validate_persistent_survey_artifact_dir(persistent_artifact_dir)
        self._pinned_path = (
            Path(pinned_plan_path).expanduser().resolve()
            if pinned_plan_path is not None
            else (Path(repo_root).expanduser().resolve() / PINNED_SURVEY_RELATIVE_PATH)
        )
        self._reviewed_calibrated_survey_sha256 = reviewed_calibrated_survey_sha256
        self._authoritative_topology_producer_available = bool(
            authoritative_topology_producer_available
        )
        self._calibration_path: Path | None = (
            Path(topology_calibration_path).expanduser()
            if topology_calibration_path is not None
            else None
        )
        self._calibration_evidence_root: Path | None = (
            Path(topology_calibration_evidence_root).expanduser()
            if topology_calibration_evidence_root is not None
            else (self._calibration_path.parent if self._calibration_path is not None else None)
        )
        self._calibrated_topology: SurfaceTopologyCalibration | None = None
        if self._calibration_path is not None:
            try:
                self._calibrated_topology = load_surface_topology_calibration(
                    self._calibration_path,
                    evidence_root=self._calibration_evidence_root,
                    verify_evidence_files=True,
                )
            except TopologyCalibrationError as error:
                raise BoundedSurveyError(
                    f"bounded survey selector failed to load calibration artifact: {error}"
                ) from error

    @property
    def pinned_path(self) -> Path:
        return self._pinned_path

    @property
    def calibrated_topology(self) -> SurfaceTopologyCalibration | None:
        return self._calibrated_topology

    @property
    def calibration_path(self) -> Path | None:
        return self._calibration_path

    @property
    def calibration_evidence_root(self) -> Path | None:
        return self._calibration_evidence_root

    @property
    def reviewed_calibrated_survey_sha256(self) -> str | None:
        return self._reviewed_calibrated_survey_sha256

    def load_pinned_plan(self) -> dict[str, Any]:
        if self._pinned_path.is_symlink() or not self._pinned_path.is_file():
            raise BoundedSurveyError(
                f"pinned bounded survey artifact is missing or symlinked: {self._pinned_path}"
            )
        try:
            loaded = strict_json_loads(
                self._pinned_path.read_text(encoding="utf-8")
            )
        except (
            OSError, UnicodeDecodeError, json.JSONDecodeError,
            DuplicateJSONKeyError,
        ) as error:
            raise BoundedSurveyError(
                f"cannot load pinned bounded survey artifact {self._pinned_path}: {error}"
            ) from error
        if not isinstance(loaded, dict):
            raise BoundedSurveyError("pinned bounded survey artifact must be a JSON object")
        return loaded

    def __call__(
        self,
        request: Any,
        previous_plan: Mapping[str, Any] | None,
        handoff: Mapping[str, Any] | None,
    ) -> Mapping[str, Any]:
        if previous_plan is not None or handoff is not None or getattr(request, "revision", 0) != 0:
            raise BoundedSurveyError(
                "bounded survey selector forbids replanning or multi-revision handoffs"
            )
        destination = getattr(request, "destination", None)
        if destination != WHITELISTED_SURVEY_DESTINATION_ID:
            raise BoundedSurveyError(
                f"bounded survey selector only allows destination {WHITELISTED_SURVEY_DESTINATION_ID!r}, "
                f"got {destination!r}"
            )
        plan = self.load_pinned_plan()
        validate_bounded_survey_static_preflight(
            plan,
            self._authorization,
            capture_dir_configured=True,
            allow_replan=False,
            persistent_artifact_dir=self._artifact_dir,
            authoritative_topology_producer_available=self._authoritative_topology_producer_available,
            calibrated_topology=self._calibrated_topology,
            reviewed_calibrated_survey_sha256=self._reviewed_calibrated_survey_sha256,
        )
        return plan


def _live_readiness_from_current(current: Any) -> BoundedSurveyLiveReadiness | None:
    if current is None:
        return None
    if isinstance(current, BoundedSurveyLiveReadiness):
        return current
    required_attrs = (
        "map_id",
        "x",
        "y",
        "facing",
        "age_ms",
        "dead",
        "in_combat",
        "position_valid",
        "instance_id",
        "instance_id_valid",
        "protocol_version",
        "raw_provenance",
        "frame",
        "sequence",
        "visual_assessment",
        "visual_age_ms",
        "visual_frame",
        "visual_captured_at_ns",
        "visual_pair_telemetry_frame",
    )
    for attr in required_attrs:
        if getattr(current, attr, None) is None:
            return None

    # This adapter sits on an authorization boundary.  Do not let Python's
    # permissive bool/int/float/string constructors turn malformed telemetry
    # into an authenticated readiness assertion (for example dead=1,
    # in_combat=0, protocol_version=9.9, or position_valid="yes").
    def finite_number(value: Any) -> bool:
        return (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(float(value))
        )

    if (
        type(current.map_id) is not int
        or current.map_id <= 0
        or not all(finite_number(value) for value in (current.x, current.y, current.facing, current.age_ms, current.visual_age_ms))
        or not (0.0 <= float(current.x) <= 1.0 and 0.0 <= float(current.y) <= 1.0)
        or float(current.age_ms) < 0.0
        or float(current.visual_age_ms) < 0.0
        or type(current.dead) is not bool
        or type(current.in_combat) is not bool
        or type(current.position_valid) is not bool
        or type(current.instance_id) is not int
        or type(current.instance_id_valid) is not bool
        or type(current.protocol_version) is not int
        or type(current.frame) is not int
        or current.frame <= 0
        or type(current.sequence) is not int
        or current.sequence < 0
        or type(current.visual_frame) is not int
        or current.visual_frame <= 0
        or type(current.visual_captured_at_ns) is not int
        or current.visual_captured_at_ns <= 0
        or type(current.visual_pair_telemetry_frame) is not int
        or current.visual_pair_telemetry_frame <= 0
        or not isinstance(current.raw_provenance, str)
        or not current.raw_provenance
        or not isinstance(current.visual_assessment, str)
        or not current.visual_assessment
    ):
        return None
    raw_in_water = getattr(current, "in_water", None)
    raw_surface = getattr(current, "surface_class", None)
    raw_z = getattr(current, "z_class", None)
    if (
        (raw_in_water is not None and type(raw_in_water) is not bool)
        or (raw_surface is not None and not isinstance(raw_surface, str))
        or (raw_z is not None and not isinstance(raw_z, str))
    ):
        return None
    loc = MapLocation(
        map_id=current.map_id,
        x=float(current.x),
        y=float(current.y),
        facing_radians=float(current.facing),
        in_water=raw_in_water,
        surface_class=raw_surface,
        z_class=raw_z,
    )
    return BoundedSurveyLiveReadiness(
        location=loc,
        age_ms=float(current.age_ms),
        dead=current.dead,
        in_combat=current.in_combat,
        position_valid=current.position_valid,
        instance_id=current.instance_id,
        instance_id_valid=current.instance_id_valid,
        protocol_version=current.protocol_version,
        raw_provenance=current.raw_provenance,
        telemetry_frame=current.frame,
        telemetry_sequence=current.sequence,
        visual_assessment=current.visual_assessment,
        visual_age_ms=float(current.visual_age_ms),
        visual_frame=current.visual_frame,
        visual_captured_at_ns=current.visual_captured_at_ns,
        visual_pair_telemetry_frame=current.visual_pair_telemetry_frame,
    )


@dataclass(frozen=True)
class ActiveSurveyLease:
    action: str
    duration_ms: int
    key_mask: tuple[str, ...]
    publication_nonce: str
    bridge_sequence: int
    reserved_yards: float
    issued_at: float
    expires_at: float


@dataclass(frozen=True)
class PrePublicationBudgetDecision:
    permitted: bool
    stop: bool
    reason: str | None
    reserved_yards: float
    proposed_yards: float
    remaining_budget_yards: float


@dataclass
class MissionTranslationBudgetDecision:
    stop: bool
    reason: str | None
    cumulative_translation_yards: float
    net_displacement_yards: float
    motion_events_published: int
    translation_events_published: int = 0
    veto_reasons: tuple[str, ...] = ()
    in_terminal_observation: bool = False


class MissionTranslationBudgetGuard:
    """Mission-global bounded survey runtime guard (non-resetting across stages/replans).

    Enforces:
    - Mandatory calibrated resolution when calibrated_resolver or calibration pin is set
      (caller-supplied raw surface_class/z_class can NEVER bypass calibration).
    - Pre-publication bound strictly to the last same-tick authenticated observation,
      ignoring forged caller topology, with atomic reservation before publication.
    - Active matching lease required on every `commit_published_motion` call.
    - Independent arrival-radius verification against destination before permitting arrival.
    - Nil topology freshness fails closed.
    - Post-observation 5.0-yd TOTAL cumulative & net displacement cap, 8-event cap,
      2.0-s terminal observation window, corridor <= 3.0 yd, and non-resetting 6-s stall/revisit.
    """

    def __init__(
        self,
        *,
        map_id: int = STORMWIND_MAP_ID,
        world_yards_per_map_x: float = 1737.5,
        world_yards_per_map_y: float = 1158.3,
        scale_x: float = 1.5,
        scale_y: float = 1.0,
        corridor_radius: float = 0.0025,
        arrival_radius: float = 0.0008,
        max_total_yards: float = WHITELISTED_SURVEY_MAX_TOTAL_YARDS,
        max_motion_events: int = WHITELISTED_SURVEY_MAX_MOTION_EVENTS,
        max_telemetry_age_ms: float = WHITELISTED_SURVEY_MAX_TELEMETRY_AGE_MS,
        route_points: Sequence[tuple[float, float]] = (),
        expected_surface_class: str = "water",
        expected_z_class: str = "moat_water",
        expected_in_water: bool = True,
        terminal_observation_window_s: float = DEFAULT_TERMINAL_OBSERVATION_WINDOW_SECONDS,
        calibrated_resolver: CalibratedTopologyResolver | None = None,
        expected_calibration_id: str | None = None,
        expected_calibration_sha256: str | None = None,
    ) -> None:
        self.map_id = map_id
        self.world_yards_per_map_x = float(world_yards_per_map_x)
        self.world_yards_per_map_y = float(world_yards_per_map_y)
        self.scale_x = float(scale_x)
        self.scale_y = float(scale_y)
        self.corridor_radius = float(corridor_radius)
        self.arrival_radius = float(arrival_radius)
        self.max_total_yards = float(max_total_yards)
        self.max_motion_events = int(max_motion_events)
        self.max_telemetry_age_ms = float(max_telemetry_age_ms)
        self.route_points = tuple((float(x), float(y)) for x, y in route_points)
        self.expected_surface_class = expected_surface_class
        self.expected_z_class = expected_z_class
        self.expected_in_water = expected_in_water
        self.terminal_observation_window_s = float(terminal_observation_window_s)
        self.calibrated_resolver = calibrated_resolver
        if calibrated_resolver is not None:
            recomputed = recompute_calibration_sha256(calibrated_resolver.artifact)
            if (
                expected_calibration_id is not None
                and expected_calibration_id != calibrated_resolver.artifact.calibration_id
            ):
                raise BoundedSurveyError("guard expected_calibration_id mismatches calibrated_resolver")
            if expected_calibration_sha256 is not None and expected_calibration_sha256 != recomputed:
                raise BoundedSurveyError("guard expected_calibration_sha256 mismatches calibrated_resolver")
            self.expected_calibration_id: str | None = calibrated_resolver.artifact.calibration_id
            self.expected_calibration_sha256: str | None = recomputed
        else:
            self.expected_calibration_id = expected_calibration_id
            self.expected_calibration_sha256 = expected_calibration_sha256

        self.anchor: tuple[float, float] | None = None
        self.last_position: tuple[float, float] | None = None
        self.cumulative_translation_yards: float = 0.0
        self.net_displacement_yards: float = 0.0
        self.reserved_pending_yards: float = 0.0
        self.active_lease_expires_at: float | None = None
        self._pending_lease: ActiveSurveyLease | None = None
        # One-shot identities remain consumed after cancellation/expiry so a
        # delayed child event cannot be reinterpreted as a later publication.
        self._used_publication_nonces: set[str] = set()
        self._used_bridge_sequences: set[int] = set()
        self._last_committed_bridge_sequence: int = 0
        self.motion_events_published: int = 0
        self.translation_events_published: int = 0
        self.terminal_observation_started_at: float | None = None
        self.last_topology: dict[str, Any] = {
            "in_water": None,
            "surface_class": None,
            "z_class": None,
            "provenance": "unknown",
            "calibration_id": None,
            "calibration_sha256": None,
            "freshness_age_ms": None,
        }
        self._last_observation_passed: bool = False
        self._last_observed_tick_now: float | None = None
        self._observed_authenticated_ticks: int = 0
        self.tripped_reason: str | None = None
        self.stall_guard = StallRevisitGuard()

    @property
    def remaining_budget_yards(self) -> float:
        consumed = max(self.cumulative_translation_yards, self.net_displacement_yards)
        return max(0.0, self.max_total_yards - consumed - self.reserved_pending_yards)

    @property
    def is_in_terminal_observation(self) -> bool:
        return self.terminal_observation_started_at is not None

    @property
    def has_pending_lease(self) -> bool:
        return self._pending_lease is not None

    @staticmethod
    def is_translational_action(action: str | None) -> bool:
        return action in TRANSLATIONAL_ACTIONS

    def proposed_translation_yards(
        self,
        *,
        action: str,
        duration_ms: int,
        speed_yards_per_second: float,
        telemetry_age_s: float = 0.0,
        control_cadence_s: float = 0.10,
    ) -> float:
        """Exact cross-language match to Swift `BoundedSurveyMissionGuard.proposedTranslationYards`."""
        if not self.is_translational_action(action):
            return 0.0
        if (
            isinstance(duration_ms, bool)
            or not isinstance(duration_ms, int)
            or duration_ms <= 0
            or not all(
                math.isfinite(v)
                for v in (
                    speed_yards_per_second,
                    telemetry_age_s,
                    control_cadence_s,
                    self.world_yards_per_map_x,
                    self.world_yards_per_map_y,
                )
            )
            or speed_yards_per_second <= 0.0
            or telemetry_age_s < 0.0
            or control_cadence_s < 0.0
            or self.world_yards_per_map_x <= 0.0
            or self.world_yards_per_map_y <= 0.0
        ):
            return math.inf
        action_factor = 1.25 if action == "jump_forward" else 1.0
        duration_s = float(duration_ms) / 1_000.0
        quantization_margin_yards = max(
            0.25,
            math.hypot(
                self.world_yards_per_map_x / 4_096.0,
                self.world_yards_per_map_y / 4_096.0,
            ),
        )
        return (
            action_factor * speed_yards_per_second * (duration_s + control_cadence_s) * 1.25
            + speed_yards_per_second * telemetry_age_s
            + quantization_margin_yards
        )

    def _authenticated_topology_valid_for_action(self) -> tuple[bool, str | None]:
        topo = self.last_topology
        fresh_ms = topo.get("freshness_age_ms")
        if (
            fresh_ms is None
            or isinstance(fresh_ms, bool)
            or not isinstance(fresh_ms, (int, float))
            or not math.isfinite(float(fresh_ms))
            or float(fresh_ms) < 0.0
            or float(fresh_ms) > self.max_telemetry_age_ms
        ):
            return False, "bounded_survey_missing_or_stale_topology_freshness"
        if self.calibrated_resolver is not None or self.expected_calibration_id is not None:
            if (
                topo.get("provenance") != CALIBRATED_TOPOLOGY_PROVENANCE
                or topo.get("calibration_id") != self.expected_calibration_id
                or topo.get("calibration_sha256") != self.expected_calibration_sha256
            ):
                return False, "bounded_survey_uncalibrated_or_mismatched_topology_provenance"
        if (
            topo.get("in_water") is not self.expected_in_water
            or topo.get("surface_class") != self.expected_surface_class
            or topo.get("z_class") != self.expected_z_class
        ):
            return False, "bounded_survey_missing_or_mismatched_live_topology"
        return True, None

    def evaluate_pre_publication(
        self,
        *,
        action: str,
        duration_ms: int,
        speed_yards_per_second: float,
        telemetry_age_s: float,
        control_cadence_s: float,
        now: float,
        key_mask: Sequence[str] | None = None,
        publication_nonce: str | None = None,
        bridge_sequence: int | None = None,
        in_water: bool | None = _UNSET,
        surface_class: str | None = _UNSET,
        z_class: str | None = _UNSET,
    ) -> PrePublicationBudgetDecision:
        """Atomic pre-publication reservation bound strictly to the last same-tick observation.

        Caller-supplied `in_water`/`surface_class`/`z_class` can NEVER authorize a
        lease (the guard ALWAYS evaluates its own same-tick authenticated `last_topology`).
        """
        if self.tripped_reason is not None:
            return PrePublicationBudgetDecision(
                permitted=False,
                stop=True,
                reason=self.tripped_reason,
                reserved_yards=0.0,
                proposed_yards=0.0,
                remaining_budget_yards=self.remaining_budget_yards,
            )
        if not isinstance(now, (int, float)) or isinstance(now, bool) or not math.isfinite(float(now)):
            return PrePublicationBudgetDecision(
                permitted=False,
                stop=False,
                reason="bounded_survey_non_finite_clock",
                reserved_yards=0.0,
                proposed_yards=math.inf,
                remaining_budget_yards=self.remaining_budget_yards,
            )
        if (
            isinstance(telemetry_age_s, bool)
            or not isinstance(telemetry_age_s, (int, float))
            or not math.isfinite(float(telemetry_age_s))
            or float(telemetry_age_s) < 0.0
            or isinstance(control_cadence_s, bool)
            or not isinstance(control_cadence_s, (int, float))
            or not math.isfinite(float(control_cadence_s))
            or not (0.0 <= float(control_cadence_s) <= MAX_SURVEY_CONTROL_CADENCE_SECONDS)
        ):
            return PrePublicationBudgetDecision(
                permitted=False,
                stop=False,
                reason="bounded_survey_invalid_publication_timing",
                reserved_yards=0.0,
                proposed_yards=math.inf,
                remaining_budget_yards=self.remaining_budget_yards,
            )
        if (
            self.motion_events_published >= self.max_motion_events
            or self.translation_events_published >= self.max_motion_events
        ):
            if self.terminal_observation_started_at is None:
                self.terminal_observation_started_at = float(now)
            return PrePublicationBudgetDecision(
                permitted=False,
                stop=False,
                reason="bounded_survey_motion_event_cap_reached",
                reserved_yards=0.0,
                proposed_yards=0.0,
                remaining_budget_yards=self.remaining_budget_yards,
            )
        # Require a passing authenticated same-tick observation before ANY motion lease!
        if (
            not self._last_observation_passed
            or self._last_observed_tick_now is None
            or abs(float(now) - self._last_observed_tick_now) > SAME_TICK_OBSERVATION_MAX_SKEW_SECONDS + 1e-9
        ):
            return PrePublicationBudgetDecision(
                permitted=False,
                stop=False,
                reason="bounded_survey_missing_or_stale_same_tick_observation",
                reserved_yards=0.0,
                proposed_yards=math.inf,
                remaining_budget_yards=self.remaining_budget_yards,
            )
        expected_mask = SURVEY_ACTION_KEY_MASKS.get(action)
        actual_mask: tuple[str, ...] | None = None
        if (
            expected_mask is not None
            and isinstance(key_mask, Sequence)
            and not isinstance(key_mask, (str, bytes, bytearray))
            and all(isinstance(key, str) and key for key in key_mask)
        ):
            actual_mask = tuple(sorted(key_mask))
        if (
            expected_mask is None
            or isinstance(duration_ms, bool)
            or not isinstance(duration_ms, int)
            or duration_ms <= 0
            or duration_ms > MAX_SURVEY_PUBLICATION_DURATION_MS
            or actual_mask != tuple(sorted(expected_mask))
            or not isinstance(publication_nonce, str)
            or not _SURVEY_PUBLICATION_NONCE_RE.fullmatch(publication_nonce)
            or publication_nonce in self._used_publication_nonces
            or type(bridge_sequence) is not int
            or bridge_sequence <= 0
            or bridge_sequence in self._used_bridge_sequences
            or bridge_sequence <= self._last_committed_bridge_sequence
        ):
            return PrePublicationBudgetDecision(
                permitted=False,
                stop=False,
                reason="bounded_survey_invalid_publication_identity",
                reserved_yards=0.0,
                proposed_yards=math.inf,
                remaining_budget_yards=self.remaining_budget_yards,
            )
        # Reap expired uncommitted lease if caller never published it; reject concurrent active lease.
        if self._pending_lease is not None:
            if float(now) > self._pending_lease.expires_at + 1e-9:
                self.reserved_pending_yards = max(
                    0.0, self.reserved_pending_yards - self._pending_lease.reserved_yards
                )
                self._pending_lease = None
            else:
                return PrePublicationBudgetDecision(
                    permitted=False,
                    stop=False,
                    reason="bounded_survey_uncommitted_lease_already_active",
                    reserved_yards=0.0,
                    proposed_yards=math.inf,
                    remaining_budget_yards=self.remaining_budget_yards,
                )

        if not self.is_translational_action(action):
            if action not in TURN_ACTIONS:
                return PrePublicationBudgetDecision(
                    permitted=False,
                    stop=False,
                    reason="bounded_survey_unknown_action",
                    reserved_yards=0.0,
                    proposed_yards=math.inf,
                    remaining_budget_yards=self.remaining_budget_yards,
                )
            lease_dur = max(0.05, (float(duration_ms) / 1_000.0 if isinstance(duration_ms, int) and duration_ms > 0 else 0.25))
            lease_end = float(now) + lease_dur + max(0.0, float(control_cadence_s))
            self._pending_lease = ActiveSurveyLease(
                action=action,
                duration_ms=duration_ms,
                key_mask=actual_mask,
                publication_nonce=publication_nonce,
                bridge_sequence=bridge_sequence,
                reserved_yards=0.0,
                issued_at=float(now),
                expires_at=lease_end,
            )
            self._used_publication_nonces.add(publication_nonce)
            self._used_bridge_sequences.add(bridge_sequence)
            return PrePublicationBudgetDecision(
                permitted=True,
                stop=False,
                reason=None,
                reserved_yards=0.0,
                proposed_yards=0.0,
                remaining_budget_yards=self.remaining_budget_yards,
            )

        topo_ok, topo_reason = self._authenticated_topology_valid_for_action()
        if not topo_ok:
            return PrePublicationBudgetDecision(
                permitted=False,
                stop=False,
                reason=topo_reason,
                reserved_yards=0.0,
                proposed_yards=math.inf,
                remaining_budget_yards=self.remaining_budget_yards,
            )
        # Optional caller hints can only veto if contradictory, NEVER substitute for self.last_topology.
        if (
            (in_water is not _UNSET and in_water is not self.last_topology.get("in_water"))
            or (surface_class is not _UNSET and surface_class != self.last_topology.get("surface_class"))
            or (z_class is not _UNSET and z_class != self.last_topology.get("z_class"))
        ):
            return PrePublicationBudgetDecision(
                permitted=False,
                stop=False,
                reason="bounded_survey_caller_topology_contradicts_same_tick_observation",
                reserved_yards=0.0,
                proposed_yards=math.inf,
                remaining_budget_yards=self.remaining_budget_yards,
            )

        proposed = self.proposed_translation_yards(
            action=action,
            duration_ms=duration_ms,
            speed_yards_per_second=speed_yards_per_second,
            telemetry_age_s=telemetry_age_s,
            control_cadence_s=control_cadence_s,
        )
        remaining = self.remaining_budget_yards
        if not math.isfinite(proposed) or proposed > remaining + 1e-9:
            if self.terminal_observation_started_at is None:
                self.terminal_observation_started_at = float(now)
            return PrePublicationBudgetDecision(
                permitted=False,
                stop=False,
                reason="bounded_survey_pre_publication_budget_cap",
                reserved_yards=0.0,
                proposed_yards=proposed,
                remaining_budget_yards=remaining,
            )
        self.reserved_pending_yards += proposed
        lease_end = float(now) + float(duration_ms) / 1_000.0 + float(control_cadence_s)
        self.active_lease_expires_at = (
            lease_end
            if self.active_lease_expires_at is None
            else max(self.active_lease_expires_at, lease_end)
        )
        self._pending_lease = ActiveSurveyLease(
            action=action,
            duration_ms=duration_ms,
            key_mask=actual_mask,
            publication_nonce=publication_nonce,
            bridge_sequence=bridge_sequence,
            reserved_yards=proposed,
            issued_at=float(now),
            expires_at=lease_end,
        )
        self._used_publication_nonces.add(publication_nonce)
        self._used_bridge_sequences.add(bridge_sequence)
        return PrePublicationBudgetDecision(
            permitted=True,
            stop=False,
            reason=None,
            reserved_yards=proposed,
            proposed_yards=proposed,
            remaining_budget_yards=self.remaining_budget_yards,
        )

    def cancel_uncommitted_lease(self) -> None:
        """Roll back an uncommitted pre-publication lease if publication did not execute."""
        if self._pending_lease is not None:
            self.reserved_pending_yards = max(
                0.0, self.reserved_pending_yards - self._pending_lease.reserved_yards
            )
            self._pending_lease = None

    def commit_published_motion(
        self,
        *,
        action: str | None = None,
        duration_ms: int | None = None,
        key_mask: Sequence[str] | None = None,
        publication_nonce: str | None = None,
        bridge_sequence: int | None = None,
        now: float | None = None,
    ) -> MissionTranslationBudgetDecision:
        """Commit a published motion event ONLY against an active matching pre-publication lease."""
        if self.tripped_reason is not None:
            return self._decision(True, self.tripped_reason)
        lease = self._pending_lease
        committed_mask = (
            tuple(sorted(key_mask))
            if isinstance(key_mask, Sequence)
            and not isinstance(key_mask, (str, bytes, bytearray))
            and all(isinstance(key, str) and key for key in key_mask)
            else None
        )
        if (
            lease is None
            or action is None
            or lease.action != action
            or type(duration_ms) is not int
            or lease.duration_ms != duration_ms
            or committed_mask != lease.key_mask
            or publication_nonce != lease.publication_nonce
            or type(bridge_sequence) is not int
            or bridge_sequence != lease.bridge_sequence
            or now is None
            or isinstance(now, bool)
            or not isinstance(now, (int, float))
            or not math.isfinite(float(now))
            or float(now) < lease.issued_at - 1e-9
            or float(now) > lease.expires_at + 1e-9
        ):
            self.tripped_reason = "bounded_survey_commit_without_active_matching_lease"
            return self._decision(True, self.tripped_reason)
        self._pending_lease = None
        self._last_committed_bridge_sequence = lease.bridge_sequence
        self.motion_events_published += 1
        if self.is_translational_action(action):
            self.translation_events_published += 1
        if (
            self.motion_events_published > self.max_motion_events
            or self.translation_events_published > self.max_motion_events
        ):
            self.tripped_reason = "bounded_survey_motion_event_budget_exceeded"
            return self._decision(True, self.tripped_reason)
        if (
            self.motion_events_published == self.max_motion_events
            and self.terminal_observation_started_at is None
        ):
            self.terminal_observation_started_at = float(now)
        return self._decision(False, None)

    def record_observed_published_motion(
        self,
        *,
        action: str | None = None,
        duration_ms: int | None = None,
        key_mask: Sequence[str] | None = None,
        publication_nonce: str | None = None,
        bridge_sequence: int | None = None,
        now: float | None = None,
    ) -> MissionTranslationBudgetDecision:
        """Compatibility entry point that can no longer bypass lease commit."""
        return self.commit_published_motion(
            action=action,
            duration_ms=duration_ms,
            key_mask=key_mask,
            publication_nonce=publication_nonce,
            bridge_sequence=bridge_sequence,
            now=now,
        )

    def is_within_destination_radius(self, *, x: float, y: float) -> bool:
        """Pure independent endpoint check used before accepting child arrival."""
        if (
            len(self.route_points) < 2
            or isinstance(x, bool)
            or isinstance(y, bool)
            or not isinstance(x, (int, float))
            or not isinstance(y, (int, float))
            or not math.isfinite(float(x))
            or not math.isfinite(float(y))
        ):
            return False
        dst_x, dst_y = self.route_points[-1]
        distance = scaled_route_distance(
            float(x), float(y), dst_x, dst_y, self.scale_x, self.scale_y
        )
        return math.isfinite(distance) and distance <= self.arrival_radius + 1e-9

    def observe(
        self,
        *,
        map_id: int,
        x: float,
        y: float,
        now: float,
        facing_radians: float = 0.0,
        age_ms: float = 0.0,
        topology_freshness_age_ms: float | None = _UNSET,
        in_water: bool | None = None,
        surface_class: str | None = None,
        z_class: str | None = None,
        is_stalled: bool = False,
        swept_safe: bool = True,
        arrived: bool = False,
        dead: bool | None = None,
        in_combat: bool | None = None,
        instance_id: int | None = None,
        instance_id_valid: bool = False,
        position_valid: bool | None = None,
        protocol_version: int | None = None,
        raw_provenance: str | None = None,
        telemetry_frame: int | None = None,
        telemetry_sequence: int | None = None,
        visual_assessment: str | None = None,
        visual_age_ms: float | None = None,
        visual_frame: int | None = None,
        visual_captured_at_ns: int | None = None,
        visual_pair_telemetry_frame: int | None = None,
    ) -> MissionTranslationBudgetDecision:
        self._last_observation_passed = False
        if self.tripped_reason is not None:
            return self._decision(True, self.tripped_reason)

        if map_id != self.map_id:
            self.tripped_reason = "bounded_survey_map_mismatch"
            return self._decision(True, self.tripped_reason)
        if not all(
            not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))
            for v in (x, y, now, facing_radians, age_ms)
        ):
            self.tripped_reason = "bounded_survey_non_finite_telemetry"
            return self._decision(True, self.tripped_reason)
        if not (0.0 <= float(x) <= 1.0 and 0.0 <= float(y) <= 1.0):
            self.tripped_reason = "bounded_survey_out_of_bounds_position"
            return self._decision(True, self.tripped_reason)
        if float(age_ms) < 0.0 or float(age_ms) > self.max_telemetry_age_ms:
            self.tripped_reason = "bounded_survey_stale_frame"
            return self._decision(True, self.tripped_reason)

        # Nil topology freshness MUST fail closed.
        eff_topo_age_ms: float | None = (
            float(age_ms) if topology_freshness_age_ms is _UNSET else topology_freshness_age_ms
        )
        if (
            eff_topo_age_ms is None
            or isinstance(eff_topo_age_ms, bool)
            or not isinstance(eff_topo_age_ms, (int, float))
            or not math.isfinite(float(eff_topo_age_ms))
            or float(eff_topo_age_ms) < 0.0
            or float(eff_topo_age_ms) > self.max_telemetry_age_ms
        ):
            self.tripped_reason = "bounded_survey_missing_or_stale_topology_freshness"
            return self._decision(True, self.tripped_reason)

        resolved_provenance: str = "unknown"
        resolved_cal_id: str | None = None
        resolved_cal_sha: str | None = None

        # Mandatory & authoritative calibration when resolver or calibration pin is configured.
        # Caller-supplied raw surface_class / z_class / in_water can NEVER bypass it!
        if self.calibrated_resolver is not None or self.expected_calibration_id is not None:
            if self.calibrated_resolver is None:
                self.last_topology = {
                    "in_water": None,
                    "surface_class": None,
                    "z_class": None,
                    "provenance": "unknown",
                    "calibration_id": None,
                    "calibration_sha256": None,
                    "freshness_age_ms": None,
                }
                self.tripped_reason = "bounded_survey_missing_calibrated_resolver"
                return self._decision(True, self.tripped_reason)
            caller_in_water, caller_surface, caller_z = in_water, surface_class, z_class
            cal_res = self.calibrated_resolver.resolve(
                x=float(x),
                y=float(y),
                map_id=map_id,
                instance_id=instance_id,
                instance_id_valid=instance_id_valid,
                position_valid=position_valid,
                dead=dead,
                in_combat=in_combat,
                protocol_version=protocol_version,
                raw_provenance=raw_provenance,
                telemetry_age_ms=float(age_ms),
                telemetry_frame=telemetry_frame,
                telemetry_sequence=telemetry_sequence,
                visual_assessment=visual_assessment,
                visual_age_ms=visual_age_ms,
                visual_frame=visual_frame,
                visual_captured_at_ns=visual_captured_at_ns,
                visual_pair_telemetry_frame=visual_pair_telemetry_frame,
                is_stalled=is_stalled,
            )
            if not cal_res.resolved:
                self.last_topology = {
                    "in_water": None,
                    "surface_class": None,
                    "z_class": None,
                    "provenance": "unknown",
                    "calibration_id": None,
                    "calibration_sha256": None,
                    "freshness_age_ms": None,
                }
                self.tripped_reason = f"bounded_survey_calibrated_topology_failed:{cal_res.reason}"
                return self._decision(True, self.tripped_reason)
            if (
                cal_res.provenance != CALIBRATED_TOPOLOGY_PROVENANCE
                or cal_res.calibration_id != self.expected_calibration_id
                or cal_res.calibration_sha256 != self.expected_calibration_sha256
            ):
                self.tripped_reason = "bounded_survey_uncalibrated_or_mismatched_topology_provenance"
                return self._decision(True, self.tripped_reason)
            if (
                (caller_in_water is not None and caller_in_water is not cal_res.in_water)
                or (caller_surface is not None and caller_surface != cal_res.surface_class)
                or (caller_z is not None and caller_z != cal_res.z_class)
            ):
                self.tripped_reason = "bounded_survey_raw_semantics_contradict_calibration"
                return self._decision(True, self.tripped_reason)
            in_water = cal_res.in_water
            surface_class = cal_res.surface_class
            z_class = cal_res.z_class
            resolved_provenance = cal_res.provenance
            resolved_cal_id = cal_res.calibration_id
            resolved_cal_sha = cal_res.calibration_sha256
        else:
            resolved_provenance = raw_provenance or "live_telemetry"

        self.last_topology = {
            "in_water": in_water,
            "surface_class": surface_class,
            "z_class": z_class,
            "provenance": resolved_provenance,
            "calibration_id": resolved_cal_id,
            "calibration_sha256": resolved_cal_sha,
            "freshness_age_ms": float(eff_topo_age_ms),
        }

        if self.anchor is None:
            self.anchor = (float(x), float(y))
            self.last_position = (float(x), float(y))
        else:
            assert self.last_position is not None
            step_yards = math.hypot(
                (float(x) - self.last_position[0]) * self.world_yards_per_map_x,
                (float(y) - self.last_position[1]) * self.world_yards_per_map_y,
            )
            self.cumulative_translation_yards += step_yards
            self.net_displacement_yards = math.hypot(
                (float(x) - self.anchor[0]) * self.world_yards_per_map_x,
                (float(y) - self.anchor[1]) * self.world_yards_per_map_y,
            )
            self.last_position = (float(x), float(y))
            self.reserved_pending_yards = max(0.0, self.reserved_pending_yards - step_yards)
            if (
                self.active_lease_expires_at is not None
                and float(now) >= self.active_lease_expires_at + 0.15
            ):
                self.reserved_pending_yards = 0.0
                self.active_lease_expires_at = None

        if (
            self.cumulative_translation_yards > self.max_total_yards + 1e-9
            or self.net_displacement_yards > self.max_total_yards + 1e-9
        ):
            self.tripped_reason = "bounded_survey_translation_budget_exceeded"
            return self._decision(True, self.tripped_reason)

        if (
            self.motion_events_published > self.max_motion_events
            or self.translation_events_published > self.max_motion_events
        ):
            self.tripped_reason = "bounded_survey_motion_event_budget_exceeded"
            return self._decision(True, self.tripped_reason)

        if in_water is None or surface_class is None or z_class is None:
            self.tripped_reason = "bounded_survey_unknown_live_topology"
            return self._decision(True, self.tripped_reason)
        if in_water is True and surface_class == "dry_paving":
            self.tripped_reason = "bounded_survey_contradictory_topology"
            return self._decision(True, self.tripped_reason)
        if (
            in_water is not self.expected_in_water
            or surface_class != self.expected_surface_class
            or z_class != self.expected_z_class
        ):
            self.tripped_reason = "bounded_survey_topology_mismatch"
            return self._decision(True, self.tripped_reason)

        cross_track_yards = 0.0
        if len(self.route_points) >= 2:
            _, scaled_ct = scaled_polyline_join_distance(
                float(x), float(y), self.route_points, self.scale_x, self.scale_y
            )
            if not math.isfinite(scaled_ct) or scaled_ct > self.corridor_radius:
                self.tripped_reason = "bounded_survey_outside_corridor"
                return self._decision(True, self.tripped_reason)
            max_yards_per_scaled = max(
                self.world_yards_per_map_x / self.scale_x,
                self.world_yards_per_map_y / self.scale_y,
            )
            cross_track_yards = scaled_ct * max_yards_per_scaled

        vetoes = translation_veto_reasons({
            "cross_track_yards": cross_track_yards,
            "current_surface_class": surface_class,
            "current_z_class": z_class,
            "segment_surface_class": self.expected_surface_class,
            "segment_z_class": self.expected_z_class,
            "in_water": in_water,
            "swept_corridor_water_safe": swept_safe,
            "live_topology_unknown": False,
        })
        if vetoes:
            self.tripped_reason = f"bounded_survey_translation_veto:{','.join(vetoes)}"
            return self._decision(True, self.tripped_reason, veto_reasons=vetoes)

        cutoff, stall_reason = self.stall_guard.observe(
            x=float(x),
            y=float(y),
            now=float(now),
            facing_radians=float(facing_radians),
            is_stalled=is_stalled,
        )
        if cutoff:
            self.tripped_reason = f"bounded_survey_stall_or_revisit:{stall_reason}"
            return self._decision(True, self.tripped_reason)

        self._last_observation_passed = True
        self._last_observed_tick_now = float(now)
        self._observed_authenticated_ticks += 1

        if arrived:
            # Independent destination-radius verification: NEVER trust arrived=True alone!
            if len(self.route_points) < 2:
                self.tripped_reason = "bounded_survey_arrived_without_destination_route"
                self._last_observation_passed = False
                return self._decision(True, self.tripped_reason)
            dst_x, dst_y = self.route_points[-1]
            dest_scaled = scaled_route_distance(
                float(x), float(y), dst_x, dst_y, self.scale_x, self.scale_y
            )
            if not math.isfinite(dest_scaled) or dest_scaled > self.arrival_radius + 1e-9:
                self.tripped_reason = "bounded_survey_arrived_outside_destination_radius"
                self._last_observation_passed = False
                return self._decision(True, self.tripped_reason)
            return self._decision(False, None)

        if (
            self.terminal_observation_started_at is not None
            and float(now) - self.terminal_observation_started_at >= self.terminal_observation_window_s
        ):
            self.tripped_reason = "bounded_survey_budget_exhausted_without_arrival"
            self._last_observation_passed = False
            return self._decision(True, self.tripped_reason)

        return self._decision(False, None)

    def terminal_metrics(self, *, terminal_reason: str | None) -> dict[str, Any]:
        return {
            "terminal_reason": terminal_reason,
            "cumulative_translation_yards": self.cumulative_translation_yards,
            "net_displacement_yards": self.net_displacement_yards,
            "motion_events": self.motion_events_published,
            "translation_events": self.translation_events_published,
            "final_topology": dict(self.last_topology),
        }

    def _decision(
        self,
        stop: bool,
        reason: str | None,
        *,
        veto_reasons: tuple[str, ...] = (),
    ) -> MissionTranslationBudgetDecision:
        return MissionTranslationBudgetDecision(
            stop=stop,
            reason=reason,
            cumulative_translation_yards=self.cumulative_translation_yards,
            net_displacement_yards=self.net_displacement_yards,
            motion_events_published=self.motion_events_published,
            translation_events_published=self.translation_events_published,
            veto_reasons=veto_reasons,
            in_terminal_observation=self.is_in_terminal_observation,
        )
