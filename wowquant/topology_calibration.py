"""Offline fallback surface-topology calibration contract (`wowquant.surface-topology-calibration.v1`).

When a WoW client/ghost runtime cannot report live raw water state or world Z
(as empirically proven on Forever 16001 ghost probes where IsSwimming=false,
IsSubmerged=false, and UnitPosition return #3 is placeholder 0 across the open
basin), semantic surface_class/z_class MUST NEVER be fabricated from raw false
booleans, frozen plan.current metadata, or visual labels alone.

Instead, live fallback topology requires the four-way conjunction of:
1. Fresh checksum-authenticated protocol-v9 pixel telemetry (exact protocol 9,
   provenance="vox_pixel_telemetry_v9", map_id=1453, instance_id=0 valid,
   position_valid=true, dead=true, in_combat=false, age_ms <= 500 ms, strictly
   advancing frame & mod-256 sequence with no replay/regression).
2. Containment inside a separately validated, lossless canonical-SHA-256-digested,
   human-labeled non-collinear 2D polygon (with inward boundary inset >= 1 yd)
   or corridor capsule (anisotropic centerline spacing <= 5.0 yd, half-width <= 2.0 yd,
   non-null entry/exit regions, acyclic monotonic DAG).
3. Explicit route/layer continuity and legal DAG transition enforcement (no direct
   water -> dry_paving jumps, no water -> elevated_deck jumps, no cycles or illegal
   re-entry, sticky water latched until verified water -> ramp/dock -> ground_bank).
   Cross-layer multiple candidates ALWAYS fail closed as unknown.
4. Fresh visual-semantic agreement bound to the exact capture/telemetry pair
   (age <= 1,750 ms normal / <= 650 ms stalled). Visual semantics may ONLY veto;
   they NEVER select or promote a region.

All production launch gates remain strictly FALSE until real human-labeled
calibration evidence is collected, digested, reviewed, and explicitly pinned.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
from typing import Any

from wowquant.strict_json import DuplicateJSONKeyError, strict_json_loads

from wowquant.locomotion_planner import (
    STORMWIND_CANONICAL_SCALE,
    STORMWIND_MAP_ID,
    surface_transition_allowed,
    validate_surface_class,
    validate_z_class as validate_semantic_z_class,
)
from wowquant.mlx_vlm_backend import (
    EXTERNAL_SERIAL_VISUAL_MAX_AGE_NS,
    STALLED_RECOVERY_VISUAL_MAX_AGE_NS,
    VISUAL_FUSION_TEXT,
)

CALIBRATION_SCHEMA = "wowquant.surface-topology-calibration.v1"
CALIBRATION_VERSION = 1
CALIBRATED_TOPOLOGY_PROVENANCE = "calibrated_xy_polygon_and_visual_v1"
EXPECTED_INSTANCE_ID = 0
EXPECTED_PROTOCOL_VERSION = 9
EXPECTED_RAW_PROVENANCE = "vox_pixel_telemetry_v9"

CANONICAL_SCALE_X = 1.5
CANONICAL_SCALE_Y = 1.0
CANONICAL_HEADING_OFFSET_RADIANS = 0.0
CANONICAL_WORLD_YARDS_PER_MAP_X = float(STORMWIND_CANONICAL_SCALE[0])  # 1737.5
CANONICAL_WORLD_YARDS_PER_MAP_Y = float(STORMWIND_CANONICAL_SCALE[1])  # 1158.3
SCALE_TOLERANCE = 1e-9

MIN_WITNESS_TELEMETRY_EVENTS = 30
MIN_WITNESS_DECODED_FRAMES = 30
MAX_WITNESS_STATIONARY_DRIFT_YARDS = 0.50
MAX_WITNESS_SEQUENCE_STEP = 16
MAX_WITNESS_FRAME_STEP = 16
MAX_LIVE_SEQUENCE_STEP = 64
MAX_VISUAL_PAIR_FRAME_LAG_NORMAL = 35
MAX_VISUAL_PAIR_FRAME_LAG_STALLED = 13

MIN_POLYGON_WITNESS_COUNT = 3
MIN_POLYGON_MINOR_AXIS_YARDS = 2.0
MAX_VERTEX_TO_WITNESS_HULL_YARDS = 2.0
MIN_POLYGON_BOUNDARY_INSET_YARDS = 1.0
MAX_CAPSULE_WITNESS_SPACING_YARDS = 5.0
MAX_CAPSULE_HALF_WIDTH_YARDS = 2.0
MAX_TRANSITION_ADJACENCY_GAP_YARDS = 1.0
MAX_CAPSULE_BACKWARD_JITTER_YARDS = 1.5
RAMP_EXIT_VISUAL_APPROACH_MAX_YARDS = 6.0

MAX_TELEMETRY_AGE_MS = 500.0
MAX_VISUAL_AGE_MS = EXTERNAL_SERIAL_VISUAL_MAX_AGE_NS / 1_000_000.0  # 1750.0 ms
MAX_STALLED_VISUAL_AGE_MS = STALLED_RECOVERY_VISUAL_MAX_AGE_NS / 1_000_000.0  # 650.0 ms

VALID_LAYERS = frozenset({
    "water_level",
    "ramp_transition",
    "ground_bank",
    "elevated_deck",
})
VALID_REGION_KINDS = frozenset({"polygon", "corridor_capsule"})
ELEVATED_BRIDGE_DECK_Z_CLASSES = frozenset({
    "valley_causeway_deck",
    "bridge_deck",
    "canal_bridge_deck",
})
RAMP_Z_CLASSES = frozenset({"bank_ramp", "canal_dirt_ramp"})
DOCK_Z_CLASSES = frozenset({"dock_level", "canal_dock"})
GROUND_BANK_Z_CLASSES = frozenset({"street_level", "valley_south_bank", "city_paving"})
ALLOWED_LAYER_TRANSITIONS: dict[str, frozenset[str]] = {
    "water_level": frozenset({"water_level", "ramp_transition"}),
    "ramp_transition": frozenset({"ramp_transition", "ground_bank"}),
    "ground_bank": frozenset({"ground_bank", "elevated_deck"}),
    "elevated_deck": frozenset({"elevated_deck", "ground_bank"}),
}
KNOWN_VISUAL_ASSESSMENTS = frozenset(VISUAL_FUSION_TEXT.keys())
DRY_VERIFIED_VISUALS = frozenset({"open_walkable", "low_jumpable_step"})
RAMP_TRAVERSAL_VISUALS = frozenset({"water_exit_visible", "open_walkable", "low_jumpable_step"})

_IDENTIFIER_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{1,127}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_UTC_TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z$")
_FORBIDDEN_LABELER_PLACEHOLDERS = frozenset({
    "auto",
    "bot",
    "fabricated",
    "placeholder",
    "synthetic",
    "unknown",
    "none",
    "null",
    "true",
    "false",
    "llm",
    "model",
    "ai",
    "agent",
    "test",
})

_TOP_LEVEL_KEYS = frozenset({
    "schema_version",
    "calibration_version",
    "calibration_id",
    "client_profile",
    "map_id",
    "instance_id",
    "geometry",
    "evidence_witnesses",
    "regions",
    "allowed_transitions",
})
_GEOMETRY_KEYS = frozenset({
    "scale_x",
    "scale_y",
    "heading_offset_radians",
    "world_yards_per_map_x",
    "world_yards_per_map_y",
})
_WITNESS_KEYS = frozenset({
    "witness_id",
    "capture_jsonl_relpath",
    "capture_jsonl_sha256",
    "telemetry_events",
    "decoded_frames",
    "decode_failures",
    "protocol_version",
    "provenance",
    "map_id",
    "instance_id",
    "dead",
    "in_combat",
    "moving",
    "max_age_ms",
    "first_sequence",
    "last_sequence",
    "x",
    "y",
    "human_surface_class",
    "human_z_class",
    "human_labeled_by",
    "human_labeled_utc",
    "visual_notes",
    "screenshot_relpath",
    "screenshot_sha256",
})
_POLYGON_REGION_KEYS = frozenset({
    "region_id",
    "kind",
    "surface_class",
    "z_class",
    "layer",
    "in_water",
    "supporting_witness_ids",
    "boundary_inset_yards",
    "vertices",
})
_CAPSULE_REGION_KEYS = frozenset({
    "region_id",
    "kind",
    "surface_class",
    "z_class",
    "layer",
    "in_water",
    "supporting_witness_ids",
    "half_width_yards",
    "centerline",
    "entry_region_id",
    "exit_region_id",
})
_POINT_KEYS = frozenset({"x", "y"})
_TRANSITION_KEYS = frozenset({"from_region_id", "to_region_id"})
_WITNESS_TELEMETRY_EVENT_KEYS = frozenset({
    "age_ms", "dead", "event", "facing", "facing_valid", "frame", "health",
    "in_combat", "instance_id", "instance_id_valid", "is_submerged", "is_swimming",
    "map_id", "moving", "position_valid", "sequence", "topology_protocol_version",
    "topology_provenance", "world_z_valid", "x", "y",
})
_WITNESS_SUMMARY_EVENT_KEYS = frozenset({
    "decode_failures", "decoded_frames", "event", "first_sequence", "frames",
    "telemetry_located",
})


class TopologyCalibrationError(ValueError):
    """Raised when a surface-topology calibration artifact fails validation."""


@dataclass(frozen=True)
class CalibrationWitness:
    witness_id: str
    capture_jsonl_relpath: str
    capture_jsonl_sha256: str
    telemetry_events: int
    decoded_frames: int
    decode_failures: int
    protocol_version: int
    provenance: str
    map_id: int
    instance_id: int
    dead: bool
    in_combat: bool
    moving: bool
    max_age_ms: float
    first_sequence: int
    last_sequence: int
    x: float
    y: float
    human_surface_class: str
    human_z_class: str
    human_labeled_by: str
    human_labeled_utc: str
    visual_notes: str
    screenshot_relpath: str
    screenshot_sha256: str


@dataclass(frozen=True)
class CalibrationRegion:
    region_id: str
    kind: str  # "polygon" | "corridor_capsule"
    surface_class: str
    z_class: str
    layer: str
    in_water: bool
    supporting_witness_ids: tuple[str, ...]
    points: tuple[tuple[float, float], ...]  # vertices for polygon, centerline for capsule
    boundary_inset_yards: float | None = None
    half_width_yards: float | None = None
    entry_region_id: str | None = None
    exit_region_id: str | None = None


@dataclass(frozen=True)
class CalibrationTransition:
    from_region_id: str
    to_region_id: str


@dataclass(frozen=True)
class SurfaceTopologyCalibration:
    schema_version: str
    calibration_version: int
    calibration_id: str
    client_profile: str
    map_id: int
    instance_id: int
    scale_x: float
    scale_y: float
    heading_offset_radians: float
    world_yards_per_map_x: float
    world_yards_per_map_y: float
    witnesses: tuple[CalibrationWitness, ...]
    regions: tuple[CalibrationRegion, ...]
    allowed_transitions: tuple[CalibrationTransition, ...]
    canonical_sha256: str

    def region_by_id(self, region_id: str) -> CalibrationRegion | None:
        for region in self.regions:
            if region.region_id == region_id:
                return region
        return None


@dataclass(frozen=True)
class CalibratedTopologyResolution:
    resolved: bool
    reason: str | None
    in_water: bool | None = None
    surface_class: str | None = None
    z_class: str | None = None
    layer: str | None = None
    region_id: str | None = None
    provenance: str = "unknown"
    calibration_id: str | None = None
    calibration_sha256: str | None = None


def _reject_unknown_keys(obj: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(str(k) for k in obj.keys() if k not in allowed)
    if extra:
        raise TopologyCalibrationError(
            f"{context} contains unknown schema keys: {', '.join(extra)}"
        )


def _strict_float(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TopologyCalibrationError(f"{field} must be numeric")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise TopologyCalibrationError(f"{field} must be finite")
    return 0.0 if numeric == 0.0 else numeric


def _strict_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TopologyCalibrationError(f"{field} must be an integer")
    return value


def _strict_bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise TopologyCalibrationError(f"{field} must be boolean")
    return value


def _strict_nonempty_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise TopologyCalibrationError(f"{field} must be a trimmed non-empty string")
    if any(ch in value for ch in ("\n", "\r", "|")):
        raise TopologyCalibrationError(f"{field} contains forbidden delimiter characters")
    return value


def _strict_id(value: Any, field: str) -> str:
    text = _strict_nonempty_str(value, field)
    if not _IDENTIFIER_RE.match(text):
        raise TopologyCalibrationError(f"{field} has invalid identifier format: {text!r}")
    return text


def _strict_sha256(value: Any, field: str) -> str:
    text = _strict_nonempty_str(value, field)
    if not _HEX64_RE.match(text):
        raise TopologyCalibrationError(f"{field} must be a 64-character lowercase SHA-256 hex digest")
    return text


def _strict_utc_timestamp(value: Any, field: str) -> str:
    text = _strict_nonempty_str(value, field)
    if not _UTC_TIMESTAMP_RE.match(text):
        raise TopologyCalibrationError(
            f"{field} must be an ISO-8601 UTC timestamp (YYYY-MM-DDTHH:MM:SS[.ffffff]Z): {text!r}"
        )
    fmt = "%Y-%m-%dT%H:%M:%S.%fZ" if "." in text else "%Y-%m-%dT%H:%M:%SZ"
    try:
        parsed = datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
    except ValueError as error:
        raise TopologyCalibrationError(
            f"{field} is not a valid calendar UTC timestamp: {text!r}"
        ) from error
    if parsed.year < 2020 or parsed.year > 2100:
        raise TopologyCalibrationError(f"{field} year out of valid range: {text!r}")
    return text


def _validate_safe_relpath(relpath: str, field: str) -> Path:
    if relpath.startswith("/") or relpath.startswith("~") or "\\" in relpath or "\x00" in relpath:
        raise TopologyCalibrationError(f"{field} must be a safe relative POSIX path: {relpath!r}")
    parts = Path(relpath).parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise TopologyCalibrationError(f"{field} must not contain traversal segments: {relpath!r}")
    return Path(relpath)


def _fmt_float_lossless(value: float) -> str:
    """Lossless canonical IEEE-754 binary64 encoding (exact bit-for-bit parity with Swift).

    Prevents sub-1e-10 rounding collisions by encoding the exact normalized
    big-endian IEEE-754 double bit pattern.
    """
    normalized = 0.0 if value == 0.0 else float(value)
    return "f64:" + struct.pack(">d", normalized).hex()


def _fmt_opt_float_lossless(value: float | None) -> str:
    return "null" if value is None else _fmt_float_lossless(value)


def _fmt_opt_str(value: str | None) -> str:
    return "null" if value is None else value


def _fmt_bool(value: bool) -> str:
    return "true" if value else "false"


def _to_yards(pt: tuple[float, float], world_x: float, world_y: float) -> tuple[float, float]:
    return (pt[0] * world_x, pt[1] * world_y)


def _point_to_segment_distance_yards(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    vx = bx - ax
    vy = by - ay
    wx = px - ax
    wy = py - ay
    denom = vx * vx + vy * vy
    if denom <= 0.0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / denom))
    proj_x = ax + t * vx
    proj_y = ay + t * vy
    return math.hypot(px - proj_x, py - proj_y)


def _point_in_polygon_yards(px: float, py: float, poly: Sequence[tuple[float, float]]) -> bool:
    n = len(poly)
    if n < 3:
        return False
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        if _point_to_segment_distance_yards(px, py, ax, ay, bx, by) <= 1e-9:
            return True
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / (yj - yi) + xi
        ):
            inside = not inside
        j = i
    return inside


def _distance_to_polygon_boundary_yards(
    px: float, py: float, poly: Sequence[tuple[float, float]]
) -> float:
    n = len(poly)
    best = math.inf
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        d = _point_to_segment_distance_yards(px, py, ax, ay, bx, by)
        if d < best:
            best = d
    return best


def _distance_to_polyline_yards(
    px: float, py: float, line: Sequence[tuple[float, float]]
) -> float:
    best = math.inf
    for i in range(len(line) - 1):
        ax, ay = line[i]
        bx, by = line[i + 1]
        d = _point_to_segment_distance_yards(px, py, ax, ay, bx, by)
        if d < best:
            best = d
    return best


def _polyline_arc_progress_yards(
    px: float, py: float, line: Sequence[tuple[float, float]]
) -> float:
    """Return cumulative arc-length yards along `line` of closest projection to `(px, py)`."""
    best_dist = math.inf
    best_arc = 0.0
    cum = 0.0
    for i in range(len(line) - 1):
        ax, ay = line[i]
        bx, by = line[i + 1]
        vx, vy = bx - ax, by - ay
        seg_len = math.hypot(vx, vy)
        denom = vx * vx + vy * vy
        t = 0.0 if denom <= 0.0 else max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / denom))
        d = math.hypot(px - (ax + t * vx), py - (ay + t * vy))
        if d < best_dist:
            best_dist = d
            best_arc = cum + t * seg_len
        cum += seg_len
    return best_arc


def _cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _on_segment(a: tuple[float, float], b: tuple[float, float], p: tuple[float, float]) -> bool:
    eps = 1e-9
    return (
        min(a[0], b[0]) - eps <= p[0] <= max(a[0], b[0]) + eps
        and min(a[1], b[1]) - eps <= p[1] <= max(a[1], b[1]) + eps
    )


def _segments_intersect(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> bool:
    eps = 1e-12
    o1 = _cross(a1, a2, b1)
    o2 = _cross(a1, a2, b2)
    o3 = _cross(b1, b2, a1)
    o4 = _cross(b1, b2, a2)
    if ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
        (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
    ):
        return True
    if abs(o1) <= eps and _on_segment(a1, a2, b1):
        return True
    if abs(o2) <= eps and _on_segment(a1, a2, b2):
        return True
    if abs(o3) <= eps and _on_segment(b1, b2, a1):
        return True
    if abs(o4) <= eps and _on_segment(b1, b2, a2):
        return True
    return False


def _segment_to_segment_distance_yards(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> float:
    if _segments_intersect(a1, a2, b1, b2):
        return 0.0
    return min(
        _point_to_segment_distance_yards(a1[0], a1[1], b1[0], b1[1], b2[0], b2[1]),
        _point_to_segment_distance_yards(a2[0], a2[1], b1[0], b1[1], b2[0], b2[1]),
        _point_to_segment_distance_yards(b1[0], b1[1], a1[0], a1[1], a2[0], a2[1]),
        _point_to_segment_distance_yards(b2[0], b2[1], a1[0], a1[1], a2[0], a2[1]),
    )


def _polygon_signed_area_yards2(poly: Sequence[tuple[float, float]]) -> float:
    area = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


def _validate_simple_polygon(poly_yd: Sequence[tuple[float, float]], region_id: str) -> None:
    n = len(poly_yd)
    if n < 3:
        raise TopologyCalibrationError(f"polygon region {region_id!r} requires >= 3 vertices")
    for i in range(n):
        ax, ay = poly_yd[i]
        bx, by = poly_yd[(i + 1) % n]
        if math.hypot(bx - ax, by - ay) <= 1e-3:
            raise TopologyCalibrationError(
                f"polygon region {region_id!r} has degenerate/duplicate consecutive vertex at index {i}"
            )
    if abs(_polygon_signed_area_yards2(poly_yd)) <= 1e-3:
        raise TopologyCalibrationError(f"polygon region {region_id!r} has near-zero area")
    for i in range(n):
        a1 = poly_yd[i]
        a2 = poly_yd[(i + 1) % n]
        b2 = poly_yd[(i + 2) % n]
        ux, uy = a2[0] - a1[0], a2[1] - a1[1]
        vx, vy = b2[0] - a2[0], b2[1] - a2[1]
        if abs(ux * vy - uy * vx) <= 1e-9 and (ux * vx + uy * vy) < 0.0:
            raise TopologyCalibrationError(
                f"polygon region {region_id!r} folds back onto itself at vertex {(i + 1) % n}"
            )
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            c1 = poly_yd[j]
            c2 = poly_yd[(j + 1) % n]
            if _segments_intersect(a1, a2, c1, c2):
                raise TopologyCalibrationError(
                    f"polygon region {region_id!r} is self-intersecting between edges {i} and {j}"
                )


def _witness_minor_axis_span_yards(points_yd: Sequence[tuple[float, float]]) -> float:
    n = len(points_yd)
    if n < 3:
        return 0.0
    mx = sum(p[0] for p in points_yd) / n
    my = sum(p[1] for p in points_yd) / n
    cov_xx = sum((p[0] - mx) ** 2 for p in points_yd) / n
    cov_yy = sum((p[1] - my) ** 2 for p in points_yd) / n
    cov_xy = sum((p[0] - mx) * (p[1] - my) for p in points_yd) / n
    theta = 0.5 * math.atan2(2.0 * cov_xy, cov_xx - cov_yy)
    vx = -math.sin(theta)
    vy = math.cos(theta)
    projs = [(p[0] - mx) * vx + (p[1] - my) * vy for p in points_yd]
    return max(projs) - min(projs)


def _convex_hull_yards(points_yd: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    unique = sorted(set((round(p[0], 9), round(p[1], 9)) for p in points_yd))
    if len(unique) <= 2:
        return unique
    lower: list[tuple[float, float]] = []
    for p in unique:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(unique):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _point_to_convex_hull_distance_yards(
    px: float, py: float, hull_yd: Sequence[tuple[float, float]]
) -> float:
    if not hull_yd:
        return math.inf
    if len(hull_yd) == 1:
        return math.hypot(px - hull_yd[0][0], py - hull_yd[0][1])
    if len(hull_yd) == 2:
        return _point_to_segment_distance_yards(
            px, py, hull_yd[0][0], hull_yd[0][1], hull_yd[1][0], hull_yd[1][1]
        )
    if _point_in_polygon_yards(px, py, hull_yd):
        return 0.0
    return _distance_to_polygon_boundary_yards(px, py, hull_yd)


def _polygon_to_segment_distance_yards(
    poly_yd: Sequence[tuple[float, float]],
    a: tuple[float, float],
    b: tuple[float, float],
) -> float:
    if _point_in_polygon_yards(a[0], a[1], poly_yd) or _point_in_polygon_yards(b[0], b[1], poly_yd):
        return 0.0
    best = math.inf
    n = len(poly_yd)
    for i in range(n):
        e1 = poly_yd[i]
        e2 = poly_yd[(i + 1) % n]
        d = _segment_to_segment_distance_yards(e1, e2, a, b)
        if d < best:
            best = d
    return best


def _region_to_region_distance_yards(
    a: CalibrationRegion,
    b: CalibrationRegion,
    world_x: float,
    world_y: float,
) -> float:
    pts_a = [_to_yards(p, world_x, world_y) for p in a.points]
    pts_b = [_to_yards(p, world_x, world_y) for p in b.points]
    if a.kind == "polygon" and b.kind == "polygon":
        for p in pts_a:
            if _point_in_polygon_yards(p[0], p[1], pts_b):
                return 0.0
        for p in pts_b:
            if _point_in_polygon_yards(p[0], p[1], pts_a):
                return 0.0
        best = math.inf
        for i in range(len(pts_a)):
            a1, a2 = pts_a[i], pts_a[(i + 1) % len(pts_a)]
            for j in range(len(pts_b)):
                b1, b2 = pts_b[j], pts_b[(j + 1) % len(pts_b)]
                d = _segment_to_segment_distance_yards(a1, a2, b1, b2)
                if d < best:
                    best = d
        return best
    if a.kind == "polygon" and b.kind == "corridor_capsule":
        best = math.inf
        for j in range(len(pts_b) - 1):
            d = _polygon_to_segment_distance_yards(pts_a, pts_b[j], pts_b[j + 1])
            if d < best:
                best = d
        return max(0.0, best - float(b.half_width_yards or 0.0))
    if a.kind == "corridor_capsule" and b.kind == "polygon":
        return _region_to_region_distance_yards(b, a, world_x, world_y)
    best = math.inf
    for i in range(len(pts_a) - 1):
        for j in range(len(pts_b) - 1):
            d = _segment_to_segment_distance_yards(pts_a[i], pts_a[i + 1], pts_b[j], pts_b[j + 1])
            if d < best:
                best = d
    return max(0.0, best - float(a.half_width_yards or 0.0) - float(b.half_width_yards or 0.0))


def _same_layer_regions_overlap(
    a: CalibrationRegion,
    b: CalibrationRegion,
    world_x: float,
    world_y: float,
) -> bool:
    pts_a = [_to_yards(p, world_x, world_y) for p in a.points]
    pts_b = [_to_yards(p, world_x, world_y) for p in b.points]
    if a.kind == "polygon" and b.kind == "polygon":
        for i in range(len(pts_a)):
            a1, a2 = pts_a[i], pts_a[(i + 1) % len(pts_a)]
            mid = (0.5 * (a1[0] + a2[0]), 0.5 * (a1[1] + a2[1]))
            if _point_in_polygon_yards(a1[0], a1[1], pts_b) or _point_in_polygon_yards(mid[0], mid[1], pts_b):
                return True
        for j in range(len(pts_b)):
            b1, b2 = pts_b[j], pts_b[(j + 1) % len(pts_b)]
            mid = (0.5 * (b1[0] + b2[0]), 0.5 * (b1[1] + b2[1]))
            if _point_in_polygon_yards(b1[0], b1[1], pts_a) or _point_in_polygon_yards(mid[0], mid[1], pts_a):
                return True
        for i in range(len(pts_a)):
            a1, a2 = pts_a[i], pts_a[(i + 1) % len(pts_a)]
            for j in range(len(pts_b)):
                b1, b2 = pts_b[j], pts_b[(j + 1) % len(pts_b)]
                if _segments_intersect(a1, a2, b1, b2):
                    return True
        return False
    if a.kind == "polygon" and b.kind == "corridor_capsule":
        hw = float(b.half_width_yards or 0.0)
        for j in range(len(pts_b) - 1):
            if _polygon_to_segment_distance_yards(pts_a, pts_b[j], pts_b[j + 1]) <= hw - 1e-6:
                return True
        return False
    if a.kind == "corridor_capsule" and b.kind == "polygon":
        return _same_layer_regions_overlap(b, a, world_x, world_y)
    hw_sum = float(a.half_width_yards or 0.0) + float(b.half_width_yards or 0.0)
    for i in range(len(pts_a) - 1):
        for j in range(len(pts_b) - 1):
            if _segment_to_segment_distance_yards(pts_a[i], pts_a[i + 1], pts_b[j], pts_b[j + 1]) <= hw_sum - 1e-6:
                return True
    return False


def _point_distance_to_region_yards(
    px: float, py: float, region: CalibrationRegion, world_x: float, world_y: float
) -> float:
    pts = [_to_yards(p, world_x, world_y) for p in region.points]
    if region.kind == "polygon":
        if _point_in_polygon_yards(px, py, pts):
            return 0.0
        return _distance_to_polygon_boundary_yards(px, py, pts)
    return max(0.0, _distance_to_polyline_yards(px, py, pts) - float(region.half_width_yards or 0.0))


def _region_contains_point(
    px: float, py: float, region: CalibrationRegion, world_x: float, world_y: float
) -> bool:
    pts = [_to_yards(p, world_x, world_y) for p in region.points]
    if region.kind == "polygon":
        inset = float(region.boundary_inset_yards or 0.0)
        return (
            _point_in_polygon_yards(px, py, pts)
            and _distance_to_polygon_boundary_yards(px, py, pts) >= inset - 1e-9
        )
    hw = float(region.half_width_yards or 0.0)
    return _distance_to_polyline_yards(px, py, pts) <= hw + 1e-9


def _validate_layer_and_surface(
    *, layer: str, surface_class: str, z_class: str, in_water: bool, region_id: str
) -> None:
    if layer not in VALID_LAYERS:
        raise TopologyCalibrationError(
            f"region {region_id!r} layer must be one of {sorted(VALID_LAYERS)}, got {layer!r}"
        )
    if layer == "water_level":
        if surface_class != "water" or z_class != "moat_water" or in_water is not True:
            raise TopologyCalibrationError(
                f"region {region_id!r} layer='water_level' requires water/moat_water and in_water=true"
            )
    elif layer == "ramp_transition":
        if (
            surface_class not in {"dock", "ramp"}
            or (surface_class == "ramp" and z_class not in RAMP_Z_CLASSES)
            or (surface_class == "dock" and z_class not in DOCK_Z_CLASSES)
            or in_water is not False
        ):
            raise TopologyCalibrationError(
                f"region {region_id!r} layer='ramp_transition' requires dock/ramp with a canonical ramp z_class and in_water=false"
            )
    elif layer == "ground_bank":
        if (
            surface_class != "dry_paving"
            or z_class not in GROUND_BANK_Z_CLASSES
            or in_water is not False
        ):
            raise TopologyCalibrationError(
                f"region {region_id!r} layer='ground_bank' requires dry_paving with a canonical ground z_class and in_water=false"
            )
    elif layer == "elevated_deck":
        if (
            surface_class != "dry_paving"
            or z_class not in ELEVATED_BRIDGE_DECK_Z_CLASSES
            or in_water is not False
        ):
            raise TopologyCalibrationError(
                f"region {region_id!r} layer='elevated_deck' requires dry_paving with a canonical elevated deck z_class and in_water=false"
            )


def _validate_transition_legality(
    src: CalibrationRegion, dst: CalibrationRegion
) -> None:
    if src.region_id == dst.region_id:
        raise TopologyCalibrationError(
            f"self-transition {src.region_id!r}->{dst.region_id!r} is redundant/forbidden"
        )
    if src.layer == "water_level" and dst.layer in {"ground_bank", "elevated_deck"}:
        raise TopologyCalibrationError(
            f"illegal direct water->dry transition {src.region_id!r} ({src.layer}) -> {dst.region_id!r} ({dst.layer}); "
            "must traverse an explicit ramp_transition region"
        )
    if src.layer in {"ground_bank", "elevated_deck"} and dst.layer == "water_level":
        raise TopologyCalibrationError(
            f"direct dry->water transition is forbidden: {src.region_id!r}->{dst.region_id!r}"
        )
    if dst.layer not in ALLOWED_LAYER_TRANSITIONS.get(src.layer, frozenset()):
        raise TopologyCalibrationError(
            f"disallowed non-monotonic layer transition {src.region_id!r} ({src.layer}) -> "
            f"{dst.region_id!r} ({dst.layer})"
        )
    ok, reason = surface_transition_allowed(
        src.surface_class,
        src.z_class,
        dst.surface_class,
        dst.z_class,
        require_exact_join_match=False,
    )
    if not ok:
        raise TopologyCalibrationError(
            f"illegal transition {src.region_id!r}->{dst.region_id!r}: {reason}"
        )


def _validate_acyclic_graph(
    region_ids: Sequence[str],
    transitions: Sequence[CalibrationTransition],
) -> None:
    indegree: dict[str, int] = {rid: 0 for rid in region_ids}
    adj: dict[str, list[str]] = {rid: [] for rid in region_ids}
    for tr in transitions:
        adj[tr.from_region_id].append(tr.to_region_id)
        indegree[tr.to_region_id] += 1
    queue = deque(rid for rid in region_ids if indegree[rid] == 0)
    visited = 0
    while queue:
        node = queue.popleft()
        visited += 1
        for nxt in adj[node]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
    if visited != len(region_ids):
        raise TopologyCalibrationError(
            "allowed_transitions contains a directed cycle/re-entry inconsistent with monotonic progression"
        )


def _validate_rooted_route_graph(
    regions: Sequence[CalibrationRegion],
    transitions: Sequence[CalibrationTransition],
) -> str:
    """Require one water root with every calibrated region reachable from it."""

    region_by_id = {region.region_id: region for region in regions}
    incoming: dict[str, int] = {region.region_id: 0 for region in regions}
    outgoing: dict[str, list[str]] = {region.region_id: [] for region in regions}
    for transition in transitions:
        incoming[transition.to_region_id] += 1
        outgoing[transition.from_region_id].append(transition.to_region_id)
    roots = sorted(region_id for region_id, count in incoming.items() if count == 0)
    if len(roots) != 1:
        raise TopologyCalibrationError(
            "allowed_transitions must form one rooted route-continuity DAG; "
            f"found {len(roots)} roots: {roots}"
        )
    root_id = roots[0]
    root = region_by_id[root_id]
    if (
        root.layer != "water_level"
        or root.in_water is not True
        or root.surface_class != "water"
        or root.z_class != "moat_water"
    ):
        raise TopologyCalibrationError(
            "route-continuity DAG root must be authenticated water/moat_water on water_level"
        )
    reached: set[str] = set()
    queue = deque([root_id])
    while queue:
        region_id = queue.popleft()
        if region_id in reached:
            continue
        reached.add(region_id)
        queue.extend(outgoing[region_id])
    missing = sorted(set(region_by_id) - reached)
    if missing:
        raise TopologyCalibrationError(
            "allowed_transitions contains disconnected/unreachable calibrated regions: "
            + ", ".join(missing)
        )
    return root_id


def _read_regular_file_under_pinned_root(
    root: Path, relpath: Path, label: str
) -> tuple[bytes, Path]:
    expanded_root = root.expanduser()
    if os.path.islink(expanded_root):
        raise TopologyCalibrationError(f"evidence_root must not be a symlink: {expanded_root}")
    try:
        root_st = os.lstat(expanded_root)
    except OSError as error:
        raise TopologyCalibrationError(f"evidence_root does not exist: {expanded_root}") from error
    if not stat.S_ISDIR(root_st.st_mode):
        raise TopologyCalibrationError(f"evidence_root must be a directory: {expanded_root}")
    root_real = expanded_root.resolve()

    cur = root_real
    parts = relpath.parts
    for idx, part in enumerate(parts):
        cur = cur / part
        try:
            st = os.lstat(cur)
        except OSError as error:
            raise TopologyCalibrationError(
                f"evidence path missing for {label}: {cur}"
            ) from error
        if stat.S_ISLNK(st.st_mode):
            raise TopologyCalibrationError(
                f"evidence path for {label} contains symlink component {part!r}: {cur}"
            )
        if idx < len(parts) - 1:
            if not stat.S_ISDIR(st.st_mode):
                raise TopologyCalibrationError(
                    f"evidence parent component for {label} is not a directory: {cur}"
                )
        else:
            if not stat.S_ISREG(st.st_mode):
                raise TopologyCalibrationError(
                    f"evidence file for {label} must be a regular file: {cur}"
                )

    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(cur, open_flags)
    except OSError as error:
        raise TopologyCalibrationError(
            f"cannot safely open evidence file for {label} without following symlinks: {cur}"
        ) from error
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise TopologyCalibrationError(
                f"opened evidence descriptor for {label} is not a regular file: {cur}"
            )
        resolved = cur.resolve()
        try:
            resolved.relative_to(root_real)
        except ValueError as error:
            raise TopologyCalibrationError(
                f"evidence file for {label} escapes evidence_root: {cur}"
            ) from error
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks), resolved
    finally:
        os.close(fd)


def _read_regular_artifact_file(path: Path, evidence_root: Path | None) -> bytes:
    candidate = Path(path).expanduser()
    if os.path.islink(candidate):
        raise TopologyCalibrationError(f"calibration artifact must not be a symlink: {candidate}")
    if evidence_root is not None:
        exp_root = evidence_root.expanduser()
        if os.path.islink(exp_root):
            raise TopologyCalibrationError(f"evidence_root must not be a symlink: {exp_root}")
        # If the artifact lies lexically under evidence_root, enforce zero parent symlinks under root.
        try:
            rel_to_root = candidate.absolute().relative_to(exp_root.absolute())
        except ValueError:
            rel_to_root = None
        if rel_to_root is not None:
            data, _ = _read_regular_file_under_pinned_root(exp_root, rel_to_root, "calibration_artifact")
            return data
    # Walk lexical parent directories rejecting non-system parent symlinks.
    abs_path = candidate.absolute()
    prefix = Path(abs_path.anchor)
    for part in abs_path.parts[1:]:
        prefix = prefix / part
        if os.path.islink(prefix):
            if str(prefix) in {"/var", "/tmp", "/etc"}:
                continue
            raise TopologyCalibrationError(
                f"calibration artifact path contains symlink component {part!r}: {prefix}"
            )
    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(abs_path, open_flags)
    except OSError as error:
        raise TopologyCalibrationError(
            f"cannot safely open calibration artifact {abs_path}: {error}"
        ) from error
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise TopologyCalibrationError(
                f"calibration artifact must be a regular file: {abs_path}"
            )
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _verify_witness_files(
    witness: CalibrationWitness,
    evidence_root: Path,
    *,
    world_x: float,
    world_y: float,
) -> tuple[Path, Path]:
    jsonl_rel = _validate_safe_relpath(witness.capture_jsonl_relpath, "capture_jsonl_relpath")
    raw_bytes, resolved_jsonl = _read_regular_file_under_pinned_root(
        evidence_root, jsonl_rel, f"witness {witness.witness_id!r} capture JSONL"
    )
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != witness.capture_jsonl_sha256:
        raise TopologyCalibrationError(
            f"witness {witness.witness_id!r} capture JSONL SHA-256 mismatch: "
            f"got {actual_sha}, expected {witness.capture_jsonl_sha256}"
        )
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as error:
        raise TopologyCalibrationError(
            f"witness {witness.witness_id!r} capture JSONL is not valid UTF-8"
        ) from error

    telem_rows: list[dict[str, Any]] = []
    summary_row: dict[str, Any] | None = None
    nonempty_lines = [(idx, line) for idx, line in enumerate(text.splitlines()) if line.strip()]
    for nonempty_index, (idx, line) in enumerate(nonempty_lines):
        try:
            row = strict_json_loads(line)
        except (json.JSONDecodeError, DuplicateJSONKeyError) as error:
            raise TopologyCalibrationError(
                f"witness {witness.witness_id!r} malformed JSONL line {idx + 1}: {error}"
            ) from error
        if not isinstance(row, dict):
            raise TopologyCalibrationError(
                f"witness {witness.witness_id!r} JSONL line {idx + 1} must be an object"
            )
        ev = row.get("event")
        if ev == "telemetry":
            _reject_unknown_keys(
                row, _WITNESS_TELEMETRY_EVENT_KEYS,
                f"witness {witness.witness_id!r} telemetry JSONL line {idx + 1}",
            )
            if nonempty_index == len(nonempty_lines) - 1:
                raise TopologyCalibrationError(
                    f"witness {witness.witness_id!r} capture JSONL must end with exactly one summary event"
                )
            telem_rows.append(row)
        elif ev == "summary":
            _reject_unknown_keys(
                row, _WITNESS_SUMMARY_EVENT_KEYS,
                f"witness {witness.witness_id!r} summary JSONL line {idx + 1}",
            )
            if summary_row is not None or nonempty_index != len(nonempty_lines) - 1:
                raise TopologyCalibrationError(
                    f"witness {witness.witness_id!r} capture JSONL requires exactly one final summary event"
                )
            summary_row = row
        else:
            raise TopologyCalibrationError(
                f"witness {witness.witness_id!r} capture JSONL line {idx + 1} has unknown event {ev!r}"
            )

    if summary_row is None:
        raise TopologyCalibrationError(
            f"witness {witness.witness_id!r} capture JSONL missing summary event"
        )
    decode_failures = summary_row.get("decode_failures")
    if type(decode_failures) is not int or decode_failures != 0:
        raise TopologyCalibrationError(
            f"witness {witness.witness_id!r} capture JSONL had invalid or non-zero decode_failures"
        )
    if summary_row.get("telemetry_located") is not True:
        raise TopologyCalibrationError(
            f"witness {witness.witness_id!r} capture JSONL telemetry_located != true"
        )
    summary_frames = _strict_int(
        summary_row.get("frames"), f"witness[{witness.witness_id}].summary.frames"
    )
    summary_decoded = summary_row.get("decoded_frames")
    if (
        isinstance(summary_decoded, bool)
        or not isinstance(summary_decoded, int)
        or summary_decoded < MIN_WITNESS_DECODED_FRAMES
        or summary_decoded != witness.decoded_frames
    ):
        raise TopologyCalibrationError(
            f"witness {witness.witness_id!r} decoded_frames mismatch or below minimum "
            f"({summary_decoded} vs {witness.decoded_frames})"
        )
    if len(telem_rows) < MIN_WITNESS_TELEMETRY_EVENTS or len(telem_rows) != witness.telemetry_events:
        raise TopologyCalibrationError(
            f"witness {witness.witness_id!r} telemetry_events mismatch or below minimum "
            f"({len(telem_rows)} vs declared {witness.telemetry_events})"
        )
    if summary_decoded < len(telem_rows):
        raise TopologyCalibrationError(
            f"witness {witness.witness_id!r} decoded_frames ({summary_decoded}) < telemetry_events ({len(telem_rows)})"
        )
    if summary_frames != summary_decoded:
        raise TopologyCalibrationError(
            f"witness {witness.witness_id!r} summary.frames ({summary_frames}) != decoded_frames ({summary_decoded})"
        )
    sum_first_seq = summary_row.get("first_sequence")
    if isinstance(sum_first_seq, bool) or type(sum_first_seq) is not int or sum_first_seq != witness.first_sequence:
        raise TopologyCalibrationError(
            f"witness {witness.witness_id!r} summary.first_sequence ({sum_first_seq}) != {witness.first_sequence}"
        )

    prev_frame: int | None = None
    prev_seq: int | None = None
    for row_idx, row in enumerate(telem_rows):
        row_map_id = row.get("map_id")
        row_instance_id = row.get("instance_id")
        row_protocol_version = row.get("topology_protocol_version")
        if (
            type(row_map_id) is not int
            or row_map_id != witness.map_id
            or type(row_instance_id) is not int
            or row_instance_id != witness.instance_id
            or row.get("instance_id_valid") is not True
            or row.get("position_valid") is not True
            or row.get("dead") is not True
            or row.get("in_combat") is not False
            or row.get("moving") is not False
            or type(row_protocol_version) is not int
            or row_protocol_version != EXPECTED_PROTOCOL_VERSION
            or row.get("topology_provenance") != EXPECTED_RAW_PROVENANCE
            or row.get("facing_valid") is not True
            or row.get("is_swimming") is not False
            or row.get("is_submerged") is not False
            or row.get("world_z_valid") is not False
        ):
            raise TopologyCalibrationError(
                f"witness {witness.witness_id!r} telemetry row {row_idx} failed authenticated v9 / ghost / stationary check"
            )
        age_ms = _strict_float(row.get("age_ms"), f"witness[{witness.witness_id}].row[{row_idx}].age_ms")
        _strict_float(row.get("facing"), f"witness[{witness.witness_id}].row[{row_idx}].facing")
        _strict_float(row.get("health"), f"witness[{witness.witness_id}].row[{row_idx}].health")
        if age_ms < 0.0 or age_ms > MAX_TELEMETRY_AGE_MS or age_ms > witness.max_age_ms + 1e-9:
            raise TopologyCalibrationError(
                f"witness {witness.witness_id!r} row {row_idx} age_ms={age_ms:.3f} exceeds bound "
                f"(declared max_age_ms={witness.max_age_ms:.3f}, ceiling={MAX_TELEMETRY_AGE_MS:.1f})"
            )
        frame = _strict_int(row.get("frame"), f"witness[{witness.witness_id}].row[{row_idx}].frame")
        seq = _strict_int(row.get("sequence"), f"witness[{witness.witness_id}].row[{row_idx}].sequence")
        if frame <= 0 or not (0 <= seq <= 255):
            raise TopologyCalibrationError(
                f"witness {witness.witness_id!r} row {row_idx} has invalid frame={frame} or sequence={seq}"
            )
        if prev_frame is not None:
            frame_step = frame - prev_frame
            if frame_step < 1 or frame_step > MAX_WITNESS_FRAME_STEP:
                raise TopologyCalibrationError(
                    f"witness {witness.witness_id!r} non-contiguous/replayed frame step "
                    f"{prev_frame}->{frame} (allowed 1..{MAX_WITNESS_FRAME_STEP})"
                )
        if prev_seq is not None:
            seq_delta = (seq - prev_seq) & 0xFF
            if seq_delta < 1 or seq_delta > MAX_WITNESS_SEQUENCE_STEP:
                raise TopologyCalibrationError(
                    f"witness {witness.witness_id!r} replayed/regressed/gapped sequence step "
                    f"{prev_seq}->{seq} (mod-256 delta={seq_delta}, allowed 1..{MAX_WITNESS_SEQUENCE_STEP})"
                )
        prev_frame = frame
        prev_seq = seq

        rx = _strict_float(row.get("x"), f"witness[{witness.witness_id}].row[{row_idx}].x")
        ry = _strict_float(row.get("y"), f"witness[{witness.witness_id}].row[{row_idx}].y")
        drift_yd = math.hypot((rx - witness.x) * world_x, (ry - witness.y) * world_y)
        if drift_yd > MAX_WITNESS_STATIONARY_DRIFT_YARDS + 1e-9:
            raise TopologyCalibrationError(
                f"witness {witness.witness_id!r} row {row_idx} anisotropic drift {drift_yd:.3f} yd "
                f"exceeds stationary limit {MAX_WITNESS_STATIONARY_DRIFT_YARDS:.2f} yd"
            )

    if telem_rows[0]["sequence"] != witness.first_sequence:
        raise TopologyCalibrationError(
            f"witness {witness.witness_id!r} first telemetry sequence {telem_rows[0]['sequence']} "
            f"!= declared first_sequence {witness.first_sequence}"
        )
    if telem_rows[-1]["sequence"] != witness.last_sequence:
        raise TopologyCalibrationError(
            f"witness {witness.witness_id!r} last telemetry sequence {telem_rows[-1]['sequence']} "
            f"!= declared last_sequence {witness.last_sequence}"
        )

    shot_rel = _validate_safe_relpath(witness.screenshot_relpath, "screenshot_relpath")
    shot_bytes, resolved_shot = _read_regular_file_under_pinned_root(
        evidence_root, shot_rel, f"witness {witness.witness_id!r} screenshot"
    )
    actual_shot_sha = hashlib.sha256(shot_bytes).hexdigest()
    if actual_shot_sha != witness.screenshot_sha256:
        raise TopologyCalibrationError(
            f"witness {witness.witness_id!r} screenshot SHA-256 mismatch: "
            f"got {actual_shot_sha}, expected {witness.screenshot_sha256}"
        )
    return resolved_jsonl, resolved_shot


def calibration_canonical_payload(
    *,
    schema_version: str,
    calibration_version: int,
    calibration_id: str,
    client_profile: str,
    map_id: int,
    instance_id: int,
    scale_x: float,
    scale_y: float,
    heading_offset_radians: float,
    world_yards_per_map_x: float,
    world_yards_per_map_y: float,
    witnesses: Sequence[CalibrationWitness],
    regions: Sequence[CalibrationRegion],
    allowed_transitions: Sequence[CalibrationTransition],
) -> str:
    """Serialize complete provenance and geometry into a lossless cross-language canonical payload.

    Uses exact big-endian IEEE-754 binary64 hex (`f64:<16-hex>`) for every floating-point
    field so Python and Swift (`CalibratedTopologyArtifact.canonicalPayload()`) compute
    bit-identical SHA-256 digests with zero sub-1e-10 rounding collisions.
    """
    lines: list[str] = [
        f"schema_version={schema_version}",
        f"calibration_version={calibration_version}",
        f"calibration_id={calibration_id}",
        f"client_profile={client_profile}",
        f"map_id={map_id}",
        f"instance_id={instance_id}",
        (
            "scale="
            f"{_fmt_float_lossless(scale_x)},"
            f"{_fmt_float_lossless(scale_y)},"
            f"{_fmt_float_lossless(heading_offset_radians)},"
            f"{_fmt_float_lossless(world_yards_per_map_x)},"
            f"{_fmt_float_lossless(world_yards_per_map_y)}"
        ),
    ]
    for idx, w in enumerate(witnesses):
        lines.append(
            f"witness[{idx}]="
            f"{w.witness_id}|"
            f"{w.capture_jsonl_relpath}|"
            f"{w.capture_jsonl_sha256}|"
            f"{w.telemetry_events}|"
            f"{w.decoded_frames}|"
            f"{w.decode_failures}|"
            f"{w.protocol_version}|"
            f"{w.provenance}|"
            f"{w.map_id}|"
            f"{w.instance_id}|"
            f"{_fmt_bool(w.dead)}|"
            f"{_fmt_bool(w.in_combat)}|"
            f"{_fmt_bool(w.moving)}|"
            f"{_fmt_float_lossless(w.max_age_ms)}|"
            f"{w.first_sequence}|"
            f"{w.last_sequence}|"
            f"{_fmt_float_lossless(w.x)}|"
            f"{_fmt_float_lossless(w.y)}|"
            f"{w.human_surface_class}|"
            f"{w.human_z_class}|"
            f"{w.human_labeled_by}|"
            f"{w.human_labeled_utc}|"
            f"{w.visual_notes}|"
            f"{w.screenshot_relpath}|"
            f"{w.screenshot_sha256}"
        )
    for idx, r in enumerate(regions):
        encoded_pts = ";".join(
            f"{_fmt_float_lossless(p[0])},{_fmt_float_lossless(p[1])}" for p in r.points
        )
        lines.append(
            f"region[{idx}]="
            f"{r.region_id}|"
            f"{r.kind}|"
            f"{r.surface_class}|"
            f"{r.z_class}|"
            f"{r.layer}|"
            f"{_fmt_bool(r.in_water)}|"
            f"{_fmt_opt_float_lossless(r.boundary_inset_yards)}|"
            f"{_fmt_opt_float_lossless(r.half_width_yards)}|"
            f"{_fmt_opt_str(r.entry_region_id)}|"
            f"{_fmt_opt_str(r.exit_region_id)}|"
            f"{','.join(r.supporting_witness_ids)}|"
            f"{encoded_pts}"
        )
    for idx, tr in enumerate(allowed_transitions):
        lines.append(f"transition[{idx}]={tr.from_region_id}->{tr.to_region_id}")
    return "\n".join(lines) + "\n"


def recompute_calibration_sha256(artifact: SurfaceTopologyCalibration) -> str:
    """Recompute the canonical SHA-256 directly from an artifact's fields (never trusting cached/caller SHA)."""
    payload = calibration_canonical_payload(
        schema_version=artifact.schema_version,
        calibration_version=artifact.calibration_version,
        calibration_id=artifact.calibration_id,
        client_profile=artifact.client_profile,
        map_id=artifact.map_id,
        instance_id=artifact.instance_id,
        scale_x=artifact.scale_x,
        scale_y=artifact.scale_y,
        heading_offset_radians=artifact.heading_offset_radians,
        world_yards_per_map_x=artifact.world_yards_per_map_x,
        world_yards_per_map_y=artifact.world_yards_per_map_y,
        witnesses=artifact.witnesses,
        regions=artifact.regions,
        allowed_transitions=artifact.allowed_transitions,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_surface_topology_calibration(
    raw: Mapping[str, Any],
    *,
    evidence_root: Path | None = None,
    verify_evidence_files: bool = True,
    expected_sha256: str | None = None,
) -> SurfaceTopologyCalibration:
    """Strictly validate a `wowquant.surface-topology-calibration.v1` payload."""
    if not isinstance(raw, Mapping):
        raise TopologyCalibrationError("calibration artifact must be a JSON object")
    _reject_unknown_keys(raw, _TOP_LEVEL_KEYS, "calibration artifact")

    schema_version = _strict_nonempty_str(raw.get("schema_version"), "schema_version")
    if schema_version != CALIBRATION_SCHEMA:
        raise TopologyCalibrationError(
            f"calibration schema_version must equal {CALIBRATION_SCHEMA!r}, got {schema_version!r}"
        )
    calibration_version = _strict_int(raw.get("calibration_version"), "calibration_version")
    if calibration_version != CALIBRATION_VERSION:
        raise TopologyCalibrationError(
            f"calibration_version must equal {CALIBRATION_VERSION}, got {calibration_version}"
        )
    calibration_id = _strict_id(raw.get("calibration_id"), "calibration_id")
    client_profile = _strict_nonempty_str(raw.get("client_profile"), "client_profile")

    map_id = _strict_int(raw.get("map_id"), "map_id")
    if map_id != STORMWIND_MAP_ID:
        raise TopologyCalibrationError(
            f"Stormwind calibration requires map_id={STORMWIND_MAP_ID}, got {map_id}"
        )
    instance_id = _strict_int(raw.get("instance_id"), "instance_id")
    if instance_id != EXPECTED_INSTANCE_ID:
        raise TopologyCalibrationError(
            f"Stormwind calibration requires instance_id={EXPECTED_INSTANCE_ID}, got {instance_id}"
        )

    geom = raw.get("geometry")
    if not isinstance(geom, Mapping):
        raise TopologyCalibrationError("calibration artifact missing geometry object")
    _reject_unknown_keys(geom, _GEOMETRY_KEYS, "geometry")
    scale_x = _strict_float(geom.get("scale_x"), "geometry.scale_x")
    scale_y = _strict_float(geom.get("scale_y"), "geometry.scale_y")
    heading_offset = _strict_float(
        geom.get("heading_offset_radians"), "geometry.heading_offset_radians"
    )
    world_x = _strict_float(geom.get("world_yards_per_map_x"), "geometry.world_yards_per_map_x")
    world_y = _strict_float(geom.get("world_yards_per_map_y"), "geometry.world_yards_per_map_y")

    if (
        abs(scale_x - CANONICAL_SCALE_X) > SCALE_TOLERANCE
        or abs(scale_y - CANONICAL_SCALE_Y) > SCALE_TOLERANCE
        or abs(heading_offset - CANONICAL_HEADING_OFFSET_RADIANS) > SCALE_TOLERANCE
        or abs(world_x - CANONICAL_WORLD_YARDS_PER_MAP_X) > SCALE_TOLERANCE
        or abs(world_y - CANONICAL_WORLD_YARDS_PER_MAP_Y) > SCALE_TOLERANCE
    ):
        raise TopologyCalibrationError(
            "calibration geometry must match canonical map-1453 scale "
            f"(scale_x={CANONICAL_SCALE_X}, scale_y={CANONICAL_SCALE_Y}, "
            f"heading_offset=0.0, world={CANONICAL_WORLD_YARDS_PER_MAP_X}x{CANONICAL_WORLD_YARDS_PER_MAP_Y})"
        )

    raw_witnesses = raw.get("evidence_witnesses")
    if (
        not isinstance(raw_witnesses, Sequence)
        or isinstance(raw_witnesses, (str, bytes))
        or len(raw_witnesses) == 0
    ):
        raise TopologyCalibrationError("calibration artifact requires non-empty evidence_witnesses")

    witnesses: list[CalibrationWitness] = []
    witness_by_id: dict[str, CalibrationWitness] = {}
    seen_jsonl_rels: set[str] = set()
    seen_jsonl_shas: set[str] = set()
    seen_jsonl_paths: set[Path] = set()
    seen_shot_rels: set[str] = set()
    seen_shot_shas: set[str] = set()
    seen_shot_paths: set[Path] = set()

    for idx, entry in enumerate(raw_witnesses):
        if not isinstance(entry, Mapping):
            raise TopologyCalibrationError(f"evidence_witnesses[{idx}] must be an object")
        _reject_unknown_keys(entry, _WITNESS_KEYS, f"evidence_witnesses[{idx}]")

        wid = _strict_id(entry.get("witness_id"), f"evidence_witnesses[{idx}].witness_id")
        if wid in witness_by_id:
            raise TopologyCalibrationError(f"duplicate witness_id {wid!r}")
        relpath = _strict_nonempty_str(
            entry.get("capture_jsonl_relpath"), f"evidence_witnesses[{idx}].capture_jsonl_relpath"
        )
        _validate_safe_relpath(relpath, f"evidence_witnesses[{idx}].capture_jsonl_relpath")
        jsonl_sha = _strict_sha256(
            entry.get("capture_jsonl_sha256"), f"evidence_witnesses[{idx}].capture_jsonl_sha256"
        )
        if relpath in seen_jsonl_rels or jsonl_sha in seen_jsonl_shas:
            raise TopologyCalibrationError(
                f"duplicate evidence capture file reuse detected on witness {wid!r}"
            )
        seen_jsonl_rels.add(relpath)
        seen_jsonl_shas.add(jsonl_sha)

        telemetry_events = _strict_int(
            entry.get("telemetry_events"), f"evidence_witnesses[{idx}].telemetry_events"
        )
        if telemetry_events < MIN_WITNESS_TELEMETRY_EVENTS:
            raise TopologyCalibrationError(
                f"witness {wid!r} telemetry_events={telemetry_events} < minimum {MIN_WITNESS_TELEMETRY_EVENTS}"
            )
        decoded_frames = _strict_int(
            entry.get("decoded_frames"), f"evidence_witnesses[{idx}].decoded_frames"
        )
        if decoded_frames < MIN_WITNESS_DECODED_FRAMES or decoded_frames < telemetry_events:
            raise TopologyCalibrationError(
                f"witness {wid!r} decoded_frames={decoded_frames} invalid (min {MIN_WITNESS_DECODED_FRAMES}, >= telemetry_events {telemetry_events})"
            )
        decode_failures = _strict_int(
            entry.get("decode_failures"), f"evidence_witnesses[{idx}].decode_failures"
        )
        if decode_failures != 0:
            raise TopologyCalibrationError(
                f"witness {wid!r} decode_failures must be 0, got {decode_failures}"
            )
        proto_ver = _strict_int(
            entry.get("protocol_version"), f"evidence_witnesses[{idx}].protocol_version"
        )
        if proto_ver != EXPECTED_PROTOCOL_VERSION:
            raise TopologyCalibrationError(
                f"witness {wid!r} protocol_version must equal {EXPECTED_PROTOCOL_VERSION}, got {proto_ver}"
            )
        prov = _strict_nonempty_str(
            entry.get("provenance"), f"evidence_witnesses[{idx}].provenance"
        )
        if prov != EXPECTED_RAW_PROVENANCE:
            raise TopologyCalibrationError(
                f"witness {wid!r} provenance must equal {EXPECTED_RAW_PROVENANCE!r}, got {prov!r}"
            )
        w_map = _strict_int(entry.get("map_id"), f"evidence_witnesses[{idx}].map_id")
        w_inst = _strict_int(entry.get("instance_id"), f"evidence_witnesses[{idx}].instance_id")
        if w_map != map_id or w_inst != instance_id:
            raise TopologyCalibrationError(
                f"witness {wid!r} map_id/instance_id ({w_map}/{w_inst}) mismatches calibration ({map_id}/{instance_id})"
            )
        dead = _strict_bool(entry.get("dead"), f"evidence_witnesses[{idx}].dead")
        in_combat = _strict_bool(entry.get("in_combat"), f"evidence_witnesses[{idx}].in_combat")
        moving = _strict_bool(entry.get("moving"), f"evidence_witnesses[{idx}].moving")
        if dead is not True or in_combat is not False or moving is not False:
            raise TopologyCalibrationError(
                f"witness {wid!r} requires stationary non-combat ghost (dead=true, in_combat=false, moving=false)"
            )
        max_age_ms = _strict_float(entry.get("max_age_ms"), f"evidence_witnesses[{idx}].max_age_ms")
        if max_age_ms < 0.0 or max_age_ms > MAX_TELEMETRY_AGE_MS:
            raise TopologyCalibrationError(
                f"witness {wid!r} max_age_ms={max_age_ms} out of [0, {MAX_TELEMETRY_AGE_MS}]"
            )
        first_sequence = _strict_int(
            entry.get("first_sequence"), f"evidence_witnesses[{idx}].first_sequence"
        )
        last_sequence = _strict_int(
            entry.get("last_sequence"), f"evidence_witnesses[{idx}].last_sequence"
        )
        if not (0 <= first_sequence <= 255 and 0 <= last_sequence <= 255):
            raise TopologyCalibrationError(
                f"witness {wid!r} first_sequence/last_sequence must be in 0..255"
            )

        wx = _strict_float(entry.get("x"), f"evidence_witnesses[{idx}].x")
        wy = _strict_float(entry.get("y"), f"evidence_witnesses[{idx}].y")
        if not (0.0 <= wx <= 1.0 and 0.0 <= wy <= 1.0):
            raise TopologyCalibrationError(f"witness {wid!r} coordinates out of [0, 1]^2")
        try:
            h_surf = validate_surface_class(
                entry.get("human_surface_class"), f"evidence_witnesses[{idx}].human_surface_class"
            )
            h_z = validate_semantic_z_class(
                entry.get("human_z_class"), f"evidence_witnesses[{idx}].human_z_class"
            )
        except Exception as error:
            raise TopologyCalibrationError(f"witness {wid!r} invalid human surface/z label: {error}") from error
        labeled_by = _strict_nonempty_str(
            entry.get("human_labeled_by"), f"evidence_witnesses[{idx}].human_labeled_by"
        )
        if labeled_by.lower() in _FORBIDDEN_LABELER_PLACEHOLDERS:
            raise TopologyCalibrationError(
                f"witness {wid!r} human_labeled_by cannot be a placeholder: {labeled_by!r}"
            )
        labeled_utc = _strict_utc_timestamp(
            entry.get("human_labeled_utc"), f"evidence_witnesses[{idx}].human_labeled_utc"
        )
        visual_notes = _strict_nonempty_str(
            entry.get("visual_notes"), f"evidence_witnesses[{idx}].visual_notes"
        )
        shot_rel = _strict_nonempty_str(
            entry.get("screenshot_relpath"), f"evidence_witnesses[{idx}].screenshot_relpath"
        )
        _validate_safe_relpath(shot_rel, f"evidence_witnesses[{idx}].screenshot_relpath")
        shot_sha = _strict_sha256(
            entry.get("screenshot_sha256"), f"evidence_witnesses[{idx}].screenshot_sha256"
        )
        if shot_rel in seen_shot_rels or shot_sha in seen_shot_shas:
            raise TopologyCalibrationError(
                f"duplicate screenshot file reuse detected on witness {wid!r}"
            )
        seen_shot_rels.add(shot_rel)
        seen_shot_shas.add(shot_sha)

        witness = CalibrationWitness(
            witness_id=wid,
            capture_jsonl_relpath=relpath,
            capture_jsonl_sha256=jsonl_sha,
            telemetry_events=telemetry_events,
            decoded_frames=decoded_frames,
            decode_failures=decode_failures,
            protocol_version=proto_ver,
            provenance=prov,
            map_id=w_map,
            instance_id=w_inst,
            dead=dead,
            in_combat=in_combat,
            moving=moving,
            max_age_ms=max_age_ms,
            first_sequence=first_sequence,
            last_sequence=last_sequence,
            x=wx,
            y=wy,
            human_surface_class=h_surf,
            human_z_class=h_z,
            human_labeled_by=labeled_by,
            human_labeled_utc=labeled_utc,
            visual_notes=visual_notes,
            screenshot_relpath=shot_rel,
            screenshot_sha256=shot_sha,
        )
        if verify_evidence_files:
            if evidence_root is None:
                raise TopologyCalibrationError(
                    "evidence_root is required when verify_evidence_files=True"
                )
            resolved_jsonl, resolved_shot = _verify_witness_files(
                witness, evidence_root, world_x=world_x, world_y=world_y
            )
            if resolved_jsonl in seen_jsonl_paths:
                raise TopologyCalibrationError(
                    f"witness {wid!r} aliases duplicate resolved capture JSONL file"
                )
            if resolved_shot in seen_shot_paths:
                raise TopologyCalibrationError(
                    f"witness {wid!r} aliases duplicate resolved screenshot file"
                )
            seen_jsonl_paths.add(resolved_jsonl)
            seen_shot_paths.add(resolved_shot)
        witnesses.append(witness)
        witness_by_id[wid] = witness

    raw_regions = raw.get("regions")
    if (
        not isinstance(raw_regions, Sequence)
        or isinstance(raw_regions, (str, bytes))
        or len(raw_regions) == 0
    ):
        raise TopologyCalibrationError("calibration artifact requires non-empty regions")

    regions: list[CalibrationRegion] = []
    region_by_id: dict[str, CalibrationRegion] = {}
    referenced_witness_ids: set[str] = set()

    for idx, entry in enumerate(raw_regions):
        if not isinstance(entry, Mapping):
            raise TopologyCalibrationError(f"regions[{idx}] must be an object")
        kind = _strict_nonempty_str(entry.get("kind"), f"regions[{idx}].kind")
        if kind not in VALID_REGION_KINDS:
            raise TopologyCalibrationError(
                f"regions[{idx}].kind must be one of {sorted(VALID_REGION_KINDS)}, got {kind!r}"
            )
        _reject_unknown_keys(
            entry,
            _POLYGON_REGION_KEYS if kind == "polygon" else _CAPSULE_REGION_KEYS,
            f"regions[{idx}] ({kind})",
        )
        rid = _strict_id(entry.get("region_id"), f"regions[{idx}].region_id")
        if rid in region_by_id:
            raise TopologyCalibrationError(f"duplicate region_id {rid!r}")
        try:
            surf = validate_surface_class(
                entry.get("surface_class"), f"regions[{idx}].surface_class"
            )
            zc = validate_semantic_z_class(entry.get("z_class"), f"regions[{idx}].z_class")
        except Exception as error:
            raise TopologyCalibrationError(f"region {rid!r} invalid surface/z class: {error}") from error
        layer = _strict_nonempty_str(entry.get("layer"), f"regions[{idx}].layer")
        in_water = _strict_bool(entry.get("in_water"), f"regions[{idx}].in_water")
        _validate_layer_and_surface(
            layer=layer, surface_class=surf, z_class=zc, in_water=in_water, region_id=rid
        )

        raw_wids = entry.get("supporting_witness_ids")
        if (
            not isinstance(raw_wids, Sequence)
            or isinstance(raw_wids, (str, bytes))
            or len(raw_wids) == 0
        ):
            raise TopologyCalibrationError(
                f"region {rid!r} requires non-empty supporting_witness_ids"
            )
        supporting_ids: list[str] = []
        supporting_witnesses: list[CalibrationWitness] = []
        seen_wids: set[str] = set()
        for w_i, raw_wid in enumerate(raw_wids):
            wid = _strict_id(raw_wid, f"regions[{idx}].supporting_witness_ids[{w_i}]")
            if wid in seen_wids:
                raise TopologyCalibrationError(
                    f"region {rid!r} lists duplicate witness_id {wid!r}"
                )
            seen_wids.add(wid)
            w = witness_by_id.get(wid)
            if w is None:
                raise TopologyCalibrationError(
                    f"region {rid!r} references unknown witness_id {wid!r}"
                )
            if w.human_surface_class != surf or w.human_z_class != zc:
                raise TopologyCalibrationError(
                    f"region {rid!r} ({surf}/{zc}) disagrees with supporting witness {wid!r} "
                    f"label ({w.human_surface_class}/{w.human_z_class})"
                )
            supporting_ids.append(wid)
            supporting_witnesses.append(w)
            referenced_witness_ids.add(wid)

        boundary_inset: float | None = None
        half_width: float | None = None
        entry_region_id: str | None = None
        exit_region_id: str | None = None
        pts: list[tuple[float, float]] = []

        if kind == "polygon":
            boundary_inset = _strict_float(
                entry.get("boundary_inset_yards"), f"regions[{idx}].boundary_inset_yards"
            )
            if boundary_inset < MIN_POLYGON_BOUNDARY_INSET_YARDS:
                raise TopologyCalibrationError(
                    f"polygon region {rid!r} boundary_inset_yards={boundary_inset} "
                    f"< minimum {MIN_POLYGON_BOUNDARY_INSET_YARDS}"
                )
            if len(supporting_witnesses) < MIN_POLYGON_WITNESS_COUNT:
                raise TopologyCalibrationError(
                    f"polygon region {rid!r} requires >= {MIN_POLYGON_WITNESS_COUNT} supporting witnesses"
                )
            raw_verts = entry.get("vertices")
            if (
                not isinstance(raw_verts, Sequence)
                or isinstance(raw_verts, (str, bytes))
                or len(raw_verts) < 3
            ):
                raise TopologyCalibrationError(f"polygon region {rid!r} requires >= 3 vertices")
            for vi, raw_pt in enumerate(raw_verts):
                if not isinstance(raw_pt, Mapping):
                    raise TopologyCalibrationError(f"region {rid!r} vertices[{vi}] must be an object")
                _reject_unknown_keys(raw_pt, _POINT_KEYS, f"region[{rid}].vertices[{vi}]")
                vx = _strict_float(raw_pt.get("x"), f"region[{rid}].vertices[{vi}].x")
                vy = _strict_float(raw_pt.get("y"), f"region[{rid}].vertices[{vi}].y")
                if not (0.0 <= vx <= 1.0 and 0.0 <= vy <= 1.0):
                    raise TopologyCalibrationError(f"region {rid!r} vertex {vi} out of [0, 1]^2")
                pts.append((vx, vy))

            poly_yd = [_to_yards(p, world_x, world_y) for p in pts]
            _validate_simple_polygon(poly_yd, rid)

            witness_yd = [_to_yards((w.x, w.y), world_x, world_y) for w in supporting_witnesses]
            for w, w_yd in zip(supporting_witnesses, witness_yd):
                if not _point_in_polygon_yards(w_yd[0], w_yd[1], poly_yd):
                    raise TopologyCalibrationError(
                        f"polygon region {rid!r} supporting witness {w.witness_id!r} lies outside polygon"
                    )
            minor_span = _witness_minor_axis_span_yards(witness_yd)
            if minor_span < MIN_POLYGON_MINOR_AXIS_YARDS - 1e-9:
                raise TopologyCalibrationError(
                    f"polygon region {rid!r} supporting witnesses are collinear/degenerate: "
                    f"minor-axis span {minor_span:.3f} yd < minimum {MIN_POLYGON_MINOR_AXIS_YARDS:.1f} yd"
                )
            hull_yd = _convex_hull_yards(witness_yd)
            for vi, v_yd in enumerate(poly_yd):
                hull_dist = _point_to_convex_hull_distance_yards(v_yd[0], v_yd[1], hull_yd)
                if hull_dist > MAX_VERTEX_TO_WITNESS_HULL_YARDS + 1e-6:
                    raise TopologyCalibrationError(
                        f"polygon region {rid!r} vertex {vi} is {hull_dist:.3f} yd outside its "
                        f"supporting witness convex hull (max {MAX_VERTEX_TO_WITNESS_HULL_YARDS:.1f} yd)"
                    )
            cx = sum(p[0] for p in poly_yd) / len(poly_yd)
            cy = sum(p[1] for p in poly_yd) / len(poly_yd)
            interior_ok = (
                _point_in_polygon_yards(cx, cy, poly_yd)
                and _distance_to_polygon_boundary_yards(cx, cy, poly_yd) >= boundary_inset - 1e-9
            ) or any(
                _point_in_polygon_yards(w_yd[0], w_yd[1], poly_yd)
                and _distance_to_polygon_boundary_yards(w_yd[0], w_yd[1], poly_yd)
                >= boundary_inset - 1e-9
                for w_yd in witness_yd
            )
            if not interior_ok:
                raise TopologyCalibrationError(
                    f"polygon region {rid!r} boundary_inset_yards={boundary_inset} collapses interior"
                )
        else:
            # corridor_capsule
            entry_region_id = _strict_id(
                entry.get("entry_region_id"), f"regions[{idx}].entry_region_id"
            )
            exit_region_id = _strict_id(
                entry.get("exit_region_id"), f"regions[{idx}].exit_region_id"
            )
            if entry_region_id == exit_region_id or entry_region_id == rid or exit_region_id == rid:
                raise TopologyCalibrationError(
                    f"corridor_capsule {rid!r} entry_region_id and exit_region_id must be distinct non-self regions"
                )
            half_width = _strict_float(
                entry.get("half_width_yards"), f"regions[{idx}].half_width_yards"
            )
            if not (0.0 < half_width <= MAX_CAPSULE_HALF_WIDTH_YARDS + 1e-9):
                raise TopologyCalibrationError(
                    f"corridor_capsule region {rid!r} half_width_yards={half_width} "
                    f"must be in (0, {MAX_CAPSULE_HALF_WIDTH_YARDS}]"
                )
            if len(supporting_witnesses) < 2:
                raise TopologyCalibrationError(
                    f"corridor_capsule region {rid!r} requires >= 2 ordered supporting witnesses"
                )
            raw_line = entry.get("centerline")
            if (
                not isinstance(raw_line, Sequence)
                or isinstance(raw_line, (str, bytes))
                or len(raw_line) != len(supporting_witnesses)
            ):
                raise TopologyCalibrationError(
                    f"corridor_capsule region {rid!r} centerline length must equal supporting_witness_ids length"
                )
            for ci, raw_pt in enumerate(raw_line):
                if not isinstance(raw_pt, Mapping):
                    raise TopologyCalibrationError(
                        f"corridor_capsule {rid!r} centerline[{ci}] must be an object"
                    )
                _reject_unknown_keys(raw_pt, _POINT_KEYS, f"region[{rid}].centerline[{ci}]")
                cx = _strict_float(raw_pt.get("x"), f"region[{rid}].centerline[{ci}].x")
                cy = _strict_float(raw_pt.get("y"), f"region[{rid}].centerline[{ci}].y")
                if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
                    raise TopologyCalibrationError(
                        f"corridor_capsule {rid!r} centerline[{ci}] out of [0, 1]^2"
                    )
                w = supporting_witnesses[ci]
                if cx != w.x or cy != w.y:
                    raise TopologyCalibrationError(
                        f"corridor_capsule {rid!r} centerline[{ci}] must exactly match supporting witness {w.witness_id!r} coordinates"
                    )
                pts.append((cx, cy))
            line_yd = [_to_yards(p, world_x, world_y) for p in pts]
            for ci in range(len(line_yd) - 1):
                step_yd = math.hypot(
                    line_yd[ci + 1][0] - line_yd[ci][0],
                    line_yd[ci + 1][1] - line_yd[ci][1],
                )
                if step_yd <= 1e-3 or step_yd > MAX_CAPSULE_WITNESS_SPACING_YARDS + 1e-6:
                    raise TopologyCalibrationError(
                        f"corridor_capsule {rid!r} segment {ci}->{ci + 1} anisotropic spacing {step_yd:.3f} yd "
                        f"must be in (0, {MAX_CAPSULE_WITNESS_SPACING_YARDS:.1f}] yd"
                    )
            # Monotonic centerline (no fold-back U-turn between consecutive segments)
            for ci in range(len(line_yd) - 2):
                ux = line_yd[ci + 1][0] - line_yd[ci][0]
                uy = line_yd[ci + 1][1] - line_yd[ci][1]
                vx = line_yd[ci + 2][0] - line_yd[ci + 1][0]
                vy = line_yd[ci + 2][1] - line_yd[ci + 1][1]
                if (ux * vx + uy * vy) <= 0.0:
                    raise TopologyCalibrationError(
                        f"corridor_capsule {rid!r} centerline is non-monotonic/folds back at vertex {ci + 1}"
                    )

        region = CalibrationRegion(
            region_id=rid,
            kind=kind,
            surface_class=surf,
            z_class=zc,
            layer=layer,
            in_water=in_water,
            supporting_witness_ids=tuple(supporting_ids),
            points=tuple(pts),
            boundary_inset_yards=boundary_inset,
            half_width_yards=half_width,
            entry_region_id=entry_region_id,
            exit_region_id=exit_region_id,
        )
        regions.append(region)
        region_by_id[rid] = region

    unused_witnesses = sorted(set(witness_by_id.keys()) - referenced_witness_ids)
    if unused_witnesses:
        raise TopologyCalibrationError(
            f"calibration artifact contains unused evidence_witnesses: {', '.join(unused_witnesses)}"
        )

    # Reject any same-layer region overlap.
    for i in range(len(regions)):
        for j in range(i + 1, len(regions)):
            if regions[i].layer == regions[j].layer and _same_layer_regions_overlap(
                regions[i], regions[j], world_x, world_y
            ):
                raise TopologyCalibrationError(
                    f"same-layer regions {regions[i].region_id!r} and {regions[j].region_id!r} "
                    f"overlap on layer {regions[i].layer!r}"
                )

    raw_transitions = raw.get("allowed_transitions")
    if not isinstance(raw_transitions, Sequence) or isinstance(raw_transitions, (str, bytes)):
        raise TopologyCalibrationError("calibration artifact requires allowed_transitions list")

    transitions: list[CalibrationTransition] = []
    transition_pairs: set[tuple[str, str]] = set()
    incoming_by_id: dict[str, set[str]] = {r.region_id: set() for r in regions}
    outgoing_by_id: dict[str, set[str]] = {r.region_id: set() for r in regions}

    for idx, entry in enumerate(raw_transitions):
        if not isinstance(entry, Mapping):
            raise TopologyCalibrationError(f"allowed_transitions[{idx}] must be an object")
        _reject_unknown_keys(entry, _TRANSITION_KEYS, f"allowed_transitions[{idx}]")
        src_id = _strict_id(entry.get("from_region_id"), f"allowed_transitions[{idx}].from_region_id")
        dst_id = _strict_id(entry.get("to_region_id"), f"allowed_transitions[{idx}].to_region_id")
        if (src_id, dst_id) in transition_pairs:
            raise TopologyCalibrationError(f"duplicate transition {src_id!r}->{dst_id!r}")
        src = region_by_id.get(src_id)
        dst = region_by_id.get(dst_id)
        if src is None or dst is None:
            raise TopologyCalibrationError(
                f"transition {src_id!r}->{dst_id!r} references unknown region_id"
            )
        _validate_transition_legality(src, dst)
        gap_yd = _region_to_region_distance_yards(src, dst, world_x, world_y)
        if gap_yd > MAX_TRANSITION_ADJACENCY_GAP_YARDS + 1e-6:
            raise TopologyCalibrationError(
                f"transition {src_id!r}->{dst_id!r} connects non-adjacent regions "
                f"(gap {gap_yd:.3f} yd > max {MAX_TRANSITION_ADJACENCY_GAP_YARDS:.1f} yd)"
            )
        transition_pairs.add((src_id, dst_id))
        incoming_by_id[dst_id].add(src_id)
        outgoing_by_id[src_id].add(dst_id)
        transitions.append(CalibrationTransition(from_region_id=src_id, to_region_id=dst_id))

    _validate_acyclic_graph([r.region_id for r in regions], transitions)
    _validate_rooted_route_graph(regions, transitions)

    # Validate exact capsule graph correspondence & endpoint geometric adjacency/monotonicity.
    for r in regions:
        if r.kind != "corridor_capsule":
            continue
        assert r.entry_region_id is not None and r.exit_region_id is not None
        entry_reg = region_by_id.get(r.entry_region_id)
        exit_reg = region_by_id.get(r.exit_region_id)
        if entry_reg is None or exit_reg is None:
            raise TopologyCalibrationError(
                f"corridor_capsule {r.region_id!r} entry/exit region does not exist"
            )
        if incoming_by_id[r.region_id] != {r.entry_region_id}:
            raise TopologyCalibrationError(
                f"corridor_capsule {r.region_id!r} incoming transitions {sorted(incoming_by_id[r.region_id])} "
                f"must exactly match entry_region_id [{r.entry_region_id!r}]"
            )
        if outgoing_by_id[r.region_id] != {r.exit_region_id}:
            raise TopologyCalibrationError(
                f"corridor_capsule {r.region_id!r} outgoing transitions {sorted(outgoing_by_id[r.region_id])} "
                f"must exactly match exit_region_id [{r.exit_region_id!r}]"
            )
        start_yd = _to_yards(r.points[0], world_x, world_y)
        end_yd = _to_yards(r.points[-1], world_x, world_y)
        hw = float(r.half_width_yards or 0.0)
        d_start_entry = _point_distance_to_region_yards(start_yd[0], start_yd[1], entry_reg, world_x, world_y)
        d_end_entry = _point_distance_to_region_yards(end_yd[0], end_yd[1], entry_reg, world_x, world_y)
        d_end_exit = _point_distance_to_region_yards(end_yd[0], end_yd[1], exit_reg, world_x, world_y)
        d_start_exit = _point_distance_to_region_yards(start_yd[0], start_yd[1], exit_reg, world_x, world_y)
        if d_start_entry > hw + 1e-6:
            raise TopologyCalibrationError(
                f"corridor_capsule {r.region_id!r} start point is {d_start_entry:.3f} yd from entry_region {r.entry_region_id!r} (max {hw:.2f} yd)"
            )
        if d_end_exit > hw + 1e-6:
            raise TopologyCalibrationError(
                f"corridor_capsule {r.region_id!r} end point is {d_end_exit:.3f} yd from exit_region {r.exit_region_id!r} (max {hw:.2f} yd)"
            )
        if not (d_start_entry < d_end_entry and d_end_exit < d_start_exit):
            raise TopologyCalibrationError(
                f"corridor_capsule {r.region_id!r} centerline direction does not monotonically progress "
                f"from entry {r.entry_region_id!r} to exit {r.exit_region_id!r}"
            )

    payload = calibration_canonical_payload(
        schema_version=schema_version,
        calibration_version=calibration_version,
        calibration_id=calibration_id,
        client_profile=client_profile,
        map_id=map_id,
        instance_id=instance_id,
        scale_x=scale_x,
        scale_y=scale_y,
        heading_offset_radians=heading_offset,
        world_yards_per_map_x=world_x,
        world_yards_per_map_y=world_y,
        witnesses=witnesses,
        regions=regions,
        allowed_transitions=transitions,
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    if expected_sha256 is not None:
        expected_clean = _strict_sha256(expected_sha256, "expected_sha256")
        if digest != expected_clean:
            raise TopologyCalibrationError(
                f"calibration canonical SHA-256 mismatch (got {digest}, expected {expected_clean})"
            )

    return SurfaceTopologyCalibration(
        schema_version=schema_version,
        calibration_version=calibration_version,
        calibration_id=calibration_id,
        client_profile=client_profile,
        map_id=map_id,
        instance_id=instance_id,
        scale_x=scale_x,
        scale_y=scale_y,
        heading_offset_radians=heading_offset,
        world_yards_per_map_x=world_x,
        world_yards_per_map_y=world_y,
        witnesses=tuple(witnesses),
        regions=tuple(regions),
        allowed_transitions=tuple(transitions),
        canonical_sha256=digest,
    )


def load_surface_topology_calibration(
    path: Path,
    *,
    evidence_root: Path | None = None,
    verify_evidence_files: bool = True,
    expected_sha256: str | None = None,
) -> SurfaceTopologyCalibration:
    raw_bytes = _read_regular_artifact_file(path, evidence_root=evidence_root)
    try:
        raw = strict_json_loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, DuplicateJSONKeyError) as error:
        raise TopologyCalibrationError(f"cannot parse calibration artifact {path}: {error}") from error
    return validate_surface_topology_calibration(
        raw,
        evidence_root=evidence_root,
        verify_evidence_files=verify_evidence_files,
        expected_sha256=expected_sha256,
    )


class CalibratedTopologyResolver:
    """Mission-global fail-closed per-tick fallback topology resolver.

    State (`previous_region_id`, `sticky_water_latched`, replay/sequence counters,
    visual pair identity counters, capsule progression) survives every plan swap
    and can NEVER be reset or suppressed mid-mission.

    Cross-layer multiple candidates ALWAYS fail closed (`unknown`).
    Visual labels may ONLY veto; they NEVER select or promote a region.
    """

    def __init__(self, artifact: SurfaceTopologyCalibration) -> None:
        recomputed = recompute_calibration_sha256(artifact)
        if recomputed != artifact.canonical_sha256:
            raise TopologyCalibrationError(
                f"calibration artifact cached canonical_sha256 ({artifact.canonical_sha256}) "
                f"does not match recomputed digest ({recomputed})"
            )
        self.artifact = artifact
        self.canonical_sha256 = recomputed
        self._region_by_id = {r.region_id: r for r in artifact.regions}
        self._transitions = {
            (tr.from_region_id, tr.to_region_id) for tr in artifact.allowed_transitions
        }
        incoming_ids = {tr.to_region_id for tr in artifact.allowed_transitions}
        root_ids = sorted(set(self._region_by_id) - incoming_ids)
        if len(root_ids) != 1:
            raise TopologyCalibrationError(
                "resolver requires exactly one rooted route-continuity DAG"
            )
        root = self._region_by_id[root_ids[0]]
        if (
            root.layer != "water_level"
            or root.in_water is not True
            or root.surface_class != "water"
            or root.z_class != "moat_water"
        ):
            raise TopologyCalibrationError(
                "resolver route root must be authenticated water/moat_water on water_level"
            )
        self._root_region_id = root.region_id
        self._outgoing_by_id: dict[str, list[CalibrationRegion]] = {}
        for tr in artifact.allowed_transitions:
            self._outgoing_by_id.setdefault(tr.from_region_id, []).append(
                self._region_by_id[tr.to_region_id]
            )
        self._previous_region_id: str | None = None
        self._sticky_water_latched: bool = False
        self._last_telemetry_frame: int | None = None
        self._last_telemetry_sequence: int | None = None
        self._last_visual_frame: int | None = None
        self._last_visual_captured_at_ns: int | None = None
        self._active_capsule_region_id: str | None = None
        self._max_capsule_progress_yards: float = 0.0

    @property
    def previous_region_id(self) -> str | None:
        return self._previous_region_id

    @property
    def sticky_water_latched(self) -> bool:
        return self._sticky_water_latched

    @property
    def last_telemetry_frame(self) -> int | None:
        return self._last_telemetry_frame

    @property
    def last_telemetry_sequence(self) -> int | None:
        return self._last_telemetry_sequence

    def _visual_failure_reason(
        self,
        *,
        candidate: CalibrationRegion,
        prev_region: CalibrationRegion | None,
        sticky_water_latched: bool,
        visual_assessment: str,
        px: float,
        py: float,
    ) -> str | None:
        if candidate.layer == "water_level":
            if visual_assessment == "swimmable_water_path":
                return None
            if visual_assessment == "water_exit_visible":
                near_ramp = any(
                    dst.layer == "ramp_transition"
                    and _point_distance_to_region_yards(
                        px,
                        py,
                        dst,
                        self.artifact.world_yards_per_map_x,
                        self.artifact.world_yards_per_map_y,
                    )
                    <= RAMP_EXIT_VISUAL_APPROACH_MAX_YARDS + 1e-9
                    for dst in self._outgoing_by_id.get(candidate.region_id, ())
                )
                return None if near_ramp else "visual_water_exit_not_near_allowed_ramp_transition"
            return "visual_contradicts_water_region"
        if candidate.layer == "ramp_transition":
            entering_from_water = (
                (prev_region is not None and prev_region.layer == "water_level")
                or (prev_region is None and sticky_water_latched)
            )
            if entering_from_water:
                return (
                    None
                    if visual_assessment == "water_exit_visible"
                    else "visual_must_confirm_water_exit_on_ramp_entry"
                )
            return (
                None
                if visual_assessment in RAMP_TRAVERSAL_VISUALS
                else "visual_contradicts_ramp_region"
            )
        if candidate.layer == "ground_bank":
            return (
                None
                if visual_assessment in DRY_VERIFIED_VISUALS
                else "visual_contradicts_dry_bank_region"
            )
        if candidate.layer == "elevated_deck":
            if sticky_water_latched:
                return "sticky_water_elevated_deck_forbidden"
            return (
                None
                if visual_assessment in DRY_VERIFIED_VISUALS
                else "visual_contradicts_elevated_deck_region"
            )
        return "unknown_region_layer"

    def resolve(
        self,
        *,
        x: float,
        y: float,
        map_id: int,
        instance_id: int | None,
        instance_id_valid: bool,
        position_valid: bool,
        dead: bool | None,
        in_combat: bool | None,
        protocol_version: int | None,
        raw_provenance: str | None,
        telemetry_age_ms: float,
        telemetry_frame: int | None,
        telemetry_sequence: int | None,
        visual_assessment: str | None,
        visual_age_ms: float | None,
        visual_frame: int | None,
        visual_captured_at_ns: int | None,
        visual_pair_telemetry_frame: int | None,
        is_stalled: bool = False,
    ) -> CalibratedTopologyResolution:
        # 1. Authenticate exact protocol-v9 telemetry, ghost state, coordinates, and freshness.
        if (
            position_valid is not True
            or map_id != self.artifact.map_id
            or instance_id_valid is not True
            or instance_id != self.artifact.instance_id
            or protocol_version != EXPECTED_PROTOCOL_VERSION
            or raw_provenance != EXPECTED_RAW_PROVENANCE
        ):
            return CalibratedTopologyResolution(
                resolved=False, reason="unauthenticated_or_mismatched_v9_telemetry"
            )
        if dead is not True or in_combat is not False:
            return CalibratedTopologyResolution(
                resolved=False, reason="invalid_ghost_or_combat_state"
            )
        if (
            isinstance(x, bool)
            or isinstance(y, bool)
            or isinstance(telemetry_age_ms, bool)
            or not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in (x, y, telemetry_age_ms))
            or not (0.0 <= float(x) <= 1.0 and 0.0 <= float(y) <= 1.0)
        ):
            return CalibratedTopologyResolution(
                resolved=False, reason="invalid_telemetry_coordinates"
            )
        if float(telemetry_age_ms) < 0.0 or float(telemetry_age_ms) > MAX_TELEMETRY_AGE_MS:
            return CalibratedTopologyResolution(resolved=False, reason="stale_v9_telemetry")

        # 2. Enforce strictly advancing telemetry frame & mod-256 sequence (no replay/duplicate/regression).
        if (
            isinstance(telemetry_frame, bool)
            or not isinstance(telemetry_frame, int)
            or telemetry_frame <= 0
            or isinstance(telemetry_sequence, bool)
            or not isinstance(telemetry_sequence, int)
            or not (0 <= telemetry_sequence <= 255)
        ):
            return CalibratedTopologyResolution(
                resolved=False, reason="missing_or_invalid_telemetry_sequence_identity"
            )
        if self._last_telemetry_frame is not None:
            if telemetry_frame <= self._last_telemetry_frame:
                return CalibratedTopologyResolution(
                    resolved=False, reason="telemetry_frame_replay_or_regression"
                )
        if self._last_telemetry_sequence is not None:
            seq_delta = (telemetry_sequence - self._last_telemetry_sequence) & 0xFF
            if seq_delta < 1 or seq_delta > MAX_LIVE_SEQUENCE_STEP:
                return CalibratedTopologyResolution(
                    resolved=False, reason="telemetry_sequence_replay_or_regression"
                )

        # 3. Authenticate visual assessment bound to exact capture/telemetry pair + bounded age.
        if visual_assessment is None or visual_assessment not in KNOWN_VISUAL_ASSESSMENTS:
            return CalibratedTopologyResolution(
                resolved=False, reason="missing_or_unknown_visual_assessment"
            )
        if (
            isinstance(visual_frame, bool)
            or not isinstance(visual_frame, int)
            or visual_frame <= 0
            or isinstance(visual_captured_at_ns, bool)
            or not isinstance(visual_captured_at_ns, int)
            or visual_captured_at_ns <= 0
            or isinstance(visual_pair_telemetry_frame, bool)
            or not isinstance(visual_pair_telemetry_frame, int)
            or visual_pair_telemetry_frame <= 0
        ):
            return CalibratedTopologyResolution(
                resolved=False, reason="missing_visual_pair_identity"
            )
        if visual_frame != visual_pair_telemetry_frame:
            return CalibratedTopologyResolution(
                resolved=False, reason="unpaired_visual_telemetry_identity"
            )
        if visual_pair_telemetry_frame > telemetry_frame:
            return CalibratedTopologyResolution(
                resolved=False, reason="non_causal_visual_pair"
            )
        max_frame_lag = (
            MAX_VISUAL_PAIR_FRAME_LAG_STALLED if is_stalled else MAX_VISUAL_PAIR_FRAME_LAG_NORMAL
        )
        if telemetry_frame - visual_pair_telemetry_frame > max_frame_lag:
            return CalibratedTopologyResolution(
                resolved=False, reason="stale_visual_pair_frame_lag"
            )
        if self._last_visual_frame is not None:
            if visual_frame < self._last_visual_frame:
                return CalibratedTopologyResolution(
                    resolved=False, reason="visual_pair_frame_regression"
                )
            if (
                visual_frame == self._last_visual_frame
                and self._last_visual_captured_at_ns is not None
                and visual_captured_at_ns != self._last_visual_captured_at_ns
            ):
                return CalibratedTopologyResolution(
                    resolved=False, reason="visual_pair_timestamp_restamp"
                )
        if self._last_visual_captured_at_ns is not None and visual_captured_at_ns < self._last_visual_captured_at_ns:
            return CalibratedTopologyResolution(
                resolved=False, reason="visual_pair_timestamp_regression"
            )

        max_vis_ms = MAX_STALLED_VISUAL_AGE_MS if is_stalled else MAX_VISUAL_AGE_MS
        if (
            visual_age_ms is None
            or isinstance(visual_age_ms, bool)
            or not isinstance(visual_age_ms, (int, float))
            or not math.isfinite(float(visual_age_ms))
            or float(visual_age_ms) < 0.0
            or float(visual_age_ms) > max_vis_ms
        ):
            return CalibratedTopologyResolution(resolved=False, reason="stale_visual_assessment")

        # 4. Digested region containment in canonical map-1453 yards.
        px, py = _to_yards(
            (float(x), float(y)),
            self.artifact.world_yards_per_map_x,
            self.artifact.world_yards_per_map_y,
        )
        containing = [
            region
            for region in self.artifact.regions
            if _region_contains_point(
                px,
                py,
                region,
                self.artifact.world_yards_per_map_x,
                self.artifact.world_yards_per_map_y,
            )
        ]
        if not containing:
            return CalibratedTopologyResolution(
                resolved=False, reason="outside_calibrated_topology"
            )

        prev_region = (
            self._region_by_id.get(self._previous_region_id)
            if self._previous_region_id is not None
            else None
        )

        # 5. Pure geometric/graph/layer candidate resolution.
        #    Cross-layer multiple eligible candidates ALWAYS fail closed as unknown.
        #    Visual semantics NEVER select or promote a candidate.
        if len(containing) > 1:
            if prev_region is None:
                return CalibratedTopologyResolution(
                    resolved=False,
                    reason="cross_layer_overlap_ambiguous_without_prior_region",
                )
            eligible: list[CalibrationRegion] = []
            for cand in containing:
                if cand.region_id != prev_region.region_id and (
                    (prev_region.region_id, cand.region_id) not in self._transitions
                ):
                    continue
                if self._sticky_water_latched:
                    if cand.layer == "elevated_deck":
                        continue
                    if cand.layer == "ground_bank" and prev_region.layer != "ramp_transition":
                        continue
                eligible.append(cand)
            if not eligible:
                return CalibratedTopologyResolution(
                    resolved=False,
                    reason="cross_layer_overlap_unresolved_or_illegal_transition",
                )
            if len(eligible) > 1:
                return CalibratedTopologyResolution(
                    resolved=False,
                    reason="cross_layer_multiple_candidates_ambiguous",
                )
            candidate = eligible[0]
        else:
            candidate = containing[0]
            if (
                prev_region is not None
                and candidate.region_id != prev_region.region_id
                and (prev_region.region_id, candidate.region_id) not in self._transitions
            ):
                return CalibratedTopologyResolution(
                    resolved=False, reason="disallowed_region_transition"
                )

        if prev_region is None and candidate.region_id != self._root_region_id:
            return CalibratedTopologyResolution(
                resolved=False, reason="initial_region_not_route_root"
            )

        # 6. Sticky-water layer invariant.
        if self._sticky_water_latched:
            if candidate.layer == "elevated_deck":
                return CalibratedTopologyResolution(
                    resolved=False, reason="sticky_water_elevated_deck_forbidden"
                )
            if candidate.layer == "ground_bank" and (
                prev_region is None or prev_region.layer != "ramp_transition"
            ):
                return CalibratedTopologyResolution(
                    resolved=False, reason="sticky_water_direct_bank_transition_forbidden"
                )

        # 7. Monotonic capsule progression check (reject large backward regression along capsule).
        next_capsule_progress = self._max_capsule_progress_yards
        if candidate.kind == "corridor_capsule":
            line_yd = [
                _to_yards(p, self.artifact.world_yards_per_map_x, self.artifact.world_yards_per_map_y)
                for p in candidate.points
            ]
            arc_yd = _polyline_arc_progress_yards(px, py, line_yd)
            if self._active_capsule_region_id == candidate.region_id:
                if arc_yd + MAX_CAPSULE_BACKWARD_JITTER_YARDS < self._max_capsule_progress_yards:
                    return CalibratedTopologyResolution(
                        resolved=False, reason="non_monotonic_capsule_regression"
                    )
                next_capsule_progress = max(self._max_capsule_progress_yards, arc_yd)
            else:
                next_capsule_progress = arc_yd

        # 8. Visual-semantic agreement — STRICTLY VETO-ONLY.
        visual_error = self._visual_failure_reason(
            candidate=candidate,
            prev_region=prev_region,
            sticky_water_latched=self._sticky_water_latched,
            visual_assessment=visual_assessment,
            px=px,
            py=py,
        )
        if visual_error is not None:
            return CalibratedTopologyResolution(resolved=False, reason=visual_error)

        # 9. Commit mission-global state atomically on verified resolution.
        self._last_telemetry_frame = telemetry_frame
        self._last_telemetry_sequence = telemetry_sequence
        self._last_visual_frame = visual_frame
        self._last_visual_captured_at_ns = visual_captured_at_ns
        self._previous_region_id = candidate.region_id
        if candidate.kind == "corridor_capsule":
            self._active_capsule_region_id = candidate.region_id
            self._max_capsule_progress_yards = next_capsule_progress
        else:
            self._active_capsule_region_id = None
            self._max_capsule_progress_yards = 0.0
        if candidate.in_water:
            self._sticky_water_latched = True
        elif (
            self._sticky_water_latched
            and candidate.layer == "ground_bank"
            and prev_region is not None
            and prev_region.layer == "ramp_transition"
        ):
            self._sticky_water_latched = False

        return CalibratedTopologyResolution(
            resolved=True,
            reason=None,
            in_water=candidate.in_water,
            surface_class=candidate.surface_class,
            z_class=candidate.z_class,
            layer=candidate.layer,
            region_id=candidate.region_id,
            provenance=CALIBRATED_TOPOLOGY_PROVENANCE,
            calibration_id=self.artifact.calibration_id,
            calibration_sha256=self.canonical_sha256,
        )
