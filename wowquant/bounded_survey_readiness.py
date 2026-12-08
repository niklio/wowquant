"""Strict, nonce-bound startup readiness protocol for bounded surveys.

This module is deliberately transport-only.  It neither grants actuation nor
imports the planner/runtime.  Native code must first prove a live calibrated
telemetry + semantic-visual pair, emit one event described here, and echo the
same nonce/identity in ``bridge_ready``.  The supervisor can then validate and
seed its own resolver before any actuator injection.
"""

from __future__ import annotations

from dataclasses import dataclass
import base64
import hashlib
import math
import re
import secrets
from typing import Any, Mapping


READINESS_EVENT = "bounded_survey_live_readiness"
READINESS_SCHEMA = "wowquant.bounded-survey-live-readiness.v1"
EXPECTED_MAP_ID = 1453
EXPECTED_INSTANCE_ID = 0
EXPECTED_PROTOCOL_VERSION = 9
EXPECTED_RAW_PROVENANCE = "vox_pixel_telemetry_v9"
EXPECTED_RESOLVED_PROVENANCE = "calibrated_xy_polygon_and_visual_v1"
MAX_TELEMETRY_AGE_MS = 500.0
MAX_VISUAL_AGE_MS = 1_750.0
MAX_VISUAL_FRAME_LAG = 35
MAX_UINT64 = (1 << 64) - 1

KNOWN_VISUAL_ASSESSMENTS = frozenset({
    "open_walkable",
    "low_jumpable_step",
    "forward_blocked_left_clear",
    "forward_blocked_right_clear",
    "wall_or_large_obstacle",
    "camera_clipped_against_geometry",
    "water_exit_visible",
    "swimmable_water_path",
    "water_or_drop",
    "uncertain",
})

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_CALIBRATION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{1,127}$")
_NONCE = re.compile(r"^[A-Za-z0-9_-]{43}$")

_EVENT_KEYS = frozenset({
    "event",
    "schema_version",
    "readiness_nonce",
    "readiness_identity",
    "plan_digest",
    "calibration_id",
    "calibration_sha256",
    "map_id",
    "x",
    "y",
    "facing_radians",
    "telemetry_age_ms",
    "dead",
    "in_combat",
    "position_valid",
    "instance_id",
    "instance_id_valid",
    "topology_protocol_version",
    "topology_provenance",
    "telemetry_frame",
    "sequence",
    "visual_assessment",
    "visual_age_ms",
    "visual_frame",
    "visual_captured_at_ns",
    "visual_pair_telemetry_frame",
    "in_water",
    "surface_class",
    "z_class",
    "topology_resolved_provenance",
})


class BoundedSurveyReadinessError(ValueError):
    """A readiness event or handshake violates the closed protocol."""


def generate_readiness_nonce() -> str:
    """Return a canonical base64url encoding of 256 random bits."""

    return base64.urlsafe_b64encode(secrets.token_bytes(32)).decode("ascii").rstrip("=")


def validate_readiness_nonce(value: Any) -> str:
    if not isinstance(value, str) or _NONCE.fullmatch(value) is None:
        raise BoundedSurveyReadinessError(
            "readiness_nonce must be canonical unpadded base64url for exactly 32 bytes"
        )
    try:
        decoded = base64.urlsafe_b64decode(value + "=")
    except (ValueError, base64.binascii.Error) as error:
        raise BoundedSurveyReadinessError("readiness_nonce is not valid base64url") from error
    if len(decoded) != 32 or generate_canonical_nonce(decoded) != value:
        raise BoundedSurveyReadinessError("readiness_nonce is not canonical 256-bit base64url")
    return value


def generate_canonical_nonce(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _strict_hex64(value: Any, field: str) -> str:
    if not isinstance(value, str) or _HEX64.fullmatch(value) is None:
        raise BoundedSurveyReadinessError(f"{field} must be lowercase 64-hex SHA-256")
    return value


def _strict_int(value: Any, field: str, *, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise BoundedSurveyReadinessError(
            f"{field} must be an exact integer in [{minimum}, {maximum}]"
        )
    return value


def _strict_finite(value: Any, field: str, *, minimum: float, maximum: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise BoundedSurveyReadinessError(f"{field} must be a finite number")
    result = float(value)
    if not minimum <= result <= maximum:
        raise BoundedSurveyReadinessError(
            f"{field} must be in [{minimum}, {maximum}]"
        )
    return result


def _strict_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise BoundedSurveyReadinessError(f"{field} must be a non-empty trimmed string")
    return value


def readiness_identity_digest(
    *,
    nonce: str,
    plan_digest: str,
    calibration_sha256: str,
    telemetry_frame: int,
    sequence: int,
    visual_frame: int,
    visual_capture_ns: int,
) -> str:
    """Hash the exact cross-process startup identity specified by protocol v1."""

    checked_nonce = validate_readiness_nonce(nonce)
    checked_plan = _strict_hex64(plan_digest, "plan_digest")
    checked_cal = _strict_hex64(calibration_sha256, "calibration_sha256")
    checked_telemetry = _strict_int(
        telemetry_frame, "telemetry_frame", minimum=1, maximum=MAX_UINT64
    )
    checked_sequence = _strict_int(sequence, "sequence", minimum=0, maximum=255)
    checked_visual = _strict_int(
        visual_frame, "visual_frame", minimum=1, maximum=MAX_UINT64
    )
    checked_capture = _strict_int(
        visual_capture_ns, "visual_capture_ns", minimum=1, maximum=MAX_UINT64
    )
    material = (
        f"v1|{checked_nonce}|{checked_plan}|{checked_cal}|{checked_telemetry}|"
        f"{checked_sequence}|{checked_visual}|{checked_capture}"
    )
    return hashlib.sha256(material.encode("ascii")).hexdigest()


@dataclass(frozen=True)
class BoundedSurveyReadinessEvent:
    readiness_nonce: str
    readiness_identity: str
    plan_digest: str
    calibration_id: str
    calibration_sha256: str
    map_id: int
    x: float
    y: float
    facing_radians: float
    telemetry_age_ms: float
    dead: bool
    in_combat: bool
    position_valid: bool
    instance_id: int
    instance_id_valid: bool
    topology_protocol_version: int
    topology_provenance: str
    telemetry_frame: int
    sequence: int
    visual_assessment: str
    visual_age_ms: float
    visual_frame: int
    visual_captured_at_ns: int
    visual_pair_telemetry_frame: int
    in_water: bool
    surface_class: str
    z_class: str
    topology_resolved_provenance: str

    def to_payload(self) -> dict[str, object]:
        return {
            "event": READINESS_EVENT,
            "schema_version": READINESS_SCHEMA,
            **self.__dict__,
        }

    def effective_ages(self, additional_elapsed_ms: float = 0.0) -> tuple[float, float]:
        elapsed = _strict_finite(
            additional_elapsed_ms,
            "additional_elapsed_ms",
            minimum=0.0,
            maximum=float(MAX_UINT64),
        )
        return self.telemetry_age_ms + elapsed, self.visual_age_ms + elapsed

    def is_stale(self, additional_elapsed_ms: float = 0.0) -> bool:
        telemetry_age, visual_age = self.effective_ages(additional_elapsed_ms)
        return telemetry_age > MAX_TELEMETRY_AGE_MS or visual_age > MAX_VISUAL_AGE_MS

    def effective_ages_at_monotonic_ns(
        self, now_monotonic_ns: int
    ) -> tuple[float, float]:
        """Recompute current ages from the native same-host capture clock.

        The event's visual age was measured when native accepted the semantic
        response. Comparing that value with the exact capture identity yields
        transport/queue delay without resetting freshness at parse time. The
        same elapsed delay is conservatively added to telemetry age.
        """
        now_ns = _strict_int(
            now_monotonic_ns,
            "now_monotonic_ns",
            minimum=1,
            maximum=MAX_UINT64,
        )
        if now_ns < self.visual_captured_at_ns:
            raise BoundedSurveyReadinessError(
                "readiness visual capture timestamp is in the future"
            )
        current_visual_age_ms = (
            now_ns - self.visual_captured_at_ns
        ) / 1_000_000.0
        if current_visual_age_ms + 1e-6 < self.visual_age_ms:
            raise BoundedSurveyReadinessError(
                "readiness visual age contradicts its monotonic capture identity"
            )
        transport_elapsed_ms = max(
            0.0, current_visual_age_ms - self.visual_age_ms
        )
        return (
            self.telemetry_age_ms + transport_elapsed_ms,
            current_visual_age_ms,
        )

    def is_stale_at_monotonic_ns(self, now_monotonic_ns: int) -> bool:
        telemetry_age, visual_age = self.effective_ages_at_monotonic_ns(
            now_monotonic_ns
        )
        return telemetry_age > MAX_TELEMETRY_AGE_MS or visual_age > MAX_VISUAL_AGE_MS


def parse_readiness_event(payload: Mapping[str, Any]) -> BoundedSurveyReadinessEvent:
    """Parse and authenticate one closed-schema startup readiness event."""

    if not isinstance(payload, Mapping):
        raise BoundedSurveyReadinessError("readiness event must be an object")
    if any(not isinstance(key, str) for key in payload):
        raise BoundedSurveyReadinessError("readiness event keys must be strings")
    missing = sorted(_EVENT_KEYS - set(payload))
    unknown = sorted(set(payload) - _EVENT_KEYS)
    if missing or unknown:
        detail = []
        if missing:
            detail.append("missing=" + ",".join(missing))
        if unknown:
            detail.append("unknown=" + ",".join(unknown))
        raise BoundedSurveyReadinessError("readiness event schema mismatch: " + " ".join(detail))
    if payload["event"] != READINESS_EVENT or payload["schema_version"] != READINESS_SCHEMA:
        raise BoundedSurveyReadinessError("readiness event/schema version mismatch")

    nonce = validate_readiness_nonce(payload["readiness_nonce"])
    identity = _strict_hex64(payload["readiness_identity"], "readiness_identity")
    plan_digest = _strict_hex64(payload["plan_digest"], "plan_digest")
    calibration_sha = _strict_hex64(payload["calibration_sha256"], "calibration_sha256")
    calibration_id = _strict_string(payload["calibration_id"], "calibration_id")
    if _CALIBRATION_ID.fullmatch(calibration_id) is None:
        raise BoundedSurveyReadinessError("calibration_id has invalid syntax")

    map_id = _strict_int(payload["map_id"], "map_id", minimum=1, maximum=(1 << 31) - 1)
    instance_id = _strict_int(
        payload["instance_id"], "instance_id", minimum=0, maximum=(1 << 31) - 1
    )
    protocol = _strict_int(
        payload["topology_protocol_version"],
        "topology_protocol_version",
        minimum=0,
        maximum=(1 << 31) - 1,
    )
    telemetry_frame = _strict_int(
        payload["telemetry_frame"], "telemetry_frame", minimum=1, maximum=MAX_UINT64
    )
    sequence = _strict_int(payload["sequence"], "sequence", minimum=0, maximum=255)
    visual_frame = _strict_int(
        payload["visual_frame"], "visual_frame", minimum=1, maximum=MAX_UINT64
    )
    visual_capture_ns = _strict_int(
        payload["visual_captured_at_ns"],
        "visual_captured_at_ns",
        minimum=1,
        maximum=MAX_UINT64,
    )
    visual_pair_frame = _strict_int(
        payload["visual_pair_telemetry_frame"],
        "visual_pair_telemetry_frame",
        minimum=1,
        maximum=MAX_UINT64,
    )
    x = _strict_finite(payload["x"], "x", minimum=0.0, maximum=1.0)
    y = _strict_finite(payload["y"], "y", minimum=0.0, maximum=1.0)
    facing = _strict_finite(
        payload["facing_radians"],
        "facing_radians",
        minimum=-float(MAX_UINT64),
        maximum=float(MAX_UINT64),
    )
    telemetry_age = _strict_finite(
        payload["telemetry_age_ms"],
        "telemetry_age_ms",
        minimum=0.0,
        maximum=MAX_TELEMETRY_AGE_MS,
    )
    visual_age = _strict_finite(
        payload["visual_age_ms"],
        "visual_age_ms",
        minimum=0.0,
        maximum=MAX_VISUAL_AGE_MS,
    )

    for name in ("dead", "in_combat", "position_valid", "instance_id_valid", "in_water"):
        if type(payload[name]) is not bool:
            raise BoundedSurveyReadinessError(f"{name} must be an exact boolean")
    topology_provenance = _strict_string(
        payload["topology_provenance"], "topology_provenance"
    )
    resolved_provenance = _strict_string(
        payload["topology_resolved_provenance"], "topology_resolved_provenance"
    )
    visual_assessment = _strict_string(payload["visual_assessment"], "visual_assessment")
    surface_class = _strict_string(payload["surface_class"], "surface_class")
    z_class = _strict_string(payload["z_class"], "z_class")

    if (
        map_id != EXPECTED_MAP_ID
        or instance_id != EXPECTED_INSTANCE_ID
        or payload["instance_id_valid"] is not True
        or payload["position_valid"] is not True
        or payload["dead"] is not True
        or payload["in_combat"] is not False
        or protocol != EXPECTED_PROTOCOL_VERSION
        or topology_provenance != EXPECTED_RAW_PROVENANCE
    ):
        raise BoundedSurveyReadinessError(
            "readiness event lacks authenticated protocol-v9 non-combat ghost state"
        )
    if (
        payload["in_water"] is not True
        or surface_class != "water"
        or z_class != "moat_water"
        or resolved_provenance != EXPECTED_RESOLVED_PROVENANCE
    ):
        raise BoundedSurveyReadinessError(
            "readiness event lacks calibrated water/moat_water topology"
        )
    if visual_assessment not in KNOWN_VISUAL_ASSESSMENTS:
        raise BoundedSurveyReadinessError("visual_assessment is not recognized")
    if (
        visual_pair_frame != visual_frame
        or visual_frame > telemetry_frame
        or telemetry_frame - visual_frame > MAX_VISUAL_FRAME_LAG
    ):
        raise BoundedSurveyReadinessError(
            "visual identity is not a bounded causal telemetry pair"
        )
    expected_identity = readiness_identity_digest(
        nonce=nonce,
        plan_digest=plan_digest,
        calibration_sha256=calibration_sha,
        telemetry_frame=telemetry_frame,
        sequence=sequence,
        visual_frame=visual_frame,
        visual_capture_ns=visual_capture_ns,
    )
    if not secrets.compare_digest(identity, expected_identity):
        raise BoundedSurveyReadinessError("readiness_identity digest mismatch")

    return BoundedSurveyReadinessEvent(
        readiness_nonce=nonce,
        readiness_identity=identity,
        plan_digest=plan_digest,
        calibration_id=calibration_id,
        calibration_sha256=calibration_sha,
        map_id=map_id,
        x=x,
        y=y,
        facing_radians=facing,
        telemetry_age_ms=telemetry_age,
        dead=payload["dead"],
        in_combat=payload["in_combat"],
        position_valid=payload["position_valid"],
        instance_id=instance_id,
        instance_id_valid=payload["instance_id_valid"],
        topology_protocol_version=protocol,
        topology_provenance=topology_provenance,
        telemetry_frame=telemetry_frame,
        sequence=sequence,
        visual_assessment=visual_assessment,
        visual_age_ms=visual_age,
        visual_frame=visual_frame,
        visual_captured_at_ns=visual_capture_ns,
        visual_pair_telemetry_frame=visual_pair_frame,
        in_water=payload["in_water"],
        surface_class=surface_class,
        z_class=z_class,
        topology_resolved_provenance=resolved_provenance,
    )


def require_matching_bridge_ready(
    bridge_payload: Mapping[str, Any],
    readiness: BoundedSurveyReadinessEvent | None,
) -> None:
    """Require readiness-before-bridge ordering and exact echoed identity."""

    if readiness is None:
        raise BoundedSurveyReadinessError("bridge_ready arrived before live readiness")
    if not isinstance(bridge_payload, Mapping) or bridge_payload.get("event") != "bridge_ready":
        raise BoundedSurveyReadinessError("expected bridge_ready event")
    if bridge_payload.get("readiness_nonce") != readiness.readiness_nonce:
        raise BoundedSurveyReadinessError("bridge_ready readiness_nonce mismatch")
    identity = bridge_payload.get("readiness_identity")
    if not isinstance(identity, str) or not secrets.compare_digest(
        identity, readiness.readiness_identity
    ):
        raise BoundedSurveyReadinessError("bridge_ready readiness_identity mismatch")


def require_expected_readiness(
    readiness: BoundedSurveyReadinessEvent,
    *,
    expected_nonce: str,
    expected_plan_digest: str,
    expected_calibration_id: str,
    expected_calibration_sha256: str,
) -> None:
    """Bind a parsed event to the immutable artifacts for this exact launch."""

    nonce = validate_readiness_nonce(expected_nonce)
    plan_digest = _strict_hex64(expected_plan_digest, "expected_plan_digest")
    calibration_sha = _strict_hex64(
        expected_calibration_sha256, "expected_calibration_sha256"
    )
    calibration_id = _strict_string(expected_calibration_id, "expected_calibration_id")
    if readiness.readiness_nonce != nonce:
        raise BoundedSurveyReadinessError("readiness event launch nonce mismatch")
    if not secrets.compare_digest(readiness.plan_digest, plan_digest):
        raise BoundedSurveyReadinessError("readiness event plan digest mismatch")
    if readiness.calibration_id != calibration_id:
        raise BoundedSurveyReadinessError("readiness event calibration_id mismatch")
    if not secrets.compare_digest(readiness.calibration_sha256, calibration_sha):
        raise BoundedSurveyReadinessError("readiness event calibration SHA mismatch")


def readiness_is_stale(
    readiness: BoundedSurveyReadinessEvent,
    additional_elapsed_ms: float = 0.0,
    *,
    now_monotonic_ns: int | None = None,
) -> bool:
    if now_monotonic_ns is not None:
        if additional_elapsed_ms != 0.0:
            raise BoundedSurveyReadinessError(
                "choose monotonic capture age or additional elapsed age, not both"
            )
        return readiness.is_stale_at_monotonic_ns(now_monotonic_ns)
    return readiness.is_stale(additional_elapsed_ms)


@dataclass
class ReadinessReplayGuard:
    """Accept at most one readiness identity for one expected launch nonce."""

    expected_nonce: str
    expected_plan_digest: str
    expected_calibration_id: str
    expected_calibration_sha256: str
    accepted_identity: str | None = None

    def __post_init__(self) -> None:
        self.expected_nonce = validate_readiness_nonce(self.expected_nonce)
        self.expected_plan_digest = _strict_hex64(
            self.expected_plan_digest, "expected_plan_digest"
        )
        self.expected_calibration_id = _strict_string(
            self.expected_calibration_id, "expected_calibration_id"
        )
        self.expected_calibration_sha256 = _strict_hex64(
            self.expected_calibration_sha256, "expected_calibration_sha256"
        )

    def accept(self, payload: Mapping[str, Any]) -> BoundedSurveyReadinessEvent:
        event = parse_readiness_event(payload)
        require_expected_readiness(
            event,
            expected_nonce=self.expected_nonce,
            expected_plan_digest=self.expected_plan_digest,
            expected_calibration_id=self.expected_calibration_id,
            expected_calibration_sha256=self.expected_calibration_sha256,
        )
        if self.accepted_identity is not None:
            raise BoundedSurveyReadinessError("duplicate readiness event")
        self.accepted_identity = event.readiness_identity
        return event

