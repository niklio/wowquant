"""Local-only asynchronous vision-decision service for locomotion.

The service deliberately owns no input actuator.  It accepts bounded image
observations on stdin, keeps only the newest frame waiting for inference, and
emits exact-six semantic decisions on stdout.  A separately reviewed native
controller owns focus checks, safety gates, decision leases, and key presses.

Heavy model runtimes are injected through :class:`LocalVisionBackend`; merely
importing ``wowquant`` never imports MLX, Torch, or a model checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass
import argparse
import base64
import importlib
from io import BytesIO
import json
import math
import re
import threading
import time
import sys
from typing import Any, BinaryIO, Callable, Mapping, Protocol, TextIO

from PIL import Image, UnidentifiedImageError

from .locomotion_actions import LOCOMOTION_ACTIONS


SCHEMA_VERSION = 1
MAX_LINE_BYTES = 12 * 1024 * 1024
MAX_FRAME_BYTES = 8 * 1024 * 1024
# The injected capture transport emits a 768-wide gameplay crop. Keep the
# decompression bound conservative while rejecting oversized untrusted input
# before the model runtime.
MAX_IMAGE_PIXELS = 4 * 1024 * 1024
MAX_CONTEXT_BYTES = 16 * 1024
MAX_FRAME_AGE_MS = 1_000
# The native controller opts into this wider bound only for its authenticated
# serial screenshot transport. Ordinary callers retain their 250 ms native
# admission limit, and the backend still enforces a one-second end-to-end
# semantic age after queueing and inference.
MAX_VISUAL_CAPTURE_AGE_MS = 750
MIN_DEADLINE_MS = 100
MAX_DEADLINE_MS = 2_000

# Route-agnostic structural topology vocabulary.  This is deliberately
# independent from the immediate-path visual labels that authorize movement.
# A complete posterior over these classes is evidence for the native
# multi-hypothesis localization filter; it never authorizes an action here.
SURFACE_LAYER_CLASSES = (
    "open_street_or_plaza",
    "elevated_bridge_or_walkway",
    "lower_bank_or_underpass",
    "water_level",
    "interior_or_threshold",
    "stairs_or_ramp",
    "uncertain",
)
SURFACE_LAYER_CLASS_SET = frozenset(SURFACE_LAYER_CLASSES)


@dataclass(frozen=True)
class LocalVLMRequest:
    request_id: str
    sequence: int
    captured_at_ns: int
    capture_age_ms: float
    received_at_ns: int
    goal: str
    frame_bytes: bytes | None
    mime_type: str | None
    context: Mapping[str, Any]
    previous_action: str | None
    deadline_ms: int
    minimum_confidence: float
    visual_sequence: int | None = None
    visual_captured_at_ns: int | None = None
    visual_capture_age_ms: float | None = None


@dataclass(frozen=True)
class LocalVLMChoice:
    action: str | None
    confidence: float | None = None
    detail: str = ""
    # A planner handoff is a non-actuating model result, never a seventh
    # locomotion action. The native controller independently verifies
    # persistent measured no-progress before accepting it.
    replan_requested: bool = False
    # A narrow, structured exception to the numeric planner turn mask. Only a
    # matching turn produced from a confident side-opening visual assessment
    # may carry this field; the native controller validates it again before
    # admission and binds it to the exact response generation.
    visual_obstacle_direction: str | None = None
    # Atomic identity of the exact semantic visual snapshot that authorized
    # this choice.  These are control-plane fields, never parsed from
    # ``detail``.  Motion choices without a complete causal pair fail closed
    # in ``JSONLDecisionServer.evaluate``.
    semantic_visual_sequence: int | None = None
    semantic_visual_captured_at_ns: int | None = None
    # Independent closed-set structural observation from the same exact
    # semantic frame.  These three fields are atomic: legacy backends omit all
    # three; topology-aware backends supply a complete normalized posterior.
    surface_layer: str | None = None
    surface_layer_confidence: float | None = None
    surface_layer_probs: Mapping[str, float] | None = None
    layer_decode_overhead_ms: float | None = None


class LocalVisionBackend(Protocol):
    """One resident visual model.  Implementations must not synthesize input."""

    @property
    def identifier(self) -> str: ...

    def decide(self, request: LocalVLMRequest) -> LocalVLMChoice: ...


def _bounded_context(value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("context must be an object")
    encoded = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    if len(encoded) > MAX_CONTEXT_BYTES:
        raise ValueError("context is too large")
    for key, item in value.items():
        if not isinstance(key, str) or not key or len(key) > 80:
            raise ValueError("context keys must be short nonempty strings")
        if isinstance(item, bool) or item is None or isinstance(item, str):
            if isinstance(item, str) and len(item) > 500:
                raise ValueError("context string is too long")
            continue
        if isinstance(item, (int, float)) and not isinstance(item, bool):
            if not math.isfinite(float(item)):
                raise ValueError("context numbers must be finite")
            continue
        raise ValueError("context values must be scalar JSON values")
    return dict(value)


def _decode_frame(value: Any) -> tuple[bytes, str]:
    if not isinstance(value, str):
        raise ValueError("frame must be an inline PNG or JPEG")
    prefixes = {
        "data:image/jpeg;base64,": "image/jpeg",
        "data:image/png;base64,": "image/png",
    }
    prefix = next((item for item in prefixes if value.startswith(item)), None)
    if prefix is None:
        raise ValueError("frame must be an inline PNG or JPEG")
    encoded = value[len(prefix):]
    if len(encoded) > MAX_FRAME_BYTES * 4 // 3 + 4:
        raise ValueError("frame is too large")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError("frame contains invalid base64") from exc
    if not raw or len(raw) > MAX_FRAME_BYTES:
        raise ValueError("frame is empty or too large")
    try:
        with Image.open(BytesIO(raw)) as image:
            width, height = image.size
            if width < 32 or height < 32 or width * height > MAX_IMAGE_PIXELS:
                raise ValueError("frame dimensions are outside the safe bound")
            image.verify()
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError("frame is not a valid image") from exc
    return raw, prefixes[prefix]


def parse_request(
    value: Mapping[str, Any],
    *,
    now_ns: int | None = None,
) -> LocalVLMRequest:
    """Validate an untrusted request before it reaches a model runtime."""

    if not isinstance(value, Mapping):
        raise ValueError("request must be an object")
    if value.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported schema_version")
    request_id = value.get("request_id")
    if not isinstance(request_id, str) or not request_id or len(request_id) > 100:
        raise ValueError("request_id must be a short nonempty string")
    sequence = value.get("sequence")
    if type(sequence) is not int or not 0 <= sequence < 2**63:
        raise ValueError("sequence must be a nonnegative integer")
    captured_at_ns = value.get("captured_at_ns")
    if type(captured_at_ns) is not int or captured_at_ns <= 0:
        raise ValueError("captured_at_ns must be a positive opaque capture token")
    capture_age_ms = value.get("capture_age_ms")
    if (
        isinstance(capture_age_ms, bool)
        or not isinstance(capture_age_ms, (int, float))
        or not math.isfinite(float(capture_age_ms))
        or not 0 <= float(capture_age_ms) <= MAX_FRAME_AGE_MS
    ):
        raise ValueError(
            f"capture_age_ms must be between zero and {MAX_FRAME_AGE_MS}"
        )
    now_ns = time.monotonic_ns() if now_ns is None else now_ns
    goal = value.get("goal")
    if not isinstance(goal, str) or not goal.strip() or len(goal) > 240:
        raise ValueError("goal must be a nonempty string of at most 240 characters")
    allowed = value.get("allowed_actions")
    if (tuple(allowed) if isinstance(allowed, list) else ()) != LOCOMOTION_ACTIONS:
        raise ValueError("allowed_actions must equal the exact-six vocabulary")
    previous_action = value.get("previous_action")
    if previous_action is not None and previous_action not in LOCOMOTION_ACTIONS:
        raise ValueError("previous_action is not an exact-six action")
    deadline_ms = value.get("deadline_ms", 750)
    if type(deadline_ms) is not int or not MIN_DEADLINE_MS <= deadline_ms <= MAX_DEADLINE_MS:
        raise ValueError("deadline_ms is outside the supported bound")
    minimum_confidence = value.get("minimum_confidence", 0.0)
    if (
        isinstance(minimum_confidence, bool)
        or not isinstance(minimum_confidence, (int, float))
        or not math.isfinite(float(minimum_confidence))
        or not 0 <= float(minimum_confidence) <= 1
    ):
        raise ValueError("minimum_confidence must be between zero and one")
    visual_keys = (
        "frame",
        "visual_sequence",
        "visual_captured_at_ns",
        "visual_capture_age_ms",
    )
    visual_presence = tuple(key in value for key in visual_keys)
    if any(visual_presence) and not all(visual_presence):
        raise ValueError(
            "frame and visual metadata must form one atomic visual bundle"
        )
    frame_bytes: bytes | None = None
    mime_type: str | None = None
    visual_sequence: int | None = None
    visual_captured_at_ns: int | None = None
    visual_capture_age_ms: float | None = None
    if all(visual_presence):
        visual_sequence = value.get("visual_sequence")
        if (
            type(visual_sequence) is not int
            or not 0 < visual_sequence < 2**63
            or visual_sequence > sequence
        ):
            raise ValueError(
                "visual_sequence must not be newer than the decision sequence"
            )
        visual_captured_at_ns = value.get("visual_captured_at_ns")
        if (
            type(visual_captured_at_ns) is not int
            or visual_captured_at_ns <= 0
            or visual_captured_at_ns > captured_at_ns
        ):
            raise ValueError(
                "visual_captured_at_ns must not be newer than the decision capture"
            )
        visual_capture_age_ms = value.get("visual_capture_age_ms")
        if (
            isinstance(visual_capture_age_ms, bool)
            or not isinstance(visual_capture_age_ms, (int, float))
            or not math.isfinite(float(visual_capture_age_ms))
            or not 0 <= float(visual_capture_age_ms)
                <= MAX_VISUAL_CAPTURE_AGE_MS
        ):
            raise ValueError(
                "visual_capture_age_ms must be between zero and "
                f"{MAX_VISUAL_CAPTURE_AGE_MS}"
            )
        frame_bytes, mime_type = _decode_frame(value.get("frame"))
    return LocalVLMRequest(
        request_id=request_id,
        sequence=sequence,
        captured_at_ns=captured_at_ns,
        capture_age_ms=float(capture_age_ms),
        received_at_ns=now_ns,
        goal=goal.strip(),
        frame_bytes=frame_bytes,
        mime_type=mime_type,
        context=_bounded_context(value.get("context", {})),
        previous_action=previous_action,
        deadline_ms=deadline_ms,
        minimum_confidence=float(minimum_confidence),
        visual_sequence=visual_sequence,
        visual_captured_at_ns=visual_captured_at_ns,
        visual_capture_age_ms=(
            None
            if visual_capture_age_ms is None
            else float(visual_capture_age_ms)
        ),
    )


def _response(
    request: LocalVLMRequest | None,
    *,
    status: str,
    model_id: str | None,
    now_ns: int,
    action: str | None = None,
    confidence: float | None = None,
    detail: str = "",
    visual_obstacle_direction: str | None = None,
    semantic_visual_sequence: int | None = None,
    semantic_visual_captured_at_ns: int | None = None,
    surface_layer: str | None = None,
    surface_layer_confidence: float | None = None,
    surface_layer_probs: Mapping[str, float] | None = None,
    layer_decode_overhead_ms: float | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "request_id": request.request_id if request else None,
        "sequence": request.sequence if request else None,
        "captured_at_ns": request.captured_at_ns if request else None,
        "decided_at_ns": now_ns,
        "action": action,
        "confidence": confidence,
        "model_id": model_id,
        "status": status,
        "detail": detail[:200],
        "visual_obstacle_direction": visual_obstacle_direction,
        "semantic_visual_sequence": semantic_visual_sequence,
        "semantic_visual_captured_at_ns": semantic_visual_captured_at_ns,
        "surface_layer": surface_layer,
        "surface_layer_confidence": surface_layer_confidence,
        "surface_layer_probs": (
            None
            if surface_layer_probs is None
            else dict(surface_layer_probs)
        ),
        "layer_decode_overhead_ms": layer_decode_overhead_ms,
        "latency_ms": (
            None if request is None
            else (now_ns - request.received_at_ns) / 1_000_000
        ),
    }


def _validated_surface_layer_bundle(
    choice: LocalVLMChoice,
    request: LocalVLMRequest,
) -> tuple[str, float, dict[str, float]] | None:
    """Validate an atomic, causal, complete structural-layer posterior.

    The service intentionally does not repair or renormalize backend output:
    malformed perception must fail closed instead of silently manufacturing
    localization evidence.
    """

    fields = (
        choice.surface_layer,
        choice.surface_layer_confidence,
        choice.surface_layer_probs,
        choice.layer_decode_overhead_ms,
    )
    if all(value is None for value in fields):
        return None
    if any(value is None for value in fields):
        raise ValueError("surface layer observation is not atomic")
    layer = choice.surface_layer
    confidence = choice.surface_layer_confidence
    distribution = choice.surface_layer_probs
    assert layer is not None and confidence is not None
    assert distribution is not None
    overhead_ms = choice.layer_decode_overhead_ms
    assert overhead_ms is not None
    if layer not in SURFACE_LAYER_CLASS_SET:
        raise ValueError("surface layer is outside the closed set")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isfinite(float(confidence))
        or not 0 <= float(confidence) <= 1
    ):
        raise ValueError("surface layer confidence is invalid")
    if (
        isinstance(overhead_ms, bool)
        or not isinstance(overhead_ms, (int, float))
        or not math.isfinite(float(overhead_ms))
        or not 0 <= float(overhead_ms) <= 10_000
    ):
        raise ValueError("layer decode overhead is invalid")
    if not isinstance(distribution, Mapping):
        raise ValueError("surface layer distribution must be an object")
    if set(distribution) != SURFACE_LAYER_CLASS_SET:
        raise ValueError("surface layer distribution is incomplete")
    validated: dict[str, float] = {}
    for name in SURFACE_LAYER_CLASSES:
        probability = distribution[name]
        if (
            isinstance(probability, bool)
            or not isinstance(probability, (int, float))
            or not math.isfinite(float(probability))
            or not 0 <= float(probability) <= 1
        ):
            raise ValueError("surface layer probability is invalid")
        validated[name] = float(probability)
    if not math.isclose(
        sum(validated.values()), 1.0, rel_tol=0.0, abs_tol=1e-6
    ):
        raise ValueError("surface layer distribution is not normalized")
    selected_probability = validated[layer]
    if not math.isclose(
        selected_probability, float(confidence), rel_tol=0.0, abs_tol=1e-6
    ):
        raise ValueError("surface layer confidence does not match posterior")
    if selected_probability + 1e-9 < max(validated.values()):
        raise ValueError("surface layer is not the posterior argmax")
    if not (
        type(choice.semantic_visual_sequence) is int
        and 0 < choice.semantic_visual_sequence <= request.sequence
        and type(choice.semantic_visual_captured_at_ns) is int
        and 0 < choice.semantic_visual_captured_at_ns
            <= request.captured_at_ns
    ):
        raise ValueError("surface layer provenance is not causal")
    return layer, float(confidence), validated


class LatestRequestMailbox:
    """A capacity-one mailbox; queued frames are replaced, never accumulated."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._pending: LocalVLMRequest | None = None
        self._closed = False

    def submit(self, request: LocalVLMRequest) -> LocalVLMRequest | None:
        with self._condition:
            if self._closed:
                raise RuntimeError("mailbox is closed")
            replaced, self._pending = self._pending, request
            self._condition.notify()
            return replaced

    def take(self) -> LocalVLMRequest | None:
        with self._condition:
            while self._pending is None and not self._closed:
                self._condition.wait()
            value, self._pending = self._pending, None
            return value

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()


_SAFE_ERROR_CODE_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,80}$")


def _safe_model_error_detail(exc: Exception) -> str:
    """Return a bounded safe wire detail without leaking arbitrary secrets."""

    code = getattr(exc, "error_code", None)
    if isinstance(code, str) and _SAFE_ERROR_CODE_RE.match(code):
        return f"{type(exc).__name__}:{code}"
    return type(exc).__name__


def _log_model_error(
    stage: str, request: LocalVLMRequest, exc: Exception
) -> None:
    """Best-effort structured diagnostic log to stderr for model faults."""

    message = " ".join(str(exc).split())[:240]
    payload = {
        "event": "local_vlm_model_error",
        "stage": stage,
        "request_id": request.request_id,
        "sequence": request.sequence,
        "error_type": type(exc).__name__,
        "error_code": getattr(exc, "error_code", None),
        "detail": message,
    }
    try:
        sys.stderr.write(json.dumps(payload, separators=(",", ":")) + "\n")
        sys.stderr.flush()
    except OSError:
        pass


class JSONLDecisionServer:
    """Reader/worker service for a resident backend over local process pipes."""

    def __init__(
        self,
        backend: LocalVisionBackend,
        *,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self.backend = backend
        self.clock_ns = clock_ns
        self.mailbox = LatestRequestMailbox()
        self._write_lock = threading.Lock()

    def evaluate(self, request: LocalVLMRequest) -> dict[str, Any]:
        try:
            choice = self.backend.decide(request)
        except Exception as exc:  # a model fault must never become motion
            _log_model_error("decide", request, exc)
            return _response(
                request,
                status="model_error",
                model_id=self.backend.identifier,
                now_ns=self.clock_ns(),
                detail=_safe_model_error_detail(exc),
            )
        now_ns = self.clock_ns()
        elapsed_ms = (now_ns - request.received_at_ns) / 1_000_000
        # ``captured_at_ns`` is generated by the native parent and is only an
        # echoed identity token.  Some Python runtimes use a different
        # monotonic-clock epoch, so freshness is the native-reported age at
        # submission plus time spent inside this child process.
        capture_age_ms = request.capture_age_ms + elapsed_ms
        if elapsed_ms > request.deadline_ms:
            return _response(
                request, status="deadline_exceeded",
                model_id=self.backend.identifier, now_ns=now_ns,
            )
        if capture_age_ms > MAX_FRAME_AGE_MS:
            return _response(
                request, status="stale_result",
                model_id=self.backend.identifier, now_ns=now_ns,
            )
        try:
            surface_layer_bundle = _validated_surface_layer_bundle(
                choice, request
            )
        except (KeyError, TypeError, ValueError):
            return _response(
                request,
                status="invalid_model_action",
                model_id=self.backend.identifier,
                now_ns=now_ns,
                detail="surface_layer_observation_invalid",
            )
        surface_layer_fields: dict[str, Any] = {}
        if surface_layer_bundle is not None:
            surface_layer, layer_confidence, layer_distribution = (
                surface_layer_bundle
            )
            surface_layer_fields = {
                "semantic_visual_sequence":
                    choice.semantic_visual_sequence,
                "semantic_visual_captured_at_ns":
                    choice.semantic_visual_captured_at_ns,
                "surface_layer": surface_layer,
                "surface_layer_confidence": layer_confidence,
                "surface_layer_probs": layer_distribution,
                "layer_decode_overhead_ms":
                    choice.layer_decode_overhead_ms,
            }
        obstacle_direction = choice.visual_obstacle_direction
        expected_obstacle_actions = {
            "left": ("turn_left", "strafe_left"),
            "right": ("turn_right", "strafe_right"),
            "clip": ("strafe_left", "strafe_right"),
        }.get(obstacle_direction)
        if obstacle_direction is not None and (
            expected_obstacle_actions is None
            or choice.action not in expected_obstacle_actions
            or choice.replan_requested
        ):
            return _response(
                request, status="invalid_model_action",
                model_id=self.backend.identifier, now_ns=now_ns,
                detail="visual_obstacle_direction_mismatch",
            )
        if choice.replan_requested:
            if choice.action is not None:
                return _response(
                    request, status="invalid_model_action",
                    model_id=self.backend.identifier, now_ns=now_ns,
                    detail="replan_must_not_contain_action",
                )
            confidence = choice.confidence
            confidence_is_valid = (
                confidence is not None
                and not isinstance(confidence, bool)
                and isinstance(confidence, (int, float))
                and math.isfinite(float(confidence))
                and 0 <= confidence <= 1
            )
            # Replanning is a non-actuating fail-closed result.  Once the
            # native rolling-motion window has explicitly authorized planner
            # handoff, a fresh blocked-path visual need not clear the motion
            # confidence floor: that floor exists to authorize key presses.
            # Keep this exception deliberately narrow so an arbitrary backend
            # cannot turn a weak generic abstention into a planner handoff.
            handoff_mode = request.context.get("planner_handoff_mode")
            handoff_permitted = (
                isinstance(handoff_mode, str)
                and handoff_mode in {"in_process", "return_to_caller"}
                if handoff_mode is not None
                else request.context.get("planner_handoff_enabled") is True
            )
            low_confidence_handoff_is_authorized = (
                confidence_is_valid
                and handoff_permitted
                and request.context.get("replan_eligible") is True
                and isinstance(choice.detail, str)
                and choice.detail.startswith("persistent_no_progress:")
            )
            if not confidence_is_valid or (
                confidence < request.minimum_confidence
                and not low_confidence_handoff_is_authorized
            ):
                return _response(
                    request, status="low_confidence",
                    model_id=self.backend.identifier, now_ns=now_ns,
                    confidence=(
                        float(confidence)
                        if isinstance(confidence, (int, float))
                        and not isinstance(confidence, bool)
                        and math.isfinite(float(confidence))
                        else None
                    ),
                    detail=choice.detail,
                    **surface_layer_fields,
                )
            return _response(
                request, status="replan_requested",
                model_id=self.backend.identifier, now_ns=now_ns,
                confidence=float(confidence), detail=choice.detail,
                **surface_layer_fields,
            )
        if choice.action is None:
            return _response(
                request, status="abstain", model_id=self.backend.identifier,
                now_ns=now_ns, confidence=choice.confidence,
                detail=choice.detail, **surface_layer_fields,
            )
        if choice.action not in LOCOMOTION_ACTIONS:
            return _response(
                request, status="invalid_model_action",
                model_id=self.backend.identifier, now_ns=now_ns,
            )
        confidence = choice.confidence
        if (
            confidence is None
            or isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(float(confidence))
            or not 0 <= confidence <= 1
            or confidence < request.minimum_confidence
        ):
            return _response(
                request, status="low_confidence",
                model_id=self.backend.identifier, now_ns=now_ns,
                confidence=(
                    float(confidence)
                    if isinstance(confidence, (int, float))
                    and not isinstance(confidence, bool)
                    and math.isfinite(float(confidence))
                    else None
                ),
                detail=choice.detail,
                **surface_layer_fields,
            )
        semantic_visual_sequence = choice.semantic_visual_sequence
        semantic_visual_captured_at_ns = (
            choice.semantic_visual_captured_at_ns
        )
        semantic_pair_is_valid = (
            type(semantic_visual_sequence) is int
            and 0 < semantic_visual_sequence <= request.sequence
            and type(semantic_visual_captured_at_ns) is int
            and 0 < semantic_visual_captured_at_ns <= request.captured_at_ns
        )
        if not semantic_pair_is_valid:
            return _response(
                request,
                status="invalid_model_action",
                model_id=self.backend.identifier,
                now_ns=now_ns,
                detail="semantic_visual_provenance_invalid",
            )
        return _response(
            request, status="decision", model_id=self.backend.identifier,
            now_ns=now_ns, action=choice.action, confidence=confidence,
            detail=choice.detail,
            visual_obstacle_direction=obstacle_direction,
            semantic_visual_sequence=semantic_visual_sequence,
            semantic_visual_captured_at_ns=(
                semantic_visual_captured_at_ns
            ),
            surface_layer=(
                surface_layer_bundle[0]
                if surface_layer_bundle is not None else None
            ),
            surface_layer_confidence=(
                surface_layer_bundle[1]
                if surface_layer_bundle is not None else None
            ),
            surface_layer_probs=(
                surface_layer_bundle[2]
                if surface_layer_bundle is not None else None
            ),
            layer_decode_overhead_ms=(
                choice.layer_decode_overhead_ms
                if surface_layer_bundle is not None else None
            ),
        )

    def _write(self, output: TextIO, value: Mapping[str, Any]) -> None:
        line = json.dumps(value, separators=(",", ":"), allow_nan=False)
        with self._write_lock:
            output.write(line + "\n")
            output.flush()

    def serve(
        self,
        input_stream: BinaryIO,
        output: TextIO,
        *,
        emit_ready: bool = True,
        close_backend: bool = True,
    ) -> None:
        worker = threading.Thread(
            target=self._work, args=(output,), name="wowquant-local-vlm", daemon=True
        )
        worker.start()
        if emit_ready:
            self._write(output, {
                "schema_version": SCHEMA_VERSION,
                "event": "ready",
                "model_id": self.backend.identifier,
                "transport": "stdio_jsonl",
                "actions": list(LOCOMOTION_ACTIONS),
            })
        try:
            for raw_line in input_stream:
                if len(raw_line) > MAX_LINE_BYTES:
                    self._write(output, _response(
                        None, status="invalid_request", model_id=self.backend.identifier,
                        now_ns=self.clock_ns(), detail="request line is too large",
                    ))
                    continue
                try:
                    value = json.loads(raw_line)
                    request = parse_request(value, now_ns=self.clock_ns())
                except (ValueError, TypeError, json.JSONDecodeError) as exc:
                    self._write(output, _response(
                        None, status="invalid_request", model_id=self.backend.identifier,
                        now_ns=self.clock_ns(), detail=str(exc),
                    ))
                    continue
                # Optional observer hooks let a backend feed an independent
                # capacity-one perception worker directly from read order,
                # without waiting for the decision mailbox. The contract is
                # deliberately non-actuating and requires a fast, nonblocking
                # implementation. A hook fault drops only this request and can
                # never become motion.
                observer = getattr(self.backend, "submit_observation", None)
                if request.frame_bytes is not None and observer is not None:
                    try:
                        if not callable(observer):
                            raise TypeError("submit_observation is not callable")
                        observer(request)
                    except Exception as exc:
                        _log_model_error("submit_observation", request, exc)
                        self._write(output, _response(
                            request, status="model_error",
                            model_id=self.backend.identifier,
                            now_ns=self.clock_ns(),
                            detail=_safe_model_error_detail(exc),
                        ))
                        continue
                replaced = self.mailbox.submit(request)
                if replaced is not None:
                    self._write(output, _response(
                        replaced, status="superseded", model_id=self.backend.identifier,
                        now_ns=self.clock_ns(), detail="replaced before inference",
                    ))
        finally:
            self.mailbox.close()
            worker.join()
            if close_backend:
                close = getattr(self.backend, "close", None)
                if callable(close):
                    close()

    def _work(self, output: TextIO) -> None:
        while (request := self.mailbox.take()) is not None:
            try:
                self._write(output, self.evaluate(request))
            except (BrokenPipeError, ConnectionResetError, OSError):
                self.mailbox.close()
                return


def _load_backend(specification: str, model_path: str) -> LocalVisionBackend:
    """Load an explicitly selected backend only after CLI startup."""

    module_name, separator, factory_name = specification.partition(":")
    if not separator or not module_name or not factory_name:
        raise ValueError("--backend must have the form package.module:factory")
    module = importlib.import_module(module_name)
    factory = getattr(module, factory_name, None)
    if not callable(factory):
        raise ValueError("backend factory is not callable")
    backend = factory(model_path)
    if not isinstance(getattr(backend, "identifier", None), str):
        raise ValueError("backend factory returned an invalid backend")
    if not callable(getattr(backend, "decide", None)):
        raise ValueError("backend factory returned an invalid backend")
    return backend


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Local-only exact-six vision decision service over stdio"
    )
    parser.add_argument("--backend", required=True, help="package.module:factory")
    parser.add_argument("--model-path", required=True)
    arguments = parser.parse_args()
    try:
        backend = _load_backend(arguments.backend, arguments.model_path)
    except Exception as exc:
        parser.error(f"could not load backend: {type(exc).__name__}: {exc}")
    JSONLDecisionServer(backend).serve(sys.stdin.buffer, sys.stdout)


if __name__ == "__main__":
    main()

