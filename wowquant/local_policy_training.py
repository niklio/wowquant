"""Offline training and evaluation for the actuator-free local visual policy.

This module deliberately has no capture or input-control dependency.  It consumes a
versioned JSONL manifest plus a compact NPZ embedding cache, keeps whole episodes in
chronological splits, and exports the exact small MLP manifest consumed by the native
MobileCLIP shadow adapter.

The quality gate is intentionally strict.  Open-loop computer-use receipts are useful
for exercising the plumbing, but they are not synchronized teacher demonstrations and
must not silently become a production policy.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
from PIL import Image, UnidentifiedImageError

from .locomotion_actions import LOCOMOTION_ACTIONS


SCHEMA_VERSION = 1
CROP_ORDER = ("full", "left", "center", "right")
EMBEDDING_DIMENSION = 512
# Training and native inference share the same six executable model outputs.
# Confidence rejection is an abstention handled by the controller, never a
# seventh learned ``stop`` class.
ACTIONS = LOCOMOTION_ACTIONS
NUMERIC_CONTEXT_FEATURES = (
    "bearing_sin",
    "bearing_cos",
    "cross_track",
    "distance_to_waypoint",
    "progress_delta",
    "speed",
    "stuck_seconds",
)
SOURCE_CONTEXT_FEATURES = (
    "relative_bearing_radians",
    "cross_track",
    "distance_to_waypoint",
    "progress_delta",
    "speed",
    "stuck_seconds",
)
CONTEXT_FEATURES = NUMERIC_CONTEXT_FEATURES + tuple(
    f"previous_action.{action}" for action in ACTIONS
)
INPUT_DIMENSION = len(CROP_ORDER) * EMBEDDING_DIMENSION + len(CONTEXT_FEATURES)
HIDDEN_DIMENSION = 32
MAX_CAUSAL_JOIN_NANOSECONDS = 100_000_000
MAX_CONTEXT_STALENESS_NANOSECONDS = 100_000_000
LOSSLESS_FRAME_ENCODINGS = ("png",)


class LocalPolicyDataError(ValueError):
    """Raised when a dataset or exported head violates its contract."""


@dataclass(frozen=True)
class LocalPolicySample:
    sample_id: str
    episode_id: str
    frame_sequence: int
    context_frame_sequence: int
    captured_at_ns: int
    context_observed_at_ns: int
    teacher_decided_at_ns: int
    frame_path: str
    frame_encoding: str
    frame_content_sha256: str
    frame_width: int
    frame_height: int
    frame_pixel_format: str
    action: str
    context: Mapping[str, object]
    label_quality: str
    episode_outcome: str
    teacher_action_duration_ms: float
    teacher_receipt_id: str
    location_id: str | None = None


@dataclass(frozen=True)
class EpisodeSplit:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    train_episodes: tuple[str, ...]
    validation_episodes: tuple[str, ...]
    test_episodes: tuple[str, ...]


@dataclass(frozen=True)
class QualityGateConfiguration:
    minimum_episodes: int = 9
    minimum_train_per_action: int = 20
    minimum_validation_per_action: int = 5
    minimum_test_per_action: int = 5
    minimum_successful_validation_episodes: int = 2
    minimum_successful_test_episodes: int = 2
    maximum_teacher_action_duration_ms: float = 250.0
    required_label_quality: str = "synchronized_teacher"


@dataclass(frozen=True)
class QualityGateResult:
    deployment_eligible: bool
    failures: tuple[str, ...]
    split_counts: Mapping[str, Mapping[str, int]]


@dataclass
class TrainedMLP:
    layer1_weights: np.ndarray  # [input, hidden]
    layer1_bias: np.ndarray  # [hidden]
    layer2_weights: np.ndarray  # [hidden, action]
    layer2_bias: np.ndarray  # [action]
    normalization_mean: np.ndarray
    normalization_scale: np.ndarray
    temperature: float = 1.0
    confidence_threshold: float = 0.55

    def logits(self, features: np.ndarray) -> np.ndarray:
        normalized = (features - self.normalization_mean) * self.normalization_scale
        hidden = np.maximum(normalized @ self.layer1_weights + self.layer1_bias, 0.0)
        return hidden @ self.layer2_weights + self.layer2_bias

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        return softmax(self.logits(features) / self.temperature)


class EmbeddingCache:
    """A sample-keyed, copy-free-on-load cache of four MobileCLIP embeddings."""

    def __init__(self, sample_ids: Sequence[str], crops: Mapping[str, np.ndarray]):
        ids = tuple(str(value) for value in sample_ids)
        if len(ids) != len(set(ids)):
            raise LocalPolicyDataError("embedding cache contains duplicate sample ids")
        matrices: dict[str, np.ndarray] = {}
        for crop in CROP_ORDER:
            if crop not in crops:
                raise LocalPolicyDataError(f"embedding cache is missing crop {crop!r}")
            matrix = np.asarray(crops[crop], dtype=np.float32)
            expected = (len(ids), EMBEDDING_DIMENSION)
            if matrix.shape != expected:
                raise LocalPolicyDataError(
                    f"embedding crop {crop!r} has shape {matrix.shape}, expected {expected}"
                )
            if not np.isfinite(matrix).all():
                raise LocalPolicyDataError(f"embedding crop {crop!r} contains non-finite values")
            matrices[crop] = matrix
        self.sample_ids = ids
        self.crops = matrices
        self._index = {sample_id: index for index, sample_id in enumerate(ids)}

    @classmethod
    def load(cls, path: str | Path) -> "EmbeddingCache":
        with np.load(Path(path), allow_pickle=False) as values:
            required = {"sample_ids", *CROP_ORDER}
            missing = required - set(values.files)
            if missing:
                raise LocalPolicyDataError(
                    "embedding cache is missing arrays: " + ", ".join(sorted(missing))
                )
            sample_ids = [str(value) for value in values["sample_ids"].tolist()]
            crops = {crop: values[crop] for crop in CROP_ORDER}
        return cls(sample_ids, crops)

    @classmethod
    def from_jsonl(
        cls, path: str | Path, *, maximum_records: int = 50_000
    ) -> "EmbeddingCache":
        sample_ids: list[str] = []
        crop_rows: dict[str, list[np.ndarray]] = {crop: [] for crop in CROP_ORDER}
        with Path(path).open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                if len(sample_ids) >= maximum_records:
                    raise LocalPolicyDataError(
                        f"embedding JSONL exceeds {maximum_records} records"
                    )
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise LocalPolicyDataError(
                        f"embedding JSONL line {line_number} is invalid: {exc}"
                    ) from exc
                if not isinstance(value, dict) or value.get("schema_version") != SCHEMA_VERSION:
                    raise LocalPolicyDataError(
                        f"embedding JSONL line {line_number} has the wrong schema_version"
                    )
                sample_id = value.get("sample_id")
                embeddings = value.get("embeddings")
                if not isinstance(sample_id, str) or not sample_id or not isinstance(
                    embeddings, dict
                ):
                    raise LocalPolicyDataError(
                        f"embedding JSONL line {line_number} needs sample_id and embeddings"
                    )
                sample_ids.append(sample_id)
                for crop in CROP_ORDER:
                    row = np.asarray(embeddings.get(crop), dtype=np.float32)
                    if row.shape != (EMBEDDING_DIMENSION,) or not np.isfinite(row).all():
                        raise LocalPolicyDataError(
                            f"embedding JSONL line {line_number} crop {crop!r} is not 512 finite floats"
                        )
                    crop_rows[crop].append(row)
        if not sample_ids:
            raise LocalPolicyDataError("embedding JSONL contains no records")
        return cls(
            sample_ids,
            {crop: np.stack(rows) for crop, rows in crop_rows.items()},
        )

    @classmethod
    def write(
        cls,
        path: str | Path,
        sample_ids: Sequence[str],
        crops: Mapping[str, np.ndarray],
    ) -> None:
        validated = cls(sample_ids, crops)
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            destination,
            sample_ids=np.asarray(validated.sample_ids),
            **validated.crops,
        )

    def features_for(self, samples: Sequence[LocalPolicySample]) -> np.ndarray:
        rows = np.empty((len(samples), INPUT_DIMENSION), dtype=np.float32)
        for row_index, sample in enumerate(samples):
            try:
                embedding_index = self._index[sample.sample_id]
            except KeyError as exc:
                raise LocalPolicyDataError(
                    f"embedding cache has no row for sample {sample.sample_id!r}"
                ) from exc
            offset = 0
            for crop in CROP_ORDER:
                vector = self.crops[crop][embedding_index]
                norm = float(np.linalg.norm(vector))
                if not math.isfinite(norm) or norm <= 1e-12:
                    raise LocalPolicyDataError(
                        f"sample {sample.sample_id!r} crop {crop!r} has zero/invalid L2 norm"
                    )
                rows[row_index, offset : offset + EMBEDDING_DIMENSION] = vector / norm
                offset += EMBEDDING_DIMENSION
            context = _context_vector(sample.context, sample.sample_id)
            rows[row_index, offset:] = context
        return rows


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LocalPolicyDataError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise LocalPolicyDataError(f"{name} must be a finite number")
    return result


def _context_vector(context: Mapping[str, object], sample_id: str) -> np.ndarray:
    bearing = _finite_number(
        context.get("relative_bearing_radians"),
        f"sample {sample_id} context.relative_bearing_radians",
    )
    if not -math.pi <= bearing <= math.pi:
        raise LocalPolicyDataError(
            f"sample {sample_id} context.relative_bearing_radians must be in [-pi, pi]"
        )
    cross_track = _finite_number(
        context.get("cross_track"), f"sample {sample_id} context.cross_track"
    )
    distance = _finite_number(
        context.get("distance_to_waypoint"),
        f"sample {sample_id} context.distance_to_waypoint",
    )
    progress = _finite_number(
        context.get("progress_delta"), f"sample {sample_id} context.progress_delta"
    )
    speed = _finite_number(context.get("speed"), f"sample {sample_id} context.speed")
    stuck = _finite_number(
        context.get("stuck_seconds"), f"sample {sample_id} context.stuck_seconds"
    )
    if distance < 0 or speed < 0 or stuck < 0:
        raise LocalPolicyDataError(
            f"sample {sample_id} distance, speed, and stuck_seconds must be nonnegative"
        )
    values = [
        math.sin(bearing),
        math.cos(bearing),
        cross_track,
        distance,
        progress,
        speed,
        stuck,
    ]
    previous = context.get("previous_action")
    if previous is not None and previous not in ACTIONS:
        raise LocalPolicyDataError(
            f"sample {sample_id} has invalid context.previous_action {previous!r}"
        )
    values.extend(1.0 if previous == action else 0.0 for action in ACTIONS)
    return np.asarray(values, dtype=np.float32)


def load_manifest(path: str | Path) -> list[LocalPolicySample]:
    manifest_path = Path(path).resolve()
    result: list[LocalPolicySample] = []
    seen: set[str] = set()
    with manifest_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise LocalPolicyDataError(
                    f"manifest line {line_number} is not valid JSON: {exc}"
                ) from exc
            if not isinstance(value, dict) or value.get("schema_version") != SCHEMA_VERSION:
                raise LocalPolicyDataError(
                    f"manifest line {line_number} must use schema_version {SCHEMA_VERSION}"
                )
            sample_id = value.get("sample_id")
            episode_id = value.get("episode_id")
            frame_path = value.get("frame_path")
            action = value.get("action")
            if not isinstance(sample_id, str) or not sample_id:
                raise LocalPolicyDataError(f"manifest line {line_number} has no sample_id")
            if sample_id in seen:
                raise LocalPolicyDataError(f"manifest contains duplicate sample_id {sample_id!r}")
            seen.add(sample_id)
            if not isinstance(episode_id, str) or not episode_id:
                raise LocalPolicyDataError(f"sample {sample_id} has no episode_id")
            frame_sequence = value.get("frame_sequence")
            context_frame_sequence = value.get("context_frame_sequence")
            if (
                isinstance(frame_sequence, bool)
                or not isinstance(frame_sequence, int)
                or frame_sequence < 0
                or context_frame_sequence != frame_sequence
            ):
                raise LocalPolicyDataError(
                    f"sample {sample_id} must have equal frame_sequence and context_frame_sequence"
                )
            if not isinstance(frame_path, str) or not frame_path:
                raise LocalPolicyDataError(f"sample {sample_id} has no frame_path")
            declared_frame_path = Path(frame_path)
            resolved_frame_path = (
                declared_frame_path.resolve()
                if declared_frame_path.is_absolute()
                else (manifest_path.parent / declared_frame_path).resolve()
            )
            if not declared_frame_path.is_absolute():
                try:
                    resolved_frame_path.relative_to(manifest_path.parent)
                except ValueError as exc:
                    raise LocalPolicyDataError(
                        f"sample {sample_id} frame_path escapes the manifest directory"
                    ) from exc
            if action not in ACTIONS:
                raise LocalPolicyDataError(f"sample {sample_id} has invalid action {action!r}")
            timestamp = value.get("captured_at_ns")
            if isinstance(timestamp, bool) or not isinstance(timestamp, int) or timestamp < 0:
                raise LocalPolicyDataError(f"sample {sample_id} has invalid captured_at_ns")
            context_timestamp = value.get("context_observed_at_ns")
            teacher_timestamp = value.get("teacher_decided_at_ns")
            if (
                isinstance(context_timestamp, bool)
                or not isinstance(context_timestamp, int)
                or isinstance(teacher_timestamp, bool)
                or not isinstance(teacher_timestamp, int)
                or not context_timestamp <= timestamp <= teacher_timestamp
                or timestamp - context_timestamp > MAX_CONTEXT_STALENESS_NANOSECONDS
                or teacher_timestamp - timestamp > MAX_CAUSAL_JOIN_NANOSECONDS
            ):
                raise LocalPolicyDataError(
                    f"sample {sample_id} has missing, non-causal, or stale synchronized timestamps"
                )
            frame_encoding = value.get("frame_encoding")
            if frame_encoding not in LOSSLESS_FRAME_ENCODINGS:
                raise LocalPolicyDataError(
                    f"sample {sample_id} must reference a lossless frame encoding"
                )
            content_hash = value.get("frame_content_sha256")
            if (
                not isinstance(content_hash, str)
                or len(content_hash) != 64
                or any(character not in "0123456789abcdef" for character in content_hash)
            ):
                raise LocalPolicyDataError(
                    f"sample {sample_id} has no lowercase SHA-256 frame identity"
                )
            frame_width = value.get("frame_width")
            frame_height = value.get("frame_height")
            frame_pixel_format = value.get("frame_pixel_format")
            if (
                isinstance(frame_width, bool)
                or not isinstance(frame_width, int)
                or isinstance(frame_height, bool)
                or not isinstance(frame_height, int)
                or not 0 < frame_width <= 16_384
                or not 0 < frame_height <= 16_384
                or frame_pixel_format != "BGRA8"
            ):
                raise LocalPolicyDataError(
                    f"sample {sample_id} has invalid frame geometry or pixel format"
                )
            if not resolved_frame_path.is_file():
                raise LocalPolicyDataError(
                    f"sample {sample_id} lossless frame does not exist: {resolved_frame_path}"
                )
            digest = hashlib.sha256()
            with resolved_frame_path.open("rb") as frame_stream:
                for chunk in iter(lambda: frame_stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != content_hash:
                raise LocalPolicyDataError(
                    f"sample {sample_id} frame_content_sha256 does not match frame bytes"
                )
            with resolved_frame_path.open("rb") as frame_stream:
                if frame_stream.read(8) != b"\x89PNG\r\n\x1a\n":
                    raise LocalPolicyDataError(
                        f"sample {sample_id} has an invalid PNG signature"
                    )
            try:
                with Image.open(resolved_frame_path) as image:
                    if image.format != "PNG" or image.size != (frame_width, frame_height):
                        raise LocalPolicyDataError(
                            f"sample {sample_id} decoded PNG geometry disagrees with metadata"
                        )
                    image.verify()
            except (UnidentifiedImageError, OSError) as exc:
                raise LocalPolicyDataError(
                    f"sample {sample_id} PNG cannot be decoded"
                ) from exc
            context = value.get("context")
            if not isinstance(context, dict):
                raise LocalPolicyDataError(f"sample {sample_id} has no context object")
            _context_vector(context, sample_id)
            duration = _finite_number(
                value.get("teacher_action_duration_ms"),
                f"sample {sample_id} teacher_action_duration_ms",
            )
            if duration < 0:
                raise LocalPolicyDataError(
                    f"sample {sample_id} teacher_action_duration_ms cannot be negative"
                )
            quality = value.get("label_quality", "unknown")
            outcome = value.get("episode_outcome", "unknown")
            if not isinstance(quality, str) or not isinstance(outcome, str):
                raise LocalPolicyDataError(f"sample {sample_id} has invalid provenance")
            location = value.get("location_id")
            if location is not None and (not isinstance(location, str) or not location):
                raise LocalPolicyDataError(f"sample {sample_id} has invalid location_id")
            receipt = value.get("teacher_receipt_id")
            if not isinstance(receipt, str) or not receipt:
                raise LocalPolicyDataError(f"sample {sample_id} has no teacher_receipt_id")
            result.append(
                LocalPolicySample(
                    sample_id=sample_id,
                    episode_id=episode_id,
                    frame_sequence=frame_sequence,
                    context_frame_sequence=context_frame_sequence,
                    captured_at_ns=timestamp,
                    context_observed_at_ns=context_timestamp,
                    teacher_decided_at_ns=teacher_timestamp,
                    frame_path=str(resolved_frame_path),
                    frame_encoding=frame_encoding,
                    frame_content_sha256=content_hash,
                    frame_width=frame_width,
                    frame_height=frame_height,
                    frame_pixel_format=frame_pixel_format,
                    action=action,
                    context=context,
                    label_quality=quality,
                    episode_outcome=outcome,
                    teacher_action_duration_ms=duration,
                    teacher_receipt_id=receipt,
                    location_id=location,
                )
            )
    if not result:
        raise LocalPolicyDataError("manifest contains no samples")
    all_timestamps = [sample.captured_at_ns for sample in result]
    if all_timestamps != sorted(all_timestamps):
        raise LocalPolicyDataError("manifest samples must be globally chronological")
    receipts = [sample.teacher_receipt_id for sample in result]
    if len(receipts) != len(set(receipts)):
        raise LocalPolicyDataError("manifest contains duplicate teacher_receipt_id values")
    by_episode: dict[str, list[LocalPolicySample]] = {}
    for sample in result:
        by_episode.setdefault(sample.episode_id, []).append(sample)
    for episode, episode_samples in by_episode.items():
        timestamps = [sample.captured_at_ns for sample in episode_samples]
        if timestamps != sorted(timestamps) or len(timestamps) != len(set(timestamps)):
            raise LocalPolicyDataError(
                f"episode {episode!r} is not strictly chronological in the manifest"
            )
    episode_blocks: list[str] = []
    for sample in result:
        if not episode_blocks or episode_blocks[-1] != sample.episode_id:
            episode_blocks.append(sample.episode_id)
    if len(episode_blocks) != len(set(episode_blocks)):
        raise LocalPolicyDataError("episode samples must form contiguous manifest blocks")
    return result


def chronological_episode_split(
    samples: Sequence[LocalPolicySample],
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> EpisodeSplit:
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise LocalPolicyDataError("split fractions must be between zero and one")
    if train_fraction + validation_fraction >= 1:
        raise LocalPolicyDataError("train and validation fractions must leave a test split")

    episodes: dict[str, list[int]] = {}
    for index, sample in enumerate(samples):
        episodes.setdefault(sample.episode_id, []).append(index)
    if len(episodes) < 3:
        raise LocalPolicyDataError("at least three complete episodes are required")
    ordered = sorted(
        episodes,
        key=lambda episode: min(samples[index].captured_at_ns for index in episodes[episode]),
    )
    counts = np.asarray([len(episodes[episode]) for episode in ordered], dtype=np.int64)
    cumulative = np.cumsum(counts)
    total = int(cumulative[-1])

    def boundary(target: float, lower: int, upper: int) -> int:
        candidates = range(lower, upper + 1)
        # Boundary i means episodes [0, i) are on the left.
        return min(candidates, key=lambda i: abs(int(cumulative[i - 1]) - target))

    train_end = boundary(total * train_fraction, 1, len(ordered) - 2)
    validation_target = total * (train_fraction + validation_fraction)
    validation_end = boundary(validation_target, train_end + 1, len(ordered) - 1)
    train_episodes = tuple(ordered[:train_end])
    validation_episodes = tuple(ordered[train_end:validation_end])
    test_episodes = tuple(ordered[validation_end:])

    def indices(selected: Iterable[str]) -> np.ndarray:
        return np.asarray(
            [index for episode in selected for index in episodes[episode]], dtype=np.int64
        )

    return EpisodeSplit(
        train=indices(train_episodes),
        validation=indices(validation_episodes),
        test=indices(test_episodes),
        train_episodes=train_episodes,
        validation_episodes=validation_episodes,
        test_episodes=test_episodes,
    )


def _action_counts(samples: Sequence[LocalPolicySample], indices: np.ndarray) -> dict[str, int]:
    counts = {action: 0 for action in ACTIONS}
    for index in indices.tolist():
        counts[samples[index].action] += 1
    return counts


def assess_quality(
    samples: Sequence[LocalPolicySample],
    split: EpisodeSplit,
    configuration: QualityGateConfiguration = QualityGateConfiguration(),
) -> QualityGateResult:
    failures: list[str] = []
    episode_count = len({sample.episode_id for sample in samples})
    if episode_count < configuration.minimum_episodes:
        failures.append(
            f"only {episode_count} episodes; need at least {configuration.minimum_episodes}"
        )

    split_indices = {
        "train": split.train,
        "validation": split.validation,
        "test": split.test,
    }
    split_counts = {
        name: _action_counts(samples, indices) for name, indices in split_indices.items()
    }
    minima = {
        "train": configuration.minimum_train_per_action,
        "validation": configuration.minimum_validation_per_action,
        "test": configuration.minimum_test_per_action,
    }
    for split_name, counts in split_counts.items():
        for action, count in counts.items():
            if count < minima[split_name]:
                failures.append(
                    f"{split_name} has {count} {action} samples; need {minima[split_name]}"
                )

    bad_quality = sum(
        sample.label_quality != configuration.required_label_quality for sample in samples
    )
    if bad_quality:
        failures.append(
            f"{bad_quality} samples are not {configuration.required_label_quality!r} labels"
        )
    long_actions = sum(
        sample.teacher_action_duration_ms
        > configuration.maximum_teacher_action_duration_ms
        for sample in samples
    )
    if long_actions:
        failures.append(
            f"{long_actions} samples exceed the {configuration.maximum_teacher_action_duration_ms:g} ms teacher-action limit"
        )

    def successful_episodes(indices: np.ndarray) -> int:
        return len(
            {
                samples[index].episode_id
                for index in indices.tolist()
                if samples[index].episode_outcome == "success"
            }
        )

    validation_successes = successful_episodes(split.validation)
    test_successes = successful_episodes(split.test)
    if validation_successes < configuration.minimum_successful_validation_episodes:
        failures.append(
            f"validation has {validation_successes} successful episodes; need {configuration.minimum_successful_validation_episodes}"
        )
    if test_successes < configuration.minimum_successful_test_episodes:
        failures.append(
            f"test has {test_successes} successful episodes; need {configuration.minimum_successful_test_episodes}"
        )

    # A location in more than one split is not automatically leakage: forward and
    # return legs may intentionally share a city.  It is reported so the audit can
    # decide whether the held-out claim is by leg or by location.
    locations: dict[str, set[str]] = {}
    for split_name, indices in split_indices.items():
        for index in indices.tolist():
            location = samples[index].location_id
            if location:
                locations.setdefault(location, set()).add(split_name)
    for location, names in sorted(locations.items()):
        if len(names) > 1:
            failures.append(
                f"location_id {location!r} crosses splits ({', '.join(sorted(names))})"
            )

    return QualityGateResult(
        deployment_eligible=not failures,
        failures=tuple(failures),
        split_counts=split_counts,
    )


def labels_for(samples: Sequence[LocalPolicySample]) -> np.ndarray:
    action_index = {action: index for index, action in enumerate(ACTIONS)}
    return np.asarray([action_index[sample.action] for sample in samples], dtype=np.int64)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    values = np.exp(shifted)
    return values / np.sum(values, axis=1, keepdims=True)


def _negative_log_likelihood(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    probabilities = softmax(logits / temperature)
    selected = probabilities[np.arange(len(labels)), labels]
    return float(-np.mean(np.log(np.maximum(selected, 1e-12))))


def calibrate_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    if not len(labels):
        raise LocalPolicyDataError("temperature calibration needs validation samples")
    candidates = np.exp(np.linspace(math.log(0.20), math.log(5.0), 161))
    losses = np.asarray(
        [_negative_log_likelihood(logits, labels, float(value)) for value in candidates]
    )
    return float(candidates[int(np.argmin(losses))])


def _balanced_class_weights(labels: np.ndarray) -> np.ndarray:
    counts = np.bincount(labels, minlength=len(ACTIONS))
    missing = [ACTIONS[index] for index, count in enumerate(counts) if count == 0]
    if missing:
        raise LocalPolicyDataError(
            "training split has no samples for: " + ", ".join(missing)
        )
    weights = len(labels) / (len(ACTIONS) * counts.astype(np.float64))
    # Bound extreme gradients while still correcting meaningful imbalance.
    return np.clip(weights, 0.25, 4.0).astype(np.float32)


def train_mlp(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    validation_features: np.ndarray,
    validation_labels: np.ndarray,
    *,
    epochs: int = 100,
    batch_size: int = 64,
    learning_rate: float = 2e-3,
    weight_decay: float = 1e-4,
    patience: int = 15,
    seed: int = 7,
    confidence_threshold: float = 0.55,
) -> tuple[TrainedMLP, Mapping[str, object]]:
    if train_features.ndim != 2 or train_features.shape[1] != INPUT_DIMENSION:
        raise LocalPolicyDataError(
            f"train features must have shape [n, {INPUT_DIMENSION}]"
        )
    if validation_features.ndim != 2 or validation_features.shape[1] != INPUT_DIMENSION:
        raise LocalPolicyDataError(
            f"validation features must have shape [n, {INPUT_DIMENSION}]"
        )
    if len(train_features) != len(train_labels) or len(validation_features) != len(
        validation_labels
    ):
        raise LocalPolicyDataError("feature and label row counts differ")
    if epochs <= 0 or batch_size <= 0 or not 0 < confidence_threshold <= 1:
        raise LocalPolicyDataError("invalid training configuration")

    mean = np.mean(train_features, axis=0, dtype=np.float64).astype(np.float32)
    standard_deviation = np.std(train_features, axis=0, dtype=np.float64).astype(np.float32)
    scale = 1.0 / np.maximum(standard_deviation, 1e-5)
    train_x = ((train_features - mean) * scale).astype(np.float32)
    validation_x = ((validation_features - mean) * scale).astype(np.float32)
    rng = np.random.default_rng(seed)
    w1 = (
        rng.standard_normal((INPUT_DIMENSION, HIDDEN_DIMENSION), dtype=np.float32)
        * np.float32(math.sqrt(2.0 / INPUT_DIMENSION))
    )
    b1 = np.zeros(HIDDEN_DIMENSION, dtype=np.float32)
    w2 = (
        rng.standard_normal((HIDDEN_DIMENSION, len(ACTIONS)), dtype=np.float32)
        * np.float32(math.sqrt(2.0 / HIDDEN_DIMENSION))
    )
    b2 = np.zeros(len(ACTIONS), dtype=np.float32)
    parameters = [w1, b1, w2, b2]
    first_moments = [np.zeros_like(value) for value in parameters]
    second_moments = [np.zeros_like(value) for value in parameters]
    class_weights = _balanced_class_weights(train_labels)
    best_loss = math.inf
    best_values = [value.copy() for value in parameters]
    best_epoch = 0
    without_improvement = 0
    step = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(train_x))
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            x = train_x[indices]
            y = train_labels[indices]
            hidden_pre = x @ w1 + b1
            hidden = np.maximum(hidden_pre, 0.0)
            probabilities = softmax(hidden @ w2 + b2)
            sample_weights = class_weights[y]
            gradient_logits = probabilities
            gradient_logits[np.arange(len(y)), y] -= 1.0
            gradient_logits *= (sample_weights / np.sum(sample_weights))[:, None]
            gradient_w2 = hidden.T @ gradient_logits + weight_decay * w2
            gradient_b2 = np.sum(gradient_logits, axis=0)
            gradient_hidden = gradient_logits @ w2.T
            gradient_hidden[hidden_pre <= 0] = 0
            gradient_w1 = x.T @ gradient_hidden + weight_decay * w1
            gradient_b1 = np.sum(gradient_hidden, axis=0)
            gradients = [gradient_w1, gradient_b1, gradient_w2, gradient_b2]

            step += 1
            beta1, beta2 = 0.9, 0.999
            for index, (parameter, gradient) in enumerate(zip(parameters, gradients)):
                first_moments[index] *= beta1
                first_moments[index] += (1 - beta1) * gradient
                second_moments[index] *= beta2
                second_moments[index] += (1 - beta2) * gradient * gradient
                corrected_first = first_moments[index] / (1 - beta1**step)
                corrected_second = second_moments[index] / (1 - beta2**step)
                parameter -= learning_rate * corrected_first / (
                    np.sqrt(corrected_second) + 1e-8
                )

        validation_hidden = np.maximum(validation_x @ w1 + b1, 0.0)
        validation_logits = validation_hidden @ w2 + b2
        validation_loss = _negative_log_likelihood(
            validation_logits, validation_labels, 1.0
        )
        history.append({"epoch": float(epoch), "validation_nll": validation_loss})
        if validation_loss < best_loss - 1e-5:
            best_loss = validation_loss
            best_epoch = epoch
            best_values = [value.copy() for value in parameters]
            without_improvement = 0
        else:
            without_improvement += 1
            if without_improvement >= patience:
                break

    w1, b1, w2, b2 = best_values
    model = TrainedMLP(
        layer1_weights=w1,
        layer1_bias=b1,
        layer2_weights=w2,
        layer2_bias=b2,
        normalization_mean=mean,
        normalization_scale=scale,
        confidence_threshold=confidence_threshold,
    )
    validation_logits = model.logits(validation_features)
    model.temperature = calibrate_temperature(validation_logits, validation_labels)
    return model, {
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_nll_before_calibration": best_loss,
        "class_weights": {
            action: float(class_weights[index]) for index, action in enumerate(ACTIONS)
        },
        "history": history,
    }


def classification_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray | None = None,
    *,
    calibration_bins: int = 10,
) -> Mapping[str, object]:
    confusion = np.zeros((len(ACTIONS), len(ACTIONS)), dtype=np.int64)
    abstentions = 0
    for expected, predicted in zip(labels.tolist(), predictions.tolist()):
        if 0 <= predicted < len(ACTIONS):
            confusion[expected, predicted] += 1
        else:
            abstentions += 1
    per_action: dict[str, dict[str, float | int]] = {}
    recalls: list[float] = []
    f1_values: list[float] = []
    for index, action in enumerate(ACTIONS):
        true_positive = int(confusion[index, index])
        support = int(np.sum(confusion[index]))
        predicted_count = int(np.sum(confusion[:, index]))
        recall = true_positive / support if support else 0.0
        precision = true_positive / predicted_count if predicted_count else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        recalls.append(recall)
        f1_values.append(f1)
        per_action[action] = {
            "support": support,
            "predicted": predicted_count,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    result: dict[str, object] = {
        "samples": int(len(labels)),
        "accuracy": float(np.mean(labels == predictions)) if len(labels) else 0.0,
        "balanced_accuracy": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1_values)),
        "per_action": per_action,
        "confusion_matrix": confusion.tolist(),
        "abstentions": abstentions,
        "coverage": 1.0 - abstentions / len(labels) if len(labels) else 0.0,
    }
    if probabilities is not None:
        if probabilities.shape != (len(labels), len(ACTIONS)):
            raise LocalPolicyDataError("probability matrix has the wrong shape")
        result["nll"] = _negative_log_likelihood(
            np.log(np.maximum(probabilities, 1e-12)), labels, 1.0
        )
        targets = np.eye(len(ACTIONS), dtype=np.float32)[labels]
        result["brier_score"] = float(np.mean(np.sum((probabilities - targets) ** 2, axis=1)))
        confidence = np.max(probabilities, axis=1)
        correct = (predictions == labels).astype(np.float32)
        error = 0.0
        edges = np.linspace(0.0, 1.0, calibration_bins + 1)
        for bin_index in range(calibration_bins):
            lower, upper = edges[bin_index], edges[bin_index + 1]
            selected = (confidence >= lower) & (
                confidence <= upper if bin_index == calibration_bins - 1 else confidence < upper
            )
            if np.any(selected):
                error += float(np.mean(selected)) * abs(
                    float(np.mean(confidence[selected])) - float(np.mean(correct[selected]))
                )
        result["expected_calibration_error"] = error
    return result


def evaluate_model(
    model: TrainedMLP, features: np.ndarray, labels: np.ndarray
) -> Mapping[str, object]:
    probabilities = model.probabilities(features)
    raw = np.argmax(probabilities, axis=1)
    gated = raw.copy()
    gated[np.max(probabilities, axis=1) < model.confidence_threshold] = -1
    selected = gated >= 0
    return {
        "raw": classification_metrics(labels, raw, probabilities),
        # Do not feed the -1 abstention sentinel into the confusion matrix: in
        # NumPy it would alias the last executable action (strafe_right).
        "confidence_gated": classification_metrics(labels[selected], gated[selected]),
        "confidence_threshold": model.confidence_threshold,
        "abstention_rate": float(np.mean(~selected)),
        "selective_accuracy": (
            float(np.mean(gated[selected] == labels[selected])) if np.any(selected) else None
        ),
    }


def baseline_metrics(train_labels: np.ndarray, test_labels: np.ndarray) -> Mapping[str, object]:
    majority = int(np.argmax(np.bincount(train_labels, minlength=len(ACTIONS))))
    return {
        "always_forward": classification_metrics(
            test_labels, np.full_like(test_labels, ACTIONS.index("forward"))
        ),
        "train_majority": {
            "action": ACTIONS[majority],
            **classification_metrics(test_labels, np.full_like(test_labels, majority)),
        },
    }


def export_head_manifest(
    path: str | Path,
    model: TrainedMLP,
    *,
    identifier: str,
    deployment_eligible: bool,
    dataset_id: str,
    training_examples: int,
    held_out_examples: int,
    training_metadata: Mapping[str, object],
) -> None:
    if not identifier or len(identifier) > 120:
        raise LocalPolicyDataError("head identifier must contain 1-120 characters")
    if not dataset_id or training_examples <= 0 or held_out_examples <= 0:
        raise LocalPolicyDataError("head provenance needs dataset id and positive sample counts")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "identifier": identifier,
        "crop_order": list(CROP_ORDER),
        "embedding_dimension": EMBEDDING_DIMENSION,
        "context_features": list(CONTEXT_FEATURES),
        "input_dimension": INPUT_DIMENSION,
        "hidden_dimension": HIDDEN_DIMENSION,
        "actions": list(ACTIONS),
        "normalization": {
            "mean": model.normalization_mean.astype(float).tolist(),
            "scale": model.normalization_scale.astype(float).tolist(),
        },
        # Native inference stores output-neuron rows contiguously.
        "layer1_weights": model.layer1_weights.T.astype(float).tolist(),
        "layer1_bias": model.layer1_bias.astype(float).tolist(),
        "layer2_weights": model.layer2_weights.T.astype(float).tolist(),
        "layer2_bias": model.layer2_bias.astype(float).tolist(),
        "temperature": float(model.temperature),
        "confidence_threshold": float(model.confidence_threshold),
        "provenance": {
            "deployment_eligible": bool(deployment_eligible),
            "dataset_id": dataset_id,
            "training_examples": int(training_examples),
            "held_out_examples": int(held_out_examples),
        },
        "training": {
            "deployment_eligible": bool(deployment_eligible),
            **training_metadata,
        },
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def run_training(
    manifest_path: str | Path,
    embedding_cache_path: str | Path,
    output_head_path: str | Path,
    report_path: str | Path,
    *,
    identifier: str,
    allow_insufficient_data: bool = False,
    confidence_threshold: float = 0.55,
    epochs: int = 100,
    seed: int = 7,
) -> Mapping[str, object]:
    samples = load_manifest(manifest_path)
    cache = EmbeddingCache.load(embedding_cache_path)
    features = cache.features_for(samples)
    labels = labels_for(samples)
    split = chronological_episode_split(samples)
    quality = assess_quality(samples, split)
    if not quality.deployment_eligible and not allow_insufficient_data:
        report = {
            "schema_version": SCHEMA_VERSION,
            "status": "quality_gate_failed",
            "deployment_eligible": False,
            "quality_gate_failures": list(quality.failures),
            "split_action_counts": quality.split_counts,
            "head_exported": False,
        }
        _write_report(report_path, report)
        raise LocalPolicyDataError(
            "dataset failed deployment quality gates; no head was exported"
        )

    model, training = train_mlp(
        features[split.train],
        labels[split.train],
        features[split.validation],
        labels[split.validation],
        epochs=epochs,
        seed=seed,
        confidence_threshold=confidence_threshold,
    )
    evaluation = evaluate_model(model, features[split.test], labels[split.test])
    baselines = baseline_metrics(labels[split.train], labels[split.test])
    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "trained" if quality.deployment_eligible else "trained_non_deployable",
        "deployment_eligible": quality.deployment_eligible,
        "quality_gate_failures": list(quality.failures),
        "split_action_counts": quality.split_counts,
        "split_episodes": {
            "train": list(split.train_episodes),
            "validation": list(split.validation_episodes),
            "test": list(split.test_episodes),
        },
        "training": training,
        "test": evaluation,
        "baselines": baselines,
        "head_exported": True,
    }
    export_head_manifest(
        output_head_path,
        model,
        identifier=identifier,
        deployment_eligible=quality.deployment_eligible,
        dataset_id=Path(manifest_path).stem,
        training_examples=len(split.train),
        held_out_examples=len(split.test),
        training_metadata={
            "manifest": str(Path(manifest_path).resolve()),
            "embedding_cache": str(Path(embedding_cache_path).resolve()),
            "quality_gate_failures": list(quality.failures),
            "test_macro_f1": evaluation["confidence_gated"]["macro_f1"],
            "always_forward_macro_f1": baselines["always_forward"]["macro_f1"],
        },
    )
    _write_report(report_path, report)
    return report


def _write_report(path: str | Path, payload: Mapping[str, object]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")

