"""Verify and merge finalized native shadow-policy episode datasets."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Mapping, Sequence

from .local_policy_training import LocalPolicyDataError, LocalPolicySample, load_manifest


MANIFEST_FILENAME = "manifest.json"
RECORDS_FILENAME = "records.jsonl"
MAXIMUM_EPISODES = 10_000
MAXIMUM_TOTAL_RECORDS = 2_000_000


@dataclass(frozen=True)
class VerifiedEpisode:
    root: Path
    manifest: Mapping[str, object]
    records: tuple[Mapping[str, object], ...]
    samples: tuple[LocalPolicySample, ...]

    @property
    def episode_id(self) -> str:
        return str(self.manifest["episode_id"])

    @property
    def first_timestamp(self) -> int:
        return int(self.manifest["first_captured_at_ns"])

    @property
    def last_timestamp(self) -> int:
        return int(self.manifest["last_captured_at_ns"])


def _integer(
    value: object, name: str, *, minimum: int = 0, maximum: int | None = None
) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise LocalPolicyDataError(f"episode manifest {name} is invalid")
    if maximum is not None and value > maximum:
        raise LocalPolicyDataError(f"episode manifest {name} exceeds its bound")
    return value


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _episode_root(value: str | Path) -> Path:
    path = Path(value).resolve()
    if path.is_dir():
        return path
    if path.is_file() and path.name == MANIFEST_FILENAME:
        return path.parent
    raise LocalPolicyDataError(
        f"episode input must be a directory or {MANIFEST_FILENAME}: {path}"
    )


def verify_episode(value: str | Path) -> VerifiedEpisode:
    root = _episode_root(value)
    manifest_path = root / MANIFEST_FILENAME
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LocalPolicyDataError(f"cannot read episode manifest {manifest_path}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise LocalPolicyDataError(f"episode manifest {manifest_path} is not schema v1")
    episode_id = manifest.get("episode_id")
    outcome = manifest.get("episode_outcome")
    location = manifest.get("location_id")
    if not isinstance(episode_id, str) or not episode_id:
        raise LocalPolicyDataError("episode manifest has no episode_id")
    if outcome not in ("success", "failure", "aborted"):
        raise LocalPolicyDataError(f"episode {episode_id!r} has invalid outcome")
    if location is not None and (not isinstance(location, str) or not location):
        raise LocalPolicyDataError(f"episode {episode_id!r} has invalid location_id")
    if manifest.get("records_path") != RECORDS_FILENAME:
        raise LocalPolicyDataError(
            f"episode {episode_id!r} records_path must be {RECORDS_FILENAME!r}"
        )
    record_count = _integer(manifest.get("record_count"), "record_count", minimum=1)
    maximum_records = _integer(manifest.get("maximum_records"), "maximum_records", minimum=1)
    if record_count > maximum_records:
        raise LocalPolicyDataError(f"episode {episode_id!r} exceeds maximum_records")
    maximum_context_age = _integer(
        manifest.get("maximum_context_age_ns"),
        "maximum_context_age_ns",
        minimum=1,
        maximum=100_000_000,
    )
    maximum_teacher_latency = _integer(
        manifest.get("maximum_teacher_latency_ns"),
        "maximum_teacher_latency_ns",
        minimum=1,
        maximum=100_000_000,
    )
    maximum_dimension = _integer(
        manifest.get("maximum_frame_dimension"),
        "maximum_frame_dimension",
        minimum=256,
        maximum=4_096,
    )
    maximum_dataset_bytes = _integer(
        manifest.get("maximum_dataset_bytes"), "maximum_dataset_bytes", minimum=1
    )
    declared_frame_bytes = _integer(manifest.get("frame_bytes"), "frame_bytes", minimum=1)
    if declared_frame_bytes > maximum_dataset_bytes:
        raise LocalPolicyDataError(f"episode {episode_id!r} frame bytes exceed manifest bound")

    records_path = root / RECORDS_FILENAME
    try:
        raw = records_path.read_bytes()
    except OSError as exc:
        raise LocalPolicyDataError(f"cannot read {records_path}") from exc
    declared_digest = manifest.get("records_sha256")
    if (
        not isinstance(declared_digest, str)
        or len(declared_digest) != 64
        or declared_digest != _sha256(raw)
    ):
        raise LocalPolicyDataError(f"episode {episode_id!r} records digest mismatch")
    if not raw.endswith(b"\n"):
        raise LocalPolicyDataError(f"episode {episode_id!r} records are not newline terminated")
    raw_lines = raw.splitlines()
    if len(raw_lines) != record_count:
        raise LocalPolicyDataError(f"episode {episode_id!r} record count mismatch")
    try:
        records = tuple(json.loads(line) for line in raw_lines)
    except json.JSONDecodeError as exc:
        raise LocalPolicyDataError(f"episode {episode_id!r} has invalid record JSON") from exc
    if not all(isinstance(record, dict) for record in records):
        raise LocalPolicyDataError(f"episode {episode_id!r} has a non-object record")

    # The trainer's strict loader verifies every PNG signature/digest/dimension,
    # causal join, sequence identity, and within-episode chronology.
    samples = tuple(load_manifest(records_path))
    if len(samples) != record_count:
        raise LocalPolicyDataError(f"episode {episode_id!r} parsed record count mismatch")
    if any(
        sample.episode_id != episode_id
        or sample.episode_outcome != outcome
        or sample.location_id != location
        for sample in samples
    ):
        raise LocalPolicyDataError(f"episode {episode_id!r} metadata disagrees with records")
    first, last = samples[0], samples[-1]
    bounds = {
        "first_frame_sequence": first.frame_sequence,
        "last_frame_sequence": last.frame_sequence,
        "first_captured_at_ns": first.captured_at_ns,
        "last_captured_at_ns": last.captured_at_ns,
    }
    for name, expected in bounds.items():
        if _integer(manifest.get(name), name) != expected:
            raise LocalPolicyDataError(f"episode {episode_id!r} {name} mismatch")
    if any(
        sample.captured_at_ns - sample.context_observed_at_ns > maximum_context_age
        or sample.teacher_decided_at_ns - sample.captured_at_ns > maximum_teacher_latency
        or max(sample.frame_width, sample.frame_height) > maximum_dimension
        for sample in samples
    ):
        raise LocalPolicyDataError(f"episode {episode_id!r} exceeds declared timing/size bounds")
    actual_frame_bytes = sum(Path(sample.frame_path).stat().st_size for sample in samples)
    if actual_frame_bytes != declared_frame_bytes:
        raise LocalPolicyDataError(f"episode {episode_id!r} frame_bytes mismatch")
    return VerifiedEpisode(
        root=root,
        manifest=manifest,
        records=records,
        samples=samples,
    )


def merge_episodes(
    episode_inputs: Sequence[str | Path], output_path: str | Path
) -> Mapping[str, object]:
    if not episode_inputs or len(episode_inputs) > MAXIMUM_EPISODES:
        raise LocalPolicyDataError(
            f"provide between 1 and {MAXIMUM_EPISODES} finalized episodes"
        )
    verified_inputs: list[VerifiedEpisode] = []
    running_records = 0
    for value in episode_inputs:
        episode = verify_episode(value)
        running_records += len(episode.records)
        if running_records > MAXIMUM_TOTAL_RECORDS:
            raise LocalPolicyDataError("merged dataset exceeds the record bound")
        verified_inputs.append(episode)
    episodes = sorted(
        verified_inputs,
        key=lambda episode: (episode.first_timestamp, episode.episode_id),
    )
    ids = [episode.episode_id for episode in episodes]
    if len(ids) != len(set(ids)):
        raise LocalPolicyDataError("episode inputs contain duplicate episode_id values")
    for previous, current in zip(episodes, episodes[1:]):
        if current.first_timestamp <= previous.last_timestamp:
            raise LocalPolicyDataError(
                f"episodes {previous.episode_id!r} and {current.episode_id!r} have interleaving timestamps"
            )
    total_records = sum(len(episode.records) for episode in episodes)
    sample_ids: set[str] = set()
    receipt_ids: set[str] = set()
    resolved_frame_paths: set[str] = set()
    merged: list[dict[str, object]] = []
    for episode in episodes:
        for record, sample in zip(episode.records, episode.samples):
            sample_id = str(record["sample_id"])
            receipt_id = str(record["teacher_receipt_id"])
            if sample_id in sample_ids or receipt_id in receipt_ids:
                raise LocalPolicyDataError(
                    "episodes contain duplicate sample_id or teacher_receipt_id values"
                )
            sample_ids.add(sample_id)
            receipt_ids.add(receipt_id)
            if sample.frame_path in resolved_frame_paths:
                raise LocalPolicyDataError("episodes resolve two records to the same frame path")
            resolved_frame_paths.add(sample.frame_path)
            rebased = dict(record)
            rebased["frame_path"] = sample.frame_path
            merged.append(rebased)

    destination = Path(output_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if any(destination == episode.root / RECORDS_FILENAME for episode in episodes):
        raise LocalPolicyDataError("merged output cannot overwrite an episode records file")
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        try:
            for record in merged:
                json.dump(record, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
                stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, destination)
    output_bytes = destination.read_bytes()
    # Re-read through the training contract before reporting success.
    verified = load_manifest(destination)
    if len(verified) != total_records:
        raise LocalPolicyDataError("merged trainer manifest failed its final count check")
    return {
        "schema_version": 1,
        "output": str(destination),
        "records_sha256": _sha256(output_bytes),
        "episode_count": len(episodes),
        "record_count": total_records,
        "episode_ids": ids,
        "first_captured_at_ns": episodes[0].first_timestamp,
        "last_captured_at_ns": episodes[-1].last_timestamp,
    }

