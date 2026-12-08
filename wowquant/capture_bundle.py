"""Fail-closed per-run capture bundle persistence for locomotion sessions.

Persists four synchronized artifacts inside each run's capture directory:
- ``run_manifest.json``: atomic run identity, plan revisions, reconciled
  frame/event counts, file links, and terminal status — written ONLY by the
  single authoritative ``owner`` process.
- ``events.jsonl``: line-flushed JSONL stream of run events
- ``frames.mjpg``: concatenated raw SOI/EOI JPEGs submitted to the VLM
- ``frames_index.jsonl``: line-flushed index mapping each frame to byte offset,
  length, frame sequence, capture timestamp, and pose/action metadata

Ownership contract:
- Exactly one process opens a capture directory with ``role="owner"``. It
  refuses pre-existing manifests or non-empty artifacts from prior runs,
  mints the canonical ``run_id``, owns ``run_manifest.json`` updates, and
  reconciles disk ``frame_count`` / ``event_count`` on every manifest write
  and final close (preserving populated counters on both success and error).
- Child/replan processes (e.g., supervisor legs or native bridge) open the
  same directory with ``role="subordinate"`` and the exact ``run_id`` from the
  active owner manifest. Subordinates verify ``run_manifest.json`` has matching
  ``run_id`` and ``status == "running"``, validate any prior MJPEG+index bytes
  before appending, NEVER write or overwrite ``run_manifest.json``, and can
  disable event writing (``write_events=False``) when the parent tees stdout.

Startup always fails closed before any actuator or subprocess launches if the
capture directory is unwritable, symlinked to the stale legacy stream
(``/private/tmp/wowquant-current-stream.mjpg``), or attempts to reuse a stale
MJPEG file.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import tempfile
import time
from typing import Any, BinaryIO, Literal, Mapping, TextIO


CAPTURE_BUNDLE_SCHEMA = "wowquant.capture-bundle.v1"
STALE_LEGACY_STREAM_PATH = Path("/private/tmp/wowquant-current-stream.mjpg")
JPEG_SOI = b"\xff\xd8"
JPEG_EOI = b"\xff\xd9"
VALID_ROLES = frozenset({"owner", "subordinate"})


class CaptureBundleError(RuntimeError):
    """Raised when per-run capture persistence cannot initialize or write."""


def _is_stale_legacy_stream(path: Path) -> bool:
    try:
        resolved = path.expanduser().resolve()
    except OSError:
        resolved = path.expanduser()
    try:
        legacy_resolved = STALE_LEGACY_STREAM_PATH.resolve()
    except OSError:
        legacy_resolved = STALE_LEGACY_STREAM_PATH
    return (
        resolved == legacy_resolved
        or path.expanduser() == STALE_LEGACY_STREAM_PATH
        or resolved.name == STALE_LEGACY_STREAM_PATH.name
    )


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            try:
                os.unlink(temporary_name)
            except OSError:
                pass


def validate_indexed_mjpeg(frames_path: Path, index_path: Path) -> int:
    """Validate that ``frames.mjpg`` and ``frames_index.jsonl`` are consistent.

    Returns the exact number of validated SOI/EOI frames recorded on disk.
    Fails closed if ``frames.mjpg`` contains unindexed/stale bytes, truncated
    frames, or non-SOI/EOI data.
    """
    frames_size = frames_path.stat().st_size if frames_path.exists() else 0
    raw_lines: list[str] = []
    if index_path.exists():
        raw_lines = [
            line
            for line in index_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if frames_size == 0 and not raw_lines:
        return 0
    if frames_size > 0 and not raw_lines:
        raise CaptureBundleError(
            f"frames.mjpg ({frames_size} bytes) has no matching frames_index.jsonl entries"
        )
    expected_offset = 0
    with open(frames_path, "rb") as frames_file:
        for line_number, line in enumerate(raw_lines, start=1):
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as error:
                raise CaptureBundleError(
                    f"malformed frames_index.jsonl line {line_number}: {error}"
                ) from error
            if not isinstance(entry, Mapping):
                raise CaptureBundleError(
                    f"frames_index.jsonl line {line_number} must be a JSON object"
                )
            offset = entry.get("byte_offset")
            length = entry.get("byte_length")
            if (
                type(offset) is not int
                or type(length) is not int
                or offset != expected_offset
                or length < 4
                or offset + length > frames_size
            ):
                raise CaptureBundleError(
                    f"frames_index.jsonl line {line_number} byte range "
                    f"[{offset}, {length}) does not match frames.mjpg ({frames_size} bytes)"
                )
            frames_file.seek(offset)
            chunk = frames_file.read(length)
            if (
                len(chunk) != length
                or not chunk.startswith(JPEG_SOI)
                or not chunk.endswith(JPEG_EOI)
            ):
                raise CaptureBundleError(
                    f"frames.mjpg slice at offset {offset} (line {line_number}) is not a valid SOI/EOI JPEG"
                )
            expected_offset += length
    if expected_offset != frames_size:
        raise CaptureBundleError(
            f"frames.mjpg has trailing unindexed bytes ({expected_offset} != {frames_size})"
        )
    return len(raw_lines)


def _count_jsonl_lines(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        return sum(
            1
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    except (OSError, UnicodeDecodeError) as error:
        raise CaptureBundleError(f"cannot read {path.name}: {error}") from error


class RunCaptureBundle:
    """Line-flushed per-run event, manifest, and frame capture bundle."""

    def __init__(
        self,
        capture_dir: str | Path,
        *,
        role: Literal["owner", "subordinate"] = "owner",
        run_id: str | None = None,
        player_state: str | None = None,
        destination: str | None = None,
        plan_id: str | None = None,
        write_events: bool = True,
    ) -> None:
        if role not in VALID_ROLES:
            raise CaptureBundleError(
                f"capture bundle role must be 'owner' or 'subordinate'; got {role!r}"
            )
        raw_dir = Path(capture_dir).expanduser()
        if raw_dir.is_symlink():
            raise CaptureBundleError(
                f"capture directory must not be a symlink: {raw_dir}"
            )
        if _is_stale_legacy_stream(raw_dir):
            raise CaptureBundleError(
                f"refusing to reuse stale legacy stream path: {STALE_LEGACY_STREAM_PATH}"
            )
        if role == "owner":
            try:
                raw_dir.mkdir(parents=True, exist_ok=True)
            except OSError as error:
                raise CaptureBundleError(
                    f"capture directory is unwritable ({raw_dir}): {error}"
                ) from error
        elif not raw_dir.exists():
            raise CaptureBundleError(
                f"subordinate capture directory does not exist: {raw_dir}"
            )
        if not raw_dir.is_dir() or not os.access(raw_dir, os.W_OK | os.X_OK):
            raise CaptureBundleError(
                f"capture directory is not writable: {raw_dir}"
            )

        self.role = role
        self.write_events = bool(write_events)
        self.capture_dir = raw_dir.resolve()
        self.manifest_path = self.capture_dir / "run_manifest.json"
        self.events_path = self.capture_dir / "events.jsonl"
        self.frames_path = self.capture_dir / "frames.mjpg"
        self.frames_index_path = self.capture_dir / "frames_index.jsonl"

        for artifact in (
            self.manifest_path,
            self.events_path,
            self.frames_path,
            self.frames_index_path,
        ):
            if artifact.is_symlink() or _is_stale_legacy_stream(artifact):
                raise CaptureBundleError(
                    f"capture artifact must not symlink or alias stale stream: {artifact}"
                )

        if role == "owner":
            # A fresh owner run must NEVER reuse a pre-existing MJPEG or prior
            # capture bundle manifest/index/events in the same directory.
            if self.frames_path.exists() and self.frames_path.stat().st_size > 0:
                raise CaptureBundleError(
                    f"refusing to reuse pre-existing non-empty MJPEG capture: {self.frames_path}"
                )
            if self.manifest_path.exists():
                raise CaptureBundleError(
                    f"refusing to overwrite pre-existing run manifest: {self.manifest_path}"
                )
            if self.frames_index_path.exists() and self.frames_index_path.stat().st_size > 0:
                raise CaptureBundleError(
                    f"refusing to reuse pre-existing non-empty frames_index.jsonl: {self.frames_index_path}"
                )
            if self.events_path.exists() and self.events_path.stat().st_size > 0:
                raise CaptureBundleError(
                    f"refusing to reuse pre-existing non-empty events.jsonl: {self.events_path}"
                )
            if run_id is not None and (not isinstance(run_id, str) or not run_id.strip()):
                raise CaptureBundleError("run_id must be a nonempty string")
            self.run_id = run_id or f"run-{int(time.time() * 1000)}-{secrets.token_hex(4)}"
            self.player_state = player_state
            self.destination = destination
            self.started_at_ms = int(time.time() * 1_000)
            self.ended_at_ms: int | None = None
            self.status = "running"
            self.error: str | None = None
            self.plan_revisions: list[dict[str, Any]] = []
            if plan_id is not None:
                self.plan_revisions.append({"plan_id": plan_id, "revision": 0})
            self.event_count = 0
            self.frame_count = 0
            self.terminal_metadata: dict[str, Any] | None = None
        else:
            if not isinstance(run_id, str) or not run_id.strip():
                raise CaptureBundleError(
                    "subordinate capture writer requires an explicit run_id matching the active owner manifest"
                )
            if not self.manifest_path.is_file():
                raise CaptureBundleError(
                    f"subordinate capture writer requires an existing owner manifest: {self.manifest_path}"
                )
            try:
                existing_manifest = json.loads(
                    self.manifest_path.read_text(encoding="utf-8")
                )
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
                raise CaptureBundleError(
                    f"subordinate cannot read owner manifest {self.manifest_path}: {error}"
                ) from error
            if not isinstance(existing_manifest, Mapping):
                raise CaptureBundleError("owner run_manifest.json must be a JSON object")
            if existing_manifest.get("run_id") != run_id:
                raise CaptureBundleError(
                    f"subordinate run_id {run_id!r} does not match owner manifest "
                    f"run_id {existing_manifest.get('run_id')!r}"
                )
            if existing_manifest.get("status") != "running":
                raise CaptureBundleError(
                    f"subordinate cannot attach to finalized capture manifest "
                    f"(status={existing_manifest.get('status')!r})"
                )
            existing_frames = validate_indexed_mjpeg(
                self.frames_path, self.frames_index_path
            )
            self.run_id = run_id
            self.player_state = existing_manifest.get("player_state")
            self.destination = existing_manifest.get("destination")
            self.started_at_ms = int(existing_manifest.get("started_at_ms", 0))
            self.ended_at_ms = None
            self.status = "running"
            self.error = None
            self.plan_revisions = list(existing_manifest.get("plan_revisions", []))
            self.event_count = _count_jsonl_lines(self.events_path)
            self.frame_count = existing_frames
            self.terminal_metadata = None

        self._closed = False
        self._events_handle: TextIO | None = None
        self._frames_handle: BinaryIO | None = None
        self._frames_index_handle: TextIO | None = None
        try:
            if self.write_events or role == "owner":
                self._events_handle = open(self.events_path, "a", encoding="utf-8")
            self._frames_handle = open(self.frames_path, "ab")
            self._frames_index_handle = open(
                self.frames_index_path, "a", encoding="utf-8"
            )
            if role == "owner":
                self._write_manifest()
        except OSError as error:
            self._close_handles()
            raise CaptureBundleError(
                f"capture bundle initialization failed in {self.capture_dir}: {error}"
            ) from error

    @property
    def owns_manifest(self) -> bool:
        return self.role == "owner"

    def _reconcile_disk_counts(self) -> None:
        """Reconcile persisted event/frame counts across owner and subordinates."""
        for handle in (self._events_handle, self._frames_handle, self._frames_index_handle):
            if handle is not None:
                try:
                    handle.flush()
                except OSError:
                    pass
        self.event_count = _count_jsonl_lines(self.events_path)
        self.frame_count = validate_indexed_mjpeg(
            self.frames_path, self.frames_index_path
        )

    def _manifest_payload(self) -> dict[str, Any]:
        return {
            "schema_version": CAPTURE_BUNDLE_SCHEMA,
            "run_id": self.run_id,
            "status": self.status,
            "started_at_ms": self.started_at_ms,
            "ended_at_ms": self.ended_at_ms,
            "player_state": self.player_state,
            "destination": self.destination,
            "plan_revisions": list(self.plan_revisions),
            "event_count": self.event_count,
            "frame_count": self.frame_count,
            "error": self.error,
            "terminal": (
                dict(self.terminal_metadata)
                if self.terminal_metadata is not None
                else None
            ),
            "artifacts": {
                "run_manifest": str(self.manifest_path),
                "events_jsonl": str(self.events_path),
                "frames_mjpg": str(self.frames_path),
                "frames_index_jsonl": str(self.frames_index_path),
            },
            "stale_legacy_stream_excluded": str(STALE_LEGACY_STREAM_PATH),
        }

    def _write_manifest(self) -> None:
        if not self.owns_manifest:
            return
        self._reconcile_disk_counts()
        _atomic_write_json(self.manifest_path, self._manifest_payload())

    def record_plan(
        self,
        *,
        plan_id: str,
        revision: int,
        plan_path: str | Path | None = None,
        player_state: str | None = None,
    ) -> None:
        if not self.owns_manifest:
            raise CaptureBundleError(
                "subordinate capture writer cannot modify run_manifest.json"
            )
        if player_state is not None:
            self.player_state = player_state
        entry: dict[str, Any] = {"plan_id": plan_id, "revision": int(revision)}
        if plan_path is not None:
            entry["plan_path"] = str(Path(plan_path).expanduser().resolve())
        self.plan_revisions.append(entry)
        self._write_manifest()

    def record_event(self, event: Mapping[str, Any]) -> None:
        if self._closed:
            raise CaptureBundleError("capture bundle is closed")
        if not self.write_events:
            return
        if self._events_handle is None:
            raise CaptureBundleError("capture bundle events handle is unavailable")
        line = json.dumps(dict(event), sort_keys=True, separators=(",", ":")) + "\n"
        try:
            self._events_handle.write(line)
            self._events_handle.flush()
        except OSError as error:
            raise CaptureBundleError(f"failed writing events.jsonl: {error}") from error
        self.event_count += 1

    def record_frame(
        self,
        jpeg_bytes: bytes,
        *,
        frame_seq: int,
        captured_at_ns: int,
        wall_time_ms: int | None = None,
        pose: Mapping[str, Any] | None = None,
        action: str | None = None,
        visual_assessment: str | None = None,
        bridge_sequence: int | None = None,
    ) -> dict[str, Any]:
        if self._closed or self._frames_handle is None or self._frames_index_handle is None:
            raise CaptureBundleError("capture bundle is closed")
        if (
            not isinstance(jpeg_bytes, (bytes, bytearray))
            or len(jpeg_bytes) < 4
            or not jpeg_bytes.startswith(JPEG_SOI)
            or not jpeg_bytes.endswith(JPEG_EOI)
        ):
            raise CaptureBundleError("submitted frame must be a valid SOI/EOI JPEG")
        if type(frame_seq) is not int or frame_seq < 0:
            raise CaptureBundleError("frame_seq must be a non-negative integer")
        if type(captured_at_ns) is not int or captured_at_ns <= 0:
            raise CaptureBundleError("captured_at_ns must be a positive integer")
        try:
            self._frames_handle.seek(0, os.SEEK_END)
            offset = self._frames_handle.tell()
            self._frames_handle.write(jpeg_bytes)
            self._frames_handle.flush()
            index_entry: dict[str, Any] = {
                "run_id": self.run_id,
                "frame_seq": frame_seq,
                "captured_at_ns": captured_at_ns,
                "wall_time_ms": (
                    int(time.time() * 1_000) if wall_time_ms is None else int(wall_time_ms)
                ),
                "byte_offset": offset,
                "byte_length": len(jpeg_bytes),
                "pose": dict(pose) if pose is not None else None,
                "action": action,
                "visual_assessment": visual_assessment,
                "bridge_sequence": bridge_sequence,
            }
            self._frames_index_handle.write(
                json.dumps(index_entry, sort_keys=True, separators=(",", ":")) + "\n"
            )
            self._frames_index_handle.flush()
        except OSError as error:
            raise CaptureBundleError(f"failed writing frame capture: {error}") from error
        self.frame_count += 1
        return index_entry

    def _close_handles(self) -> None:
        for handle in (self._events_handle, self._frames_handle, self._frames_index_handle):
            if handle is not None:
                try:
                    handle.flush()
                except OSError:
                    pass
                try:
                    handle.close()
                except OSError:
                    pass
        self._events_handle = None
        self._frames_handle = None
        self._frames_index_handle = None

    def record_terminal_metadata(self, metadata: Mapping[str, Any]) -> None:
        if not self.owns_manifest:
            return
        merged = dict(self.terminal_metadata) if self.terminal_metadata is not None else {}
        merged.update(dict(metadata))
        self.terminal_metadata = merged

    def verify_non_empty_evidence(self) -> tuple[int, int]:
        """Verify persisted capture artifacts contain >0 frames, >0 events, and consistent run_id."""
        self._reconcile_disk_counts()
        if self.frame_count <= 0:
            raise CaptureBundleError(
                f"capture bundle has zero indexed frames in {self.capture_dir}"
            )
        if self.event_count <= 0:
            raise CaptureBundleError(
                f"capture bundle has zero recorded events in {self.capture_dir}"
            )
        try:
            index_lines = self.frames_index_path.read_text(encoding="utf-8").splitlines()
        except OSError as error:
            raise CaptureBundleError(
                f"failed reading frames_index.jsonl for run_id verification: {error}"
            ) from error
        for line_no, line in enumerate(index_lines, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                entry = json.loads(stripped)
            except json.JSONDecodeError as error:
                raise CaptureBundleError(
                    f"malformed JSON in frames_index.jsonl line {line_no}: {error}"
                ) from error
            if not isinstance(entry, Mapping) or entry.get("run_id") != self.run_id:
                raise CaptureBundleError(
                    f"frames_index.jsonl line {line_no} run_id {entry.get('run_id') if isinstance(entry, Mapping) else None!r} "
                    f"does not match owner run_id {self.run_id!r}"
                )
        return self.frame_count, self.event_count

    def close(
        self,
        *,
        status: str = "completed",
        error: str | None = None,
        terminal_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if self._closed:
            return
        self._closed = True
        self._close_handles()
        if not self.owns_manifest:
            return
        self.status = status
        self.error = error
        self.ended_at_ms = int(time.time() * 1_000)
        if terminal_metadata is not None:
            self.record_terminal_metadata(terminal_metadata)
        # Reconcile counts from persisted files written by owner and any
        # subordinate processes/legs so final manifest counts are authoritative
        # on both normal completion and error teardown.
        try:
            self._reconcile_disk_counts()
        except CaptureBundleError as reconcile_error:
            if self.error is None:
                self.error = str(reconcile_error)
            self.status = "error"
        if self.terminal_metadata is not None:
            self.terminal_metadata["run_id"] = self.run_id
            self.terminal_metadata["frame_count"] = self.frame_count
            self.terminal_metadata["event_count"] = self.event_count
        _atomic_write_json(self.manifest_path, self._manifest_payload())
