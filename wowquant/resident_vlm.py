"""Persistent, local-only model host for planner handoffs.

The native locomotion bridge deliberately owns a short lifetime so every
route can fail closed and release its actuator.  Reloading a multi-gigabyte
vision model with every bridge, however, creates a long motion gap.  This
module separates those lifetimes without moving any safety authority out of
the native bridge:

* ``daemon`` loads the selected backend once and listens on a mode-0600 Unix
  socket;
* :func:`create_backend` constructs a tiny backend proxy inside the existing
  stdio service; and
* every request and response still passes through both existing bounded JSONL
  validators.  A missing, mismatched, or stalled daemon therefore abstains.

The daemon has no actuator, network listener, route state, or seventh action.
"""

from __future__ import annotations

import argparse
import base64
from collections import deque
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import socket
import stat
import sys
import threading
import time
from typing import Any, Mapping, TextIO

from .local_vlm_service import (
    JSONLDecisionServer,
    LocalVLMChoice,
    LocalVLMRequest,
    MAX_LINE_BYTES,
    MAX_VISUAL_CAPTURE_AGE_MS,
    SCHEMA_VERSION,
    _load_backend,
    _validated_surface_layer_bundle,
)
from .locomotion_actions import LOCOMOTION_ACTIONS


RESIDENT_PROTOCOL_VERSION = 1
RESIDENT_SOCKET_ENV = "WOWQUANT_RESIDENT_VLM_SOCKET"
RESIDENT_BACKEND_ENV = "WOWQUANT_RESIDENT_VLM_BACKEND"
MAX_SOCKET_PATH_BYTES = 100
HANDSHAKE_TIMEOUT_SECONDS = 2.0


def _backend_module_source_path(backend_specification: str) -> Path | None:
    module_name, separator, _ = backend_specification.partition(":")
    if not separator or not module_name:
        return None
    package_dir = Path(__file__).resolve().parent
    if module_name.startswith("wowquant."):
        parts = module_name.split(".")[1:]
        candidate = package_dir.joinpath(*parts).with_suffix(".py")
        if candidate.is_file():
            return candidate
        package_init = package_dir.joinpath(*parts, "__init__.py")
        if package_init.is_file():
            return package_init
    try:
        spec = importlib.util.find_spec(module_name)
    except (ImportError, ModuleNotFoundError, ValueError):
        return None
    if spec is None or not spec.origin:
        return None
    origin = Path(spec.origin)
    return origin if origin.is_file() else None


def resident_source_revision(backend_specification: str) -> str:
    """Compute a deterministic digest of the resident service and backend files.

    Both the daemon (once at startup) and connecting clients compute this
    revision over the exact Python source files on disk so edits to
    ``mlx_vlm_backend.py``, ``local_vlm_service.py``, ``locomotion_actions.py``,
    or ``resident_vlm.py`` cannot silently reuse a stale daemon.
    """

    package_dir = Path(__file__).resolve().parent
    hasher = hashlib.sha256()
    tracked_files = [
        package_dir / "resident_vlm.py",
        package_dir / "local_vlm_service.py",
        package_dir / "locomotion_actions.py",
    ]
    backend_path = _backend_module_source_path(backend_specification)
    if backend_path is not None:
        if backend_path.resolve() not in {p.resolve() for p in tracked_files}:
            tracked_files.append(backend_path)
    else:
        hasher.update(f"backend_spec:{backend_specification}\0".encode("utf-8"))
    for path in sorted(tracked_files, key=lambda item: str(item.resolve())):
        resolved = path.resolve()
        hasher.update(resolved.name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(resolved.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()[:16]


_SAFE_STATUS_RE = re.compile(r"[^A-Za-z0-9_.-]+")


class ResidentProxyError(RuntimeError):
    """Structured resident proxy fault carrying a safe wire diagnostic code."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code


def _line(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
        + b"\n"
    )


def _read_json_line(stream: Any) -> Mapping[str, Any]:
    raw = stream.readline(MAX_LINE_BYTES + 1)
    if not raw:
        raise ResidentProxyError(
            "resident_proxy_closed", "resident model closed its local socket"
        )
    if len(raw) > MAX_LINE_BYTES:
        raise ResidentProxyError(
            "resident_proxy_oversized_response",
            "resident model response exceeded its bound",
        )
    try:
        value = json.loads(raw)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ResidentProxyError(
            "resident_proxy_malformed_json",
            "resident model returned malformed JSON",
        ) from exc
    if not isinstance(value, Mapping):
        raise ResidentProxyError(
            "resident_proxy_non_object_response",
            "resident model response was not an object",
        )
    return value


def _validated_socket_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute() or path.name in {"", ".", ".."}:
        raise ValueError("resident socket must be an absolute file path")
    parent = path.parent.resolve()
    path = parent / path.name
    if len(os.fsencode(path)) > MAX_SOCKET_PATH_BYTES:
        raise ValueError("resident socket path is too long")
    if not parent.is_dir():
        raise ValueError("resident socket parent must be an existing directory")
    return path


@dataclass(frozen=True)
class _PendingVisual:
    frame_bytes: bytes
    mime_type: str
    visual_sequence: int
    visual_captured_at_ns: int
    visual_capture_age_ms: float
    received_at_ns: int


def _request_payload(
    request: LocalVLMRequest,
    *,
    now_ns: int | None = None,
    carried_visual: _PendingVisual | None = None,
) -> dict[str, Any] | None:
    current_ns = time.monotonic_ns() if now_ns is None else now_ns
    elapsed_ms = max(0.0, (current_ns - request.received_at_ns) / 1_000_000)
    capture_age_ms = request.capture_age_ms + elapsed_ms
    if capture_age_ms > 1_000:
        return None
    value: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "request_id": request.request_id,
        "sequence": request.sequence,
        "captured_at_ns": request.captured_at_ns,
        "capture_age_ms": capture_age_ms,
        "goal": request.goal,
        "context": dict(request.context),
        "previous_action": request.previous_action,
        "allowed_actions": list(LOCOMOTION_ACTIONS),
        "deadline_ms": request.deadline_ms,
        "minimum_confidence": request.minimum_confidence,
    }
    if (
        request.frame_bytes is not None
        and request.mime_type in {"image/jpeg", "image/png"}
        and request.visual_sequence is not None
        and request.visual_captured_at_ns is not None
        and request.visual_capture_age_ms is not None
    ):
        visual_age_ms = request.visual_capture_age_ms + elapsed_ms
        # A visual that aged out while crossing the proxy is dropped as one
        # atomic bundle.  The resident backend may still use a previously
        # authenticated perception snapshot, while the fresh safety snapshot
        # and native controller remain authoritative.
        if visual_age_ms <= MAX_VISUAL_CAPTURE_AGE_MS:
            encoded = base64.b64encode(request.frame_bytes).decode("ascii")
            value.update({
                "frame": f"data:{request.mime_type};base64,{encoded}",
                "visual_sequence": request.visual_sequence,
                "visual_captured_at_ns": request.visual_captured_at_ns,
                "visual_capture_age_ms": visual_age_ms,
            })
    elif carried_visual is not None:
        carried_elapsed_ms = max(
            0.0, (current_ns - carried_visual.received_at_ns) / 1_000_000
        )
        visual_age_ms = (
            carried_visual.visual_capture_age_ms + carried_elapsed_ms
        )
        if (
            carried_visual.visual_sequence <= request.sequence
            and carried_visual.visual_captured_at_ns <= request.captured_at_ns
            and visual_age_ms <= MAX_VISUAL_CAPTURE_AGE_MS
        ):
            encoded = base64.b64encode(carried_visual.frame_bytes).decode(
                "ascii"
            )
            value.update({
                "frame": f"data:{carried_visual.mime_type};base64,{encoded}",
                "visual_sequence": carried_visual.visual_sequence,
                "visual_captured_at_ns": carried_visual.visual_captured_at_ns,
                "visual_capture_age_ms": visual_age_ms,
            })
    return value


class ResidentVLMProxyBackend:
    """A fail-closed backend proxy over one private Unix-socket connection."""

    def __init__(self, socket_path: Path, backend: str, model_path: str) -> None:
        expected_revision = resident_source_revision(backend)
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._read_buffer = bytearray()
        self._socket.settimeout(HANDSHAKE_TIMEOUT_SECONDS)
        try:
            self._socket.connect(str(socket_path))
            self._socket.sendall(_line({
                "resident_vlm_protocol": RESIDENT_PROTOCOL_VERSION,
                "event": "connect",
                "backend": backend,
                "model_path": str(Path(model_path).resolve()),
                "source_revision": expected_revision,
            }))
            ready = self._read_json_line_until(
                time.monotonic() + HANDSHAKE_TIMEOUT_SECONDS
            )
        except Exception:
            self._socket.close()
            raise
        if (
            ready.get("resident_vlm_protocol") != RESIDENT_PROTOCOL_VERSION
            or ready.get("event") != "ready"
            or not isinstance(ready.get("model_id"), str)
        ):
            self.close()
            detail = ready.get("detail", "resident model handshake failed")
            raise RuntimeError(str(detail))
        if ready.get("source_revision") != expected_revision:
            self.close()
            raise RuntimeError(
                "resident model source revision mismatch: "
                f"expected {expected_revision}, got {ready.get('source_revision')!r} "
                "(restart resident daemon)"
            )
        self.identifier = str(ready["model_id"])
        self.source_revision = expected_revision
        self._socket.settimeout(None)
        self._visual_lock = threading.Lock()
        self._pending_visual: _PendingVisual | None = None
        self._last_forwarded_visual_sequence: int | None = None
        self._timed_out_request_ids: deque[str] = deque(maxlen=32)
        self._clock_ns = time.monotonic_ns

    def _read_json_line_until(self, deadline: float) -> Mapping[str, Any]:
        """Read one newline-delimited JSON object directly from the socket.

        Avoids ``socket.makefile()`` whose ``SocketIO`` permanently poisons
        itself with ``OSError('cannot read from timed out object')`` after a
        single transient ``TimeoutError``.
        """

        while True:
            newline_index = self._read_buffer.find(b"\n")
            if newline_index != -1:
                if newline_index + 1 > MAX_LINE_BYTES:
                    del self._read_buffer[: newline_index + 1]
                    raise ResidentProxyError(
                        "resident_proxy_oversized_response",
                        "resident model response exceeded its bound",
                    )
                raw = bytes(self._read_buffer[: newline_index + 1])
                del self._read_buffer[: newline_index + 1]
                try:
                    value = json.loads(raw)
                except (TypeError, ValueError, json.JSONDecodeError) as exc:
                    raise ResidentProxyError(
                        "resident_proxy_malformed_json",
                        "resident model returned malformed JSON",
                    ) from exc
                if not isinstance(value, Mapping):
                    raise ResidentProxyError(
                        "resident_proxy_non_object_response",
                        "resident model response was not an object",
                    )
                return value
            if len(self._read_buffer) > MAX_LINE_BYTES:
                self._read_buffer.clear()
                raise ResidentProxyError(
                    "resident_proxy_oversized_response",
                    "resident model response exceeded its bound",
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("resident model read deadline exceeded")
            self._socket.settimeout(remaining)
            chunk = self._socket.recv(65_536)
            if not chunk:
                raise ResidentProxyError(
                    "resident_proxy_closed",
                    "resident model closed its local socket",
                )
            self._read_buffer.extend(chunk)

    def submit_observation(self, request: LocalVLMRequest) -> bool:
        """Retain the newest causal visual bundle in case a newer decision-only
        request supersedes this frame in the proxy mailbox before forwarding.
        """

        if (
            request.frame_bytes is None
            or not request.frame_bytes
            or request.mime_type not in {"image/jpeg", "image/png"}
            or request.visual_sequence is None
            or request.visual_captured_at_ns is None
            or request.visual_capture_age_ms is None
        ):
            return False
        candidate = _PendingVisual(
            frame_bytes=request.frame_bytes,
            mime_type=request.mime_type,
            visual_sequence=request.visual_sequence,
            visual_captured_at_ns=request.visual_captured_at_ns,
            visual_capture_age_ms=request.visual_capture_age_ms,
            received_at_ns=request.received_at_ns,
        )
        with self._visual_lock:
            if (
                self._last_forwarded_visual_sequence is not None
                and candidate.visual_sequence
                    <= self._last_forwarded_visual_sequence
            ):
                return False
            if (
                self._pending_visual is not None
                and candidate.visual_sequence
                    <= self._pending_visual.visual_sequence
            ):
                return False
            self._pending_visual = candidate
            return True

    def decide(self, request: LocalVLMRequest) -> LocalVLMChoice:
        now_ns = self._clock_ns()
        carried: _PendingVisual | None = None
        if request.frame_bytes is None:
            with self._visual_lock:
                pending = self._pending_visual
                if pending is not None:
                    if (
                        self._last_forwarded_visual_sequence is not None
                        and pending.visual_sequence
                            <= self._last_forwarded_visual_sequence
                    ):
                        self._pending_visual = None
                    else:
                        carried_elapsed_ms = max(
                            0.0, (now_ns - pending.received_at_ns) / 1_000_000
                        )
                        if (
                            pending.visual_capture_age_ms + carried_elapsed_ms
                            > MAX_VISUAL_CAPTURE_AGE_MS
                        ):
                            self._pending_visual = None
                        else:
                            carried = pending
        payload = _request_payload(
            request, now_ns=now_ns, carried_visual=carried
        )
        if payload is None:
            return LocalVLMChoice(None, None, "resident_proxy_stale")
        forwarded_visual_seq = payload.get("visual_sequence")
        timeout = max(0.1, min(2.1, request.deadline_ms / 1_000 + 0.1))
        deadline = time.monotonic() + timeout
        self._socket.settimeout(timeout)
        try:
            self._socket.sendall(_line(payload))
            if isinstance(forwarded_visual_seq, int):
                with self._visual_lock:
                    if (
                        self._last_forwarded_visual_sequence is None
                        or forwarded_visual_seq
                            > self._last_forwarded_visual_sequence
                    ):
                        self._last_forwarded_visual_sequence = (
                            forwarded_visual_seq
                        )
                    if (
                        self._pending_visual is not None
                        and self._pending_visual.visual_sequence
                            <= forwarded_visual_seq
                    ):
                        self._pending_visual = None
            while True:
                response = self._read_json_line_until(deadline)
                resp_status = response.get("status")
                resp_request_id = response.get("request_id")
                if resp_status == "invalid_request":
                    detail = response.get("detail")
                    detail_text = detail if isinstance(detail, str) else ""
                    raise ResidentProxyError(
                        "resident_proxy_rejected:invalid_request",
                        (
                            f"resident model rejected request: invalid_request: {detail_text}"
                            if detail_text
                            else "resident model rejected request: invalid_request"
                        ),
                    )
                if resp_request_id == request.request_id:
                    break
                if (
                    isinstance(resp_request_id, str)
                    and resp_request_id in self._timed_out_request_ids
                ):
                    self._timed_out_request_ids.remove(resp_request_id)
                    continue
                raise ResidentProxyError(
                    "resident_proxy_response_mismatch",
                    "resident model response identity mismatch: "
                    f"expected={request.request_id} got={resp_request_id!r}",
                )
        except TimeoutError:
            self._timed_out_request_ids.append(request.request_id)
            return LocalVLMChoice(None, None, "resident_proxy_timeout")
        except OSError as exc:
            raise ResidentProxyError(
                "resident_proxy_io_error",
                f"resident model request failed: {exc}",
            ) from exc
        finally:
            self._socket.settimeout(None)
        if response.get("model_id") != self.identifier:
            raise ResidentProxyError(
                "resident_proxy_model_id_changed",
                "resident model identifier changed",
            )
        status = response.get("status")
        action = response.get("action")
        confidence = response.get("confidence")
        detail = response.get("detail")
        detail = detail if isinstance(detail, str) else ""
        layer_probe = LocalVLMChoice(
            None,
            semantic_visual_sequence=response.get(
                "semantic_visual_sequence"
            ),
            semantic_visual_captured_at_ns=response.get(
                "semantic_visual_captured_at_ns"
            ),
            surface_layer=response.get("surface_layer"),
            surface_layer_confidence=response.get(
                "surface_layer_confidence"
            ),
            surface_layer_probs=response.get(
                "surface_layer_probs"
            ),
            layer_decode_overhead_ms=response.get(
                "layer_decode_overhead_ms"
            ),
        )
        try:
            surface_bundle = _validated_surface_layer_bundle(
                layer_probe, request
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ResidentProxyError(
                "resident_proxy_surface_layer_invalid",
                "resident model returned malformed surface-layer evidence",
            ) from exc
        if surface_bundle is not None and status not in {
            "decision", "abstain", "low_confidence", "replan_requested"
        }:
            raise ResidentProxyError(
                "resident_proxy_surface_layer_invalid",
                "resident model attached surface-layer evidence to stale output",
            )
        surface_fields: dict[str, Any] = {}
        if surface_bundle is not None:
            surface_fields = {
                "semantic_visual_sequence":
                    layer_probe.semantic_visual_sequence,
                "semantic_visual_captured_at_ns":
                    layer_probe.semantic_visual_captured_at_ns,
                "surface_layer": surface_bundle[0],
                "surface_layer_confidence": surface_bundle[1],
                "surface_layer_probs": surface_bundle[2],
                "layer_decode_overhead_ms":
                    layer_probe.layer_decode_overhead_ms,
            }
        if status == "decision" and action in LOCOMOTION_ACTIONS:
            semantic_visual_sequence = response.get(
                "semantic_visual_sequence"
            )
            semantic_visual_captured_at_ns = response.get(
                "semantic_visual_captured_at_ns"
            )
            if not (
                type(semantic_visual_sequence) is int
                and 0 < semantic_visual_sequence <= request.sequence
                and type(semantic_visual_captured_at_ns) is int
                and 0 < semantic_visual_captured_at_ns
                    <= request.captured_at_ns
            ):
                raise ResidentProxyError(
                    "resident_proxy_semantic_provenance_invalid",
                    "resident model decision omitted causal semantic provenance",
                )
            return LocalVLMChoice(
                action,
                confidence,
                detail,
                visual_obstacle_direction=response.get(
                    "visual_obstacle_direction"
                ),
                semantic_visual_sequence=semantic_visual_sequence,
                semantic_visual_captured_at_ns=(
                    semantic_visual_captured_at_ns
                ),
                surface_layer=(
                    surface_bundle[0]
                    if surface_bundle is not None else None
                ),
                surface_layer_confidence=(
                    surface_bundle[1]
                    if surface_bundle is not None else None
                ),
                surface_layer_probs=(
                    surface_bundle[2]
                    if surface_bundle is not None else None
                ),
                layer_decode_overhead_ms=(
                    layer_probe.layer_decode_overhead_ms
                    if surface_bundle is not None else None
                ),
            )
        if status == "replan_requested" and action is None:
            return LocalVLMChoice(
                None, confidence, detail, replan_requested=True,
                **surface_fields,
            )
        if status in {
            "abstain",
            "low_confidence",
            "deadline_exceeded",
            "stale_result",
            "superseded",
        }:
            return LocalVLMChoice(
                None, confidence, detail or str(status), **surface_fields
            )
        safe_status = _SAFE_STATUS_RE.sub("_", str(status or "unknown"))[:32]
        raise ResidentProxyError(
            f"resident_proxy_rejected:{safe_status}",
            (
                f"resident model rejected request: {status}: {detail}"
                if detail
                else f"resident model rejected request: {status}"
            ),
        )

    def close(self) -> None:
        for stream_name in ("_writer", "_reader"):
            stream = getattr(self, stream_name, None)
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
                setattr(self, stream_name, None)
        try:
            self._socket.close()
        except OSError:
            pass


def create_backend(model_path: str) -> ResidentVLMProxyBackend:
    socket_value = os.environ.get(RESIDENT_SOCKET_ENV, "")
    backend = os.environ.get(RESIDENT_BACKEND_ENV, "")
    if not socket_value or not backend:
        raise ValueError("resident model proxy environment is incomplete")
    return ResidentVLMProxyBackend(
        _validated_socket_path(socket_value), backend, model_path
    )


def _write_handshake(output: TextIO, value: Mapping[str, Any]) -> None:
    output.write(json.dumps(value, separators=(",", ":")) + "\n")
    output.flush()


def _serve_connection(
    connection: socket.socket,
    *,
    backend: Any,
    backend_specification: str,
    model_path: Path,
    source_revision: str | None = None,
) -> None:
    expected_revision = (
        resident_source_revision(backend_specification)
        if source_revision is None
        else source_revision
    )
    connection.settimeout(HANDSHAKE_TIMEOUT_SECONDS)
    reader = connection.makefile("rb")
    writer = connection.makefile("w", encoding="utf-8", newline="\n")
    try:
        hello = _read_json_line(reader)
        valid_config = (
            hello.get("resident_vlm_protocol") == RESIDENT_PROTOCOL_VERSION
            and hello.get("event") == "connect"
            and hello.get("backend") == backend_specification
            and hello.get("model_path") == str(model_path)
        )
        if not valid_config:
            _write_handshake(writer, {
                "resident_vlm_protocol": RESIDENT_PROTOCOL_VERSION,
                "event": "error",
                "detail": "resident model configuration mismatch",
            })
            return
        if hello.get("source_revision") != expected_revision:
            _write_handshake(writer, {
                "resident_vlm_protocol": RESIDENT_PROTOCOL_VERSION,
                "event": "error",
                "detail": (
                    "resident model source revision mismatch: "
                    f"daemon={expected_revision} "
                    f"client={hello.get('source_revision')!r} "
                    "(restart resident daemon)"
                ),
                "source_revision": expected_revision,
            })
            return
        _write_handshake(writer, {
            "resident_vlm_protocol": RESIDENT_PROTOCOL_VERSION,
            "event": "ready",
            "model_id": backend.identifier,
            "source_revision": expected_revision,
        })
        connection.settimeout(None)
        reset_session = getattr(backend, "reset_session", None)
        if callable(reset_session):
            reset_session()
        JSONLDecisionServer(backend).serve(
            reader,
            writer,
            emit_ready=False,
            close_backend=False,
        )
    finally:
        try:
            writer.close()
        except OSError:
            pass
        try:
            reader.close()
        except OSError:
            pass
        connection.close()


def serve_daemon(socket_path: Path, backend_specification: str, model_path: Path) -> None:
    socket_path = _validated_socket_path(str(socket_path))
    model_path = model_path.resolve()
    if socket_path.exists() or socket_path.is_symlink():
        mode = socket_path.lstat().st_mode
        if not stat.S_ISSOCK(mode) or socket_path.lstat().st_uid != os.getuid():
            raise RuntimeError("refusing to replace an unowned non-socket path")
        socket_path.unlink()
    source_revision = resident_source_revision(backend_specification)
    backend = _load_backend(backend_specification, str(model_path))
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        listener.bind(str(socket_path))
        os.chmod(socket_path, 0o600)
        listener.listen(1)
        print(json.dumps({
            "event": "resident_vlm_ready",
            "socket": str(socket_path),
            "model_id": backend.identifier,
            "source_revision": source_revision,
            "pid": os.getpid(),
        }, separators=(",", ":")), flush=True)
        while True:
            connection, _ = listener.accept()
            try:
                _serve_connection(
                    connection,
                    backend=backend,
                    backend_specification=backend_specification,
                    model_path=model_path,
                    source_revision=source_revision,
                )
            except (
                BrokenPipeError,
                ConnectionResetError,
                TimeoutError,
                OSError,
                RuntimeError,
            ) as exc:
                print(json.dumps({
                    "event": "resident_vlm_connection_closed",
                    "error_type": type(exc).__name__,
                    "detail": " ".join(str(exc).split())[:240],
                }, separators=(",", ":")), flush=True)
    finally:
        listener.close()
        close = getattr(backend, "close", None)
        if callable(close):
            close()
        try:
            if socket_path.exists() and stat.S_ISSOCK(socket_path.lstat().st_mode):
                socket_path.unlink()
        except OSError:
            pass


def check_daemon(
    socket_path: Path, backend_specification: str, model_path: Path
) -> dict[str, Any]:
    """Read-only protocol, configuration, and source-revision health check."""

    proxy = ResidentVLMProxyBackend(
        _validated_socket_path(str(socket_path)),
        backend_specification,
        str(model_path),
    )
    try:
        return {
            "event": "resident_vlm_healthy",
            "socket": str(_validated_socket_path(str(socket_path))),
            "model_id": proxy.identifier,
            "source_revision": proxy.source_revision,
        }
    finally:
        proxy.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Persistent local-only exact-six vision model host"
    )
    parser.add_argument("--socket", required=True, type=Path)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify socket readiness and matching Python source revision without starting or restarting.",
    )
    arguments = parser.parse_args()
    if arguments.check:
        try:
            status = check_daemon(
                arguments.socket, arguments.backend, arguments.model_path
            )
        except Exception as exc:
            print(
                json.dumps(
                    {"event": "resident_vlm_unhealthy", "detail": str(exc)},
                    separators=(",", ":"),
                ),
                flush=True,
            )
            raise SystemExit(1)
        print(json.dumps(status, separators=(",", ":")), flush=True)
        return
    serve_daemon(arguments.socket, arguments.backend, arguments.model_path)


if __name__ == "__main__":
    main()
