"""Endpoint-locked OpenAI Decisions transport with a fail-closed spend cap.

The credential exposed to this module can only be sent to the fixed
``/v1/decisions`` endpoint.  It is intentionally read from a dedicated
environment variable or a dedicated macOS Keychain item, never from the
generic ``OPENAI_API_KEY`` variable.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING
import fcntl
import getpass
import http.client
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Mapping
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import uuid


DECISIONS_URL = "https://api.openai.com/v1/decisions"
DECISIONS_MODEL = "gpt-6-luna"
DECISIONS_KEY_ENV = "WOWQUANT_OPENAI_DECISIONS_API_KEY"
DECISIONS_KEYCHAIN_SERVICE = "wowquant.openai.decisions"
SPEND_CAP_USD = Decimal("100.00")
REQUEST_RESERVATION_USD = Decimal("1.00")
MICRODOLLAR = Decimal("0.000001")


class DecisionCredentialError(RuntimeError):
    """The dedicated Decisions credential is unavailable or malformed."""


class DecisionBudgetExceeded(RuntimeError):
    """The next request cannot fit beneath the local cumulative cap."""


class DecisionAPIError(RuntimeError):
    """A sanitized Decisions API failure."""

    def __init__(self, message: str, *, nonbillable: bool = False):
        super().__init__(message)
        self.nonbillable = nonbillable


def load_decisions_api_key(
    *,
    environ: Mapping[str, str] | None = None,
    account: str | None = None,
    keychain_reader: Callable[[str, str], str] | None = None,
    private_file_reader: Callable[[], str] | None = None,
) -> str:
    """Load only the credential dedicated to the Decisions endpoint.

    ``OPENAI_API_KEY`` is deliberately ignored so this worker cannot borrow a
    broad credential by accident.
    """
    env = os.environ if environ is None else environ
    key = env.get(DECISIONS_KEY_ENV, "").strip()
    if not key:
        reader = keychain_reader or _read_keychain
        try:
            key = reader(account or getpass.getuser(), DECISIONS_KEYCHAIN_SERVICE).strip()
        except DecisionCredentialError:
            key = ""
    if not key:
        key = (private_file_reader or _read_private_key_file)().strip()
    if not key or not key.startswith("sk-") or any(char.isspace() for char in key):
        raise DecisionCredentialError(
            "No valid dedicated OpenAI Decisions key is available in Keychain or "
            f"{DECISIONS_KEY_ENV}"
        )
    return key


def decisions_key_file() -> Path:
    return Path.home() / ".config" / "wowquant" / "openai_decisions_api_key"


def _read_private_key_file() -> str:
    path = decisions_key_file()
    if not path.exists():
        return ""
    mode = path.stat().st_mode & 0o777
    if mode != 0o600:
        raise DecisionCredentialError(
            f"Dedicated Decisions credential file must have mode 0600, not {mode:04o}"
        )
    try:
        return path.read_text()
    except OSError as exc:
        raise DecisionCredentialError("Dedicated Decisions credential file is unreadable") from exc


def _read_keychain(account: str, service: str) -> str:
    try:
        result = subprocess.run(
            ["security", "find-generic-password", "-w", "-a", account, "-s", service],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise DecisionCredentialError(
            f"macOS Keychain item {service!r} is not available for account {account!r}"
        ) from exc
    return result.stdout


def default_ledger_path() -> Path:
    return Path.home() / ".local" / "state" / "wowquant" / "openai-decisions-spend.json"


@dataclass(frozen=True)
class SpendReservation:
    request_id: str
    amount_usd: Decimal


class DecisionSpendGuard:
    """Persistent, process-safe accounting checked before every API request.

    A full dollar is reserved before dispatch.  That is more than three times
    the documented maximum input charge for a single gpt-6-luna Decisions
    request at the model's maximum input size, long-context pricing, and the
    regional premium.  Ambiguous failures consume the entire reservation.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        cap_usd: Decimal = SPEND_CAP_USD,
        reservation_usd: Decimal = REQUEST_RESERVATION_USD,
    ):
        self.path = Path(path) if path is not None else default_ledger_path()
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        self.cap_usd = Decimal(cap_usd)
        self.reservation_usd = Decimal(reservation_usd)
        if self.cap_usd <= 0 or self.cap_usd > SPEND_CAP_USD:
            raise ValueError(f"Decision spend cap must be in (0, {SPEND_CAP_USD}]")
        if self.reservation_usd <= 0 or self.reservation_usd > self.cap_usd:
            raise ValueError("Request reservation must be positive and no larger than the cap")

    def reserve(self) -> SpendReservation:
        request_id = str(uuid.uuid4())
        with self._locked() as ledger:
            spent = _money(ledger["spent_usd"])
            outstanding = sum((_money(v) for v in ledger["reservations"].values()), Decimal(0))
            if spent + outstanding + self.reservation_usd > self.cap_usd:
                raise DecisionBudgetExceeded(
                    "OpenAI Decisions spend guard stopped before the next request"
                )
            ledger["reservations"][request_id] = _format_money(self.reservation_usd)
            ledger["request_count"] += 1
            ledger["updated_at"] = int(time.time())
        return SpendReservation(request_id, self.reservation_usd)

    def settle(self, reservation: SpendReservation, response: Mapping[str, Any]) -> Decimal:
        cost = conservative_decision_cost(response)
        if cost > reservation.amount_usd:
            self.fail_closed(reservation, "usage exceeded request reservation")
            raise DecisionBudgetExceeded(
                "OpenAI Decisions usage exceeded the conservative request reservation"
            )
        with self._locked() as ledger:
            held = self._pop_reservation(ledger, reservation)
            if held != reservation.amount_usd:
                raise RuntimeError("Decision spend reservation amount changed")
            ledger["spent_usd"] = _format_money(_money(ledger["spent_usd"]) + cost)
            ledger["settled_count"] += 1
            ledger["updated_at"] = int(time.time())
        return cost

    def fail_closed(self, reservation: SpendReservation, reason: str) -> Decimal:
        """Charge the entire reservation when billing outcome is ambiguous."""
        with self._locked() as ledger:
            held = self._pop_reservation(ledger, reservation)
            ledger["spent_usd"] = _format_money(_money(ledger["spent_usd"]) + held)
            ledger["uncertain_count"] += 1
            ledger["last_uncertain_reason"] = str(reason)[:160]
            ledger["updated_at"] = int(time.time())
        return held

    def reject(self, reservation: SpendReservation, reason: str) -> None:
        """Release a reservation for an HTTP rejection that ran no model."""
        with self._locked() as ledger:
            self._pop_reservation(ledger, reservation)
            ledger["rejected_count"] = int(ledger.get("rejected_count", 0)) + 1
            ledger["last_rejected_reason"] = str(reason)[:160]
            ledger["updated_at"] = int(time.time())

    def status(self) -> dict[str, Any]:
        with self._locked(write=False) as ledger:
            spent = _money(ledger["spent_usd"])
            reserved = sum((_money(v) for v in ledger["reservations"].values()), Decimal(0))
            return {
                "cap_usd": _format_money(self.cap_usd),
                "spent_usd": _format_money(spent),
                "reserved_usd": _format_money(reserved),
                "remaining_usd": _format_money(max(Decimal(0), self.cap_usd - spent - reserved)),
                "request_count": int(ledger["request_count"]),
                "settled_count": int(ledger["settled_count"]),
                "uncertain_count": int(ledger["uncertain_count"]),
                "rejected_count": int(ledger.get("rejected_count", 0)),
                "ledger": str(self.path),
            }

    def _pop_reservation(
        self, ledger: dict[str, Any], reservation: SpendReservation
    ) -> Decimal:
        raw = ledger["reservations"].pop(reservation.request_id, None)
        if raw is None:
            raise RuntimeError("Decision spend reservation is missing or already settled")
        return _money(raw)

    class _LockedLedger:
        def __init__(self, owner: "DecisionSpendGuard", write: bool):
            self.owner, self.write = owner, write
            self.handle = None
            self.ledger: dict[str, Any] | None = None

        def __enter__(self) -> dict[str, Any]:
            directory = self.owner.path.parent
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            try:
                directory.chmod(0o700)
            except OSError:
                pass
            self.handle = self.owner.lock_path.open("a+")
            os.chmod(self.owner.lock_path, 0o600)
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX)
            self.ledger = self.owner._read_ledger()
            return self.ledger

        def __exit__(self, exc_type, exc, traceback) -> None:
            try:
                if exc_type is None and self.write and self.ledger is not None:
                    self.owner._write_ledger(self.ledger)
            finally:
                if self.handle is not None:
                    fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
                    self.handle.close()

    def _locked(self, *, write: bool = True) -> "DecisionSpendGuard._LockedLedger":
        return self._LockedLedger(self, write)

    def _read_ledger(self) -> dict[str, Any]:
        if not self.path.exists():
            return {
                "version": 1,
                "model": DECISIONS_MODEL,
                "endpoint": "/v1/decisions",
                "cap_usd": _format_money(self.cap_usd),
                "spent_usd": _format_money(Decimal(0)),
                "reservations": {},
                "request_count": 0,
                "settled_count": 0,
                "uncertain_count": 0,
                "rejected_count": 0,
                "pricing_verified_at": "2026-11-28",
                "updated_at": int(time.time()),
            }
        try:
            data = json.loads(self.path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise DecisionBudgetExceeded("Decision spend ledger is unreadable; refusing requests") from exc
        required = {
            "version", "model", "endpoint", "cap_usd", "spent_usd", "reservations",
            "request_count", "settled_count", "uncertain_count",
        }
        if not required.issubset(data) or data["model"] != DECISIONS_MODEL:
            raise DecisionBudgetExceeded("Decision spend ledger is invalid; refusing requests")
        if data["endpoint"] != "/v1/decisions" or _money(data["cap_usd"]) != self.cap_usd:
            raise DecisionBudgetExceeded("Decision spend ledger scope or cap changed; refusing requests")
        if _money(data["spent_usd"]) < 0 or not isinstance(data["reservations"], dict):
            raise DecisionBudgetExceeded("Decision spend ledger contains invalid amounts")
        return data

    def _write_ledger(self, ledger: Mapping[str, Any]) -> None:
        directory = self.path.parent
        fd, temporary = tempfile.mkstemp(prefix=self.path.name + ".", dir=directory)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w") as handle:
                json.dump(ledger, handle, sort_keys=True, separators=(",", ":"))
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
            os.chmod(self.path, 0o600)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)


def conservative_decision_cost(response: Mapping[str, Any]) -> Decimal:
    """Return a deliberately high estimate from Decisions usage metadata.

    Rates use the documented long-context prices plus the 10% regional
    premium, even for short-context US requests.  Output is free on the
    Decisions endpoint.  Missing or malformed usage is rejected so the caller
    can consume its full reservation instead.
    """
    if response.get("model") not in (None, DECISIONS_MODEL):
        raise ValueError("Unexpected Decisions model in response")
    usage = response.get("usage")
    if not isinstance(usage, Mapping):
        raise ValueError("Decisions response omitted usage")
    total = _nonnegative_int(usage.get("input_tokens"), "input_tokens")
    details = usage.get("input_tokens_details", {})
    if not isinstance(details, Mapping):
        raise ValueError("Decisions usage details are malformed")
    cached = _nonnegative_int(details.get("cached_tokens", 0), "cached_tokens")
    written = _nonnegative_int(details.get("cache_write_tokens", 0), "cache_write_tokens")
    if cached + written > total:
        raise ValueError("Decisions usage token categories exceed input total")
    ordinary = total - cached - written
    # Per million tokens: long-context gpt-6-luna rates, including a 10% premium.
    raw = (
        Decimal(ordinary) * Decimal("0.220")
        + Decimal(cached) * Decimal("0.022")
        + Decimal(written) * Decimal("0.275")
    ) / Decimal(1_000_000)
    return raw.quantize(MICRODOLLAR, rounding=ROUND_CEILING)


class OpenAIDecisionsTransport:
    """POST only to OpenAI's Decisions endpoint under the persistent cap."""

    def __init__(
        self,
        *,
        key_provider: Callable[[], str] = load_decisions_api_key,
        spend_guard: DecisionSpendGuard | None = None,
        post: Callable[[str, bytes, Mapping[str, str], float], Mapping[str, Any]] | None = None,
        timeout_seconds: float = 30,
    ):
        self.key_provider = key_provider
        self.spend_guard = spend_guard or DecisionSpendGuard()
        self.post = post or _post_json
        self.timeout_seconds = timeout_seconds

    def __call__(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        if payload.get("model") != DECISIONS_MODEL:
            raise DecisionAPIError(f"Only {DECISIONS_MODEL} is allowed for navigation decisions")
        if not isinstance(payload.get("questions"), list) or not payload["questions"]:
            raise DecisionAPIError("Decisions payload has no typed questions")
        key = self.key_provider()
        reservation = self.spend_guard.reserve()
        try:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            response = self.post(
                DECISIONS_URL,
                body,
                {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                self.timeout_seconds,
            )
            if not isinstance(response, Mapping):
                raise ValueError("Decisions response is not an object")
            self.spend_guard.settle(reservation, response)
            return response
        except Exception as exc:
            try:
                if isinstance(exc, DecisionAPIError) and exc.nonbillable:
                    self.spend_guard.reject(reservation, str(exc))
                else:
                    self.spend_guard.fail_closed(reservation, type(exc).__name__)
            except RuntimeError:
                # ``settle`` may already have consumed the reservation before
                # raising on a post-settlement invariant.
                pass
            if isinstance(exc, (DecisionBudgetExceeded, DecisionCredentialError)):
                raise
            if isinstance(exc, DecisionAPIError):
                raise
            raise DecisionAPIError(f"OpenAI Decisions request failed: {type(exc).__name__}") from exc


class PersistentDecisionsPoster:
    """Thread-local HTTP/1.1 keep-alive poster for the fixed Decisions endpoint.

    A shadow loop may have several bounded inference workers.  Each worker gets
    one reusable TLS connection; a connection is never shared concurrently and
    a failed request is never retried because its billing outcome may be
    ambiguous.  Callers still wrap this poster in ``OpenAIDecisionsTransport``
    so the credential, model lock, and spend guard remain authoritative.
    """

    def __init__(
        self,
        connection_factory: Callable[[str, int, float], Any] | None = None,
    ):
        self._connection_factory = connection_factory or (
            lambda host, port, timeout: http.client.HTTPSConnection(
                host, port=port, timeout=timeout
            )
        )
        self._local = threading.local()
        self._connections: set[Any] = set()
        self._connections_lock = threading.Lock()

    def _connection(self, timeout_seconds: float) -> Any:
        connection = getattr(self._local, "connection", None)
        if connection is None:
            connection = self._connection_factory(
                "api.openai.com", 443, timeout_seconds
            )
            self._local.connection = connection
            with self._connections_lock:
                self._connections.add(connection)
        else:
            connection.timeout = timeout_seconds
            socket = getattr(connection, "sock", None)
            if socket is not None:
                socket.settimeout(timeout_seconds)
        return connection

    def _discard(self, connection: Any) -> None:
        try:
            connection.close()
        finally:
            if getattr(self._local, "connection", None) is connection:
                self._local.connection = None
            with self._connections_lock:
                self._connections.discard(connection)

    def close(self) -> None:
        with self._connections_lock:
            connections = tuple(self._connections)
            self._connections.clear()
        for connection in connections:
            try:
                connection.close()
            except OSError:
                pass

    def __call__(
        self,
        url: str,
        body: bytes,
        headers: Mapping[str, str],
        timeout_seconds: float,
    ) -> Mapping[str, Any]:
        if url != DECISIONS_URL:
            raise DecisionAPIError("Persistent poster refused a non-Decisions endpoint")
        connection = self._connection(timeout_seconds)
        try:
            connection.request("POST", "/v1/decisions", body=body, headers=dict(headers))
            response = connection.getresponse()
            raw = response.read(64 * 1024 * 1024)
        except (OSError, http.client.HTTPException) as exc:
            self._discard(connection)
            raise DecisionAPIError("OpenAI Decisions network request failed") from exc
        if getattr(response, "will_close", False):
            self._discard(connection)
        if not 200 <= response.status < 300:
            error_type = error_code = error_param = None
            try:
                data = json.loads(raw)
                error = data.get("error", {}) if isinstance(data, Mapping) else {}
                if isinstance(error, Mapping):
                    error_type = error.get("type")
                    error_code = error.get("code")
                    error_param = error.get("param")
            except (ValueError, TypeError):
                pass
            detail = "/".join(
                str(value) for value in (error_type, error_code) if value
            )
            if error_param:
                detail = f"{detail} param={error_param}" if detail else f"param={error_param}"
            suffix = f" ({detail})" if detail else ""
            raise DecisionAPIError(
                f"OpenAI Decisions returned HTTP {response.status}{suffix}",
                nonbillable=400 <= response.status < 500,
            )
        try:
            data = json.loads(raw)
        except (ValueError, TypeError) as exc:
            raise DecisionAPIError("OpenAI Decisions returned invalid JSON") from exc
        if not isinstance(data, Mapping):
            raise DecisionAPIError("OpenAI Decisions response is not an object")
        return data


def _post_json(
    url: str, body: bytes, headers: Mapping[str, str], timeout_seconds: float
) -> Mapping[str, Any]:
    request = Request(url, data=body, headers=dict(headers), method="POST")
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            return json.loads(response.read())
    except HTTPError as exc:
        error_type = error_code = error_param = None
        try:
            data = json.loads(exc.read(64 * 1024))
            error = data.get("error", {}) if isinstance(data, Mapping) else {}
            if isinstance(error, Mapping):
                error_type = error.get("type")
                error_code = error.get("code")
                error_param = error.get("param")
        except (ValueError, OSError):
            pass
        detail = "/".join(str(value) for value in (error_type, error_code) if value)
        if error_param:
            detail = f"{detail} param={error_param}" if detail else f"param={error_param}"
        suffix = f" ({detail})" if detail else ""
        raise DecisionAPIError(
            f"OpenAI Decisions returned HTTP {exc.code}{suffix}",
            nonbillable=400 <= exc.code < 500,
        ) from exc
    except URLError as exc:
        raise DecisionAPIError("OpenAI Decisions network request failed") from exc


def _nonnegative_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _money(value: Any) -> Decimal:
    try:
        amount = Decimal(str(value))
    except Exception as exc:
        raise DecisionBudgetExceeded("Decision spend ledger contains an invalid amount") from exc
    if not amount.is_finite():
        raise DecisionBudgetExceeded("Decision spend ledger contains a non-finite amount")
    return amount


def _format_money(value: Decimal) -> str:
    return format(Decimal(value).quantize(MICRODOLLAR), "f")
