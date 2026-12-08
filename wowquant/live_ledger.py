"""Import an exact native ledger suffix when continuity with the local account is proven."""

import json
import time
from pathlib import Path
from zlib import adler32

from .live_quote import MAX_PACKET_BYTES, array, parse_integers

KIND = "ledger_checkpoint_v1"
MAX_ROWS = 50_000
MAX_SUFFIX_ROWS = 48
NATIVE_KINDS = {
    "sale", "buy", "deposit", "expired", "cancelled", "vsale", "vbuy", "repair", "mailin", "mailout",
    "quest", "loot", "tradein", "tradeout", "flight", "train", "otherin", "otherout",
}


def canonical_row(row):
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"


def prefix_checksum(rows):
    checksum = 1
    for row in rows:
        checksum = adler32(canonical_row(row).encode(), checksum)
    return checksum


def validate_row(row, stamp):
    if (type(row) is not dict or type(row.get("t")) is not int or not 0 < row["t"] <= stamp
            or type(row.get("char")) is not str or not row["char"]
            or type(row.get("type")) is not str or row["type"] not in NATIVE_KINDS):
        raise ValueError("Malformed native ledger record")
    for key in ("amount", "qty", "itemID", "refund"):
        if key in row and (type(row[key]) is not int or not 0 <= row[key] < 10**15):
            raise ValueError("Invalid native ledger value")


def decode_ledger_checkpoint(packet, *, character, realm, house, now, maximum_age):
    if not 0 < len(packet) <= MAX_PACKET_BYTES:
        raise ValueError("Invalid ledger packet size")
    header, *records = packet.decode("utf-8").split("\n")
    version, name, observed_realm, market, kind, stamp, metadata = header.split("|")
    market, stamp = parse_integers(f"{market},{stamp}")
    if ((version, name, observed_realm, market, kind) != ("WQ1", character, realm, house, KIND)
            or not 0 < stamp <= now or now - stamp > maximum_age):
        raise ValueError("Unknown, stale, or mismatched ledger checkpoint")
    total, prefix, checksum = parse_integers(metadata)
    if (not 0 <= prefix <= total <= MAX_ROWS or not 0 <= checksum <= 0xFFFFFFFF
            or total - prefix > MAX_SUFFIX_ROWS or len(records) != total - prefix + 1 or records[-1] != ""):
        raise ValueError("Ledger suffix is incomplete")
    rows = []
    for encoded in records[:-1]:
        row = json.loads(encoded)
        validate_row(row, stamp)
        if canonical_row(row) != encoded + "\n":
            raise ValueError("Noncanonical native ledger row")
        rows.append(row)
    return {"at": stamp, "prefix": prefix, "checksum": checksum, "total": total, "rows": rows}


def ledger_rows(account):
    raw = (account.get("ledger") or {}).get("tx") or []
    if isinstance(raw, dict) and not all(type(key) is str for key in raw):
        if not all(type(key) is int for key in raw):
            raise ValueError("Malformed native ledger index")
        rows = []
        for index in range(1, len(raw) + 1):
            if index not in raw:
                raise ValueError("Malformed native ledger index")
            rows.append(raw[index])
        return rows
    return array(raw)


def import_ledger_checkpoint(db, checkpoint, observed_at):
    """Preserve the native ledger identity and first external observation time."""
    from .store import record_live_personal, saved

    with db:
        db.execute("BEGIN IMMEDIATE")
        account = saved(db)
        outcome, added = project_ledger_checkpoint(db, account, checkpoint, observed_at)
        if outcome == "ingested":
            record_live_personal(db, "account", account, observed_at)
        return outcome, added


def project_ledger_checkpoint(db, current, checkpoint, observed_at):
    from .store import getmeta, ingest_native_ledger, native_ledger_identity

    stamp = checkpoint["at"]
    if not 0 < stamp <= observed_at:
        raise ValueError("Native ledger checkpoint is newer than its collection")
    if not current or getmeta(db, "ledger_identity_version") != 2:
        raise ValueError("A previously collected native ledger is required")
    previous_at = current.get("liveLedgerCheckpointAt", 0)
    if stamp < previous_at:
        return "obsolete", 0
    baseline = ledger_rows(current)
    prefix = checkpoint["prefix"]
    if prefix > len(baseline) or prefix_checksum(baseline[:prefix]) != checkpoint["checksum"]:
        raise ValueError("Native ledger continuity could not be verified")
    rows = baseline[:prefix] + checkpoint["rows"]
    if len(rows) < len(baseline):
        raise ValueError("Native ledger predates the committed state or was truncated")
    if any(native_ledger_identity(old) != native_ledger_identity(new)
           for old, new in zip(baseline[prefix:], checkpoint["rows"])):
        raise ValueError("Native ledger history was reordered or corrected outside its stable identity")
    if rows == baseline:
        return "duplicate", 0
    if previous_at == stamp:
        raise ValueError("Conflicting native ledger checkpoints share one observation time")
    current.setdefault("ledger", {})["tx"] = {str(index): row for index, row in enumerate(rows, 1)}
    current["liveLedgerCheckpointAt"] = stamp
    inserted = ingest_native_ledger(db, rows, first_row=prefix)
    return "ingested", inserted


def preserve_live_ledger(disk, current, disk_mtime):
    stamp = current.get("liveLedgerCheckpointAt", 0)
    if not stamp or disk_mtime > stamp:
        return disk
    disk_rows, live_rows = ledger_rows(disk), ledger_rows(current)
    # Identical or appended disk rows supersede a live copy. Older rows must
    # not erase additions or amendments already used by the executor.
    if disk_rows[:len(live_rows)] == live_rows:
        return disk
    merged = dict(disk.get("ledger") or {})
    merged["tx"] = current["ledger"]["tx"]
    return {**disk, "ledger": merged, "liveLedgerCheckpointAt": stamp}


def await_ledger_checkpoint(cfg, after, wait_seconds=26, *, maximum_age=60):
    """Wait for a native ledger observation fresh enough for the requested action."""
    from .craft_execution import DEFAULT_PASSIVE_CHARACTER_STATE

    path = cfg.get("passive_character_state_path", DEFAULT_PASSIVE_CHARACTER_STATE)
    if not path:
        return None
    character, _, realm = cfg["character"].partition("-")
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            raw = json.loads(Path(path).read_bytes()).get(KIND)
            if type(raw) is str:
                result = decode_ledger_checkpoint(raw.encode(), character=character, realm=realm, house=cfg["house"],
                                                  now=int(time.time()), maximum_age=maximum_age)
                if result["at"] >= after:
                    return result
        except (OSError, ValueError, UnicodeError, AttributeError, TypeError):
            pass
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(0.2, remaining))
