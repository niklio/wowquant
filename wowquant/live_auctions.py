"""Match complete owned-auction observations with the native account snapshot."""

from collections import Counter
import json
from pathlib import Path
import time

from .character_identity import resolve_auctions_by_char, resolve_inventory_entry
from .live_quote import MAX_PACKET_BYTES, array, parse_integers
from .store import record_live_personal, saved

KIND = "owned_checkpoint_v1"
ACTIVE = {"lowest", "undercut", "nodata"}
CANCEL_SOURCES = {"native_id", "native_success_message"}
MARKETS = {"faction": ("f", "ahf", "liveOwnedCheckpointAt"),
           "neutral": ("bw", "ahbw", "liveNeutralOwnedCheckpointAt")}
RAW_FIELDS = ("auctionID", "item", "quantity", "status", "unitPrice", "total", "rawBuyout", "timeLeft", "endsAt")


def integer(record, key, minimum=0, *, optional=False):
    value = record.get(key)
    if optional and value is None:
        return None
    if type(value) is not int or not minimum <= value < 10**15:
        raise ValueError("Invalid owned-auction value")
    return value


def matching_account_rows(account, raw):
    typed = Counter()
    for row in account:
        status = row.get("4")
        if status not in ACTIVE | {"sold"}:
            raise ValueError("Unknown native owned-auction status")
        if "8" in row and type(row["8"]) is not bool:
            raise ValueError("Invalid deposit evidence")
        if "9" in row and type(row["9"]) is not str:
            raise ValueError("Invalid item variant evidence")
        integer(row, "5", optional=True)
        integer(row, "7", optional=True)
        typed[(integer(row, "6", 1), integer(row, "1", 1), integer(row, "2", 1), status == "sold",
               integer(row, "3", optional=True))] += 1
    visible = Counter()
    for row in raw:
        status = integer(row, "status")
        if status not in (0, 1):
            raise ValueError("Unknown raw owned-auction status")
        visible[(integer(row, "auctionID", 1), integer(row, "item", 1), integer(row, "quantity", 1),
                 status == 1, integer(row, "unitPrice", optional=True))] += 1
    if visible != typed:
        raise ValueError("Native owned-auction sources disagree")
    if any(count > 1 and not key[3] for key, count in visible.items()):
        raise ValueError("Duplicate active auction")
    active_ids = [key[0] for key in visible if not key[3]]
    if len(active_ids) != len(set(active_ids)):
        raise ValueError("Active auction identity is ambiguous")


def decode_owned_checkpoint(packet, *, character, realm, house, now, maximum_age=45, expected_market="faction"):
    if not 0 < len(packet) <= MAX_PACKET_BYTES:
        raise ValueError("Invalid owned-auction checkpoint size")
    version, name, observed_realm, market, kind, clock, details = packet.decode("utf-8").split("|", 6)
    market, stamp = parse_integers(f"{market},{clock}")
    if ((version, name, observed_realm, market, kind) != ("WQ1", character, realm, house, KIND)
            or not 0 < stamp <= now or now - stamp > maximum_age):
        raise ValueError("Wrong scope or stale owned-auction checkpoint")
    result = json.loads(details)
    owner, account, raw = result["owner"], result["saved"], result["raw"]
    if (expected_market not in MARKETS or type(owner) is not str or account.get("at") != stamp
            or account.get("bw") is not (expected_market == "neutral")):
        raise ValueError("Invalid native auction account")
    if ((raw.get("character"), raw.get("realm"), raw.get("house"), raw.get("market"))
            != (character, realm, house, expected_market) or raw.get("complete") is not True
            or not 0 <= stamp - integer(raw, "at", 1) <= 3):
        raise ValueError("Unpaired owned-auction observations")
    account_rows = array(account["rows"])
    columns = {str(index): key for index, key in enumerate(RAW_FIELDS, 1)}
    try:
        raw_rows = [{columns[key]: value for key, value in row.items()} for row in array(raw["rows"])]
    except KeyError as exc:
        raise ValueError("Unknown native auction column") from exc
    matching_account_rows(account_rows, raw_rows)
    if isinstance(account["rows"], list):
        account["rows"] = {str(index): row for index, row in enumerate(account_rows, 1)}
    raw["rows"] = {str(index): row for index, row in enumerate(raw_rows, 1)}
    confirmations = array(result["confirmations"])
    if len(confirmations) > 12 or (confirmations and expected_market != "faction"):
        raise ValueError("Too many cancel confirmations")
    for proof in confirmations:
        attempt = integer(proof, "attemptedAt", 1)
        confirmed = integer(proof, "at", 1)
        integer(proof, "auctionID", 1)
        if (proof.get("source") not in CANCEL_SOURCES or not 0 <= confirmed - attempt <= 12
                or not 0 <= raw["at"] - confirmed <= 90):
            raise ValueError("Invalid cancellation proof")
    return result


def await_owned_checkpoint(cfg, after, *, cancellation=None, wait_seconds=16, market="faction"):
    from .craft_execution import DEFAULT_PASSIVE_CHARACTER_STATE

    filename = cfg.get("passive_character_state_path", DEFAULT_PASSIVE_CHARACTER_STATE)
    if not filename:
        return None
    path = Path(filename)
    character, _, realm = cfg["character"].partition("-")
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            wire = json.loads(path.read_bytes()).get(KIND)
            if isinstance(wire, str):
                checkpoint = decode_owned_checkpoint(wire.encode(), character=character, realm=realm,
                                                      house=cfg["house"], now=int(time.time()), expected_market=market)
                actionable = cancellation is None or cancellation_proof(checkpoint, cancellation) is not None
                if checkpoint["raw"]["at"] >= after and actionable:
                    return checkpoint
        except (OSError, UnicodeError, ValueError, TypeError, AttributeError, KeyError):
            pass
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(.2, remaining))


def cancellation_proof(checkpoint, cancellation):
    target, after, before = (cancellation[key] for key in ("id", "after", "before"))
    proofs = [proof for proof in array(checkpoint["confirmations"])
              if proof["auctionID"] == target and after <= proof["attemptedAt"] <= before]
    if len(proofs) != 1:
        return None
    if any(row["auctionID"] == target and row["status"] == 0 for row in array(checkpoint["raw"]["rows"])):
        return None
    return proofs[0]


def cancel_authorized_row(db, account, cfg, cancellation):
    """Read the exact active listing the API showed before the UI operation."""
    target = cancellation["id"]
    after = cancellation["after"]
    snapshots = db.execute(
        """SELECT payload FROM personal_history WHERE source='account' AND observed_at BETWEEN ? AND ?
           ORDER BY observed_at DESC LIMIT 12""", (after - 900, after),
    )
    occurrences = [account, *(json.loads(row[0]) for row in snapshots)]
    for source in occurrences:
        _, original = resolve_auctions_by_char(source, cfg, after, market_key="f")
        if not original or not 0 < after - original["at"] <= 900:
            continue
        for row in array(original["rows"]):
            if (row.get("6") == target and row.get("4") in ACTIVE
                    and (row.get("1"), row.get("2"), row.get("3")) ==
                    (cancellation["item"], cancellation["quantity"], cancellation["unit_price"])):
                sold = sum(r.get("2", 0) for r in array(original["rows"])
                           if r.get("6") == target and r.get("4") == "sold")
                return sold
        # A newer authoritative pre-action view supersedes older terms.
        break
    raise ValueError("No matching pre-cancel auction at the selected quantity and price")


def project_owned_checkpoint(db, cfg, account, capture, checkpoint, observed_at, *, cancellation=None):
    character, _, realm = cfg["character"].partition("-")
    snapshot, raw = checkpoint["saved"], checkpoint["raw"]
    stamp = snapshot["at"]
    market = raw["market"]
    market_key, count_key, clock = MARKETS[market]
    key, previous = resolve_auctions_by_char(account, cfg, observed_at, market_key=market_key)
    if (not key or key != checkpoint["owner"] or not previous
            or (raw["character"], raw["realm"], raw["house"]) != (character, realm, cfg["house"])
            or not 0 < stamp <= observed_at):
        raise ValueError("Owned-auction checkpoint has no matching account")
    if stamp < previous["at"] or (stamp == previous["at"] and snapshot != previous):
        raise ValueError("Owned-auction checkpoint conflicts with a committed snapshot")

    proof = None
    if cancellation is not None:
        if market != "faction":
            raise ValueError("The cancellation contract requires the faction market")
        evidence = cancellation_proof(checkpoint, cancellation)
        if evidence is None:
            raise ValueError("No matching native confirmation and completed auction refresh")
        saved_proofs = capture.setdefault("liveConfirmedCancels", {})
        proof = {**evidence, "item": cancellation["item"], "quantity": cancellation["quantity"],
                 "unit_price": cancellation["unit_price"], "owned_observed_at": raw["at"], "return_pending": True}
        committed_proof = saved_proofs.get(str(proof["auctionID"]))
        if committed_proof and all(committed_proof.get(k) == v for k, v in proof.items() if k != "owned_observed_at"):
            proof = committed_proof
        else:
            old_sold = cancel_authorized_row(db, account, cfg, cancellation)
            new_sold = sum(r["quantity"] for r in array(raw["rows"])
                           if r["auctionID"] == cancellation["id"] and r["status"] == 1)
            if new_sold > old_sold:
                raise ValueError("Selected auction sold more units during the cancellation")
            saved_proofs[str(proof["auctionID"])] = proof
            if len(saved_proofs) > 96:
                oldest = min(saved_proofs, key=lambda k: saved_proofs[k]["at"])
                del saved_proofs[oldest]

    inventory_key, entry = resolve_inventory_entry(account, cfg, observed_at, place="ah")
    if not entry or inventory_key != key:
        raise ValueError("Owned-auction inventory does not resolve to the same character")
    counts = Counter()
    for row in array(snapshot["rows"]):
        if row["4"] in ACTIVE:
            counts[str(row["1"])] += row["2"]
    entry[count_key] = dict(counts)
    _update_auction_stock(entry, stamp)
    account["auctionsByChar"][key][market_key] = snapshot
    account[clock] = stamp
    owned = capture.setdefault("ownedAuctions", {})
    capture_key = f"{cfg['character']}@{cfg['house']}:{market}"
    if raw["at"] >= (owned.get(capture_key) or {}).get("at", 0):
        owned[capture_key] = raw
    capture[clock] = stamp
    return proof


def import_owned_checkpoint(db, cfg, checkpoint, persisted_at):
    with db:
        db.execute("BEGIN IMMEDIATE")
        account, capture = saved(db), saved(db, "capture")
        project_owned_checkpoint(db, cfg, account, capture, checkpoint, persisted_at)
        record_live_personal(db, "account", account, persisted_at)
        record_live_personal(db, "capture", capture, persisted_at)


def _update_auction_stock(entry, stamp):
    total = Counter(entry.get("ahf") or {})
    total.update(entry.get("ahbw") or {})
    entry.setdefault("places", {})["ah"] = dict(total)
    clocks = entry.setdefault("at", {})
    clocks["ah"] = max(stamp, clocks.get("ah", 0))


def preserve_live_account_auctions(disk, current, cfg):
    for market_key, count_key, clock in MARKETS.values():
        stamp = current.get(clock)
        if type(stamp) is not int:
            continue
        source_key, source = resolve_auctions_by_char(current, cfg, market_key=market_key)
        target_key, target = resolve_auctions_by_char(disk, cfg, market_key=market_key)
        if not source or not target or source_key != target_key or source["at"] <= target["at"]:
            continue
        _, entry = resolve_inventory_entry(current, cfg, place="ah")
        _, target_entry = resolve_inventory_entry(disk, cfg, place="ah")
        if not entry or not target_entry:
            continue
        target_entry[count_key] = entry[count_key]
        _update_auction_stock(target_entry, stamp)
        disk["auctionsByChar"][target_key][market_key] = source
        disk[clock] = stamp
    return disk


def preserve_live_capture_auctions(disk, current, cfg):
    for market, (_, _, clock) in MARKETS.items():
        stamp = current.get(clock)
        if type(stamp) is not int:
            continue
        key = f"{cfg['character']}@{cfg['house']}:{market}"
        source = (current.get("ownedAuctions") or {}).get(key)
        target = (disk.get("ownedAuctions") or {}).get(key) or {}
        if source and source["at"] > target.get("at", 0):
            disk.setdefault("ownedAuctions", {})[key] = source
        disk[clock] = stamp
    if current.get("liveConfirmedCancels"):
        disk["liveConfirmedCancels"] = current["liveConfirmedCancels"]
    return disk
