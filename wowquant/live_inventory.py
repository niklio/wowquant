"""Collect complete physical bag contents with the corresponding wallet evidence."""

import json
from pathlib import Path
import time

from .live_quote import MAX_PACKET_BYTES, parse_integers, project_market_scan

KIND = "bags_checkpoint_v1"


def decode_bag_checkpoint(packet, *, character, realm, house, now, maximum_age=25):
    if not 0 < len(packet) <= MAX_PACKET_BYTES:
        raise ValueError("Invalid bag checkpoint size")
    header, items = packet.decode("utf-8").split("\n")
    version, name, observed_realm, market, kind, clock, details = header.split("|")
    market, stamp = parse_integers(f"{market},{clock}")
    if ((version, name, observed_realm, market, kind) != ("WQ1", character, realm, house, KIND)
            or not 0 < stamp <= now or now - stamp > maximum_age):
        raise ValueError("Wrong scope or stale bag checkpoint")
    cash, revision, wallet_at, free, capacity = parse_integers(details)
    if not 0 < wallet_at <= stamp or not 0 <= free <= capacity <= 500:
        raise ValueError("Invalid wallet or capacity observation")
    counts = {}
    for row in items.split(";") if items else ():
        item, quantity = parse_integers(row)
        if not item or not quantity or item in counts or len(counts) >= 500:
            raise ValueError("Malformed bag quantities")
        counts[item] = quantity
    identity = {"character": character, "realm": realm, "house": house}
    return {
        **identity, "at": stamp, "counts": counts,
        "wallet": {**identity, "at": wallet_at, "revision": revision, "amount": cash},
        "capacity": ({**identity, "at": stamp, "complete": True, "ordinaryFreeSlots": free,
                      "ordinaryTotalSlots": capacity, "counts": {str(k): v for k, v in counts.items()}}
                     if capacity else None),
    }


def await_bag_checkpoint(cfg, after, wait_seconds=12):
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
                snapshot = decode_bag_checkpoint(wire.encode(), character=character, realm=realm, house=cfg["house"],
                                                 now=int(time.time()))
                if snapshot["at"] >= after:
                    return snapshot
        except (OSError, UnicodeError, ValueError, TypeError, AttributeError):
            pass
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(0.2, remaining))


def import_bag_checkpoint(db, cfg, snapshot, observed_at, *, scan=None, owned=None, cancellation=None,
                          mail=None, pickup_token=None, ledger=None, bank=None, withdrawal_token=None, journal=None, posting=None,
                          vendor=None, vendor_sale=None):
    from .character_identity import resolve_inventory_entry
    from .craft_execution import _last_stock_mutation
    from .store import record_live_personal, saved

    if posting is not None and (owned is None or ledger is None or journal is None):
        raise ValueError("Posting reconciliation requires owned, ledger, and native auction snapshots")
    if (vendor is not None or vendor_sale is not None) and ledger is None:
        raise ValueError("Merchant reconciliation requires a live native ledger")
    character, _, realm = cfg["character"].partition("-")
    stamp = snapshot["at"]
    if ((snapshot["character"], snapshot["realm"], snapshot["house"]) != (character, realm, cfg["house"])
            or not 0 < stamp <= observed_at or (scan is not None and stamp < scan["finished_at"])):
        raise ValueError("Inventory checkpoint is outside the expected scope or time")
    with db:
        db.execute("BEGIN IMMEDIATE")
        account, capture = saved(db), saved(db, "capture")
        ledger_outcome = None
        if ledger is not None:
            from .live_ledger import project_ledger_checkpoint

            ledger_outcome, _ = project_ledger_checkpoint(db, account, ledger, observed_at)
            if ledger_outcome == "obsolete":
                raise ValueError("A newer native ledger is already committed")
        journal_added = 0
        if journal is not None:
            from .live_auction_journal import project_auction_journal

            journal_added = project_auction_journal(db, capture, journal, observed_at)
        last_mutation = _last_stock_mutation(db, cfg, observed_at)
        if last_mutation is not None and stamp <= last_mutation:
            raise ValueError("Inventory checkpoint predates the latest recorded change")
        proof = None
        if vendor is not None:
            from .live_vendor import verify_vendor_purchase

            proof = verify_vendor_purchase(db, cfg, account, snapshot, vendor, observed_at)
        if vendor_sale is not None:
            from .live_vendor import verify_merchant_sale

            proof = verify_merchant_sale(db, cfg, account, snapshot, vendor_sale)
        if owned is not None:
            from .live_auctions import project_owned_checkpoint

            if stamp < owned["saved"]["at"]:
                raise ValueError("Inventory checkpoint predates the My Auctions refresh")
            proof = project_owned_checkpoint(db, cfg, account, capture, owned, observed_at,
                                             cancellation=cancellation)
            if posting is not None:
                from .live_posting import verify_live_post

                proof = verify_live_post(cfg, account, snapshot, owned, journal, posting)
        if mail is not None:
            from .live_mail import project_mail_checkpoint
            from .live_mail_pickup import verify_mail_pickup

            inbox, inbox_counts = mail
            if stamp < inbox["at"]:
                raise ValueError("Inventory checkpoint predates the complete mailbox observation")
            if pickup_token is not None:
                proof = verify_mail_pickup(db, cfg, pickup_token, inbox, inbox_counts, snapshot)
            mail_outcome = project_mail_checkpoint(cfg, account, capture, inbox, inbox_counts, observed_at)
            if mail_outcome == "obsolete":
                raise ValueError("A newer inbox is already committed")
        else:
            mail_outcome = None
        bank_outcome = None
        if bank is not None:
            from .live_bank import project_bank_checkpoint, verify_bank_withdrawal

            if withdrawal_token is not None:
                proof = verify_bank_withdrawal(db, cfg, withdrawal_token, bank, snapshot)
            bank_outcome = project_bank_checkpoint(cfg, account, bank, snapshot, observed_at)
        key, entry = resolve_inventory_entry(account, cfg, observed_at, place="bags")
        if entry is None or key not in (account.get("inventory") or {}):
            raise ValueError("No baseline inventory for this character")
        places, clocks = entry.setdefault("places", {}), entry.setdefault("at", {})
        prior_bags = clocks.get("bags", 0)
        if stamp < prior_bags:
            raise ValueError("A newer bag checkpoint is already committed")
        counts = {str(k): v for k, v in snapshot["counts"].items()}
        if stamp == prior_bags and places.get("bags", {}) != counts:
            raise ValueError("Bag counts conflict within one observation time")

        wallets = capture.setdefault("wallets", {})
        existing_wallet = wallets.get(character) or {}
        wallet = snapshot["wallet"]
        wallet_at = existing_wallet.get("at", 0)
        wallet_revision = existing_wallet.get("revision")
        if wallet_revision == wallet["revision"] and existing_wallet.get("amount") != wallet["amount"]:
            raise ValueError("Bag wallet conflicts with the committed wallet revision")
        if wallet["at"] >= wallet_at and type(wallet_revision) is int and wallet_revision > wallet["revision"]:
            raise ValueError("Wallet revision moved backwards")
        new_wallet = wallet["at"] > wallet_at
        capacities = capture.setdefault("bagCapacity", {})
        previous_capacity = capacities.get(cfg["character"]) or {}
        capacity_at = previous_capacity.get("at", 0)
        capacity = snapshot["capacity"]
        if capacity and capacity_at == stamp and capacity != previous_capacity:
            raise ValueError("Bag capacity conflicts within one observation time")
        update_capacity = stamp > capacity_at and (capacity is not None or bool(previous_capacity))
        if scan is not None:
            scan_outcome = project_market_scan(db, cfg, scan, observed_at, capture)
            if scan_outcome == "obsolete":
                raise ValueError("A newer market scan or book is already committed")
        else:
            scan_outcome = None

        if update_capacity:
            if capacity is None:
                capacities.pop(cfg["character"], None)
            else:
                capacities[cfg["character"]] = capacity
        if new_wallet:
            wallets[character] = wallet
        changed = stamp > prior_bags
        if changed:
            places["bags"], clocks["bags"] = counts, stamp
            account["liveBagCheckpointAt"] = stamp
        if (changed or owned is not None or mail_outcome == "ingested" or ledger_outcome == "ingested"
                or bank_outcome == "ingested"):
            record_live_personal(db, "account", account, observed_at)
        if changed or update_capacity or new_wallet:
            capture["liveBagCheckpointAt"] = stamp
        if (changed or update_capacity or new_wallet or scan_outcome == "ingested" or owned is not None
                or mail_outcome == "ingested" or journal_added):
            record_live_personal(db, "capture", capture, observed_at)
        return ("ingested" if changed or update_capacity or new_wallet else "duplicate"), scan_outcome, proof


def preserve_live_account_bags(disk, current, cfg):
    from .character_identity import resolve_inventory_entry

    stamp = current.get("liveBagCheckpointAt")
    if type(stamp) is not int:
        return disk
    key, entry = resolve_inventory_entry(current, cfg, place="bags")
    disk_key, disk_entry = resolve_inventory_entry(disk, cfg, place="bags")
    if not isinstance(entry, dict) or not isinstance(disk_entry, dict) or key != disk_key:
        return disk
    if stamp <= (disk_entry.get("at") or {}).get("bags", 0):
        return disk
    disk_entry.setdefault("at", {})["bags"] = stamp
    disk_entry.setdefault("places", {})["bags"] = entry["places"]["bags"]
    disk["liveBagCheckpointAt"] = stamp
    return disk


def preserve_live_capture_bags(disk, current, cfg):
    stamp = current.get("liveBagCheckpointAt")
    if type(stamp) is not int:
        return disk
    character, _, _ = cfg["character"].partition("-")
    capacity = (current.get("bagCapacity") or {}).get(cfg["character"])
    old_capacity = (disk.get("bagCapacity") or {}).get(cfg["character"]) or {}
    if stamp > old_capacity.get("at", 0):
        if capacity is None:
            (disk.get("bagCapacity") or {}).pop(cfg["character"], None)
        else:
            disk.setdefault("bagCapacity", {})[cfg["character"]] = capacity
    wallet = (current.get("wallets") or {}).get(character) or {}
    old_wallet = (disk.get("wallets") or {}).get(character) or {}
    if wallet.get("at", 0) > old_wallet.get("at", 0) and wallet.get("revision", 0) >= old_wallet.get("revision", 0):
        disk.setdefault("wallets", {})[character] = wallet
    disk["liveBagCheckpointAt"] = stamp
    return disk
