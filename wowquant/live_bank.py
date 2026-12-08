"""Verify personal bank inventory and conserve exact quantities on withdrawal."""

from hashlib import sha256
import json
import math
from pathlib import Path
import time

from .character_identity import resolve_inventory_entry
from .live_quote import MAX_PACKET_BYTES, parse_integers
from .store import getmeta, jdump, setmeta


KIND = "bank_checkpoint_v1"


def decode_bank_checkpoint(packet, *, character, realm, house, now, maximum_age=25):
    if not 0 < len(packet) <= MAX_PACKET_BYTES:
        raise ValueError("Invalid personal bank checkpoint size")
    header, items = packet.decode("utf-8").split("\n")
    version, name, observed_realm, market, kind, clock, slots = header.split("|")
    market, stamp, slots = parse_integers(f"{market},{clock},{slots}")
    if ((version, name, observed_realm, market, kind) != ("WQ1", character, realm, house, KIND)
            or not 0 < stamp <= now or now - stamp > maximum_age or not 0 < slots <= 5000):
        raise ValueError("Wrong scope, stale or incomplete personal bank observation")
    counts, bound = {}, {}
    for row in items.split(";") if items else ():
        item, quantity, flag = parse_integers(row)
        key = str(item)
        if not item or not quantity or flag not in (0, 1) or key in counts or len(counts) >= slots:
            raise ValueError("Malformed personal bank stock")
        counts[key] = quantity
        if flag:
            bound[key] = True
    return {"character": character, "realm": realm, "house": house, "at": stamp, "slots": slots,
            "counts": counts, "bound": bound}


def await_bank_checkpoint(cfg, after, wait_seconds=12):
    from .craft_execution import DEFAULT_PASSIVE_CHARACTER_STATE

    path = cfg.get("passive_character_state_path", DEFAULT_PASSIVE_CHARACTER_STATE)
    if not path:
        return None
    character, _, realm = cfg["character"].partition("-")
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            wire = json.loads(Path(path).read_bytes()).get(KIND)
            if isinstance(wire, str):
                bank = decode_bank_checkpoint(wire.encode(), character=character, realm=realm, house=cfg["house"],
                                              now=int(time.time()))
                if bank["at"] >= after:
                    return bank
        except (OSError, UnicodeError, ValueError, TypeError, AttributeError):
            pass
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(0.2, remaining))


def project_bank_checkpoint(cfg, account, bank, bag, observed_at):
    character, _, realm = cfg["character"].partition("-")
    stamp = bank["at"]
    if ((bank["character"], bank["realm"], bank["house"]) != (character, realm, cfg["house"])
            or not 0 < stamp <= bag["at"] <= observed_at or bag["at"] - stamp > 25):
        raise ValueError("Personal bank and bags do not share the expected scope and time")
    key, entry = resolve_inventory_entry(account, cfg, observed_at, place="bank")
    bag_key, _ = resolve_inventory_entry(account, cfg, observed_at, place="bags")
    if not entry or key != bag_key:
        raise ValueError("Bank and bags do not resolve to the same personal inventory")
    clocks, places = entry.setdefault("at", {}), entry.setdefault("places", {})
    previous = clocks.get("bank", 0)
    if stamp < previous:
        raise ValueError("A newer personal bank observation is committed")
    if stamp == previous:
        if places.get("bank", {}) != bank["counts"] or entry.get("bankBound", {}) != bank["bound"]:
            raise ValueError("Inconsistent personal bank observations at the same time")
        return "duplicate"
    places["bank"] = bank["counts"]
    entry["bankBound"] = bank["bound"]
    clocks["bank"] = stamp
    account["liveBankCheckpointAt"] = stamp
    return "ingested"


def preserve_live_account_bank(disk, current, cfg):
    stamp = current.get("liveBankCheckpointAt")
    if type(stamp) is not int:
        return disk
    key, entry = resolve_inventory_entry(current, cfg, place="bank")
    disk_key, disk_entry = resolve_inventory_entry(disk, cfg, place="bank")
    if not entry or not disk_entry or key != disk_key or stamp <= (disk_entry.get("at") or {}).get("bank", 0):
        return disk
    disk_entry.setdefault("at", {})["bank"] = stamp
    disk_entry.setdefault("places", {})["bank"] = entry["places"]["bank"]
    disk_entry["bankBound"] = entry["bankBound"]
    disk["liveBankCheckpointAt"] = stamp
    return disk


def withdrawal_key(cfg):
    return f"live_bank_withdrawal_v1:{cfg['character']}:{cfg['house']}"


def withdrawal_baseline(db, cfg, token):
    state = getmeta(db, withdrawal_key(cfg)) or {}
    if not token or state.get("token") != token:
        raise ValueError("No matching prepared bank withdrawal")
    return state


def prepare_bank_withdrawal(db, cfg, bank, bags, caps, recheck_by, now):
    from .quest_items import protected_items

    if not 0 < bank["at"] <= bags["at"] <= now < recheck_by or now - bank["at"] > 25:
        raise ValueError("Bank withdrawal requires fresh bank and bags within the approved quote window")
    existing = getmeta(db, withdrawal_key(cfg)) or {}
    if existing and not existing.get("receipt") and now <= existing["expires_at"]:
        if existing["caps"] != caps:
            raise ValueError("Resolve the pending bank withdrawal first")
        return existing, False

    free = (bags.get("capacity") or {}).get("ordinaryFreeSlots", 0)
    slots = 0
    before_bags = {str(k): v for k, v in bags["counts"].items()}
    protected = protected_items(db, cfg)
    for item, limit in caps.items():
        bank_count = bank["counts"].get(item, 0)
        qty, reserve = limit["quantity"], limit["reserve"]
        if int(item) in protected or bank["bound"].get(item) or bank_count < qty:
            raise ValueError("Bank does not contain the authorized tradable stock")
        if bank_count + before_bags.get(item, 0) - qty < reserve:
            raise ValueError("Bank withdrawal would encroach on the owner reserve")
        stack = db.execute("SELECT stack FROM items WHERE item=?", (int(item),)).fetchone()
        if not stack or type(stack[0]) is not int or stack[0] <= 0:
            raise ValueError("No verified stack size for the approved withdrawal")
        slots += math.ceil(qty / stack[0])
    if slots > free:
        raise ValueError("Bags do not have room for the approved bank withdrawal")
    state = {"caps": caps, "before_bank": bank["counts"], "before_bags": before_bags, "wallet": bags["wallet"]["amount"],
             "after": max(bank["at"], bags["at"]) + 1, "expires_at": min(recheck_by, now + 90)}
    state["token"] = sha256(jdump([cfg["character"], cfg["house"], state]).encode()).hexdigest()[:24]
    with db:
        setmeta(db, withdrawal_key(cfg), state)
    return state, True


def verify_bank_withdrawal(db, cfg, token, bank, bags):
    original = withdrawal_baseline(db, cfg, token)
    if original.get("receipt"):
        return original["receipt"]
    if not original["after"] <= bank["at"] <= original["expires_at"] + 120 or bags["at"] < bank["at"]:
        raise ValueError("The bank observation is outside the withdrawal checkpoint")
    if original["wallet"] != bags["wallet"]["amount"]:
        raise ValueError("Wallet changed during the bank withdrawal")
    before_bank, before_bags = original["before_bank"], original["before_bags"]
    after_bank = bank["counts"]
    after_bags = {str(k): v for k, v in bags["counts"].items()}
    bank_delta = _diff(before_bank, after_bank)
    bags_delta = _diff(after_bags, before_bags)
    caps = original["caps"]
    if (not bank_delta or bank_delta != bags_delta
            or any(key not in caps or not 0 < qty <= caps[key]["quantity"] for key, qty in bank_delta.items())):
        raise ValueError("Bank and bags do not reconcile to the approved withdrawal")
    result = {"token": token, "items_withdrawn": bank_delta, "bank_observed_at": bank["at"],
              "bags_observed_at": bags["at"], "wallet_copper": bags["wallet"]["amount"]}
    original["receipt"] = result
    setmeta(db, withdrawal_key(cfg), original)
    return result


def _diff(left, right):
    return {key: delta for key in left.keys() | right.keys() if (delta := left.get(key, 0) - right.get(key, 0))}
