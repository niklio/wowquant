"""Inventory-netted opening craft proposals and single-use executor claims."""

import hashlib
import json
import math
import re
import sqlite3
import uuid
from collections import Counter
from pathlib import Path

from .balance import addon_balance, reconcile_executor_seller_invoices
from .character_identity import query_ledger_rows, resolve_auctions_by_char, resolve_character_identities
from .forecasts import DURATIONS as VALID_LISTING_HOURS
from .ingredient_stock import (
    checkout_slot_envelope,
    reconcile_ingredient_stock,
    verified_bag_capacity,
    verified_bag_stock,
)
from .model import book_cost, depth_book, vals
from .service_lag import extract_ex_ante_estimates
from .store import (
    CRAFT_CLAIM_GRANT_SCHEMA,
    _has_craft_claim_members,
    _has_craft_claim_posting_receipts,
    craft_claim_grant,
    craft_claim_orders,
    craft_claim_posting_receipts,
    ensure_craft_claim_posting_receipts_table,
    save_craft_claim_grant,
    save_craft_claim_orders,
    save_craft_claim_posting_receipt,
    saved,
    table_get,
)
from .vendor_inputs import npc_vendor_verification


SCHEMA = "wowquant.craft_execution.v1"
PASSIVE_BAG_MAX_AGE_SECONDS = 25
DEFAULT_PASSIVE_CHARACTER_STATE = Path.home() / ".config/wowquant-dashboard/character-state.json"
LEDGER_OVERLAP_RECEIPT_WINDOW_SECONDS = 300
LEDGER_OVERLAP_APPEARED_WINDOW_SECONDS = 60
SALE_SETTLEMENT_WINDOW_SECONDS = 15
SALE_MATURATION_CLOCK_SLACK_SECONDS = 30
SOLD_CHUNK_MATCH_TOLERANCE_SECONDS = 5
CLOCK_SKEW_TOLERANCE_SECONDS = 60
MIN_SOLD_CHUNK_DELIVERY_SECONDS = 3600 - CLOCK_SKEW_TOLERANCE_SECONDS
MAX_SOLD_CHUNK_DELIVERY_SECONDS = 3600 + CLOCK_SKEW_TOLERANCE_SECONDS
_AH_CUT_NOTE_RE = re.compile(r"^AH cut (?:(\d+)g)?(?:\s*(\d+)s)?(?:\s*(\d+)c)?$")


def _last_stock_mutation(db, cfg, now):
    character = cfg["character"]
    res = resolve_character_identities(cfg, saved(db))
    identities = res.identities if res.valid and res.identities else (character,)
    placeholders = ",".join("?" for _ in identities)
    parts = [
        "SELECT max(ts) AS stamp FROM executions "
        "WHERE ts<=? AND side IN ('buy','craft','post','sell','cancel','expire')",
        f"SELECT max(ts) FROM ledger WHERE character IN ({placeholders}) AND ts<=? "
        "AND kind IN ('buy','deposit','cancelled','expired','vsale','loot','otherin')",
        "SELECT max(event_ts) FROM personal_auction_events "
        "WHERE character=? AND house=? AND event_ts<=? AND observed_at<=? "
        "AND kind IN ('purchase_succeeded','commodity_purchase_succeeded',"
        "'buyer_mail_arrival','created_signal','cancelled_signal')",
    ]
    params = [now, *identities, now, character.split("-", 1)[0], cfg["house"], now, now]
    if _has_craft_claim_posting_receipts(db):
        parts.append(
            "SELECT max(posted_at) FROM craft_execution_claim_posting_receipts "
            "WHERE character=? AND house=? AND posted_at<=?"
        )
        params.extend((character, cfg["house"], now))
    return db.execute(f"SELECT max(stamp) FROM ({' UNION ALL '.join(parts)})", params).fetchone()[0]


def _item_stacks(db, item_ids):
    ids = sorted({item for item in item_ids if type(item) is int and item > 0})
    if not ids:
        return {}
    placeholders = ",".join("?" for _ in ids)
    return {
        row["item"]: row["stack"]
        for row in db.execute(f"SELECT item, stack FROM items WHERE item IN ({placeholders})", ids)
        if type(row["stack"]) is int and row["stack"] > 0
    }


def current_bag_stock(db, cfg, now):
    """Require a bag observation after the latest recorded stock mutation."""
    max_age = int(cfg["max_depth_age_minutes"] * 60)
    last_mutation = _last_stock_mutation(db, cfg, now)
    stock = verified_bag_stock(
        saved(db), cfg["character"], now,
        maximum_age_seconds=max_age,
        required_after=last_mutation,
        cfg=cfg,
    )
    bag = _execution_bag(db, cfg, stock)
    if bag["status"] == "VERIFIED":
        capacity = verified_bag_capacity(
            saved(db, "capture"), cfg["character"], cfg["house"], now,
            maximum_age_seconds=max_age,
            bag_quantities=stock["quantities"],
            required_after=last_mutation,
        )
        if capacity is not None:
            bag["ordinary_bag_capacity"] = capacity
    return bag


def _execution_bag(db, cfg, stock):
    if stock["status"] != "VERIFIED":
        return stock
    from .quest_items import protected_items

    protected = protected_items(db, cfg)
    # Preserve the physical snapshot fingerprint for existing contracts and
    # receipts. Only the stock available to the executor is projected.
    return {**stock, "quantities": {item: qty for item, qty in stock["quantities"].items() if item not in protected}}


def _wq1_uint(value, minimum=0):
    if not isinstance(value, str) or not value.isascii() or not value.isdecimal() or len(value) > 15:
        raise ValueError("invalid passive observation integer")
    n = int(value)
    if n < minimum:
        raise ValueError("invalid passive observation integer")
    return n


def _wq1_counts(text):
    result = {}
    for pair in text.split(";") if text else ():
        key, qty = pair.split(",")
        item = _wq1_uint(key, 1)
        if item in result:
            raise ValueError("duplicate passive inventory item")
        result[item] = _wq1_uint(qty, 1)
    return result


def _parse_wq1_faction(packet, character, house, now):
    if not isinstance(packet, str):
        return None
    try:
        version, name, realm, market_id, kind, stamp, body = packet.split("|", 6)
        at = _wq1_uint(stamp, 1)
        if version != "WQ1" or kind != "faction" or f"{name}-{realm}" != character:
            return None
        if _wq1_uint(market_id) != house or not 0 < at <= now:
            return None
        rows = []
        for encoded in body.split(";") if body else ():
            item, qty, status, unit, _total, due, auction = encoded.split(",")
            rows.append({
                "item": _wq1_uint(item, 1),
                "quantity": _wq1_uint(qty, 1),
                "status": _wq1_uint(status),
                "auctionID": _wq1_uint(auction, 1),
                "unit_price_copper": _wq1_uint(unit) if unit != "-" else None,
                "expires_at": _wq1_uint(due) if due != "-" else None,
            })
        return {"at": at, "rows": rows}
    except ValueError:
        return None


def _parse_wq1_posting_wallet(packet, character, house, bag_at, bag_cash):
    if not isinstance(packet, str):
        return None
    try:
        version, name, realm, market_id, kind, stamp, body = packet.split("|", 6)
        at = _wq1_uint(stamp, 1)
        if (version != "WQ1" or kind != "wallet" or f"{name}-{realm}" != character
                or _wq1_uint(market_id) != house or at > bag_at):
            return None
        changes_text, auctions_text = body.split("|")
        changes = []
        for row in changes_text.split(";"):
            revision, event_at, cash = row.split(",")
            changes.append((_wq1_uint(revision, 1), _wq1_uint(event_at, 1), _wq1_uint(cash)))
        created = {}
        for row in auctions_text.split(";") if auctions_text else ():
            auction_id, created_at = (_wq1_uint(value, 1) for value in row.split(","))
            if auction_id in created or created_at > bag_at:
                return None
            created[auction_id] = created_at
        if (not 1 <= len(changes) <= 16 or len(created) > 16 or changes[-1][1:] != (at, bag_cash)
                or any(b[0] != a[0] + 1 or b[1] < a[1] for a, b in zip(changes, changes[1:]))):
            return None
    except ValueError:
        return None
    return {"changes": changes, "created": created}


def _resolved_owned_checkpoint_owner(account, cfg):
    if not isinstance(account, dict) or not account:
        return None
    resolution = resolve_character_identities(cfg, account)
    if not resolution.valid:
        return None
    key, previous = resolve_auctions_by_char(account, cfg, market_key="f")
    if key is not None and previous is not None:
        return key
    all_auctions = account.get("auctionsByChar")
    if isinstance(all_auctions, dict) and any(
        isinstance(all_auctions.get(ident), dict)
        and isinstance(all_auctions[ident].get("f"), dict)
        for ident in resolution.identities
    ):
        return None
    from .character_identity import resolve_inventory_entry

    inv_key, inv_entry = resolve_inventory_entry(account, cfg)
    return inv_key if inv_entry is not None else None


def _parse_wq1_owned_checkpoint(packet, character, house, now, maximum_age, *, account=None, cfg=None):
    if not isinstance(packet, str):
        return None
    from .live_auctions import decode_owned_checkpoint
    from .live_quote import array

    name, _, realm = character.partition("-")
    if not name or not realm:
        return None
    expected_owner = _resolved_owned_checkpoint_owner(account, cfg) if cfg is not None else character
    if expected_owner is None:
        return None
    try:
        checkpoint = decode_owned_checkpoint(
            packet.encode("utf-8"),
            character=name, realm=realm, house=house, now=now,
            maximum_age=maximum_age, expected_market="faction",
        )
        if checkpoint.get("owner") != expected_owner:
            return None
        raw = checkpoint["raw"]
        rows = []
        for row in array(raw["rows"]):
            unit_price = row.get("unitPrice")
            total = row.get("total")
            raw_buyout = row.get("rawBuyout")
            ends_at = row.get("endsAt")
            time_left = row.get("timeLeft")
            if ends_at is not None and (type(ends_at) is not int or not 1 <= ends_at < 10**15):
                return None
            if time_left is not None and (type(time_left) is not int or not 0 <= time_left < 10**15):
                return None
            if total is not None and (
                type(total) is not int or unit_price is None or total != row["quantity"] * unit_price
            ):
                return None
            if raw_buyout is not None and (
                type(raw_buyout) is not int or unit_price is None
                or raw_buyout not in (unit_price, row["quantity"] * unit_price)
            ):
                return None
            rows.append({
                "item": row["item"],
                "quantity": row["quantity"],
                "status": row["status"],
                "auctionID": row["auctionID"],
                "unit_price_copper": unit_price,
                "expires_at": ends_at,
            })
        return {"at": raw["at"], "saved_at": checkpoint["saved"]["at"], "rows": rows}
    except (UnicodeError, ValueError, TypeError, KeyError, AttributeError):
        return None


def _parse_wq1_auction_journal(raw, character, house, now, maximum_age):
    from .live_auction_journal import KIND as JOURNAL_KIND, decode_auction_checkpoint, merge_auction_checkpoints

    name, _, realm = character.partition("-")
    if not name or not realm:
        return None
    history = raw.get("_auction_checkpoints")
    packets = [*(history[-32:] if isinstance(history, list) else ()), raw.get(JOURNAL_KIND)]
    checkpoints = []
    for packet in dict.fromkeys(p for p in packets if isinstance(p, str)):
        try:
            checkpoints.append(decode_auction_checkpoint(
                packet.encode("utf-8"),
                character=name, realm=realm, house=house, now=now, maximum_age=maximum_age,
            ))
        except (UnicodeError, ValueError, TypeError, KeyError, AttributeError):
            continue
    if not checkpoints:
        return None
    max_stamp = max(c["stamp"] for c in checkpoints)
    if len({c["epoch"] for c in checkpoints if c["stamp"] == max_stamp}) > 1:
        return {"conflict": True, "stamp": 0, "events": []}
    try:
        merged = merge_auction_checkpoints(checkpoints)
    except (ValueError, TypeError, KeyError):
        return {"conflict": True, "stamp": 0, "events": []}
    epoch = merged.get("epoch")
    stamp = merged.get("stamp")
    if type(epoch) is not int or epoch < 1 or type(stamp) is not int or stamp < 1:
        return {"conflict": True, "stamp": 0, "events": []}
    prev_seq = 0
    prev_at = 0
    for event in merged["events"]:
        seq = event.get("seq")
        ev_at = event.get("at")
        if (event.get("epoch") != epoch or type(seq) is not int or seq <= prev_seq
                or type(ev_at) is not int or ev_at < prev_at or ev_at > stamp):
            return {"conflict": True, "stamp": 0, "events": []}
        prev_seq = seq
        prev_at = ev_at
    events = [
        event for event in merged["events"]
        if (event.get("character"), event.get("realm"), event.get("house"), event.get("market"))
        == (name, realm, house, "faction")
    ]
    return {
        "stamp": stamp,
        "epoch": epoch,
        "first": merged["first"],
        "last": merged["last"],
        "character": name,
        "realm": realm,
        "house": house,
        "events": events,
    }


def _saved_posting_wallet(capture, character, house):
    if not isinstance(capture, dict):
        return None
    name, _, realm = character.partition("-")
    entry = (capture.get("wallets") or {}).get(name)
    if not isinstance(entry, dict):
        return None
    at = entry.get("at")
    amount = entry.get("amount")
    revision = entry.get("revision")
    if (entry.get("realm") != realm or entry.get("house") != house
            or type(at) is not int or at < 1
            or type(amount) is not int or amount < 0
            or type(revision) is not int or revision < 1):
        return None
    return {"at": at, "amount": amount, "revision": revision}


def passive_bag_stock(db, cfg, now, *, state_path=None, include_post_evidence=False):
    """Read a strictly validated live WQ1 bags snapshot from the passive CharacterFeed cache.

    Scoped for active progress/material readiness checks; never replaces DB claim fingerprints.
    Expensive post-observer checkpoint/journal/capture reads are opt-in via include_post_evidence.
    """
    configured = cfg.get("passive_character_state_path", DEFAULT_PASSIVE_CHARACTER_STATE)
    if state_path is None:
        if not configured:
            return None
        state_path = Path(configured)
    else:
        state_path = Path(state_path)
    try:
        raw = json.loads(state_path.read_bytes())
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(raw, dict) or not isinstance(raw.get("bags"), str):
        return None
    account = saved(db)
    if not resolve_character_identities(cfg, account).valid:
        return None
    character = cfg["character"]
    house = cfg["house"]
    depth_max_age = int(cfg["max_depth_age_minutes"] * 60)
    max_age = min(
        int(cfg.get("passive_bag_max_age_seconds", PASSIVE_BAG_MAX_AGE_SECONDS)),
        depth_max_age,
    )
    if max_age <= 0:
        return None
    try:
        version, name, realm, market_id, kind, stamp, body = raw["bags"].split("|", 6)
        at = _wq1_uint(stamp, 1)
        if version != "WQ1" or kind != "bags" or f"{name}-{realm}" != character or _wq1_uint(market_id) != house:
            return None
        amount_text, contents = body.split("|")
        wallet_copper = _wq1_uint(amount_text, 0)
        quantities = _wq1_counts(contents)
    except ValueError:
        return None
    if not 0 <= now - at <= max_age:
        return None
    last_mutation = _last_stock_mutation(db, cfg, now)
    if last_mutation is not None and at <= last_mutation:
        return None
    contents_sorted = sorted((item, qty) for item, qty in quantities.items() if qty > 0)
    canonical = json.dumps([character, contents_sorted], separators=(",", ":")).encode("utf-8")
    posting_wallet = _parse_wq1_posting_wallet(raw.get("wallet"), character, house, at, wallet_copper)
    extra = {}
    if include_post_evidence:
        owned_checkpoint = _parse_wq1_owned_checkpoint(
            raw.get("owned_checkpoint_v1"), character, house, now, depth_max_age,
            account=account, cfg=cfg,
        )
        auction_journal = _parse_wq1_auction_journal(raw, character, house, now, depth_max_age)
        saved_wallet = _saved_posting_wallet(saved(db, "capture"), character, house)
        if saved_wallet is not None:
            extra["saved_wallet"] = saved_wallet
        if owned_checkpoint is not None:
            extra["owned_checkpoint"] = owned_checkpoint
        if auction_journal is not None:
            extra["auction_journal"] = auction_journal
    return _execution_bag(db, cfg, {
        "status": "VERIFIED",
        "observed_at": at,
        "quantities": quantities,
        "fingerprint": hashlib.sha256(canonical).hexdigest(),
        "source": "passive_character_feed",
        "wallet_copper": wallet_copper,
        "faction": _parse_wq1_faction(raw.get("faction"), character, house, now),
        **({"posting_wallet": posting_wallet} if posting_wallet is not None else {}),
        **extra,
        "blockers": [],
    })


def opening_stock_plan(db, cfg, plan, now, pending, staged):
    from .quest_items import protected_items, trade_uses_protected_item

    protected = protected_items(db, cfg)
    crafts = [trade for trade in plan if trade["strategy"] == "craft"
              and not trade_uses_protected_item(trade, protected)]
    bag = current_bag_stock(db, cfg, now)
    available = bag.get("quantities") or {}
    locked = {int(item): available.get(int(item), 0) for item in pending}
    for position in staged:
        item = int(position["item"])
        locked[item] = min(available.get(item, 0), max(locked.get(item, 0),
                                                      int(position.get("held", 0))))
    opening = reconcile_ingredient_stock(crafts, bag, locked_units=locked)
    opening["locked_units"] = locked
    if bag.get("ordinary_bag_capacity") is not None:
        opening["ordinary_bag_capacity"] = bag["ordinary_bag_capacity"]
    return opening


def _vendor_source(trade, item):
    sources = (trade.get("forecast") or {}).get("vendor_input_sources") or {}
    return sources.get(item, sources.get(str(item)))


def _price_purchases(db, cfg, trade, stock_ticket, names, now):
    purchases, blockers = [], []
    for item, need in sorted(stock_ticket["purchase_inputs"].items()):
        if not need:
            continue
        source = _vendor_source(trade, item)
        name = names.get(item, str(item))
        quoted_total = None
        quoted_worst = None
        purchase = {"item": item, "name": name, "quantity": need}
        if source:
            checked = npc_vendor_verification(cfg, item, source, need, now)
            pack = checked["modeled_pack_units"]
            maximum = checked["modeled_unit_cost_ceiling_copper"]
            merchant = checked.get("observed_merchant") or source.get("merchant")
            purchase.update(source="npc_vendor", merchant=merchant, pack_units=pack)
            if checked["verified"] and pack > 0 and need % pack == 0:
                quoted_total = checked["observed_unit_cost_copper"] * need
                quoted_worst = checked["observed_unit_cost_copper"]
                purchase["quote_valid_until"] = checked["as_of"] + int(checked["maximum_age_hours"] * 3600)
            else:
                blockers.append(f"verify exact merchant price, stock and pack for {need} × {name}")
        else:
            prices = trade["input_prices"]
            maximum = math.floor(prices.get(item, prices.get(str(item), 0)))
            purchase["source"] = "auction_house"
            book = depth_book(db, cfg, item, now)
            quote = book_cost(book, need) if book else None
            if quote and quote[1] <= maximum:
                quoted_total = math.ceil(quote[0])
                quoted_worst = quote[1]
                if type(book.get("ts")) is int:
                    purchase["quote_valid_until"] = book["ts"] + int(cfg["max_depth_age_minutes"] * 60)
            else:
                blockers.append(f"verify fresh ask depth for the {need} × {name} deficit")
        purchase.update(maximum_unit_price_copper=maximum,
                        quoted_worst_unit_price_copper=quoted_worst,
                        quoted_total_cost_copper=quoted_total,
                        maximum_total_cost_copper=quoted_total)
        purchases.append(purchase)
    return purchases, blockers


def modeled_net_input_budget_copper(trade, stock_ticket):
    """Charge owned reagents their modeled opportunity cost before sizing a cash cap."""
    prices = trade["input_prices"]
    owned_basis = sum(
        qty * prices.get(item, prices.get(str(item), 0))
        for item, qty in stock_ticket["owned_inputs"].items()
    )
    lot_basis = trade["cost"] * stock_ticket["craft_batches"]
    return max(0, math.floor(lot_basis - owned_basis + 1e-9))


def _authorize_purchases(trade, stock_ticket, purchases, wallet_budget):
    """Allocate any cash headroom while keeping all leg ceilings jointly safe."""
    quoted_total = sum(p["quoted_total_cost_copper"] for p in purchases)
    if quoted_total > wallet_budget:
        return "opening deficit and deposit exceed verified available cash"
    basis = modeled_net_input_budget_copper(trade, stock_ticket) if purchases else 0
    if quoted_total > basis:
        return "the current input basket exceeds the modeled net input basis"
    headroom = [
        p["quantity"] * p["maximum_unit_price_copper"] - p["quoted_total_cost_copper"]
        if p["source"] == "auction_house" else 0
        for p in purchases
    ]
    total_room = sum(headroom)
    if total_room:
        buffer = min(wallet_budget - quoted_total, basis - quoted_total, total_room)
        shares = [divmod(buffer * room, total_room) for room in headroom]
        remainder = buffer - sum(whole for whole, _ in shares)
        priority = sorted(range(len(shares)), key=lambda index: shares[index][1], reverse=True)
        extra_unit = set(priority[:remainder])
        for index, (purchase, (whole, _)) in enumerate(zip(purchases, shares)):
            purchase["maximum_total_cost_copper"] = purchase["quoted_total_cost_copper"] + whole + (index in extra_unit)
    return None


def _reserve_copper(cfg, trade, *, includes_staged_initial):
    staged_initial = cfg.get("staged_initial_posting_earmark_gold", 0) if includes_staged_initial else 0
    return math.ceil(10000 * (float(cfg.get("existing_relist_reserve_gold", 0)) + float(staged_initial))
                     + trade.get("operational_reserve", 0))


def execution_contract(db, cfg, plan, opening, now, cash):
    """Expose separate craft, post and cash requirements without changing alpha."""
    drafted = {row["ticket_key"]: row for row in opening["tickets"]}
    tickets = []
    for trade in plan:
        if trade["strategy"] != "craft":
            continue
        row = drafted.get(trade["key"])
        blockers = list(trade.get("blockers") or [])
        if row is None:
            blockers.extend(opening.get("blockers") or ["capture verified available bags"])
        names = trade.get("input_names") or {}
        purchases, reasons = (_price_purchases(db, cfg, trade, row, names, now)
                              if row else ([], []))
        blockers.extend(reasons)
        quoted_costs = [purchase["quoted_total_cost_copper"] for purchase in purchases]
        quoted_cash = sum(quoted_costs) if row and all(c is not None for c in quoted_costs) else None
        target_qty = row["owned_output_units"] + row["craft_output_units"] if row else 0
        deposit = math.ceil(target_qty * trade["deposit"] / trade["output"])
        if row and not target_qty:
            blockers.append("verified stock and recipe batch size leave no opening action")
        buy_cash = None
        if quoted_cash is not None:
            wallet_budget = (math.floor(cash) - deposit - _reserve_copper(cfg, trade, includes_staged_initial=False)
                             if cash is not None else -1)
            problem = _authorize_purchases(trade, row, purchases, wallet_budget)
            if problem:
                blockers.append(problem)
            else:
                buy_cash = sum(p["maximum_total_cost_copper"] for p in purchases)
        blockers = list(dict.fromkeys(blockers))
        status = "BLOCKED" if blockers else "CHECK_REQUIRED"
        # Legacy consumers cannot treat the gross research row as a buy order.
        trade["execution_status"] = "BLOCKED" if blockers else "USE_EXECUTION_CONTRACT"
        trade["status"] = "CONDITIONAL_RESEARCH_ONLY"
        trade["blockers"] = blockers
        assumptions = extract_ex_ante_estimates(
            trade,
            craft_batches=(row["craft_batches"] if row and row["craft_batches"] else None),
        )
        tickets.append({
            "ticket_key": trade["key"], "status": status, "item": trade["item"],
            "name": trade["name"],"target_output_units": trade["quantity"],
            "owned_output_units": row["owned_output_units"] if row else None,
            "craft_batches": row["craft_batches"] if row else None,
            "craft_output_units": row["craft_output_units"] if row else None,
            "unfilled_target_output_units": row["unfilled_target_output_units"] if row else None,
            "ingredients": [{"item": item, "name": names.get(item,str(item)),
                             "gross_requirement": row["gross_inputs"][item],
                             "craft_requirement": need,
                             "reserve_from_bags": row["owned_inputs"][item],
                             "net_buy_quantity": row["purchase_inputs"][item]}
                            for item, need in row["craft_inputs"].items()] if row else [],
            "purchases": purchases if row else None,
            "new_input_cash_copper": buy_cash, "quoted_new_input_cash_copper": quoted_cash,
            "post_deposit_copper": deposit if row else None,
            "blockers": blockers, "target_copper": trade["target"],
            "listing_hours": trade["listing_hours"],
            **({"forecast_assumptions": assumptions} if assumptions is not None else {}),
        })
    return {
        "schema": SCHEMA, "report_ts": now, "character": cfg["character"],
        "house": cfg["house"],
        "status": "CHECK_REQUIRED" if any(t["status"] == "CHECK_REQUIRED" for t in tickets) else "BLOCKED",
        "inventory_observed_at": opening.get("observed_at"),
        "inventory_fingerprint": opening.get("inventory_fingerprint"),
        "locked_units": opening["locked_units"], "tickets": tickets,
    }


def _claim_output_baseline(account, character, now, bag, item, *, cfg=None):
    """Capture verified bag and auction baselines for one output item at claim time."""
    bag_units = (bag.get("quantities") or {}).get(item, 0)
    if cfg is not None:
        _, resolved_snap = resolve_auctions_by_char(account, cfg, now, market_key="f")
        snap = resolved_snap or {}
    else:
        snap = account.get("auctionsByChar", {}).get(character, {}).get("f", {})
    snap_at = snap.get("at")
    if type(snap_at) is int and 0 < snap_at <= now:
        from .owned_inventory import _auction_rows

        active = [(qty, row["auction_id"]) for a_item, qty, row in _auction_rows(account, character, now, cfg=cfg)
                  if a_item == item]
        listed_units = sum(qty for qty, _ in active)
        auction_ids = {aid for _, aid in active}
        for row in vals(snap.get("rows")):
            if table_get(row, 1) == item:
                aid = table_get(row, 6)
                if type(aid) is int and aid > 0:
                    auction_ids.add(aid)
        return bag_units, listed_units, sorted(auction_ids)
    return bag_units, None, None


def _blocked(reason):
    return {"schema": SCHEMA, "status": "BLOCKED", "blockers": [reason]}


def auction_checkout_capture_step(cfg, claim_id, purchases, claimed_at):
    if (cfg.get("executor_live_bags_enabled") and cfg.get("executor_live_ledger_enabled")
            and any(row["source"] == "auction_house" for row in purchases)):
        return {"after_auction_checkout": {
            "game_command": "/wqcheckpoint ledger",
            "command_argv": ["./wowq", "checkout-capture", "--claim-id", claim_id,
                             "--claimed-at", str(claimed_at)],
        }}
    return {}


def claim_craft(db, cfg, report_ts, ticket_key, now, *, after_scan=None, max_batches=None):
    """Claim one opening ticket. Serialize requests before any spending."""
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            active = db.execute(
                """SELECT id,report_ts,ticket_key,claimed_at FROM craft_execution_claims
                   WHERE character=? AND house=? AND released_at IS NULL""",
                (cfg["character"], cfg["house"]),
            ).fetchone()
            if active:
                return {**_blocked("reconcile and release the outstanding craft claim first"),
                        "active_claim": dict(active)}
            stored = db.execute("SELECT ts,payload FROM reports ORDER BY ts DESC LIMIT 1").fetchone()
            if stored is None or stored["ts"] != report_ts:
                return _blocked("use the newest stored decision report")
            if after_scan is None and not 0 <= now - report_ts <= cfg["max_depth_age_minutes"] * 60:
                return _blocked("the decision is stale; refresh books and regenerate the report")
            report = json.loads(stored["payload"])
            wallet = None
            if after_scan is not None:
                from .craft_batch import _reprice_scanned_openings, recent_depth_pass
                scan = recent_depth_pass(db, cfg, now)
                if not scan or scan["startedAt"] != after_scan:
                    return _blocked("use the current completed price-check pass")
                wallet = reconcile_executor_seller_invoices(db, cfg, now, addon_balance(db, cfg, [], now))
                report = _reprice_scanned_openings(
                    db, cfg, report, report_ts, scan, now, wallet,
                )
                if not report:
                    return _blocked("the completed price-check pass produced no current craft quote from this forecast")
            contract = report.get("execution_contract") or {}
            if ((contract.get("schema"), contract.get("report_ts"), contract.get("character"),
                 contract.get("house")) != (SCHEMA, report_ts, cfg["character"], cfg["house"])):
                return _blocked("this report has no matching inventory-netted craft contract")
            if contract.get("status") != "CHECK_REQUIRED":
                return _blocked("the current execution contract is blocked")
            ticket = next((t for t in contract["tickets"] if t["ticket_key"] == ticket_key), None)
            if ticket is None or ticket["status"] != "CHECK_REQUIRED":
                return _blocked("this craft ticket did not clear the report's opening checks")
            if after_scan is not None and not (ticket.get("craft_batches") or 0):
                return _blocked("this craft ticket has no remaining batches to craft")
            bag = current_bag_stock(db, cfg, now)
            if (bag["status"] != "VERIFIED" or bag["observed_at"] != contract["inventory_observed_at"]
                    or bag["fingerprint"] != contract["inventory_fingerprint"]):
                return _blocked("bag state changed or is stale; capture and rerun before spending")
            plan = next((t for t in report["plan"] if t["key"] == ticket_key), None)
            if plan is None or plan["strategy"] != "craft":
                return _blocked("the contract does not match an ordinary craft forecast")
            from .quest_items import protected_items, trade_uses_protected_item
            if trade_uses_protected_item(plan, protected_items(db, cfg)):
                return _blocked("the craft uses an item protected for questing")
            if after_scan is not None:
                expected_value = plan.get("expected_pnl", 0)
                marginal_value = plan.get("leave_one_ticket_out_robust_pnl", expected_value)
                if expected_value <= 0 or marginal_value <= 0:
                    return _blocked("this craft ticket no longer has positive expected robust profit")
            # The one active claim has priority over draft reservations belonging to
            # later tickets. Re-net against all free physical bags before any buy.
            opening = reconcile_ingredient_stock([plan], bag, locked_units=contract["locked_units"])
            if opening["status"] != "READY":
                return _blocked("unable to reconcile current stock against this recipe")
            stock = opening["tickets"][0]
            if stock["owned_output_units"] != ticket["owned_output_units"]:
                return _blocked("finished-stock allocation changed; rerun before acting")
            claim_post_deposit = ticket["post_deposit_copper"]
            if max_batches is not None:
                if type(max_batches) is not int or not 0 < max_batches <= stock["craft_batches"]:
                    return _blocked("requested partial craft batches must be between 1 and the ticket's craft batches")
                if max_batches < stock["craft_batches"]:
                    output_per_batch = plan["output"]
                    prior_batches = plan["batches"]
                    owned_output = stock["owned_output_units"]
                    new_batches = (owned_output + output_per_batch - 1) // output_per_batch + max_batches
                    fraction = new_batches / prior_batches if prior_batches > 0 else 1.0
                    plan = dict(plan)
                    plan["batches"] = new_batches
                    plan["quantity"] = new_batches * output_per_batch
                    for lot_key in ("expected_pnl", "expected_daily_pnl", "leave_one_ticket_out_robust_pnl",
                                    "cash_required", "cash_required_with_relist_reserve", "relist_reserve",
                                    "additional_reprice_deposit_cash", "operational_reserve",
                                    "locked_copper_hours", "craft_queue_minutes"):
                        if lot_key in plan and plan[lot_key] is not None:
                            plan[lot_key] = plan[lot_key] * fraction
                    opening = reconcile_ingredient_stock([plan], bag, locked_units=contract["locked_units"])
                    if opening["status"] != "READY":
                        return _blocked("unable to reconcile current stock against this partial recipe")
                    stock = opening["tickets"][0]
                    target_qty = stock["owned_output_units"] + stock["craft_output_units"]
                    claim_post_deposit = math.ceil(target_qty * plan["deposit"] / output_per_batch)
            old_purchases = {p["item"]:p for p in ticket["purchases"]}
            if any(need > old_purchases.get(item, {}).get("quantity", 0)
                   for item, need in stock["purchase_inputs"].items()):
                return _blocked("current shortage exceeds the published cap; rerun before spending")
            names = {int(item): name for item,name in plan.get("input_names",{}).items()}
            purchases, reasons = _price_purchases(db, cfg, plan, stock, names, now)
            if reasons:
                return {"schema": SCHEMA, "status": "BLOCKED", "blockers": reasons}
            legacy = "quoted_new_input_cash_copper" not in ticket
            for purchase in purchases:
                old = old_purchases[purchase["item"]]
                if (legacy or purchase["source"] == "npc_vendor") and (
                        purchase["quoted_total_cost_copper"] > old["maximum_total_cost_copper"]):
                    return _blocked("a current input quote exceeds the published cash cap; rerun")
            from .live import continuous_live_target
            book = depth_book(db, cfg, plan["item"], now)
            asks = [r["price"] for r in vals((book or {}).get("tiers"))
                    if r.get("price",0)>0 and r.get("qty",0)>r.get("own",0) and not r.get("bidOnly")]
            if not asks or continuous_live_target(plan,min(asks)) < ticket["target_copper"]:
                return _blocked("refresh the output book and rerun the entry economics")
            max_age = int(cfg["max_depth_age_minutes"] * 60)
            report_expiry = report.get("opening_quote_expires_at", report_ts + max_age)
            expiry = min(report_expiry, bag["observed_at"] + max_age, book.get("ts",now) + max_age)
            expiry = min([expiry, *(p["quote_valid_until"] for p in purchases if "quote_valid_until" in p)])
            if expiry <= now:
                return _blocked("fresh quote time is required for a useful purchase cap")
            if wallet is None:
                wallet = reconcile_executor_seller_invoices(db, cfg, now, addon_balance(db, cfg, [], now))
            report_config = report["config"]
            reserved = _reserve_copper(report_config, plan, includes_staged_initial=True)
            quoted_cash = sum(p["quoted_total_cost_copper"] for p in purchases)
            wallet_budget = math.floor(wallet["cash"]) - claim_post_deposit - reserved
            if wallet["blocking_reasons"] or quoted_cash > wallet_budget:
                return _blocked("reconcile the wallet and cover the deficit, deposit and reserves")
            if not legacy:
                problem = _authorize_purchases(plan, stock, purchases, min(wallet_budget, ticket["new_input_cash_copper"]))
                if problem:
                    return _blocked(problem)
            bought = {p["item"]: p["quantity"] for p in purchases if p.get("quantity", 0) > 0}
            slot_check = checkout_slot_envelope(
                bought,
                [plan["item"]] if stock["craft_output_units"] > 0 else [],
                _item_stacks(db, bought),
                bag.get("ordinary_bag_capacity"),
            )
            if slot_check is not None and not slot_check["fits"]:
                return _blocked(
                    f"purchases budget {slot_check['required_ordinary_slots']} ordinary bag slots "
                    f"({slot_check['estimated_purchase_slots']} inputs + "
                    f"{slot_check['craft_output_headroom_slots']} craft headroom), "
                    f"exceeding {slot_check['ordinary_free_slots']} verified free ordinary slots"
                )
            # Check the input most likely to breach its limit before taking on a
            # cheap leg that would then be stranded in bags or in the mailbox.
            purchases.sort(key=lambda p: (
                min(1 - p["quoted_total_cost_copper"] / max(1, p["maximum_total_cost_copper"]),
                    1 - p["quoted_worst_unit_price_copper"] / max(1, p["maximum_unit_price_copper"])),
                -p["quoted_total_cost_copper"],
            ))
            buy_cash = sum(p["maximum_total_cost_copper"] for p in purchases)
            claim_id = uuid.uuid4().hex
            db.execute("""INSERT INTO craft_execution_claims
                          (id,character,house,report_ts,ticket_key,claimed_at)
                          VALUES (?,?,?,?,?,?)""",
                       (claim_id,cfg["character"],cfg["house"],report_ts,ticket_key,now))
            bag_units, listed_units, auction_ids = _claim_output_baseline(
                saved(db), cfg["character"], now, bag, plan["item"], cfg=cfg,
            )
            save_craft_claim_orders(db, claim_id, [{
                "ticket_key": ticket_key,
                "item": plan["item"],
                "name": ticket.get("name") or plan.get("name") or str(plan["item"]),
                "target_output_units": stock["target_output_units"],
                "owned_output_units": stock["owned_output_units"],
                "craft_batches": stock["craft_batches"],
                "craft_output_units": stock["craft_output_units"],
                "inventory_observed_at": bag["observed_at"],
                "baseline_bag_output_units": bag_units,
                "baseline_listed_output_units": listed_units,
                "baseline_auction_ids": auction_ids,
            }])
            from .live_vendor import vendor_checkout_terms

            checkout = vendor_checkout_terms(purchases, bag["quantities"], wallet["cash"])
            save_craft_claim_grant(db, claim_id, {
                "schema": CRAFT_CLAIM_GRANT_SCHEMA,
                **({"vendor_checkout": checkout} if checkout else {}),
                "claim_id": claim_id,
                "character": cfg["character"],
                "house": cfg["house"],
                "report_ts": report_ts,
                "claimed_at": now,
                "after_scan": after_scan,
                "inventory_observed_at": bag["observed_at"],
                "purchase_cap_valid_until": expiry,
                "new_input_cash_copper": buy_cash,
                "quoted_new_input_cash_copper": quoted_cash,
                "post_deposit_copper": claim_post_deposit,
                "orders": {
                    ticket_key: {
                        "ticket_key": ticket_key,
                        "item": plan["item"],
                        "target_output_units": stock["target_output_units"],
                        "owned_output_units": stock["owned_output_units"],
                        "craft_batches": stock["craft_batches"],
                        "craft_output_units": stock["craft_output_units"],
                        "target_copper": ticket["target_copper"],
                        "listing_hours": ticket["listing_hours"],
                        "post_deposit_copper": claim_post_deposit,
                        "output_book_ts": book.get("ts") if isinstance(book, dict) else None,
                        "competing_ask_copper": min(asks) if asks else None,
                    },
                },
            })
    except sqlite3.IntegrityError:
        return _blocked("this report's ticket was already claimed")
    assumptions = extract_ex_ante_estimates(
        plan,
        craft_batches=(stock["craft_batches"] if stock["craft_batches"] else None),
    )
    from .vendor_observe import checkout_quote_step, vendor_observer_step

    return {"schema": SCHEMA, "status": "CLAIMED", "claim_id": claim_id,
            "report_ts": report_ts,"ticket_key":ticket_key,
            "purchase_cap_valid_until": expiry,
            "inventory_observed_at": bag["observed_at"],
            "target_output_units": stock["target_output_units"],
            "unfilled_target_output_units": stock["unfilled_target_output_units"],
            "owned_output_units": stock["owned_output_units"],
            "craft_batches": stock["craft_batches"], "craft_output_units": stock["craft_output_units"],
            "owned_inputs": stock["owned_inputs"], "purchases": purchases,
            "new_input_cash_copper": buy_cash, "quoted_new_input_cash_copper": quoted_cash,
            "post_deposit_copper": claim_post_deposit,
            "target_copper": ticket["target_copper"], "listing_hours": ticket["listing_hours"],
            "recheck_output_before_crafting": True,
            **auction_checkout_capture_step(cfg, claim_id, purchases, now),
            **checkout_quote_step(cfg, purchases, expiry),
            **vendor_observer_step(claim_id, ticket_key, purchases, bag["quantities"], wallet["cash"], now, cfg=cfg),
            **({"after_scan": after_scan} if after_scan is not None else {}),
            **({"bag_capacity": slot_check} if slot_check is not None else {}),
            **({"forecast_assumptions": assumptions} if assumptions is not None else {})}


def release_craft(db, cfg, claim_id, now, *, after_adverse_checkpoint=False):
    """Release serialization after collecting post-action state."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        native_state = None
        claim = db.execute("""SELECT claimed_at FROM craft_execution_claims
                             WHERE id=? AND character=? AND house=? AND released_at IS NULL""",
                           (claim_id,cfg["character"],cfg["house"])).fetchone()
        if claim is None:
            return _blocked("no matching active craft claim")
        if after_adverse_checkpoint:
            from .executor_decision import next_decision, session_in_flight_state
            from .executor_handoff import scheduler_task

            station = "auction_house"
            native_state = session_in_flight_state()
            step = next_decision(
                db, cfg, now, station=station, in_flight=native_state,
                handoff_task=scheduler_task(db, cfg, now, station),
            )
            if (step.get("reason_code") != "partial_claim_adverse_price_ready_to_release"
                    or step["ids"].get("claim_id") != claim_id or step["recheck_by"] <= now):
                return _blocked("the partial claim exit is no longer ready; request a fresh decision")
        bag = current_bag_stock(db, cfg, now)
        wallet = reconcile_executor_seller_invoices(db, cfg, now, addon_balance(db, cfg, [], now))
        if (bag["status"] != "VERIFIED" or bag["observed_at"] <= claim["claimed_at"]
                or wallet["cash_at"] <= claim["claimed_at"] or wallet["blocking_reasons"]):
            return _blocked("collect fresh reconciled bags and wallet after the last craft action")
        if after_adverse_checkpoint and native_state != session_in_flight_state():
            return _blocked("native queue evidence changed; request a fresh decision")
        db.execute("UPDATE craft_execution_claims SET released_at=? WHERE id=?",(now,claim_id))
        return {"schema":SCHEMA,"status":"RELEASED","claim_id":claim_id}


def _strict_int(value, *, minimum=0):
    if type(value) is not int or value < minimum:
        return None
    return value


def _is_sha256_hex(value):
    return (type(value) is str and len(value) == 64
            and all(ch in "0123456789abcdef" for ch in value))


def _parse_posting_receipt_file(receipt_path):
    path = Path(receipt_path)
    try:
        resolved = path.resolve(strict=True)
        if not resolved.is_file():
            return None, "posting receipt path must point to a regular JSON file"
        raw_bytes = resolved.read_bytes()
    except OSError:
        return None, "posting receipt file could not be read"
    digest = hashlib.sha256(raw_bytes).hexdigest()
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None, "posting receipt file is not valid UTF-8 JSON"
    if not isinstance(payload, dict):
        return None, "posting receipt payload must be a JSON object"

    claim_id = payload.get("claim_id")
    if type(claim_id) is not str or not claim_id.strip() or claim_id != claim_id.strip():
        return None, "posting receipt is missing a valid claim_id"
    item = _strict_int(payload.get("item"), minimum=1)
    posted_at = _strict_int(payload.get("ts") if "ts" in payload else payload.get("posted_at"), minimum=1)
    quantity = _strict_int(payload.get("quantity"), minimum=1)
    unit_price = _strict_int(
        payload.get("unit_copper") if "unit_copper" in payload else payload.get("unit_price_copper"),
        minimum=1,
    )
    listing_hours = _strict_int(
        payload.get("listing_hours") if "listing_hours" in payload else payload.get("hours"),
        minimum=1,
    )
    deposit_copper = _strict_int(
        payload.get("deposit_copper") if "deposit_copper" in payload else payload.get("deposit"),
        minimum=1,
    )
    wallet_before = _strict_int(
        payload.get("wallet_before") if "wallet_before" in payload else payload.get("wallet_before_copper"),
        minimum=0,
    )
    wallet_after = _strict_int(
        payload.get("wallet_after") if "wallet_after" in payload else payload.get("wallet_after_copper"),
        minimum=0,
    )
    if None in (item, posted_at, quantity, unit_price, listing_hours, deposit_copper, wallet_before, wallet_after):
        return None, "posting receipt is missing required exact integer fields"
    if listing_hours not in VALID_LISTING_HOURS:
        return None, f"posting receipt listing_hours must be one of {VALID_LISTING_HOURS}"
    if wallet_before - wallet_after != deposit_copper:
        return None, "posting receipt wallet debit does not equal deposit_copper"

    embedded_aid = None
    if "auction_id" in payload or "auctionID" in payload:
        raw_aid = payload.get("auction_id") if "auction_id" in payload else payload.get("auctionID")
        embedded_aid = _strict_int(raw_aid, minimum=1)
        if embedded_aid is None:
            return None, "posting receipt contains an invalid auction_id"

    return {
        "claim_id": claim_id,
        "item": item,
        "posted_at": posted_at,
        "quantity": quantity,
        "unit_price_copper": unit_price,
        "listing_hours": listing_hours,
        "deposit_copper": deposit_copper,
        "wallet_before_copper": wallet_before,
        "wallet_after_copper": wallet_after,
        "embedded_auction_id": embedded_aid,
        "receipt_path": str(resolved),
        "receipt_sha256": digest,
    }, None


def _account_snapshots_for_corroboration(db, account, cutoff, now):
    """Yield current and historical post-cutoff account snapshots (read-only)."""
    if isinstance(account, dict) and account:
        yield account
    rows = db.execute(
        """SELECT payload FROM personal_history
            WHERE source='account' AND observed_at>? AND observed_at<=?
            ORDER BY observed_at ASC""",
        (cutoff, now),
    ).fetchall()
    for row in rows:
        try:
            parsed = json.loads(row["payload"])
        except (TypeError, ValueError):
            continue
        if isinstance(parsed, dict) and parsed:
            yield parsed


def _order_caps_from_claim_report(db, claim, persisted):
    """Return exact original (quantity_cap, deposit_cap_copper) from the claim's report."""
    qty_cap = persisted["owned_output_units"] + persisted["craft_output_units"]
    if persisted.get("target_output_units") is not None:
        qty_cap = min(qty_cap, persisted["target_output_units"])
    if qty_cap <= 0:
        return None, None, "claim order has no positive authorized quantity cap"

    row = db.execute("SELECT payload FROM reports WHERE ts=?", (claim["report_ts"],)).fetchone()
    if row is None:
        return None, None, "claim report could not be loaded to verify original order deposit cap"
    try:
        report = json.loads(row["payload"])
    except (TypeError, ValueError):
        return None, None, "claim report payload is corrupted"

    ticket_key = persisted["ticket_key"]
    contract = report.get("execution_contract") or {}
    ticket = next(
        (t for t in (contract.get("tickets") or [])
         if isinstance(t, dict) and t.get("ticket_key") == ticket_key),
        None,
    )
    if (ticket is not None
            and type(ticket.get("post_deposit_copper")) is int and ticket["post_deposit_copper"] > 0
            and ticket.get("craft_output_units") == persisted["craft_output_units"]
            and ticket.get("owned_output_units") == persisted["owned_output_units"]):
        return qty_cap, ticket["post_deposit_copper"], None

    trade = next(
        (t for t in (report.get("plan") or [])
         if isinstance(t, dict) and t.get("key") == ticket_key),
        None,
    )
    if trade is not None:
        dep = trade.get("deposit")
        out = trade.get("output")
        if (type(dep) in (int, float) and math.isfinite(dep) and dep > 0
                and type(out) in (int, float) and math.isfinite(out) and out > 0):
            return qty_cap, math.ceil(qty_cap * dep / out), None
    return None, None, "original order deposit cap could not be verified from claim report"


def _finite_num(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _book_competing_ask(book):
    asks = [
        r["price"] for r in vals((book or {}).get("tiers"))
        if _finite_num(r.get("price")) and r["price"] > 0
        and _finite_num(r.get("qty", 0)) and _finite_num(r.get("own", 0))
        and r.get("qty", 0) > r.get("own", 0)
        and not r.get("bidOnly")
    ]
    return min(asks) if asks else None


def _expected_order_caps(persisted, orig_ticket, orig_trade):
    qty_cap = persisted["owned_output_units"] + persisted["craft_output_units"]
    if persisted.get("target_output_units") is not None:
        qty_cap = min(qty_cap, persisted["target_output_units"])
    if qty_cap <= 0:
        return None, None, "claim order has no positive authorized quantity cap"
    if (isinstance(orig_ticket, dict)
            and type(orig_ticket.get("post_deposit_copper")) is int and orig_ticket["post_deposit_copper"] > 0
            and orig_ticket.get("craft_output_units") == persisted["craft_output_units"]
            and orig_ticket.get("owned_output_units") == persisted["owned_output_units"]):
        return qty_cap, orig_ticket["post_deposit_copper"], None
    if isinstance(orig_trade, dict):
        dep = orig_trade.get("deposit")
        out = orig_trade.get("output")
        if _finite_num(dep) and dep > 0 and _finite_num(out) and out > 0:
            return qty_cap, math.ceil(qty_cap * dep / out), None
    return None, None, "original order deposit cap could not be verified from claim report"


def _scan_item_ids(scan, key):
    entries = (scan or {}).get(key) or []
    raw = entries.values() if isinstance(entries, dict) else entries
    return {v for v in raw if type(v) is int and v > 0}


def _latest_pre_claim_capture(db, claimed_at):
    """Return the latest causal capture snapshot observed at or before claimed_at."""
    candidates = []
    for row in db.execute(
        """SELECT observed_at, payload FROM personal_history
            WHERE source='capture' AND observed_at<=?
            ORDER BY observed_at DESC""",
        (claimed_at,),
    ).fetchall():
        candidates.append((row["observed_at"], row["payload"]))
    cur = db.execute(
        """SELECT observed_at, payload FROM personal
            WHERE source='capture' AND observed_at<=?""",
        (claimed_at,),
    ).fetchone()
    if cur is not None:
        candidates.append((cur["observed_at"], cur["payload"]))
    valid_obs = [obs for obs, _ in candidates if type(obs) is int and 0 < obs <= claimed_at]
    if not valid_obs:
        return False, None, "No pre-claim capture snapshot exists to verify after-scan claim."
    latest_obs = max(valid_obs)
    latest_scans = []
    latest_capture = None
    for obs, raw_payload in candidates:
        if obs != latest_obs:
            continue
        try:
            parsed = json.loads(raw_payload)
        except (TypeError, ValueError):
            return False, None, "Pre-claim capture snapshot is corrupted."
        if not isinstance(parsed, dict):
            return False, None, "Pre-claim capture snapshot is malformed."
        latest_capture = parsed
        latest_scans.append(parsed.get("depthScan"))
    if any(scan != latest_scans[0] for scan in latest_scans[1:]):
        return False, None, "Conflicting pre-claim capture depthScan records at claim baseline."
    return True, latest_capture, None


def _report_feed_fresh_at(report, report_ts, live_cfg, claimed_at):
    feed_ts = report.get("feed_ts")
    max_feed_hours = live_cfg.get("max_feed_age_hours")
    if type(feed_ts) is not int or not _finite_num(max_feed_hours) or max_feed_hours <= 0:
        return False
    market_age = int(max_feed_hours * 3600)
    return 0 < feed_ts <= claimed_at < min(feed_ts, report_ts) + market_age


def _validate_continuous_target_hurdle(trade, live_cfg, target_copper):
    """Mirror live.ticket_checks continuous risk hurdle for an after-scan repriced target."""
    if not isinstance(trade, dict) or trade.get("strategy") != "craft":
        return False, "Claim plan row is not a craft strategy."
    forecast = trade.get("forecast") or {}
    if not isinstance(forecast, dict) or forecast.get("allocation_checks"):
        return False, "Claim plan row has disqualifying forecast allocation checks."
    cost = trade.get("cost")
    output = trade.get("output")
    robust_pnl = trade.get("robust_pnl")
    modeled_target = forecast.get("modeled_target", trade.get("target"))
    turns = forecast.get("capital_turns_per_day", 1)
    fill = trade.get("fill_probability", 0)
    daily_robust = forecast.get("daily_robust_pnl", robust_pnl)
    craft_lag = forecast.get("craft_purchase_to_post_lag_hours", 0)
    faction_cut = live_cfg.get("faction_cut")
    min_roi = live_cfg.get("min_robust_roi")
    if not (
        _finite_num(cost) and cost > 0
        and _finite_num(output) and output > 0
        and _finite_num(robust_pnl) and robust_pnl > 0
        and _finite_num(modeled_target) and modeled_target > 0
        and _finite_num(turns) and turns > 0
        and _finite_num(fill) and 0 <= fill <= 1
        and _finite_num(daily_robust)
        and _finite_num(craft_lag) and craft_lag >= 0
        and _finite_num(faction_cut) and 0 <= faction_cut < 1
        and _finite_num(min_roi) and min_roi >= 0
    ):
        return False, "Claim plan row lacks valid numeric risk-hurdle inputs."
    loto = trade.get("leave_one_ticket_out_robust_pnl")
    if loto is not None and (not _finite_num(loto) or loto <= 0):
        return False, "Claim plan row does not have positive marginal robust profit."
    minimum = forecast.get("minimum_fee_net_output_price")
    if minimum is not None and (not _finite_num(minimum) or target_copper < float(minimum)):
        return False, "Granted target falls below minimum fee-net output price."
    modeled_net = math.floor(float(output) * float(modeled_target) * (1 - float(faction_cut)))
    live_net = math.floor(float(output) * target_copper * (1 - float(faction_cut)))
    price_delta = live_net - modeled_net
    proceeds_adj = min(0, price_delta) if float(craft_lag) > 0 else float(fill) * price_delta
    live_cycle = float(robust_pnl) + proceeds_adj
    live_daily = float(daily_robust) + float(turns) * proceeds_adj
    if live_net <= float(cost) or live_cycle <= 0 or live_daily <= 0 or live_daily / float(cost) < float(min_roi):
        return False, "Granted target fails the fee-adjusted risk hurdle."
    return True, None


def _validate_persisted_claim_grant(
    db, cfg, claim, members, persisted_orders, report, orig_tickets, orig_plans, live_cfg, grant,
):
    from .live import continuous_live_target

    def fail(reason):
        return {
            "valid": False,
            "source": None,
            "after_scan": None,
            "error_code": "invalid_claim_grant",
            "error": reason,
            "orders": {},
        }

    if not isinstance(grant, dict):
        return fail("Persisted craft claim grant record is corrupted.")
    report_ts = claim["report_ts"]
    claimed_at = claim["claimed_at"]
    max_age = int(live_cfg["max_depth_age_minutes"] * 60)
    if (
        grant.get("schema") != CRAFT_CLAIM_GRANT_SCHEMA
        or grant.get("claim_id") != claim["id"]
        or grant.get("character") != cfg["character"]
        or grant.get("house") != cfg["house"]
        or grant.get("report_ts") != report_ts
        or grant.get("claimed_at") != claimed_at
    ):
        return fail("Persisted craft claim grant does not match active claim identity.")
    after_scan = grant.get("after_scan")
    if after_scan is not None and (type(after_scan) is not int or not 0 < after_scan <= claimed_at):
        return fail("Persisted craft claim grant has an invalid after_scan timestamp.")
    if after_scan is not None and not _report_feed_fresh_at(report, report_ts, live_cfg, claimed_at):
        return fail("Persisted after-scan claim grant references an expired report feed.")
    grant_orders = grant.get("orders")
    if not isinstance(grant_orders, dict) or set(grant_orders.keys()) != set(members):
        return fail("Persisted craft claim grant orders do not match active claim members.")
    grant_inv_at = grant.get("inventory_observed_at")
    if type(grant_inv_at) is not int or not 0 < grant_inv_at <= claimed_at:
        return fail("Persisted craft claim grant has an invalid inventory_observed_at.")

    resolved_orders = {}
    total_deposit_cap = 0
    for key in members:
        persisted = persisted_orders[key]
        orig_ticket = orig_tickets[key]
        orig_trade = orig_plans[key]
        g_ord = grant_orders.get(key)
        if not isinstance(g_ord, dict):
            return fail(f"Persisted claim grant entry for {key} is malformed.")
        if (
            g_ord.get("ticket_key") != key
            or g_ord.get("item") != persisted["item"]
            or g_ord.get("target_output_units") != persisted["target_output_units"]
            or g_ord.get("owned_output_units") != persisted["owned_output_units"]
            or g_ord.get("craft_batches") != persisted["craft_batches"]
            or g_ord.get("craft_output_units") != persisted["craft_output_units"]
            or persisted["inventory_observed_at"] != grant_inv_at
        ):
            return fail(f"Persisted claim grant quantities for {key} contradict claim order baseline.")
        target_copper = _strict_int(g_ord.get("target_copper"), minimum=1)
        listing_hours = _strict_int(g_ord.get("listing_hours"), minimum=1)
        post_deposit = _strict_int(g_ord.get("post_deposit_copper"), minimum=1)
        if target_copper is None or listing_hours not in VALID_LISTING_HOURS or post_deposit is None:
            return fail(f"Persisted claim grant for {key} has invalid price, duration, or deposit terms.")
        if listing_hours != orig_ticket.get("listing_hours") or listing_hours != orig_trade.get("listing_hours"):
            return fail(f"Persisted claim grant duration for {key} contradicts original report.")
        _, expected_deposit, cap_err = _expected_order_caps(persisted, orig_ticket, orig_trade)
        if cap_err or post_deposit != expected_deposit:
            return fail(f"Persisted claim grant deposit cap for {key} contradicts verified claim cap.")

        output_book_ts = g_ord.get("output_book_ts")
        competing_ask = g_ord.get("competing_ask_copper")
        if after_scan is None:
            if target_copper != orig_ticket.get("target_copper"):
                return fail(f"Direct claim grant target for {key} contradicts original report ticket.")
            if output_book_ts is not None and (type(output_book_ts) is not int or not 0 < output_book_ts <= claimed_at):
                return fail(f"Persisted claim grant output_book_ts for {key} is invalid.")
            if competing_ask is not None and (not _finite_num(competing_ask) or competing_ask <= 0):
                return fail(f"Persisted claim grant competing_ask_copper for {key} is invalid.")
        else:
            if (
                type(output_book_ts) is not int
                or not 0 < output_book_ts <= claimed_at
                or claimed_at - output_book_ts > max_age
                or not _finite_num(competing_ask)
                or competing_ask <= 0
            ):
                return fail(f"Persisted after-scan grant for {key} lacks valid claim-time book evidence.")
            claim_book = depth_book(db, live_cfg, persisted["item"], claimed_at)
            if claim_book is None or claim_book.get("ts") != output_book_ts:
                return fail(f"Persisted after-scan grant for {key} could not be corroborated in pre-claim depth.")
            db_ask = _book_competing_ask(claim_book)
            if db_ask is None or db_ask != competing_ask:
                return fail(f"Persisted after-scan grant ask for {key} contradicts immutable pre-claim depth.")
            mode = (orig_trade.get("forecast") or {}).get("execution_mode")
            if mode in ("continuous", "continuous_hourly_rolling_first_ask"):
                if continuous_live_target(orig_trade, db_ask) != target_copper:
                    return fail(f"Persisted after-scan target for {key} contradicts claim-time book pricing rule.")
                ok_hurdle, hurdle_err = _validate_continuous_target_hurdle(orig_trade, live_cfg, target_copper)
                if not ok_hurdle:
                    return fail(f"Persisted after-scan target for {key} failed validation: {hurdle_err}")
            else:
                if target_copper != orig_ticket.get("target_copper") or continuous_live_target(orig_trade, db_ask) < target_copper:
                    return fail(f"Persisted after-scan non-continuous target for {key} contradicts report terms.")

        total_deposit_cap += post_deposit
        resolved_orders[key] = {
            "target_copper": target_copper,
            "listing_hours": listing_hours,
            "post_deposit_copper": post_deposit,
            "target_output_units": persisted["target_output_units"],
            "owned_output_units": persisted["owned_output_units"],
            "craft_batches": persisted["craft_batches"],
            "craft_output_units": persisted["craft_output_units"],
            "source": "persisted_grant",
            "after_scan": after_scan,
            "report_target_copper": orig_ticket.get("target_copper"),
        }

    if grant.get("post_deposit_copper") != total_deposit_cap:
        return fail("Persisted craft claim grant total deposit cap contradicts order sum.")

    return {
        "valid": True,
        "source": "persisted_grant",
        "after_scan": after_scan,
        "error_code": None,
        "error": None,
        "orders": resolved_orders,
    }


def _reconstruct_after_scan_terms(
    db, cfg, claim, members, persisted_orders, report, orig_tickets, orig_plans, live_cfg,
):
    """Fail-closed causal reconstruction for an existing pre-fix after-scan claim."""
    from .live import continuous_live_target

    def fail(reason):
        return {
            "valid": False,
            "source": None,
            "after_scan": None,
            "error_code": "unverified_after_scan_claim_grant",
            "error": reason,
            "orders": {},
        }

    report_ts = claim["report_ts"]
    claimed_at = claim["claimed_at"]
    max_age = int(live_cfg["max_depth_age_minutes"] * 60)
    if not _report_feed_fresh_at(report, report_ts, live_cfg, claimed_at):
        return fail("Claim report feed was not fresh at claim time for after-scan reconstruction.")

    ok_cap, capture, cap_err = _latest_pre_claim_capture(db, claimed_at)
    if not ok_cap:
        return fail(cap_err)
    scan = (capture or {}).get("depthScan")
    if not isinstance(scan, dict):
        return fail("No pre-claim depthScan record exists to verify after-scan claim terms.")
    started = scan.get("startedAt")
    finished = scan.get("finishedAt")
    if (
        scan.get("house") != cfg["house"]
        or scan.get("character") != cfg["character"].split("-", 1)[0]
        or type(started) is not int
        or type(finished) is not int
        or not 0 < started <= finished <= claimed_at
        or claimed_at - finished >= max_age
    ):
        return fail("Pre-claim depthScan record is stale, mismatched, or incomplete at claim time.")
    prev_release = db.execute(
        """SELECT max(released_at) FROM craft_execution_claims
            WHERE character=? AND house=? AND released_at IS NOT NULL
              AND released_at<=? AND id<>?""",
        (cfg["character"], cfg["house"], claimed_at, claim["id"]),
    ).fetchone()[0]
    if prev_release and prev_release >= started:
        return fail("Pre-claim depthScan predates a prior released craft claim.")
    item_ids = _scan_item_ids(scan, "items")
    passed_ids = _scan_item_ids(scan, "passed")
    if not item_ids:
        return fail("Pre-claim depthScan contains no scanned items.")

    resolved_orders = {}
    for key in members:
        persisted = persisted_orders[key]
        orig_ticket = orig_tickets[key]
        orig_trade = orig_plans[key]
        item_id = persisted["item"]
        inv_at = persisted["inventory_observed_at"]
        if type(inv_at) is not int or not 0 < inv_at <= claimed_at or claimed_at - inv_at > max_age:
            return fail(f"Claim inventory baseline for {key} was stale at claim time.")
        if (
            orig_trade.get("strategy") != "craft"
            or orig_trade.get("item") != item_id
            or not _finite_num(orig_trade.get("robust_pnl"))
            or orig_trade["robust_pnl"] <= 0
            or (orig_trade.get("forecast") or {}).get("allocation_checks")
        ):
            return fail(f"Original plan row for {key} was ineligible for after-scan repricing.")
        plan_qty = _strict_int(orig_trade.get("quantity"), minimum=1)
        if plan_qty is None or persisted["target_output_units"] > plan_qty:
            return fail(f"Claim order quantity for {key} exceeds original report quantity.")

        markets = {item_id}
        raw_inputs = orig_trade.get("inputs") or {}
        if not isinstance(raw_inputs, dict):
            return fail(f"Original plan inputs for {key} are malformed.")
        for raw_ing in raw_inputs:
            try:
                ing_id = int(raw_ing)
            except (TypeError, ValueError):
                return fail(f"Original plan input key for {key} is malformed.")
            if not _vendor_source(orig_trade, ing_id):
                markets.add(ing_id)
        if markets.intersection(item_ids - passed_ids):
            return fail(f"Required market for {key} failed in the pre-claim depthScan.")

        claim_book = depth_book(db, live_cfg, item_id, claimed_at)
        if claim_book is None:
            return fail(f"No complete fresh pre-claim output book exists for {key} at claim time.")
        if item_id in item_ids and (type(claim_book.get("ts")) is not int or claim_book["ts"] < started):
            return fail(f"Pre-claim output book for {key} predates the after-scan pass.")
        ask = _book_competing_ask(claim_book)
        if ask is None:
            return fail(f"Pre-claim output book for {key} has no competing ask.")

        mode = (orig_trade.get("forecast") or {}).get("execution_mode")
        if mode in ("continuous", "continuous_hourly_rolling_first_ask"):
            reconstructed_target = continuous_live_target(orig_trade, ask)
            ok_hurdle, hurdle_err = _validate_continuous_target_hurdle(orig_trade, live_cfg, reconstructed_target)
            if not ok_hurdle:
                return fail(f"Reconstructed after-scan target for {key} failed risk hurdle: {hurdle_err}")
        else:
            reconstructed_target = _strict_int(orig_ticket.get("target_copper"), minimum=1)
            if reconstructed_target is None or continuous_live_target(orig_trade, ask) < reconstructed_target:
                return fail(f"Non-continuous pre-claim output book for {key} did not clear report target.")

        listing_hours = _strict_int(orig_ticket.get("listing_hours"), minimum=1)
        if listing_hours not in VALID_LISTING_HOURS or listing_hours != orig_trade.get("listing_hours"):
            return fail(f"Original listing_hours for {key} could not be verified.")
        _, expected_deposit, cap_err = _expected_order_caps(persisted, orig_ticket, orig_trade)
        if cap_err or expected_deposit is None:
            return fail(cap_err or f"Original deposit cap for {key} could not be verified.")

        resolved_orders[key] = {
            "target_copper": reconstructed_target,
            "listing_hours": listing_hours,
            "post_deposit_copper": expected_deposit,
            "target_output_units": persisted["target_output_units"],
            "owned_output_units": persisted["owned_output_units"],
            "craft_batches": persisted["craft_batches"],
            "craft_output_units": persisted["craft_output_units"],
            "source": "reconstructed_after_scan",
            "after_scan": started,
            "report_target_copper": orig_ticket.get("target_copper"),
        }

    return {
        "valid": True,
        "source": "reconstructed_after_scan",
        "after_scan": started,
        "error_code": None,
        "error": None,
        "orders": resolved_orders,
    }


def resolve_craft_claim_terms(db, cfg, claim, members, persisted_orders, report, now):
    """Resolve and validate exact granted craft/post terms for an active claim (read-only)."""
    from .live import continuous_live_target

    def fail(code, reason):
        return {
            "valid": False,
            "source": None,
            "after_scan": None,
            "error_code": code,
            "error": reason,
            "orders": {},
        }

    if not isinstance(claim, dict) or not claim.get("id"):
        return fail("claim_orders_unavailable", "Active craft claim identity is missing.")
    if claim.get("character") not in (None, cfg["character"]) or claim.get("house") not in (None, cfg["house"]):
        return fail("invalid_claim_grant", "Active craft claim scope does not match configuration.")
    if not members or not persisted_orders or set(persisted_orders.keys()) != set(members):
        return fail("unpersisted_claim_baseline", "Persisted claim order baselines are incomplete.")
    if not isinstance(report, dict) or not report:
        return fail("missing_claim_report_ticket", "Original claim report could not be loaded.")

    orig_contract = report.get("execution_contract") or {}
    orig_tickets = {
        t["ticket_key"]: t for t in (orig_contract.get("tickets") or [])
        if isinstance(t, dict) and t.get("ticket_key")
    }
    orig_plans = {
        t["key"]: t for t in (report.get("plan") or [])
        if isinstance(t, dict) and t.get("key")
    }
    for key in members:
        if key not in orig_tickets or key not in orig_plans:
            return fail("missing_claim_report_ticket", "Original claim report ticket or plan row could not be loaded.")

    live_cfg = {**(report.get("config") or {}), **cfg}
    found, grant = craft_claim_grant(db, claim["id"])
    if found:
        return _validate_persisted_claim_grant(
            db, cfg, claim, members, persisted_orders, report, orig_tickets, orig_plans, live_cfg, grant,
        )

    # Pre-fix active claim with no persisted grant: only reconstruct after-scan terms
    # when positive pre-claim evidence proves a direct report claim was impossible.
    report_ts = claim["report_ts"]
    claimed_at = claim["claimed_at"]
    max_age = int(live_cfg["max_depth_age_minutes"] * 60)
    must_be_after_scan = False
    if type(report_ts) is not int or type(claimed_at) is not int or not 0 < report_ts <= claimed_at <= now:
        return fail("invalid_claim_grant", "Active craft claim timestamps are invalid.")
    if claimed_at - report_ts > max_age:
        must_be_after_scan = True
    if orig_contract.get("status") != "CHECK_REQUIRED":
        must_be_after_scan = True
    if len(members) == 1 and _has_craft_claim_members(db):
        has_member_row = db.execute(
            "SELECT 1 FROM craft_execution_claim_members WHERE claim_id=? LIMIT 1",
            (claim["id"],),
        ).fetchone()
        if has_member_row is not None:
            must_be_after_scan = True
    if not must_be_after_scan:
        for key in members:
            persisted = persisted_orders[key]
            orig_ticket = orig_tickets[key]
            orig_trade = orig_plans[key]
            if orig_ticket.get("status") != "CHECK_REQUIRED":
                must_be_after_scan = True
                break
            if persisted["inventory_observed_at"] != orig_contract.get("inventory_observed_at"):
                must_be_after_scan = True
                break
            if (
                persisted["target_output_units"] != orig_ticket.get("target_output_units")
                or persisted["owned_output_units"] != orig_ticket.get("owned_output_units")
                or persisted["craft_batches"] != orig_ticket.get("craft_batches")
                or persisted["craft_output_units"] != orig_ticket.get("craft_output_units")
            ):
                must_be_after_scan = True
                break
            claim_book = depth_book(db, live_cfg, persisted["item"], claimed_at)
            ask = _book_competing_ask(claim_book)
            orig_target = orig_ticket.get("target_copper")
            if (
                ask is not None
                and type(orig_target) is int
                and continuous_live_target(orig_trade, ask) < orig_target
            ):
                must_be_after_scan = True
                break

    if must_be_after_scan:
        return _reconstruct_after_scan_terms(
            db, cfg, claim, members, persisted_orders, report, orig_tickets, orig_plans, live_cfg,
        )

    resolved_orders = {}
    for key in members:
        persisted = persisted_orders[key]
        orig_ticket = orig_tickets[key]
        orig_trade = orig_plans[key]
        target_copper = _strict_int(orig_ticket.get("target_copper"), minimum=1)
        listing_hours = _strict_int(orig_ticket.get("listing_hours"), minimum=1)
        if target_copper is None or listing_hours not in VALID_LISTING_HOURS:
            return fail("missing_posting_quote_bounds", "Original claim report ticket lacks valid price or duration bounds.")
        _, expected_deposit, cap_err = _expected_order_caps(persisted, orig_ticket, orig_trade)
        if cap_err or expected_deposit is None:
            return fail("missing_claim_order_caps", cap_err or "Claim order deposit cap could not be verified.")
        resolved_orders[key] = {
            "target_copper": target_copper,
            "listing_hours": listing_hours,
            "post_deposit_copper": expected_deposit,
            "target_output_units": persisted["target_output_units"],
            "owned_output_units": persisted["owned_output_units"],
            "craft_batches": persisted["craft_batches"],
            "craft_output_units": persisted["craft_output_units"],
            "source": "report_contract",
            "after_scan": None,
            "report_target_copper": target_copper,
        }
    return {
        "valid": True,
        "source": "report_contract",
        "after_scan": None,
        "error_code": None,
        "error": None,
        "orders": resolved_orders,
    }


def _corroborate_auction_in_db(db, cfg, account, claim, persisted, *,
                               auction_id, item_id, quantity, unit_price_copper,
                               deposit_copper, now):
    """Require exact whole-lot corroboration within one single immutable snapshot or creation event."""
    resolution = resolve_character_identities(cfg, account)
    if not resolution.valid:
        return False, None, f"character identity alias validation failed ({resolution.error})"

    cutoff = persisted["inventory_observed_at"]
    claimed_at = claim["claimed_at"]
    sources = []
    exact_snapshot = False
    saw_snapshot = False

    for snap_account in _account_snapshots_for_corroboration(db, account, cutoff, now):
        by_char = snap_account.get("auctionsByChar")
        if not isinstance(by_char, dict):
            continue
        for identity in resolution.identities:
            markets = by_char.get(identity)
            if not isinstance(markets, dict):
                continue
            snap = markets.get("f")
            if not isinstance(snap, dict):
                continue
            snap_at = snap.get("at")
            if type(snap_at) is not int or not claimed_at < snap_at <= now:
                continue
            rows_map = snap.get("rows")
            if not isinstance(rows_map, (dict, list)):
                continue
            rows_iter = rows_map.values() if isinstance(rows_map, dict) else rows_map
            matched_qty = 0
            for row in rows_iter:
                if not isinstance(row, dict) or table_get(row, 6) != auction_id:
                    continue
                row_item = table_get(row, 1)
                row_qty = table_get(row, 2)
                row_price = table_get(row, 3)
                if row_item != item_id:
                    return False, None, "corroborating auction snapshot item does not match receipt"
                if type(row_qty) is not int or row_qty <= 0:
                    return False, None, "corroborating auction snapshot has invalid quantity"
                if row_price is not None and row_price != unit_price_copper:
                    return False, None, "corroborating auction snapshot unit price does not match receipt"
                matched_qty += row_qty
            if matched_qty > 0:
                if matched_qty > quantity:
                    return False, None, "observed server auction quantity exceeds reconciled receipt quantity"
                saw_snapshot = True
                if matched_qty == quantity:
                    exact_snapshot = True

    if exact_snapshot:
        sources.append("auctions_by_char_exact")
    elif saw_snapshot:
        sources.append("auctions_by_char_partial")

    short_names = resolution.short_names or (cfg["character"].split("-", 1)[0],)
    placeholders = ",".join("?" for _ in short_names)
    ev_rows = db.execute(
        f"""SELECT kind, item, quantity, unit_price, event_ts
              FROM personal_auction_events
             WHERE character IN ({placeholders}) AND house=? AND auction_id=?
               AND event_ts>? AND event_ts<=? AND observed_at<=?""",
        (*short_names, cfg["house"], auction_id, cutoff, now, now),
    ).fetchall()
    exact_creation_event = False
    saw_event = False
    for ev in ev_rows:
        kind = ev["kind"]
        if kind in ("cancelled_signal", "purchase_succeeded", "commodity_purchase_succeeded", "buyer_mail_arrival"):
            return False, None, f"auction {auction_id} has disqualifying lifecycle event ({kind})"
        if ev["item"] is not None and ev["item"] != item_id:
            return False, None, "corroborating auction event item does not match receipt"
        if ev["unit_price"] is not None and ev["unit_price"] != unit_price_copper:
            return False, None, "corroborating auction event unit price does not match receipt"
        if ev["quantity"] is not None and (type(ev["quantity"]) is not int or ev["quantity"] <= 0 or ev["quantity"] > quantity):
            return False, None, "corroborating auction event quantity contradicts receipt"
        if kind in ("appeared", "created_signal") and ev["quantity"] == quantity:
            exact_creation_event = True
        saw_event = True
    if exact_creation_event:
        sources.append("personal_auction_events_exact")
    elif saw_event:
        sources.append("personal_auction_events_partial")

    if not (exact_snapshot or exact_creation_event):
        if saw_snapshot or saw_event:
            return False, None, (
                f"auction_id {auction_id} lacks exact whole-lot quantity corroboration "
                f"({quantity}) within a single immutable owned-auction snapshot or creation event"
            )
        return False, None, f"no post-claim server auction evidence found in DB for auction_id {auction_id}"
    return True, "+".join(sources), None


def _captured_wallet_observations(db, cfg, cutoff, now):
    """Return sorted unique (at, amount) wallet observations from capture and capture history."""
    short = cfg["character"].split("-", 1)[0]
    house = cfg["house"]
    seen = {}

    def ingest(payload):
        if not isinstance(payload, dict):
            return
        wallet = (payload.get("wallets") or {}).get(short)
        if not isinstance(wallet, dict) or wallet.get("house") != house:
            return
        at = wallet.get("at")
        amount = wallet.get("amount")
        if type(at) is int and cutoff <= at <= now and type(amount) is int and amount >= 0:
            if at in seen and seen[at] != amount:
                return
            seen[at] = amount

    ingest(saved(db, "capture"))
    rows = db.execute(
        """SELECT payload FROM personal_history
            WHERE source='capture' AND observed_at>=? AND observed_at<=?
            ORDER BY observed_at ASC""",
        (cutoff, now),
    ).fetchall()
    for row in rows:
        try:
            ingest(json.loads(row["payload"]))
        except (TypeError, ValueError):
            continue
    return sorted(seen.items())


def _validate_wallet_window_debits(db, cfg, account, receipts, cutoff, now):
    """Cross-check reconciled receipt deposits against captured wallet-window deltas."""
    if not receipts:
        return None
    wallets = _captured_wallet_observations(db, cfg, cutoff, now)
    if not wallets:
        return None

    ordered = sorted(receipts, key=lambda r: (r["posted_at"], r["auction_id"]))
    by_window = {}
    for rec in ordered:
        posted_at = rec["posted_at"]
        pre = None
        post = None
        for at, amount in wallets:
            if at <= posted_at:
                pre = (at, amount)
            elif post is None:
                post = (at, amount)
                break
        if pre is not None and post is not None:
            by_window.setdefault((pre, post), []).append(rec)

    for (pre, post), group in by_window.items():
        pre_at, pre_amount = pre
        post_at, post_amount = post
        res, window_ledger = query_ledger_rows(
            db, cfg, account=account, after_ts=pre_at, until_ts=post_at,
        )
        if not res.valid:
            return f"character identity alias validation failed ({res.error})"
        # Only enforce exact cash-drop bound when no non-deposit cash inflows/adjustments
        # occurred in this captured wallet window.
        if any(row["kind"] != "deposit" for row in window_ledger):
            continue
        ledger_debits = 0
        for row in window_ledger:
            amt = row["amount"]
            if type(amt) in (int, float) and math.isfinite(amt) and amt > 0 and int(amt) == amt:
                ledger_debits += int(amt)
        reconciled_debits = sum(r["deposit_copper"] for r in group)
        wallet_drop = pre_amount - post_amount
        if wallet_drop < 0 or reconciled_debits + ledger_debits > wallet_drop:
            return (
                "reconciled receipt deposits exceed independently captured wallet delta "
                f"({reconciled_debits + ledger_debits} > {wallet_drop})"
            )
        if not window_ledger:
            for prev_rec, next_rec in zip(group, group[1:]):
                if prev_rec["wallet_after_copper"] < next_rec["wallet_before_copper"]:
                    return "reconciled receipt wallet chain is inconsistent within captured wallet window"
            if group[0]["wallet_before_copper"] > pre_amount or group[-1]["wallet_after_copper"] < post_amount:
                return "reconciled receipt wallet bounds contradict captured wallet window"
    return None


def _overlaps_recorded_ledger_deposit(db, cfg, account, ledger_rows, *,
                                      auction_id, posted_at, quantity, deposit_copper, cutoff, now):
    """Prevent double-counting a posting that already exists in raw addon ledger."""
    resolution = resolve_character_identities(cfg, account)
    short_names = resolution.short_names if resolution.valid and resolution.short_names else (cfg["character"].split("-", 1)[0],)
    placeholders = ",".join("?" for _ in short_names)
    appeared_times = [
        row["event_ts"]
        for row in db.execute(
            f"""SELECT event_ts FROM personal_auction_events
                 WHERE character IN ({placeholders}) AND house=? AND auction_id=?
                   AND kind='appeared' AND event_ts>? AND event_ts<=? AND observed_at<=?""",
            (*short_names, cfg["house"], auction_id, cutoff, now, now),
        ).fetchall()
        if type(row["event_ts"]) is int
    ]
    for row in ledger_rows:
        if row["kind"] != "deposit":
            continue
        r_qty = row["qty"]
        r_amt = row["amount"]
        r_ts = row["ts"]
        if (type(r_ts) is not int or type(r_qty) not in (int, float) or type(r_amt) not in (int, float)
                or int(r_qty) != quantity or int(r_amt) != deposit_copper):
            continue
        if abs(r_ts - posted_at) <= LEDGER_OVERLAP_RECEIPT_WINDOW_SECONDS:
            return True
        if any(abs(r_ts - appeared_ts) <= LEDGER_OVERLAP_APPEARED_WINDOW_SECONDS for appeared_ts in appeared_times):
            return True
    return False


def _parse_ah_cut_note(note):
    """Strictly parse optional ForeverProfiteer 'AH cut ...' ledger note into copper."""
    if note is None or not isinstance(note, str) or not note.startswith("AH cut "):
        return True, None
    match = _AH_CUT_NOTE_RE.match(note.strip())
    if not match or not any(match.groups()):
        return False, None
    gold = int(match.group(1)) if match.group(1) is not None else 0
    silver = int(match.group(2)) if match.group(2) is not None else 0
    copper = int(match.group(3)) if match.group(3) is not None else 0
    if (match.group(1) is not None and silver >= 100) or ((match.group(1) is not None or match.group(2) is not None) and copper >= 100):
        return False, None
    return True, gold * 10000 + silver * 100 + copper


def _expected_item_name(db, persisted):
    name = persisted.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    row = db.execute("SELECT name FROM items WHERE item=?", (persisted["item"],)).fetchone()
    if row and isinstance(row["name"], str) and row["name"].strip():
        return row["name"].strip()
    return None


def _extract_owned_auction_entry(payload, short_names, house, canon_realm, item_id, *,
                                 observed_at=None, require_complete=True):
    """Extract one validated faction ownedAuctions entry for the character/house."""
    if not isinstance(payload, dict):
        return True, None, None
    owned = payload.get("ownedAuctions")
    if not isinstance(owned, dict):
        return True, None, None
    matches = []
    for entry in owned.values():
        if not isinstance(entry, dict):
            continue
        if entry.get("market") != "faction" or entry.get("house") != house:
            continue
        if entry.get("character") not in short_names:
            continue
        realm = entry.get("realm")
        if canon_realm is not None and realm is not None and realm != canon_realm:
            continue
        matches.append(entry)
    if not matches:
        return True, None, None
    if len(matches) > 1:
        return False, None, "Conflicting faction ownedAuctions entries found in capture snapshot."
    entry = matches[0]
    if require_complete and entry.get("complete") is not True:
        return True, None, None
    oa_at = _strict_int(entry.get("at"), minimum=1)
    if oa_at is None:
        return False, None, "Pre-claim ownedAuctions snapshot is missing a valid timestamp."
    if observed_at is not None and oa_at > observed_at + CLOCK_SKEW_TOLERANCE_SECONDS:
        return False, None, "Capture ownedAuctions clock exceeds snapshot observation timestamp."
    parsed_rows = []
    for row in vals(entry.get("rows")):
        if not isinstance(row, dict) or row.get("item") != item_id:
            continue
        aid = _strict_int(row.get("auctionID"), minimum=1)
        qty = _strict_int(row.get("quantity"), minimum=1)
        unit_price = _strict_int(row.get("unitPrice"), minimum=1)
        status = row.get("status")
        ends_at = _strict_int(row.get("endsAt"), minimum=1)
        if None in (aid, qty, unit_price, ends_at) or status not in (0, 1):
            return False, None, "Malformed ownedAuctions row prevented pre-claim sale attribution."
        parsed_rows.append((aid, unit_price, qty, status, ends_at))
    parsed_rows.sort()
    return True, {"at": oa_at, "rows": tuple(parsed_rows)}, None


def _extract_mailbox_at(payload, short_names, house, canon_realm, *, cutoff, observed_at):
    """Extract one validated complete pre-claim mailbox observation timestamp."""
    if not isinstance(payload, dict):
        return True, None, None
    mailboxes = payload.get("mailboxes")
    if not isinstance(mailboxes, dict):
        return True, None, None
    matches = []
    for key, entry in mailboxes.items():
        if key not in short_names or not isinstance(entry, dict):
            continue
        if entry.get("house") != house:
            continue
        realm = entry.get("realm")
        if canon_realm is not None and realm is not None and realm != canon_realm:
            continue
        matches.append(entry)
    if not matches:
        return True, None, None
    if len(matches) > 1:
        return False, None, "Conflicting mailbox entries found in capture snapshot."
    entry = matches[0]
    if entry.get("complete") is not True:
        return True, None, None
    mb_at = _strict_int(entry.get("at"), minimum=1)
    if mb_at is None:
        return False, None, "Pre-claim mailbox snapshot is missing a valid timestamp."
    if mb_at > observed_at + CLOCK_SKEW_TOLERANCE_SECONDS:
        return False, None, "Capture mailbox clock exceeds snapshot observation timestamp."
    if mb_at > cutoff:
        return True, None, None
    return True, mb_at, None


def _pre_claim_sold_capacity(db, cfg, claim, persisted, account, resolution, now):
    """Build exact uncollected pre-claim sold chunks from immutable pre-claim captures."""
    cutoff = persisted["inventory_observed_at"]
    claimed_at = claim["claimed_at"]
    item_id = persisted["item"]
    house = cfg["house"]
    baseline_ids = persisted.get("baseline_auction_ids")
    short_names = resolution.short_names
    canon_realm = resolution.canonical.split("-", 1)[1] if "-" in resolution.canonical else None

    max_age_seconds = max(60, int(float(cfg.get("max_balance_age_hours", 2)) * 3600))
    history_floor = max(0, cutoff - (max_age_seconds + 7200))

    capture_rows = []
    for row in db.execute(
        """SELECT observed_at, payload FROM personal_history
            WHERE source='capture' AND observed_at>=? AND observed_at<=?
            ORDER BY observed_at ASC""",
        (history_floor, min(claimed_at, now)),
    ).fetchall():
        capture_rows.append((row["observed_at"], row["payload"]))
    current_cap = db.execute(
        """SELECT observed_at, payload FROM personal
            WHERE source='capture' AND observed_at>=? AND observed_at<=?""",
        (history_floor, min(claimed_at, now)),
    ).fetchone()
    if current_cap is not None:
        capture_rows.append((current_cap["observed_at"], current_cap["payload"]))

    snapshots_by_at = {}
    latest_mb_at = None
    for obs_at, raw_payload in capture_rows:
        if type(obs_at) is not int or obs_at <= 0 or obs_at > claimed_at or obs_at > now:
            continue
        try:
            payload = json.loads(raw_payload)
        except (TypeError, ValueError):
            return False, None, "Corrupt pre-claim capture payload prevented sale attribution."
        ok, entry, err = _extract_owned_auction_entry(
            payload, short_names, house, canon_realm, item_id,
            observed_at=obs_at, require_complete=True,
        )
        if not ok:
            return False, None, err
        if entry is not None and entry["at"] <= cutoff:
            oa_at = entry["at"]
            rows_tuple = entry["rows"]
            if oa_at in snapshots_by_at and snapshots_by_at[oa_at] != rows_tuple:
                return False, None, "Conflicting pre-claim ownedAuctions snapshots for the same timestamp."
            snapshots_by_at[oa_at] = rows_tuple
        ok_mb, mb_at, err_mb = _extract_mailbox_at(
            payload, short_names, house, canon_realm, cutoff=cutoff, observed_at=obs_at,
        )
        if not ok_mb:
            return False, None, err_mb
        if mb_at is not None and (latest_mb_at is None or mb_at > latest_mb_at):
            latest_mb_at = mb_at

    if not snapshots_by_at:
        return False, None, "No complete pre-claim owned-auction snapshot exists to attribute post-baseline sales."

    ordered_times = sorted(snapshots_by_at)
    latest_oa_at = ordered_times[-1]
    if cutoff - latest_oa_at > max_age_seconds:
        return False, None, "Pre-claim owned-auction snapshot clock is stale relative to claim baseline."

    pre_res, pre_sales_after_oa = query_ledger_rows(
        db, cfg, account=account, item=item_id, after_ts=latest_oa_at, until_ts=cutoff, kinds=("sale",),
    )
    if not pre_res.valid:
        return False, None, f"Character identity alias validation failed ({pre_res.error})."
    if pre_sales_after_oa:
        return False, None, "Pre-claim owned-auction snapshot predates a pre-claim sale ledger event."

    latest_rows = snapshots_by_at[latest_oa_at]
    active_prices = set()
    active_by_price = {}
    for aid, up, qty, status, ends_at in latest_rows:
        if status != 0:
            continue
        active_prices.add(up)
        active_by_price.setdefault(up, []).append((aid, up, qty, ends_at))
    pool = []
    for aid, up, qty, status, ends_at in latest_rows:
        if status != 1:
            continue
        if aid not in baseline_ids:
            return False, None, "Pre-claim sold auction is missing from persisted claim baseline_auction_ids."
        pool.append({
            "auction_id": aid,
            "unit_price": up,
            "quantity": qty,
            "remaining_qty": qty,
            "ends_at": ends_at,
        })

    # Reconstruct pre-claim sold chunks that matured into an unopened mailbox between
    # the last complete pre-claim mailbox check and latest_oa_at, without double-counting.
    if latest_mb_at is not None and cutoff - latest_mb_at <= max_age_seconds:
        mb_res, sales_after_mb = query_ledger_rows(
            db, cfg, account=account, item=item_id, after_ts=latest_mb_at, until_ts=cutoff, kinds=("sale",),
        )
        if not mb_res.valid:
            return False, None, f"Character identity alias validation failed ({mb_res.error})."
        if not sales_after_mb:
            # Track unmatched chunks from snapshots strictly after S_{idx+1} to detect
            # flickering captures where a sold chunk disappears then reappears later.
            for idx in range(len(ordered_times) - 2, -1, -1):
                t_prev = ordered_times[idx]
                t_next = ordered_times[idx + 1]
                if t_next <= latest_mb_at:
                    break
                prev_sold = [r for r in snapshots_by_at[t_prev] if r[3] == 1]
                next_sold = [r for r in snapshots_by_at[t_next] if r[3] == 1]
                used_next = [False] * len(next_sold)
                # Identify chunks in any strictly later snapshot S_m (m >= idx + 2) that were
                # NOT already present in S_{idx+1} (multiset-aware, so surviving duplicates do not false-positive).
                reappeared_candidates = []
                for later_t in ordered_times[idx + 2:]:
                    later_rows = [r for r in snapshots_by_at[later_t] if r[3] == 1]
                    used_later = [False] * len(later_rows)
                    for n_aid, n_up, n_qty, _, n_ends in next_sold:
                        best_k = None
                        best_d = None
                        for k, (l_aid, l_up, l_qty, _, l_ends) in enumerate(later_rows):
                            if used_later[k] or l_aid != n_aid or l_up != n_up or l_qty != n_qty:
                                continue
                            d = abs(n_ends - l_ends)
                            if d <= SOLD_CHUNK_MATCH_TOLERANCE_SECONDS and (best_d is None or d < best_d):
                                best_d = d
                                best_k = k
                        if best_k is not None:
                            used_later[best_k] = True
                    for k, row in enumerate(later_rows):
                        if not used_later[k]:
                            reappeared_candidates.append(row)
                for p_aid, p_up, p_qty, _, p_ends in prev_sold:
                    best_j = None
                    best_diff = None
                    for j, (n_aid, n_up, n_qty, _, n_ends) in enumerate(next_sold):
                        if used_next[j] or n_aid != p_aid or n_up != p_up or n_qty != p_qty:
                            continue
                        diff = abs(p_ends - n_ends)
                        if diff <= SOLD_CHUNK_MATCH_TOLERANCE_SECONDS and (best_diff is None or diff < best_diff):
                            best_diff = diff
                            best_j = j
                    if best_j is not None:
                        used_next[best_j] = True
                        continue
                    reappeared = any(
                        l_aid == p_aid and l_up == p_up and l_qty == p_qty
                        and abs(p_ends - l_ends) <= SOLD_CHUNK_MATCH_TOLERANCE_SECONDS
                        for l_aid, l_up, l_qty, _, l_ends in reappeared_candidates
                    )
                    if reappeared:
                        return (
                            False,
                            None,
                            "Inconsistent pre-claim ownedAuctions history: a sold chunk disappeared "
                            "in an intermediate snapshot and reappeared later.",
                        )
                    if latest_mb_at + SOLD_CHUNK_MATCH_TOLERANCE_SECONDS < p_ends <= t_next + SOLD_CHUNK_MATCH_TOLERANCE_SECONDS:
                        pool.append({
                            "auction_id": p_aid,
                            "unit_price": p_up,
                            "quantity": p_qty,
                            "remaining_qty": p_qty,
                            "ends_at": p_ends,
                        })

    return True, {
        "pool": pool,
        "active_prices": active_prices,
        "active_by_price": active_by_price,
        "pre_snapshots_by_at": snapshots_by_at,
        "latest_oa_at": latest_oa_at,
        "latest_mb_at": latest_mb_at,
    }, None


def _load_post_claim_owned_snapshots(db, cfg, persisted, resolution, pre_snapshots_by_at, latest_oa_at, now):
    """Load validated complete post-claim ownedAuctions captures ordered by snapshot clock."""
    cutoff = persisted["inventory_observed_at"]
    item_id = persisted["item"]
    house = cfg["house"]
    short_names = resolution.short_names
    canon_realm = resolution.canonical.split("-", 1)[1] if "-" in resolution.canonical else None

    capture_rows = list(
        db.execute(
            """SELECT observed_at, payload FROM personal_history
                WHERE source='capture' AND observed_at>? AND observed_at<=?
                ORDER BY observed_at ASC""",
            (cutoff, now),
        ).fetchall()
    )
    current_cap = db.execute(
        """SELECT observed_at, payload FROM personal
            WHERE source='capture' AND observed_at>? AND observed_at<=?""",
        (cutoff, now),
    ).fetchone()
    if current_cap is not None:
        capture_rows.append(current_cap)

    post_snapshots = {}
    for row in capture_rows:
        obs_at = row["observed_at"]
        if type(obs_at) is not int or obs_at <= cutoff or obs_at > now:
            continue
        try:
            payload = json.loads(row["payload"])
        except (TypeError, ValueError):
            return False, None, "Corrupt post-claim capture payload prevented active-listing conservation check."
        ok, entry, err = _extract_owned_auction_entry(
            payload, short_names, house, canon_realm, item_id,
            observed_at=obs_at, require_complete=True,
        )
        if not ok:
            return False, None, err
        if entry is None:
            continue
        oa_at = entry["at"]
        if oa_at > now:
            return False, None, "Post-claim ownedAuctions snapshot clock exceeds current time."
        rows_tuple = entry["rows"]
        if oa_at in pre_snapshots_by_at:
            if pre_snapshots_by_at[oa_at] != rows_tuple:
                return False, None, "Conflicting ownedAuctions snapshots for the same timestamp."
            continue
        if oa_at <= latest_oa_at:
            continue
        if oa_at in post_snapshots:
            if post_snapshots[oa_at]["rows"] != rows_tuple:
                return False, None, "Conflicting post-claim ownedAuctions snapshots for the same timestamp."
            if obs_at < post_snapshots[oa_at]["obs_at"]:
                post_snapshots[oa_at]["obs_at"] = obs_at
        else:
            post_snapshots[oa_at] = {"rows": rows_tuple, "obs_at": obs_at}
    return True, post_snapshots, None


def _active_lots_conserved_in_snapshot(baseline_active_rows, baseline_ids, snapshot_rows):
    """Return True iff every baseline active lot is conserved with no non-baseline same-price rows."""
    target_price = baseline_active_rows[0][1]
    active_map = {}
    for aid, up, qty, status, ends_at in snapshot_rows:
        if up == target_price and aid not in baseline_ids:
            return False
        if status != 0:
            continue
        if aid in active_map:
            return False
        active_map[aid] = (up, qty, ends_at)
    for aid, up, qty, pre_ends in baseline_active_rows:
        found = active_map.get(aid)
        if found is None:
            return False
        s_up, s_qty, s_ends = found
        if s_up != up or s_qty != qty or abs(s_ends - pre_ends) > SOLD_CHUNK_MATCH_TOLERANCE_SECONDS:
            return False
    return True


def _post_settlement_active_conserved(baseline_active_rows, baseline_ids, post_snapshots, *,
                                      settle_ts, event_obs, now):
    """Prove same-price baseline active lots remained intact continuously through a clean post-settlement capture."""
    if not baseline_active_rows:
        return False, None
    seen_aids = set()
    for aid, _, _, _ in baseline_active_rows:
        if aid not in baseline_ids or aid in seen_aids:
            return False, "Claim-baseline active listing identity could not be verified for conservation."
        seen_aids.add(aid)
    for oa_at in sorted(post_snapshots):
        snap = post_snapshots[oa_at]
        if not _active_lots_conserved_in_snapshot(baseline_active_rows, baseline_ids, snap["rows"]):
            return False, None
        if oa_at > settle_ts + CLOCK_SKEW_TOLERANCE_SECONDS and oa_at <= now and snap["obs_at"] >= event_obs:
            return True, None
    return False, None


def _match_sold_chunk_index(target_aid, target_qty, target_ends, candidates, used):
    """Return the closest-expiry unmatched (aid, qty, ends_at) index within SOLD_CHUNK_MATCH_TOLERANCE_SECONDS."""
    best_j = None
    best_d = None
    for j, (c_aid, c_qty, c_ends) in enumerate(candidates):
        if used[j] or c_aid != target_aid or c_qty != target_qty:
            continue
        d = abs(target_ends - c_ends)
        if d <= SOLD_CHUNK_MATCH_TOLERANCE_SECONDS and (best_d is None or d < best_d):
            best_d = d
            best_j = j
    return best_j


def _has_ambiguous_events_through_witness(db, cfg, resolution, item_id, baseline_ids,
                                          baseline_active_aids, *, latest_oa_at, cutoff,
                                          witness_at, now):
    """Return True if any intervening native auction event or manual execution clouds [latest_oa_at, witness_at]."""
    if db.execute(
        "SELECT 1 FROM executions WHERE item=? AND ts>? AND ts<=? LIMIT 1",
        (item_id, cutoff, witness_at),
    ).fetchone() is not None:
        return True

    short_names = resolution.short_names
    active_ids = sorted(baseline_active_aids)
    if not short_names or not active_ids:
        return True
    placeholders = ",".join("?" for _ in short_names)
    active_placeholders = ",".join("?" for _ in active_ids)
    ev_rows = db.execute(
        f"""SELECT kind, auction_id, item, event_ts
              FROM personal_auction_events
             WHERE character IN ({placeholders}) AND house=?
               AND observed_at<=?
               AND event_ts>? AND event_ts<=?
               AND (item=? OR auction_id IN ({active_placeholders}))""",
        (*short_names, cfg["house"], now, min(latest_oa_at, cutoff), witness_at, item_id, *active_ids),
    ).fetchall()
    allowed_active_kinds = {"disappeared", "appeared", "sold_status"}
    for ev in ev_rows:
        kind = ev["kind"]
        aid = ev["auction_id"]
        ev_item = ev["item"]
        ev_ts = ev["event_ts"]
        if type(ev_ts) is not int:
            return True
        if aid in baseline_active_aids and ev_ts > latest_oa_at:
            if kind not in allowed_active_kinds:
                return True
            if ev_item is not None and ev_item != item_id:
                return True
        if ev_item == item_id and ev_ts > cutoff:
            if kind == "mail_settlement" and aid is None:
                continue
            if kind not in allowed_active_kinds:
                return True
            if aid is None or aid not in baseline_ids:
                return True
    return False


def _verify_contiguous_no_creation_witness(
    db, cfg, resolution, item_id, baseline_ids, baseline_active_aids, *,
    latest_oa_at, cutoff, witness_at, witness_snap, now,
):
    """Require an anchored, gap-free native journal through witness_at with zero same-item creations or ambiguity."""
    baseline_row = db.execute(
        """SELECT payload FROM personal_history WHERE source='capture' AND observed_at<=?
            ORDER BY observed_at DESC LIMIT 1""",
        (cutoff,),
    ).fetchone()
    if baseline_row is None:
        return False
    try:
        before = json.loads(baseline_row["payload"])
    except (TypeError, ValueError):
        return False
    if not isinstance(before, dict):
        return False
    low = _strict_int(before.get("auctionSeq"), minimum=1)
    if low is None:
        return False

    short_names = resolution.short_names
    if not short_names or not baseline_active_aids:
        return False
    canon_realm = resolution.canonical.partition("-")[2]
    house = cfg["house"]

    captures = db.execute(
        """SELECT payload FROM personal_history WHERE source='capture' AND observed_at=?
             UNION SELECT payload FROM personal WHERE source='capture' AND observed_at=?""",
        (witness_snap["obs_at"], witness_snap["obs_at"]),
    ).fetchall()
    if not captures:
        return False

    allowed_active_kinds = {"disappeared", "appeared", "sold_status"}
    disqualifying_baseline_kinds = {
        "cancelled_signal", "disappeared_after_cancel", "price_change", "created_signal",
        "purchase_succeeded", "commodity_purchase_succeeded", "buyer_mail_arrival",
    }

    verified_journal = False
    for row in captures:
        try:
            after = json.loads(row["payload"])
        except (TypeError, ValueError):
            return False
        ok_entry, entry, _ = _extract_owned_auction_entry(
            after, short_names, house, canon_realm, item_id,
            observed_at=witness_snap["obs_at"], require_complete=True,
        )
        if not ok_entry:
            return False
        if entry is None or entry["at"] != witness_at or entry["rows"] != witness_snap["rows"]:
            continue
        created = _continuous_auction_creations(
            before, after, cutoff, witness_at, resolution, house, item_id, baseline_ids,
        )
        if created is None:
            return False
        if any(proof[0] == item_id or aid in baseline_ids for aid, proof in created.items()):
            return False

        raw_events = after.get("auctionEvents") or {}
        for ev in raw_events.values():
            if not isinstance(ev, dict) or ev.get("seq", 0) <= low:
                continue
            if ev.get("house") != house or ev.get("character") not in short_names:
                continue
            ev_at = ev.get("at")
            if type(ev_at) is not int or ev_at > witness_at:
                continue
            kind = ev.get("kind")
            aid = ev.get("auctionID")
            ev_item = ev.get("item")
            if aid in baseline_active_aids and ev_at > latest_oa_at:
                if kind not in allowed_active_kinds or (ev_item is not None and ev_item != item_id):
                    return False
            if aid in baseline_ids and ev_at > latest_oa_at and kind in disqualifying_baseline_kinds:
                return False
            if ev_item == item_id and ev_at > cutoff:
                if kind == "mail_settlement" and aid is None:
                    continue
                if kind not in allowed_active_kinds or aid is None or aid not in baseline_ids:
                    return False
        verified_journal = True

    if not verified_journal:
        return False

    return not _has_ambiguous_events_through_witness(
        db, cfg, resolution, item_id, baseline_ids, baseline_active_aids,
        latest_oa_at=latest_oa_at, cutoff=cutoff, witness_at=witness_at, now=now,
    )


def _post_settlement_active_to_unmatured_sold_conserved(
    unit_price, baseline_active_rows, baseline_rows, baseline_ids, latest_oa_at, post_snapshots, *,
    db, cfg, resolution, item_id, cutoff, earliest_post_listing, settle_ts, event_obs, now,
):
    """Prove same-price baseline active lots split exclusively into continuously conserved, strictly unmatured sold rows."""
    if not baseline_active_rows or not post_snapshots:
        return False
    if earliest_post_listing is not None and settle_ts >= earliest_post_listing:
        return False

    orig_active = {}
    for aid, up, qty, ends_at in baseline_active_rows:
        if up != unit_price or aid not in baseline_ids or aid in orig_active:
            return False
        orig_active[aid] = (qty, ends_at)

    cur_active = dict(orig_active)
    pre_sold = [
        (aid, qty, ends_at)
        for aid, up, qty, status, ends_at in baseline_rows
        if status == 1 and up == unit_price and aid in baseline_ids
    ]
    spawned_sold = []
    disappeared_pre_sold = []
    prev_oa_at = latest_oa_at
    baseline_active_aids = set(orig_active)

    for oa_at in sorted(post_snapshots):
        if oa_at <= prev_oa_at:
            return False
        if earliest_post_listing is not None and oa_at >= earliest_post_listing:
            return False
        snap = post_snapshots[oa_at]
        snap_active = {}
        snap_sold = []
        for aid, r_up, qty, status, ends_at in snap["rows"]:
            if r_up != unit_price:
                continue
            if aid not in baseline_ids:
                return False
            if status == 0:
                if aid in snap_active or aid not in cur_active:
                    return False
                snap_active[aid] = (qty, ends_at)
            else:
                snap_sold.append((aid, qty, ends_at))

        used_sold = [False] * len(snap_sold)
        next_pre_sold = []
        for p_aid, p_qty, p_orig_ends in pre_sold:
            best_j = _match_sold_chunk_index(p_aid, p_qty, p_orig_ends, snap_sold, used_sold)
            if best_j is not None:
                used_sold[best_j] = True
                # Preserve immutable first-observed ends_at to prevent cumulative per-hop drift.
                next_pre_sold.append((p_aid, p_qty, p_orig_ends))
            else:
                if p_orig_ends > oa_at + SOLD_CHUNK_MATCH_TOLERANCE_SECONDS:
                    return False
                disappeared_pre_sold.append((p_aid, p_qty, p_orig_ends))

        next_spawned_sold = []
        for s_aid, s_qty, s_orig_ends in spawned_sold:
            best_j = _match_sold_chunk_index(s_aid, s_qty, s_orig_ends, snap_sold, used_sold)
            if best_j is None:
                return False
            used_sold[best_j] = True
            next_spawned_sold.append((s_aid, s_qty, s_orig_ends))

        new_sold_by_aid = {}
        for j, (c_aid, c_qty, c_ends) in enumerate(snap_sold):
            if used_sold[j]:
                continue
            if any(
                d_aid == c_aid and d_qty == c_qty
                and abs(d_ends - c_ends) <= SOLD_CHUNK_MATCH_TOLERANCE_SECONDS
                for d_aid, d_qty, d_ends in disappeared_pre_sold
            ):
                return False
            if not (
                prev_oa_at + MIN_SOLD_CHUNK_DELIVERY_SECONDS
                <= c_ends
                <= oa_at + MAX_SOLD_CHUNK_DELIVERY_SECONDS
            ):
                return False
            if (c_ends <= settle_ts + SALE_MATURATION_CLOCK_SLACK_SECONDS
                    or c_ends <= oa_at + SOLD_CHUNK_MATCH_TOLERANCE_SECONDS):
                return False
            if c_aid not in cur_active:
                return False
            new_sold_by_aid.setdefault(c_aid, []).append((c_qty, c_ends))
            next_spawned_sold.append((c_aid, c_qty, c_ends))

        next_active = {}
        for aid, (prev_qty, orig_ends) in cur_active.items():
            if aid in snap_active:
                cur_qty, cur_ends = snap_active[aid]
                if cur_qty > prev_qty or abs(cur_ends - orig_ends) > SOLD_CHUNK_MATCH_TOLERANCE_SECONDS:
                    return False
                delta = prev_qty - cur_qty
                next_active[aid] = (cur_qty, orig_ends)
            else:
                delta = prev_qty
            matched_qty = sum(q for q, _ in new_sold_by_aid.get(aid, ()))
            if matched_qty != delta:
                return False

        for aid, (orig_qty, _) in orig_active.items():
            rem_active = next_active[aid][0] if aid in next_active else 0
            rem_spawned = sum(q for s_aid, q, _ in next_spawned_sold if s_aid == aid)
            if rem_active + rem_spawned != orig_qty:
                return False

        cur_active = next_active
        pre_sold = next_pre_sold
        spawned_sold = next_spawned_sold
        prev_oa_at = oa_at

        if (oa_at > settle_ts + CLOCK_SKEW_TOLERANCE_SECONDS
                and oa_at <= now
                and snap["obs_at"] >= event_obs
                and spawned_sold
                and all(
                    s_orig_ends > settle_ts + SALE_MATURATION_CLOCK_SLACK_SECONDS
                    and s_orig_ends > oa_at + SOLD_CHUNK_MATCH_TOLERANCE_SECONDS
                    for _, _, s_orig_ends in spawned_sold
                )):
            return _verify_contiguous_no_creation_witness(
                db, cfg, resolution, item_id, baseline_ids, baseline_active_aids,
                latest_oa_at=latest_oa_at, cutoff=cutoff, witness_at=oa_at,
                witness_snap=snap, now=now,
            )

    return False


def _earliest_post_claim_listing_ts(db, cfg, claim, persisted, account, ledger_rows, resolution, now,
                                    *, reconciled_receipts=None):
    """Return earliest timestamp in (cutoff, now] of any post-claim listing/posting activity."""
    cutoff = persisted["inventory_observed_at"]
    item_id = persisted["item"]
    house = cfg["house"]
    baseline_ids = persisted.get("baseline_auction_ids") or ()
    short_names = resolution.short_names
    canon_realm = resolution.canonical.split("-", 1)[1] if "-" in resolution.canonical else None
    earliest = None

    def consider(stamp):
        nonlocal earliest
        if type(stamp) is int and cutoff < stamp <= now:
            if earliest is None or stamp < earliest:
                earliest = stamp

    for row in ledger_rows:
        if row["kind"] == "deposit":
            consider(row["ts"])

    receipts = (
        craft_claim_posting_receipts(db, claim["id"], persisted["ticket_key"])
        if reconciled_receipts is None
        else reconciled_receipts
    )
    for rec in receipts:
        consider(rec.get("posted_at"))

    placeholders = ",".join("?" for _ in short_names)
    ev_rows = db.execute(
        f"""SELECT event_ts, kind, auction_id FROM personal_auction_events
             WHERE character IN ({placeholders}) AND house=? AND item=?
               AND event_ts>? AND event_ts<=? AND observed_at<=?""",
        (*short_names, house, item_id, cutoff, now, now),
    ).fetchall()
    for ev in ev_rows:
        kind = ev["kind"]
        aid = ev["auction_id"]
        if kind == "created_signal":
            consider(ev["event_ts"])
        elif aid is not None and aid not in baseline_ids:
            consider(ev["event_ts"])
        elif aid is None and kind in ("appeared", "sold_status", "disappeared"):
            consider(ev["event_ts"])

    post_caps = list(
        db.execute(
            """SELECT observed_at, payload FROM personal_history
                WHERE source='capture' AND observed_at>? AND observed_at<=?
                ORDER BY observed_at ASC""",
            (cutoff, now),
        ).fetchall()
    )
    cur_cap = db.execute(
        """SELECT observed_at, payload FROM personal
            WHERE source='capture' AND observed_at>? AND observed_at<=?""",
        (cutoff, now),
    ).fetchone()
    if cur_cap is not None:
        post_caps.append(cur_cap)
    for row in post_caps:
        try:
            payload = json.loads(row["payload"])
        except (TypeError, ValueError):
            consider(row["observed_at"])
            continue
        ok, entry, _ = _extract_owned_auction_entry(
            payload, short_names, house, canon_realm, item_id,
            observed_at=row["observed_at"], require_complete=False,
        )
        if not ok:
            consider(row["observed_at"])
            continue
        if entry is not None and cutoff < entry["at"] <= now:
            if any(aid not in baseline_ids for aid, _, _, _, _ in entry["rows"]):
                consider(entry["at"])

    _, resolved_snap = resolve_auctions_by_char(account, cfg, now, market_key="f")
    if isinstance(resolved_snap, dict):
        snap_at = resolved_snap.get("at")
        if type(snap_at) is int and cutoff < snap_at <= now:
            for a_row in vals(resolved_snap.get("rows")):
                if table_get(a_row, 1) != item_id:
                    continue
                aid = table_get(a_row, 6)
                if type(aid) is not int or aid <= 0 or aid not in baseline_ids:
                    consider(snap_at)
                    break

    return earliest


def _is_corroborated_sold_reload_blip(event, created_info, appeared_rows, through, used_reappear_seqs):
    """Allow a disappeared_after_cancel event only if it was an already-sold row that reappeared identically within 1s."""
    if event.get("status") != 1:
        return False
    ev_item = _strict_int(event.get("item"), minimum=1)
    ev_qty = _strict_int(event.get("quantity"), minimum=1)
    ev_up = _strict_int(event.get("unitPrice"), minimum=1)
    ev_ends = _strict_int(event.get("endsAt"), minimum=1)
    if None in (ev_item, ev_qty, ev_up, ev_ends):
        return False
    if ev_item != created_info[0] or ev_up != created_info[2]:
        return False
    for row in appeared_rows:
        seq = row["seq"]
        if seq in used_reappear_seqs or seq <= event["seq"]:
            continue
        if not (0 <= row["at"] - event["at"] <= 1 and row["at"] <= through):
            continue
        if (row.get("status") == 1 and row.get("item") == ev_item
                and row.get("quantity") == ev_qty and row.get("unitPrice") == ev_up):
            r_ends = _strict_int(row.get("endsAt"), minimum=1)
            if r_ends is not None and abs(r_ends - ev_ends) <= SOLD_CHUNK_MATCH_TOLERANCE_SECONDS:
                used_reappear_seqs.add(seq)
                return True
    return False


def _continuous_auction_creations(before, after, cutoff, through, resolution, house, item, baseline_ids):
    """Identify all faction auction creations in a contiguous native event stream."""
    if not isinstance(before, dict) or not isinstance(after, dict):
        return None
    low = _strict_int(before.get("auctionSeq"), minimum=1)
    high = _strict_int(after.get("auctionSeq"), minimum=1)
    epoch = _strict_int(before.get("telemetryEpoch"), minimum=1)
    if low is None or high is None or epoch is None or after.get("telemetryEpoch") != epoch or high < low:
        return None
    old_raw = before.get("auctionEvents")
    raw = after.get("auctionEvents")
    if not isinstance(old_raw, dict) or not isinstance(raw, dict):
        return None
    anchors = [row for row in old_raw.values() if isinstance(row, dict) and row.get("seq") == low]
    if (len(anchors) != 1 or anchors[0].get("epoch") != epoch
            or type(anchors[0].get("at")) is not int or anchors[0]["at"] > cutoff):
        return None
    events = []
    for event in raw.values():
        if not isinstance(event, dict) or type(event.get("seq")) is not int:
            return None
        if event["seq"] > low:
            events.append(event)
    events.sort(key=lambda event: event["seq"])
    if len(events) != high - low or any(
        event["seq"] != expected or event.get("epoch") != epoch or type(event.get("at")) is not int
        for expected, event in enumerate(events, low + 1)
    ) or any(right["at"] < left["at"] for left, right in zip(events, events[1:])):
        return None
    if [row for row in raw.values() if row.get("seq") == low] != anchors:
        return None
    if events and events[0]["at"] < anchors[0]["at"]:
        return None
    if any(
        event.get("kind") == "created_signal" and cutoff <= event["at"] <= through
        and (type(event.get("house")) is not int
             or not isinstance(event.get("character"), str) or not event["character"])
        for event in events
    ):
        return None

    realm = resolution.canonical.partition("-")[2]
    own = [event for event in events if event.get("house") == house
           and event.get("character") in resolution.short_names]
    if any(event.get("realm") != realm for event in own):
        return None
    appeared = {}
    for event in own:
        if event.get("kind") == "appeared" and event.get("market") == "faction":
            aid = _strict_int(event.get("auctionID"), minimum=1)
            if aid is None:
                return None
            appeared.setdefault(aid, []).append(event)

    created = {}
    for event in own:
        if event.get("kind") != "created_signal" or event["at"] < cutoff or event["at"] > through:
            continue
        if event["at"] == cutoff:
            return None
        aid = _strict_int(event.get("auctionID"), minimum=1)
        if aid is None or aid in created or event.get("market") not in {"faction", "neutral"}:
            return None
        if event["market"] == "neutral":
            continue
        offer = next((row for row in appeared.get(aid, ()) if row["seq"] > event["seq"]
                      and 0 <= row["at"] - event["at"] <= 1
                      and row["at"] <= through), None)
        if offer is None or any(_strict_int(offer.get(field), minimum=1) is None
                                for field in ("item", "quantity", "unitPrice")):
            return None
        has_instant_fill_signal = any(
            row.get("kind") == "cancelled_signal" and row.get("auctionID") == aid
            and event["seq"] < row["seq"] < offer["seq"]
            for row in own
        )
        created[aid] = (
            offer["item"], offer["quantity"], offer["unitPrice"],
            event["at"], offer["at"], has_instant_fill_signal,
        )
    if any(
        event.get("item") == item and cutoff < event["at"] <= through
        for aid, rows in appeared.items() if aid not in baseline_ids and aid not in created for event in rows
    ):
        return None
    used_reappear_seqs = set()
    for event in own:
        if not (cutoff < event["at"] <= through):
            continue
        aid = event.get("auctionID")
        if aid not in created:
            continue
        kind = event.get("kind")
        if kind == "price_change":
            return None
        if kind == "disappeared_after_cancel":
            if not _is_corroborated_sold_reload_blip(
                event, created[aid], appeared.get(aid, ()), through, used_reappear_seqs,
            ):
                return None
    return created


def _sold_chunks_visible_until_maturity(chunks, snapshots, observed_at, settled):
    for at, snap in snapshots.items():
        if not observed_at < at < settled:
            continue
        current = [row for row in snap["rows"] if row[3] == 1]
        for chunk in chunks:
            if chunk[4] <= at + SOLD_CHUNK_MATCH_TOLERANCE_SECONDS:
                continue
            match = next((index for index, row in enumerate(current) if row[:4] == chunk[:4]
                          and abs(row[4] - chunk[4]) <= SOLD_CHUNK_MATCH_TOLERANCE_SECONDS), None)
            if match is None:
                return False
            current.pop(match)
    return True


def _match_deposits_to_creations(posts, posts_for_item):
    """Require an exact 1-to-1 bijection between deposit ledger rows and created auctions."""
    if not posts or len(posts) != len(posts_for_item):
        return False
    creation_list = sorted(posts_for_item.items(), key=lambda kv: (kv[1][3], kv[1][4], kv[1][1], kv[0]))
    adj = []
    for post in posts:
        p_ts = post["ts"]
        p_qty = int(post["qty"])
        edges = [
            j for j, (_, proof) in enumerate(creation_list)
            if proof[1] == p_qty and proof[3] <= p_ts <= proof[4]
        ]
        if not edges:
            return False
        adj.append(edges)
    match_right = [-1] * len(creation_list)

    def augment(left_idx, seen):
        for right_idx in adj[left_idx]:
            if seen[right_idx]:
                continue
            seen[right_idx] = True
            if match_right[right_idx] == -1 or augment(match_right[right_idx], seen):
                match_right[right_idx] = left_idx
                return True
        return False

    for i in range(len(posts)):
        if not augment(i, [False] * len(creation_list)):
            return False
    return True


def _init_baseline_price_tracker(unit_price, baseline_active_rows, latest_rows, baseline_ids, latest_oa_at):
    """Initialize a monotonic per-price baseline active-to-sold tracker with immutable expiry anchors."""
    if not baseline_active_rows:
        return None
    prev_active = {}
    for aid, up, qty, ends_at in baseline_active_rows:
        if up != unit_price or aid not in baseline_ids or aid in prev_active:
            return None
        prev_active[aid] = (qty, ends_at)
    prev_sold = [
        (aid, qty, ends_at)
        for aid, up, qty, status, ends_at in latest_rows
        if status == 1 and up == unit_price and aid in baseline_ids
    ]
    return {
        "unit_price": unit_price,
        "prev_active": prev_active,
        "prev_sold": prev_sold,
        "prev_oa_at": latest_oa_at,
        "disappeared_sold": [],
    }


def _advance_baseline_price_tracker(tracker, baseline_ids, ordered_post_times, post_snapshots, *,
                                    max_settle_ts, witness_at, allowed_post_claim_aids=()):
    """Verify chronological baseline active-to-sold conservation through witness_at with immutable expiry anchors."""
    up = tracker["unit_price"]
    new_pool_chunks = []
    for oa_at in ordered_post_times:
        if oa_at > witness_at:
            break
        rows = post_snapshots[oa_at]["rows"]
        cur_active = {}
        cur_sold = []
        for aid, r_up, qty, status, ends_at in rows:
            if r_up != up:
                continue
            if aid not in baseline_ids:
                if aid in allowed_post_claim_aids:
                    continue
                return False, []
            if status == 0:
                if aid in cur_active or aid not in tracker["prev_active"]:
                    return False, []
                cur_active[aid] = (qty, ends_at)
            else:
                cur_sold.append((aid, qty, ends_at))

        prev_sold = tracker["prev_sold"]
        used_cur = [False] * len(cur_sold)
        next_sold = []
        for p_aid, p_qty, p_orig_ends in prev_sold:
            best_j = _match_sold_chunk_index(p_aid, p_qty, p_orig_ends, cur_sold, used_cur)
            if best_j is not None:
                used_cur[best_j] = True
                # Preserve immutable first-observed ends_at to prevent cumulative per-hop drift.
                next_sold.append((p_aid, p_qty, p_orig_ends))
            else:
                if p_orig_ends > oa_at + SOLD_CHUNK_MATCH_TOLERANCE_SECONDS:
                    return False, []
                tracker["disappeared_sold"].append((p_aid, p_qty, p_orig_ends))

        new_sold_by_aid = {}
        for j, (c_aid, c_qty, c_ends) in enumerate(cur_sold):
            if used_cur[j]:
                continue
            if any(
                d_aid == c_aid and d_qty == c_qty
                and abs(d_ends - c_ends) <= SOLD_CHUNK_MATCH_TOLERANCE_SECONDS
                for d_aid, d_qty, d_ends in tracker["disappeared_sold"]
            ):
                return False, []
            if not (tracker["prev_oa_at"] - SOLD_CHUNK_MATCH_TOLERANCE_SECONDS < c_ends
                    <= oa_at + MAX_SOLD_CHUNK_DELIVERY_SECONDS):
                return False, []
            if c_aid not in tracker["prev_active"]:
                return False, []
            new_sold_by_aid.setdefault(c_aid, []).append((c_qty, c_ends))
            next_sold.append((c_aid, c_qty, c_ends))

        next_active = {}
        pre_settlement = oa_at <= max_settle_ts + SALE_MATURATION_CLOCK_SLACK_SECONDS
        for aid, (prev_qty, orig_ends) in tracker["prev_active"].items():
            if aid in cur_active:
                cur_qty, cur_ends = cur_active[aid]
                # Compare against immutable claim-baseline ends_at (no cumulative per-hop drift).
                if cur_qty > prev_qty or abs(cur_ends - orig_ends) > SOLD_CHUNK_MATCH_TOLERANCE_SECONDS:
                    return False, []
                delta = prev_qty - cur_qty
                next_active[aid] = (cur_qty, orig_ends)
            else:
                delta = prev_qty
            matched_new = new_sold_by_aid.get(aid, ())
            matched_qty = sum(q for q, _ in matched_new)
            if pre_settlement:
                if matched_qty != delta:
                    return False, []
                for q, ends_at in matched_new:
                    new_pool_chunks.append({
                        "auction_id": aid,
                        "unit_price": up,
                        "quantity": q,
                        "remaining_qty": q,
                        "ends_at": ends_at,
                    })
            elif matched_qty > delta:
                return False, []

        tracker["prev_active"] = next_active
        tracker["prev_sold"] = next_sold
        tracker["prev_oa_at"] = oa_at

    return True, new_pool_chunks


def _resolve_creation_lot_rows(proof, aid_rows):
    """Verify initial/witness conservation for one created auction (exact or instant-partial-fill split)."""
    if not aid_rows or sum(r[3] == 0 for r in aid_rows) > 1:
        return None
    witness_qty = sum(r[2] for r in aid_rows)
    offer_qty = proof[1]
    if witness_qty == offer_qty:
        return offer_qty
    if witness_qty > offer_qty and proof[5]:
        # Capture.lua keys its diff map by auctionID, so an instant same-second partial fill
        # between created_signal and appeared can leave appeared.quantity below total posted qty
        # while immutable ownedAuctions preserves all split rows (status=1 instant fill + remainder).
        active_qty = sum(r[2] for r in aid_rows if r[3] == 0)
        instant_sold_qty = sum(
            r[2] for r in aid_rows
            if r[3] == 1
            and proof[3] + 3600 - SOLD_CHUNK_MATCH_TOLERANCE_SECONDS
            <= r[4]
            <= proof[4] + 3600 + SOLD_CHUNK_MATCH_TOLERANCE_SECONDS
        )
        if active_qty <= offer_qty and instant_sold_qty >= witness_qty - offer_qty:
            return witness_qty
    return None


def _track_post_claim_sale_price_lots(sale_price_posts, ordered_post_times, post_snapshots, *,
                                      max_settled, witness_at):
    """Chronologically verify conservation and maturation of post-claim lots at corroborated sale prices."""
    trackers = {}
    resolved_posts = {}
    pool_chunks = []
    prev_oa_at = None

    for oa_at in ordered_post_times:
        if oa_at > witness_at:
            break
        rows_by_aid = {}
        for row in post_snapshots[oa_at]["rows"]:
            r_aid, r_up = row[0], row[1]
            if r_aid not in sale_price_posts:
                continue
            if r_up != sale_price_posts[r_aid][2]:
                return False, {}, []
            rows_by_aid.setdefault(r_aid, []).append(row)

        for aid, proof in sale_price_posts.items():
            _, offer_qty, post_up, created_at, appeared_at, has_instant_fill = proof
            aid_rows = rows_by_aid.get(aid, ())
            if aid not in trackers:
                if oa_at < created_at:
                    if aid_rows:
                        return False, {}, []
                    continue
                if oa_at < appeared_at and not aid_rows:
                    continue
                resolved_qty = _resolve_creation_lot_rows(proof, aid_rows)
                if resolved_qty is None:
                    return False, {}, []
                active_rows = [r for r in aid_rows if r[3] == 0]
                sold_rows = [r for r in aid_rows if r[3] == 1]
                for _, _, s_qty, _, s_ends in sold_rows:
                    if not (created_at + MIN_SOLD_CHUNK_DELIVERY_SECONDS
                            <= s_ends <= oa_at + MAX_SOLD_CHUNK_DELIVERY_SECONDS):
                        return False, {}, []
                    pool_chunks.append({
                        "auction_id": aid,
                        "unit_price": post_up,
                        "quantity": s_qty,
                        "remaining_qty": s_qty,
                        "ends_at": s_ends,
                        "origin": "post_claim",
                    })
                resolved_posts[aid] = (proof[0], resolved_qty, post_up, created_at, appeared_at, has_instant_fill)
                trackers[aid] = {
                    "active": (active_rows[0][2], active_rows[0][4]) if active_rows else None,
                    "sold": [(r[2], r[4]) for r in sold_rows],
                    "disappeared_sold": [],
                }
                continue

            tr = trackers[aid]
            cur_active_rows = [r for r in aid_rows if r[3] == 0]
            if len(cur_active_rows) > 1:
                return False, {}, []
            cur_sold = [(aid, r[2], r[4]) for r in aid_rows if r[3] == 1]

            used_cur = [False] * len(cur_sold)
            next_sold = []
            for s_qty, s_orig_ends in tr["sold"]:
                best_j = _match_sold_chunk_index(aid, s_qty, s_orig_ends, cur_sold, used_cur)
                if best_j is not None:
                    used_cur[best_j] = True
                    # Preserve immutable first-observed ends_at to prevent cumulative per-hop drift.
                    next_sold.append((s_qty, s_orig_ends))
                else:
                    if s_orig_ends > oa_at + SOLD_CHUNK_MATCH_TOLERANCE_SECONDS:
                        return False, {}, []
                    tr["disappeared_sold"].append((s_qty, s_orig_ends))

            new_sold_qty = 0
            for j, (_, c_qty, c_ends) in enumerate(cur_sold):
                if used_cur[j]:
                    continue
                if any(
                    d_qty == c_qty and abs(d_ends - c_ends) <= SOLD_CHUNK_MATCH_TOLERANCE_SECONDS
                    for d_qty, d_ends in tr["disappeared_sold"]
                ):
                    return False, {}, []
                if tr["active"] is None:
                    return False, {}, []
                if not (prev_oa_at + MIN_SOLD_CHUNK_DELIVERY_SECONDS
                        <= c_ends <= oa_at + MAX_SOLD_CHUNK_DELIVERY_SECONDS):
                    return False, {}, []
                new_sold_qty += c_qty
                next_sold.append((c_qty, c_ends))
                pool_chunks.append({
                    "auction_id": aid,
                    "unit_price": post_up,
                    "quantity": c_qty,
                    "remaining_qty": c_qty,
                    "ends_at": c_ends,
                    "origin": "post_claim",
                })

            prev_active = tr["active"]
            if cur_active_rows:
                if prev_active is None:
                    return False, {}, []
                cur_qty, cur_ends = cur_active_rows[0][2], cur_active_rows[0][4]
                prev_qty, orig_ends = prev_active
                if cur_qty > prev_qty or abs(cur_ends - orig_ends) > SOLD_CHUNK_MATCH_TOLERANCE_SECONDS:
                    return False, {}, []
                delta = prev_qty - cur_qty
                next_active = (cur_qty, orig_ends)
            elif prev_active is None:
                delta = 0
                orig_ends = None
                next_active = None
            else:
                delta, orig_ends = prev_active
                next_active = None

            strict_conservation = (
                oa_at <= max_settled + SALE_MATURATION_CLOCK_SLACK_SECONDS
                or orig_ends is None
                or orig_ends > oa_at + SOLD_CHUNK_MATCH_TOLERANCE_SECONDS
            )
            if strict_conservation:
                if new_sold_qty != delta:
                    return False, {}, []
            elif new_sold_qty > delta:
                return False, {}, []

            tr["active"] = next_active
            tr["sold"] = next_sold

        prev_oa_at = oa_at

    if len(resolved_posts) != len(sale_price_posts):
        return False, {}, []
    return True, resolved_posts, pool_chunks


def _late_pre_claim_sales_proven(db, cfg, persisted, resolution, cap, corroborated_sales, ledger_rows, now,
                                 *, counts_out=None):
    """Prove all post-claim creations are 1:1 deposit-matched/conserved and all late sales are covered."""
    cutoff = persisted["inventory_observed_at"]
    posts = []
    for row in ledger_rows:
        if row["kind"] != "deposit":
            continue
        qty = row["qty"]
        amt = row["amount"]
        if (type(qty) not in (int, float) or not math.isfinite(qty) or qty <= 0 or int(qty) != qty
                or type(amt) not in (int, float) or not math.isfinite(amt) or amt <= 0 or int(amt) != amt
                or type(row["ts"]) is not int or not (cutoff < row["ts"] <= now)
                or row["quality"] != "recorded" or row["market"] != "f"):
            return False
        posts.append(row)
    if not posts:
        return False

    baseline = db.execute(
        """SELECT payload FROM personal_history WHERE source='capture' AND observed_at<=?
            ORDER BY observed_at DESC LIMIT 1""", (cutoff,),
    ).fetchone()
    if baseline is None:
        return False
    try:
        before = json.loads(baseline["payload"])
    except (TypeError, ValueError):
        return False

    ok, snapshots, _ = _load_post_claim_owned_snapshots(
        db, cfg, persisted, resolution, cap["pre_snapshots_by_at"], cap["latest_oa_at"], now,
    )
    if not ok or not snapshots:
        return False

    ordered_post_times = sorted(snapshots)
    sale_prices = {s["unit_price"] for s in corroborated_sales}
    max_settled_by_price = {}
    max_settled = 0
    max_event_obs = 0
    for s in corroborated_sales:
        settle_ts = max(s["sale_ts"], s["event_ts"])
        up = s["unit_price"]
        if up not in max_settled_by_price or settle_ts > max_settled_by_price[up]:
            max_settled_by_price[up] = settle_ts
        if settle_ts > max_settled:
            max_settled = settle_ts
        if s["event_obs"] > max_event_obs:
            max_event_obs = s["event_obs"]

    ids = persisted["baseline_auction_ids"]
    item_id = persisted["item"]
    canon_realm = resolution.canonical.partition("-")[2]
    witness_at = None
    witness_posts_for_item = {}
    witness_sale_price_aids = set()
    post_claim_pool_chunks = []
    for at in ordered_post_times:
        snap = snapshots[at]
        if at <= max_settled + CLOCK_SKEW_TOLERANCE_SECONDS or at > now or snap["obs_at"] < max_event_obs:
            continue
        captures = db.execute(
            """SELECT payload FROM personal_history WHERE source='capture' AND observed_at=?
                 UNION SELECT payload FROM personal WHERE source='capture' AND observed_at=?""",
            (snap["obs_at"], snap["obs_at"]),
        )
        for row in captures:
            try:
                after = json.loads(row["payload"])
            except (TypeError, ValueError):
                continue
            ok_entry, entry, _ = _extract_owned_auction_entry(
                after, resolution.short_names, cfg["house"], canon_realm,
                item_id, observed_at=snap["obs_at"],
            )
            if not ok_entry or entry is None or entry["at"] != at or entry["rows"] != snap["rows"]:
                continue
            created = _continuous_auction_creations(
                before, after, cutoff, at, resolution, cfg["house"], item_id, ids,
            )
            if created is None:
                continue
            posts_through_at = [p for p in posts if p["ts"] <= at]
            posts_for_item = {aid: proof for aid, proof in created.items() if proof[0] == item_id}
            if not posts_for_item or len(posts_through_at) != len(posts_for_item):
                continue
            if any(aid in ids for aid in posts_for_item):
                continue
            sale_price_posts = {aid: proof for aid, proof in posts_for_item.items() if proof[2] in sale_prices}
            non_sale_price_posts = {aid: proof for aid, proof in posts_for_item.items() if proof[2] not in sale_prices}
            new_rows = [r for r in snap["rows"] if r[0] not in ids]
            non_sale_by_aid = {}
            rows_ok = True
            for r in new_rows:
                r_aid, r_up, _, r_status, r_ends = r
                proof = posts_for_item.get(r_aid)
                if proof is None or r_up != proof[2]:
                    rows_ok = False
                    break
                if r_aid in non_sale_price_posts:
                    if r_status == 1 and r_ends <= max_settled + SALE_MATURATION_CLOCK_SLACK_SECONDS:
                        rows_ok = False
                        break
                    non_sale_by_aid.setdefault(r_aid, []).append(r)
            if not rows_ok:
                continue
            resolved_posts_for_item = {}
            conserved_all = True
            for aid, proof in non_sale_price_posts.items():
                resolved_qty = _resolve_creation_lot_rows(proof, non_sale_by_aid.get(aid, ()))
                if resolved_qty is None:
                    conserved_all = False
                    break
                resolved_posts_for_item[aid] = (proof[0], resolved_qty, proof[2], proof[3], proof[4], proof[5])
            if not conserved_all:
                continue
            # Belt-and-suspenders: ensure no snapshot through candidate witness exposes any unknown non-baseline row.
            for oa_at in ordered_post_times:
                if oa_at > at:
                    break
                for r_aid, r_up, _, _, _ in snapshots[oa_at]["rows"]:
                    if r_aid not in ids and (r_aid not in posts_for_item or r_up != posts_for_item[r_aid][2]):
                        conserved_all = False
                        break
                if not conserved_all:
                    break
            if not conserved_all:
                continue
            candidate_post_pool = []
            if sale_price_posts:
                ok_post_track, resolved_sale_posts, candidate_post_pool = _track_post_claim_sale_price_lots(
                    sale_price_posts, ordered_post_times, snapshots,
                    max_settled=max_settled, witness_at=at,
                )
                if not ok_post_track:
                    continue
                resolved_posts_for_item.update(resolved_sale_posts)
            if len(resolved_posts_for_item) == len(posts_for_item) and _match_deposits_to_creations(
                posts_through_at, resolved_posts_for_item,
            ):
                witness_at = at
                witness_posts_for_item = posts_for_item
                witness_sale_price_aids = set(sale_price_posts)
                post_claim_pool_chunks = candidate_post_pool
                break
        if witness_at is not None:
            break

    if witness_at is None:
        return False

    # Belt-and-suspenders: ensure no snapshot through witness_at exposes any non-baseline unverified row.
    for oa_at in ordered_post_times:
        if oa_at > witness_at:
            break
        for aid, r_up, _, _, _ in snapshots[oa_at]["rows"]:
            if aid not in ids and (aid not in witness_posts_for_item or r_up != witness_posts_for_item[aid][2]):
                return False

    # Build matured capacity from verified pre-claim pool, chronological baseline active-to-sold tracking,
    # and verified post-claim sale-price lot tracking.
    by_price = {}
    for chunk in cap["pool"]:
        entry = dict(chunk)
        entry["origin"] = "pre_claim"
        by_price.setdefault(chunk["unit_price"], []).append(entry)

    active_prices = cap["active_prices"]
    active_by_price = cap["active_by_price"]
    latest_rows = cap["pre_snapshots_by_at"][cap["latest_oa_at"]]
    for up in sorted(sale_prices):
        if up in active_prices:
            tracker = _init_baseline_price_tracker(
                up, active_by_price.get(up, ()), latest_rows, ids, cap["latest_oa_at"],
            )
            if tracker is None:
                return False
            ok_track, new_chunks = _advance_baseline_price_tracker(
                tracker, ids, ordered_post_times, snapshots,
                max_settle_ts=max_settled_by_price[up],
                witness_at=witness_at,
                allowed_post_claim_aids=witness_sale_price_aids,
            )
            if not ok_track:
                return False
            for chunk in new_chunks:
                chunk["origin"] = "pre_claim"
            by_price.setdefault(up, []).extend(new_chunks)
        else:
            pool_tuples = [
                (c["auction_id"], c["unit_price"], c["quantity"], 1, c["ends_at"])
                for c in by_price.get(up, ())
            ]
            if not _sold_chunks_visible_until_maturity(
                pool_tuples, snapshots, cap["latest_oa_at"], max_settled_by_price[up],
            ):
                return False

    for chunk in post_claim_pool_chunks:
        by_price.setdefault(chunk["unit_price"], []).append(dict(chunk))

    for chunks in by_price.values():
        chunks.sort(key=lambda c: (c["ends_at"], 0 if c["origin"] == "pre_claim" else 1, c["auction_id"]))

    pre_units = 0
    post_units = 0
    pre_count = 0
    post_count = 0
    post_units_by_price = {}
    for sale in corroborated_sales:
        up = sale["unit_price"]
        qty = sale["qty"]
        settle_ts = max(sale["sale_ts"], sale["event_ts"])
        effective_ts = settle_ts + SALE_MATURATION_CLOCK_SLACK_SECONDS
        chunks = by_price.get(up, ())
        matured_available = sum(c["remaining_qty"] for c in chunks if c["ends_at"] <= effective_ts)
        if matured_available < qty:
            return False
        need = qty
        pre_taken = 0
        post_taken = 0
        for c in chunks:
            if c["ends_at"] > effective_ts or c["remaining_qty"] <= 0:
                continue
            take = min(need, c["remaining_qty"])
            c["remaining_qty"] -= take
            need -= take
            if c["origin"] == "post_claim":
                post_taken += take
            else:
                pre_taken += take
            if need == 0:
                break
        pre_units += pre_taken
        post_units += post_taken
        if post_taken > 0:
            post_units_by_price[up] = post_units_by_price.get(up, 0) + post_taken
        if pre_taken > 0:
            pre_count += 1
        if post_taken > 0:
            post_count += 1

    # Preserve same-price disjointness for pure pre-claim sales: a post-claim lot may share
    # a sale price only when at least one sale at that price is genuinely attributed to post-claim lots.
    sale_price_post_prices = {
        witness_posts_for_item[aid][2] for aid in witness_sale_price_aids
    }
    if any(post_units_by_price.get(up, 0) == 0 for up in sale_price_post_prices):
        return False

    if counts_out is not None:
        counts_out["pre_units"] = pre_units
        counts_out["pre_count"] = pre_count
        counts_out["post_units"] = post_units
        counts_out["post_count"] = post_count

    return True


def attribute_pre_claim_sales(db, cfg, claim, persisted, account, ledger_rows, now, *, reconciled_receipts=None):
    """Fail-closed attribution of post-baseline sale ledger rows to pre-claim sold lots."""
    sale_rows = []
    for row in ledger_rows:
        kind = row["kind"]
        if kind == "sale":
            sale_rows.append(row)
        elif kind != "deposit":
            return {
                "valid": False,
                "attributed_sale_units": 0,
                "attributed_sale_count": 0,
                "error": f"Non-posting ledger event ({kind}) occurred for this item after claim baseline.",
            }

    if not sale_rows:
        return {
            "valid": True,
            "attributed_sale_units": 0,
            "attributed_sale_count": 0,
            "error": None,
        }

    def fail(msg):
        return {
            "valid": False,
            "attributed_sale_units": 0,
            "attributed_sale_count": 0,
            "error": f"Non-posting ledger event (sale) could not be attributed: {msg}",
        }

    resolution = resolve_character_identities(cfg, account)
    if not resolution.valid or not resolution.short_names:
        return fail(f"Character identity alias validation failed ({resolution.error}).")

    cutoff = persisted.get("inventory_observed_at")
    claimed_at = claim.get("claimed_at")
    baseline_ids = persisted.get("baseline_auction_ids")
    if type(cutoff) is not int or type(claimed_at) is not int or not (0 < cutoff <= claimed_at <= now):
        return fail("Claim baseline timestamps are invalid for pre-claim sale attribution.")
    if baseline_ids is None:
        return fail("Cannot attribute post-baseline sales without a claim-time auction baseline.")

    item_name = _expected_item_name(db, persisted)
    if not item_name:
        return fail("Cannot attribute post-baseline sales without a verified item name.")

    earliest_post_listing = _earliest_post_claim_listing_ts(
        db, cfg, claim, persisted, account, ledger_rows, resolution, now,
        reconciled_receipts=reconciled_receipts,
    )
    late_sale = earliest_post_listing is not None and any(
        type(row["ts"]) is int and row["ts"] >= earliest_post_listing for row in sale_rows
    )
    late_error = ("Post-baseline sale occurred at or after post-claim listing activity "
                  "and cannot be attributed exclusively to pre-claim sold lots.")
    if late_sale and (reconciled_receipts
                      or craft_claim_posting_receipts(db, claim["id"], persisted["ticket_key"])):
        return fail(late_error)

    parsed_sales = []
    for row in sorted(sale_rows, key=lambda r: (r["ts"] if type(r["ts"]) is int else 0, str(r.get("id") or ""))):
        r_ts = row["ts"]
        qty = row["qty"]
        amount = row["amount"]
        refund = row["refund"]
        if (row["quality"] != "recorded" or row["market"] not in (None, "f")
                or type(r_ts) is not int or not (cutoff < r_ts <= now)
                or type(qty) not in (int, float) or not math.isfinite(qty) or qty <= 0 or int(qty) != qty
                or type(amount) not in (int, float) or not math.isfinite(amount) or amount <= 0 or int(amount) != amount
                or type(refund) not in (int, float) or not math.isfinite(refund) or refund < 0 or int(refund) != refund):
            return fail("Post-baseline sale ledger record could not be validated cleanly.")
        payload_raw = row.get("payload")
        note_cut = None
        if isinstance(payload_raw, str) and payload_raw:
            try:
                payload_obj = json.loads(payload_raw)
            except ValueError:
                return fail("Post-baseline sale ledger payload is malformed JSON.")
            if not isinstance(payload_obj, dict):
                return fail("Post-baseline sale ledger payload is not an object.")
            p_name = payload_obj.get("name")
            if p_name is not None and p_name != item_name:
                return fail("Post-baseline sale ledger item name conflicts with claimed order item.")
            p_item = payload_obj.get("itemID")
            if p_item is not None and p_item != persisted["item"]:
                return fail("Post-baseline sale ledger itemID conflicts with claimed order item.")
            cut_ok, note_cut = _parse_ah_cut_note(payload_obj.get("note"))
            if not cut_ok:
                return fail("Post-baseline sale ledger AH cut note could not be parsed.")
        parsed_sales.append({
            "id": row.get("id"),
            "ts": r_ts,
            "qty": int(qty),
            "amount": int(amount),
            "refund": int(refund),
            "note_cut": note_cut,
        })

    # Corroborate every sale ledger row 1-to-1 against seller mail_settlement telemetry.
    placeholders = ",".join("?" for _ in resolution.short_names)
    ev_rows = db.execute(
        f"""SELECT id, event_ts, observed_at, seq, payload FROM personal_auction_events
             WHERE character IN ({placeholders}) AND house=? AND kind='mail_settlement'
               AND event_ts>? AND event_ts<=? AND observed_at<=?
             ORDER BY event_ts ASC, seq ASC, id ASC""",
        (*resolution.short_names, cfg["house"], cutoff, now, now),
    ).fetchall()
    invoices = []
    for ev in ev_rows:
        ev_ts = ev["event_ts"]
        ev_obs = ev["observed_at"]
        if type(ev_ts) is not int or type(ev_obs) is not int or ev_ts > ev_obs + CLOCK_SKEW_TOLERANCE_SECONDS:
            continue
        try:
            payload = json.loads(ev["payload"])
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, dict) or payload.get("itemName") != item_name:
            continue
        mail_key = payload.get("mailKey")
        subject = payload.get("subject")
        if (not isinstance(mail_key, str) or "|seller|" not in mail_key
                or not isinstance(subject, str) or not subject.startswith("Auction successful:")):
            continue
        ev_qty = _strict_int(payload.get("quantity"), minimum=1)
        ev_bid = _strict_int(payload.get("bid"), minimum=1)
        ev_cut = _strict_int(payload.get("consignment"), minimum=0)
        ev_dep = _strict_int(payload.get("deposit"), minimum=0)
        ev_money = _strict_int(payload.get("money"), minimum=1)
        if None in (ev_qty, ev_bid, ev_cut, ev_dep, ev_money):
            continue
        if ev_bid - ev_cut + ev_dep != ev_money or ev_bid % ev_qty != 0:
            continue
        invoices.append({
            "id": ev["id"],
            "event_ts": ev_ts,
            "observed_at": ev_obs,
            "seq": ev["seq"],
            "mail_key": mail_key,
            "qty": ev_qty,
            "unit_price": ev_bid // ev_qty,
            "consignment": ev_cut,
            "deposit": ev_dep,
            "money": ev_money,
        })

    used_invoice_ids = set()
    used_mail_keys = set()
    corroborated_sales = []
    for sale in parsed_sales:
        best = None
        best_rank = None
        matches = 0
        for inv in invoices:
            if inv["id"] in used_invoice_ids or inv["mail_key"] in used_mail_keys:
                continue
            if (inv["qty"] != sale["qty"] or inv["money"] != sale["amount"]
                    or inv["deposit"] != sale["refund"]):
                continue
            if sale["note_cut"] is not None and inv["consignment"] != sale["note_cut"]:
                continue
            dt = abs(sale["ts"] - inv["event_ts"])
            if dt > SALE_SETTLEMENT_WINDOW_SECONDS:
                continue
            matches += 1
            rank = (dt, inv["event_ts"], inv["seq"], inv["id"])
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best = inv
        if late_sale and matches != 1:
            return fail(late_error)
        if best is None:
            return fail(
                "Post-baseline sale ledger event lacks a unique matching seller invoice "
                "corroborating exact quantity, price, cut, and deposit."
            )
        used_invoice_ids.add(best["id"])
        used_mail_keys.add(best["mail_key"])
        corroborated_sales.append({
            "sale_ts": sale["ts"],
            "event_ts": best["event_ts"],
            "event_obs": best["observed_at"],
            "qty": sale["qty"],
            "unit_price": best["unit_price"],
            "invoice_matches": matches,
        })

    ok_cap, cap_info, cap_err = _pre_claim_sold_capacity(
        db, cfg, claim, persisted, account, resolution, now,
    )
    if not ok_cap:
        return fail(late_error if late_sale else cap_err)

    if late_sale:
        counts_out = {}
        if not _late_pre_claim_sales_proven(
            db, cfg, persisted, resolution, cap_info, corroborated_sales, ledger_rows, now,
            counts_out=counts_out,
        ):
            return fail(late_error)
        return {
            "valid": True,
            "attributed_sale_units": counts_out["pre_units"],
            "attributed_sale_count": counts_out["pre_count"],
            "attributed_post_sale_units": counts_out["post_units"],
            "attributed_post_sale_count": counts_out["post_count"],
            "error": None,
        }

    active_prices = cap_info["active_prices"]
    active_by_price = cap_info["active_by_price"]
    post_snapshots = None
    if any(sale["unit_price"] in active_prices for sale in corroborated_sales):
        ok_post, post_snapshots, post_err = _load_post_claim_owned_snapshots(
            db, cfg, persisted, resolution,
            cap_info["pre_snapshots_by_at"], cap_info["latest_oa_at"], now,
        )
        if not ok_post:
            return fail(post_err)
    by_price = {}
    for chunk in cap_info["pool"]:
        by_price.setdefault(chunk["unit_price"], []).append(chunk)
    for chunks in by_price.values():
        chunks.sort(key=lambda c: (c["ends_at"], c["auction_id"]))

    total_attributed = 0
    for sale in corroborated_sales:
        up = sale["unit_price"]
        qty = sale["qty"]
        settle_ts = max(sale["sale_ts"], sale["event_ts"])
        if up in active_prices:
            conserved, cons_err = _post_settlement_active_conserved(
                active_by_price.get(up, ()),
                baseline_ids,
                post_snapshots or {},
                settle_ts=settle_ts,
                event_obs=sale["event_obs"],
                now=now,
            )
            if not conserved and cons_err is None and sale["invoice_matches"] == 1:
                conserved = _post_settlement_active_to_unmatured_sold_conserved(
                    up,
                    active_by_price.get(up, ()),
                    cap_info["pre_snapshots_by_at"][cap_info["latest_oa_at"]],
                    baseline_ids,
                    cap_info["latest_oa_at"],
                    post_snapshots or {},
                    db=db,
                    cfg=cfg,
                    resolution=resolution,
                    item_id=persisted["item"],
                    cutoff=cutoff,
                    earliest_post_listing=earliest_post_listing,
                    settle_ts=settle_ts,
                    event_obs=sale["event_obs"],
                    now=now,
                )
            if not conserved:
                return fail(
                    cons_err
                    or f"Post-baseline sale at {up}c overlaps an active claim-baseline listing at the same unit price."
                )
        effective_ts = settle_ts + SALE_MATURATION_CLOCK_SLACK_SECONDS
        chunks = by_price.get(up, ())
        matured_available = sum(c["remaining_qty"] for c in chunks if c["ends_at"] <= effective_ts)
        if matured_available < qty:
            return fail(
                f"Post-baseline sale ({qty}u @ {up}c) exceeds matured pre-claim sold capacity ({matured_available}u)."
            )
        need = qty
        for c in chunks:
            if c["ends_at"] > effective_ts or c["remaining_qty"] <= 0:
                continue
            take = min(need, c["remaining_qty"])
            c["remaining_qty"] -= take
            need -= take
            if need == 0:
                break
        total_attributed += qty

    return {
        "valid": True,
        "attributed_sale_units": total_attributed,
        "attributed_sale_count": len(corroborated_sales),
        "attributed_post_sale_units": 0,
        "attributed_post_sale_count": 0,
        "error": None,
    }


def validate_craft_claim_posting_receipts(db, cfg, claim, persisted, account, ledger_rows, now):
    """Fail-closed read-time verification of reconciled posting receipts for one claim order."""
    receipts = craft_claim_posting_receipts(db, claim["id"], persisted["ticket_key"])
    if not receipts:
        return {
            "valid": True,
            "reconciled_units": 0,
            "receipt_count": 0,
            "auction_ids": set(),
            "max_posted_at": None,
            "error": None,
        }

    cutoff = persisted["inventory_observed_at"]
    claimed_at = claim["claimed_at"]
    baseline_ids = persisted.get("baseline_auction_ids")
    qty_cap, deposit_cap, cap_err = _order_caps_from_claim_report(db, claim, persisted)
    if cap_err:
        return {"valid": False, "reconciled_units": 0, "receipt_count": len(receipts),
                "auction_ids": set(), "max_posted_at": None,
                "error": f"Reconciled posting receipts could not be bounded ({cap_err})."}

    seen_aids = set()
    seen_hashes = set()
    total_qty = 0
    total_deposit = 0
    max_posted_at = None

    for rec in receipts:
        if (rec["claim_id"] != claim["id"] or rec["ticket_key"] != persisted["ticket_key"]
                or rec["character"] != cfg["character"] or rec["house"] != cfg["house"]
                or rec["item"] != persisted["item"]):
            return {"valid": False, "reconciled_units": 0, "receipt_count": len(receipts),
                    "auction_ids": set(), "max_posted_at": None,
                    "error": "Reconciled posting receipt does not match active claim order scope."}
        aid = _strict_int(rec["auction_id"], minimum=1)
        posted_at = _strict_int(rec["posted_at"], minimum=1)
        qty = _strict_int(rec["quantity"], minimum=1)
        unit_price = _strict_int(rec["unit_price_copper"], minimum=1)
        hours = _strict_int(rec["listing_hours"], minimum=1)
        deposit = _strict_int(rec["deposit_copper"], minimum=1)
        w_before = _strict_int(rec["wallet_before_copper"], minimum=0)
        w_after = _strict_int(rec["wallet_after_copper"], minimum=0)
        if None in (aid, posted_at, qty, unit_price, hours, deposit, w_before, w_after):
            return {"valid": False, "reconciled_units": 0, "receipt_count": len(receipts),
                    "auction_ids": set(), "max_posted_at": None,
                    "error": "Reconciled posting receipt has invalid integer fields."}
        if hours not in VALID_LISTING_HOURS or w_before - w_after != deposit:
            return {"valid": False, "reconciled_units": 0, "receipt_count": len(receipts),
                    "auction_ids": set(), "max_posted_at": None,
                    "error": "Reconciled posting receipt failed wallet/deposit consistency check."}
        if not _is_sha256_hex(rec["receipt_sha256"]) or not isinstance(rec["receipt_path"], str) or not rec["receipt_path"].strip():
            return {"valid": False, "reconciled_units": 0, "receipt_count": len(receipts),
                    "auction_ids": set(), "max_posted_at": None,
                    "error": "Reconciled posting receipt is missing immutable source provenance."}
        if not (claimed_at <= posted_at <= now and posted_at > cutoff):
            return {"valid": False, "reconciled_units": 0, "receipt_count": len(receipts),
                    "auction_ids": set(), "max_posted_at": None,
                    "error": "Reconciled posting receipt timestamp is outside the active claim window."}
        if baseline_ids is None or aid in baseline_ids:
            return {"valid": False, "reconciled_units": 0, "receipt_count": len(receipts),
                    "auction_ids": set(), "max_posted_at": None,
                    "error": "Reconciled posting receipt conflicts with claim-time auction baseline."}
        if aid in seen_aids or rec["receipt_sha256"] in seen_hashes:
            return {"valid": False, "reconciled_units": 0, "receipt_count": len(receipts),
                    "auction_ids": set(), "max_posted_at": None,
                    "error": "Duplicate reconciled posting receipt auction or source digest detected."}
        if _overlaps_recorded_ledger_deposit(
            db, cfg, account, ledger_rows,
            auction_id=aid, posted_at=posted_at, quantity=qty, deposit_copper=deposit,
            cutoff=cutoff, now=now,
        ):
            return {"valid": False, "reconciled_units": 0, "receipt_count": len(receipts),
                    "auction_ids": set(), "max_posted_at": None,
                    "error": f"Reconciled posting receipt for auction {aid} overlaps a recorded ledger deposit."}
        ok, _, err = _corroborate_auction_in_db(
            db, cfg, account, claim, persisted,
            auction_id=aid, item_id=persisted["item"], quantity=qty,
            unit_price_copper=unit_price, deposit_copper=deposit, now=now,
        )
        if not ok:
            return {"valid": False, "reconciled_units": 0, "receipt_count": len(receipts),
                    "auction_ids": set(), "max_posted_at": None,
                    "error": f"Reconciled posting receipt failed DB corroboration ({err})."}
        seen_aids.add(aid)
        seen_hashes.add(rec["receipt_sha256"])
        total_qty += qty
        total_deposit += deposit
        max_posted_at = posted_at if max_posted_at is None else max(max_posted_at, posted_at)

    ledger_qty = sum(int(row["qty"]) for row in ledger_rows if row["kind"] == "deposit")
    ledger_deposit = sum(int(row["amount"]) for row in ledger_rows if row["kind"] == "deposit")
    if ledger_qty + total_qty > qty_cap:
        return {"valid": False, "reconciled_units": 0, "receipt_count": len(receipts),
                "auction_ids": set(), "max_posted_at": None,
                "error": "Reconciled plus recorded posted units exceed the original claim order quantity cap."}
    if ledger_deposit + total_deposit > deposit_cap:
        return {"valid": False, "reconciled_units": 0, "receipt_count": len(receipts),
                "auction_ids": set(), "max_posted_at": None,
                "error": "Reconciled plus recorded deposits exceed the original claim order deposit cap."}
    wallet_err = _validate_wallet_window_debits(db, cfg, account, receipts, cutoff, now)
    if wallet_err:
        return {"valid": False, "reconciled_units": 0, "receipt_count": len(receipts),
                "auction_ids": set(), "max_posted_at": None,
                "error": f"Reconciled posting receipts failed wallet-window cross-check ({wallet_err})."}

    if any(row["kind"] != "deposit" for row in ledger_rows):
        prior_sales = attribute_pre_claim_sales(
            db, cfg, claim, persisted, account, ledger_rows, now,
            reconciled_receipts=receipts,
        )
        if not prior_sales["valid"]:
            return {"valid": False, "reconciled_units": 0, "receipt_count": len(receipts),
                    "auction_ids": set(), "max_posted_at": None,
                    "error": prior_sales["error"]}

    return {
        "valid": True,
        "reconciled_units": total_qty,
        "reconciled_deposit_copper": total_deposit,
        "receipt_count": len(receipts),
        "auction_ids": seen_aids,
        "max_posted_at": max_posted_at,
        "error": None,
    }


def reconcile_craft_posting_receipt(db, cfg, claim_id, ticket_key, auction_id, receipt_path, now, *, note=""):
    """Record one immutable, corroborated external posting receipt for an active craft claim order."""
    aid = _strict_int(auction_id, minimum=1)
    if aid is None:
        return _blocked("auction_id must be a positive integer")
    parsed, parse_error = _parse_posting_receipt_file(receipt_path)
    if parse_error:
        return _blocked(parse_error)
    if parsed["claim_id"] != claim_id:
        return _blocked("posting receipt claim_id does not match the requested claim")
    if parsed["embedded_auction_id"] is not None and parsed["embedded_auction_id"] != aid:
        return _blocked("posting receipt auction_id does not match --auction-id")

    ensure_craft_claim_posting_receipts_table(db)
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            claim_row = db.execute(
                """SELECT id,character,house,report_ts,ticket_key,claimed_at
                     FROM craft_execution_claims
                    WHERE id=? AND character=? AND house=? AND released_at IS NULL""",
                (claim_id, cfg["character"], cfg["house"]),
            ).fetchone()
            if claim_row is None:
                return _blocked("no matching active craft claim")
            claim = dict(claim_row)
            persisted = craft_claim_orders(db, claim_id).get(ticket_key)
            if persisted is None:
                return _blocked("no persisted order baseline matches this claim and ticket_key")
            if parsed["item"] != persisted["item"]:
                return _blocked("posting receipt item does not match the claimed order item")
            baseline_ids = persisted.get("baseline_auction_ids")
            if baseline_ids is None:
                return _blocked("cannot reconcile postings without a claim-time auction baseline")
            if aid in baseline_ids:
                return _blocked("auction_id already existed in the claim-time baseline")

            cutoff = persisted["inventory_observed_at"]
            posted_at = parsed["posted_at"]
            if not (claim["claimed_at"] <= posted_at <= now and posted_at > cutoff):
                return _blocked("posting receipt timestamp is outside the active claim window")

            account = saved(db)
            resolution, ledger_rows = query_ledger_rows(
                db, cfg, account=account,
                item=persisted["item"], after_ts=cutoff, until_ts=now,
            )
            if not resolution.valid:
                return _blocked(f"character identity alias validation failed ({resolution.error})")
            ledger_posted = 0
            ledger_deposit = 0
            has_sale_rows = False
            for row in ledger_rows:
                if row["kind"] == "sale":
                    has_sale_rows = True
                    continue
                if row["kind"] != "deposit":
                    return _blocked(f"non-posting ledger event ({row['kind']}) prevents receipt reconciliation")
                qty = row["qty"]
                amt = row["amount"]
                if (row["quality"] != "recorded" or row["market"] not in (None, "f")
                        or type(qty) not in (int, float) or not math.isfinite(qty) or qty <= 0 or int(qty) != qty
                        or type(amt) not in (int, float) or not math.isfinite(amt) or amt <= 0 or int(amt) != amt):
                    return _blocked("existing deposit ledger record could not be attributed cleanly")
                ledger_posted += int(qty)
                ledger_deposit += int(amt)

            exec_count = db.execute(
                "SELECT count(*) FROM executions WHERE item=? AND ts>? AND ts<=?",
                (persisted["item"], cutoff, now),
            ).fetchone()[0]
            if exec_count:
                return _blocked("manual execution records exist for this item after claim baseline")

            short_names = resolution.short_names or (cfg["character"].split("-", 1)[0],)
            placeholders = ",".join("?" for _ in short_names)
            disqualifying = db.execute(
                f"""SELECT kind FROM personal_auction_events
                     WHERE character IN ({placeholders}) AND house=? AND item=?
                       AND event_ts>? AND event_ts<=? AND observed_at<=?
                       AND kind IN ('cancelled_signal','purchase_succeeded',
                                    'commodity_purchase_succeeded','buyer_mail_arrival')
                     LIMIT 1""",
                (*short_names, cfg["house"], persisted["item"], cutoff, now, now),
            ).fetchone()
            if disqualifying is not None:
                return _blocked(f"auction lifecycle event ({disqualifying['kind']}) prevents receipt reconciliation")

            existing = craft_claim_posting_receipts(db, claim_id)
            if has_sale_rows:
                existing_for_order = [row for row in existing if row["ticket_key"] == ticket_key]
                prior_sales = attribute_pre_claim_sales(
                    db, cfg, claim, persisted, account, ledger_rows, now,
                    reconciled_receipts=[*existing_for_order, {"posted_at": posted_at}],
                )
                if not prior_sales["valid"]:
                    return _blocked(prior_sales["error"])
            if any(row["auction_id"] == aid for row in existing):
                return _blocked(f"auction_id {aid} is already reconciled for this claim")
            if any(row["receipt_sha256"] == parsed["receipt_sha256"] for row in existing):
                return _blocked("this exact receipt file digest is already reconciled for this claim")

            if _overlaps_recorded_ledger_deposit(
                db, cfg, account, ledger_rows,
                auction_id=aid, posted_at=posted_at, quantity=parsed["quantity"],
                deposit_copper=parsed["deposit_copper"], cutoff=cutoff, now=now,
            ):
                return _blocked("posting receipt overlaps an already-recorded addon ledger deposit")

            ok, evidence_source, err = _corroborate_auction_in_db(
                db, cfg, account, claim, persisted,
                auction_id=aid, item_id=persisted["item"], quantity=parsed["quantity"],
                unit_price_copper=parsed["unit_price_copper"],
                deposit_copper=parsed["deposit_copper"], now=now,
            )
            if not ok:
                return _blocked(err)

            qty_cap, deposit_cap, cap_err = _order_caps_from_claim_report(db, claim, persisted)
            if cap_err:
                return _blocked(cap_err)
            existing_order_units = sum(row["quantity"] for row in existing if row["ticket_key"] == ticket_key)
            existing_order_deposits = sum(row["deposit_copper"] for row in existing if row["ticket_key"] == ticket_key)
            if ledger_posted + existing_order_units + parsed["quantity"] > qty_cap:
                return _blocked("reconciled plus recorded posted units would exceed original claim order quantity cap")
            if ledger_deposit + existing_order_deposits + parsed["deposit_copper"] > deposit_cap:
                return _blocked("reconciled plus recorded deposits would exceed original claim order deposit cap")

            record = {
                "id": uuid.uuid4().hex,
                "claim_id": claim_id,
                "ticket_key": ticket_key,
                "character": cfg["character"],
                "house": cfg["house"],
                "item": persisted["item"],
                "auction_id": aid,
                "posted_at": posted_at,
                "quantity": parsed["quantity"],
                "unit_price_copper": parsed["unit_price_copper"],
                "listing_hours": parsed["listing_hours"],
                "deposit_copper": parsed["deposit_copper"],
                "wallet_before_copper": parsed["wallet_before_copper"],
                "wallet_after_copper": parsed["wallet_after_copper"],
                "receipt_path": parsed["receipt_path"],
                "receipt_sha256": parsed["receipt_sha256"],
                "evidence_source": evidence_source,
                "recorded_at": now,
                "note": str(note or "").strip(),
            }
            wallet_err = _validate_wallet_window_debits(
                db, cfg, account, [*existing, record], cutoff, now,
            )
            if wallet_err:
                return _blocked(wallet_err)
            save_craft_claim_posting_receipt(db, record)
    except sqlite3.IntegrityError:
        return _blocked("posting receipt could not be recorded due to an integrity constraint")
    return {"schema": SCHEMA, "status": "RECONCILED", "receipt": record}
