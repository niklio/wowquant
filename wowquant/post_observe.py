"""Observe one expected auction listing and optionally commit the live evidence."""

import argparse
from contextlib import closing
import inspect
import json
import sqlite3
import time

from .craft_execution import passive_bag_stock as _default_passive_bag_stock
from .craft_watch import (
    ObservedLivePost, _session_state, _strategy_active, live_post_collect_argv,
    main as watch_checkpoint, watch_argv,
)
from .executor_decision import CLAIM_QUOTE_REFRESH_LEAD_SECONDS, _live_claim_checkpoint_argv
from .live_posting import live_posting_enabled
from .store import ROOT, config, craft_claim_orders


POST_CAPTURE_LIMIT_SECONDS = 90
POST_COLLECTION_WAIT_SECONDS = 15
passive_bag_stock = _default_passive_bag_stock


def _prepared_live_post_collect_argv(args, observed, *, item):
    if not isinstance(observed, dict) or observed.get("status") != "listing_observed":
        return None
    auction_id = observed.get("auction_id")
    obs_item = observed.get("item", item)
    quantity = observed.get("quantity")
    unit_price = observed.get("unit_price_copper", args.unit_price)
    listed_at = observed.get("listed_at")
    wallet_after = observed.get("wallet_copper")
    if (
        any(type(value) is not int for value in (
            auction_id, obs_item, quantity, unit_price, listed_at, wallet_after,
        ))
        or min(auction_id, obs_item, quantity, unit_price) < 1
        or obs_item != item or quantity != args.quantity or unit_price != args.unit_price
        or listed_at < args.after
        or not 0 <= wallet_after <= args.wallet_before
        or args.wallet_before - wallet_after > args.deposit_cap
    ):
        return None
    return live_post_collect_argv(
        args.after, auction_id, obs_item, quantity, unit_price,
        listed_at, args.wallet_before, wallet_after,
    )


def _observe_bag_stock(db, cfg, now):
    if passive_bag_stock is _default_passive_bag_stock:
        return passive_bag_stock(db, cfg, now, include_post_evidence=True)
    try:
        params = inspect.signature(passive_bag_stock).parameters
    except (TypeError, ValueError):
        return passive_bag_stock(db, cfg, now)
    if "include_post_evidence" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    ):
        return passive_bag_stock(db, cfg, now, include_post_evidence=True)
    return passive_bag_stock(db, cfg, now)


def _in_window(stamp, after, observed_at, before=None):
    return (type(stamp) is int and after <= stamp <= observed_at
            and (before is None or stamp < before))


def _valid_expiry(value):
    return type(value) is int and value > 0


def _valid_wallet_changes(changes):
    if not isinstance(changes, (list, tuple)):
        return False
    prev = None
    for entry in changes:
        if not isinstance(entry, (list, tuple)) or len(entry) != 3:
            return False
        rev, at, cash = entry
        if type(rev) is not int or rev < 1 or type(at) is not int or at < 1 or type(cash) is not int or cash < 0:
            return False
        if prev is not None and (rev != prev[0] + 1 or at < prev[1]):
            return False
        prev = entry
    return True


def _inspect_journal(journal):
    if not isinstance(journal, dict):
        return None
    bad = {
        "conflict": True, "events": [], "epoch": None, "has_seq": False,
        "created_signals": {}, "unidentified_created": [],
    }
    if journal.get("conflict"):
        return bad
    raw_events = journal.get("events", ())
    if not isinstance(raw_events, (list, tuple)):
        return bad
    stamp = journal.get("stamp")
    if stamp is not None and (type(stamp) is not int or stamp < 1):
        return bad
    epoch = journal.get("epoch")
    if epoch is not None and (type(epoch) is not int or epoch < 1):
        return bad
    scope_vals = tuple(journal.get(k) for k in ("character", "realm", "house"))
    has_scope = any(v is not None for v in scope_vals)
    if has_scope and any(v is None for v in scope_vals):
        return bad

    prev_seq = 0
    prev_at = 0
    saw_seq = False
    missing_seq = False
    saw_epoch = epoch is not None
    missing_epoch = False
    faction_events = []
    created_signals = {}
    unidentified_created = []

    for event in raw_events:
        if not isinstance(event, dict):
            return bad
        ev_at = event.get("at")
        if type(ev_at) is not int or ev_at < 1:
            return bad
        if stamp is not None and ev_at > stamp:
            return bad
        if "epoch" in event or saw_epoch:
            ev_epoch = event.get("epoch")
            if type(ev_epoch) is not int or ev_epoch < 1:
                return bad
            if epoch is None:
                epoch = ev_epoch
            elif ev_epoch != epoch:
                return bad
            saw_epoch = True
        else:
            missing_epoch = True
        if "seq" in event:
            seq = event.get("seq")
            if type(seq) is not int or seq <= prev_seq:
                return bad
            prev_seq = seq
            saw_seq = True
        else:
            missing_seq = True
        if ev_at < prev_at:
            return bad
        prev_at = ev_at

        if event.get("market") != "faction":
            continue
        if has_scope and (event.get("character"), event.get("realm"), event.get("house")) != scope_vals:
            continue
        faction_events.append(event)
        if event.get("kind") == "created_signal":
            aid = event.get("auctionID")
            if type(aid) is int and aid > 0:
                created_signals.setdefault(aid, []).append(event)
            else:
                unidentified_created.append(ev_at)

    if (saw_seq and missing_seq) or (saw_epoch and missing_epoch):
        return bad
    return {
        "conflict": False,
        "events": faction_events,
        "epoch": epoch,
        "has_seq": saw_seq,
        "created_signals": created_signals,
        "unidentified_created": unidentified_created,
    }


def _creation_evidence(bag, after, before_cash, deposit_cap, *, before=None):
    """Collect corroborated creation proof, pending signals, and contradictions."""
    empty = {
        "proof": None, "pending": None, "conflict": False,
        "wallet_match": None, "wallet_created": {}, "journal_created_all": {},
        "wallet_consecutive": False, "wallet_changed_at": None,
        "journal_created_event": None, "parsed_journal": None,
    }
    if not bag:
        return empty
    observed_at = bag.get("observed_at")
    wallet_copper = bag.get("wallet_copper")
    if type(observed_at) is not int or type(wallet_copper) is not int:
        return empty
    debit = before_cash - wallet_copper
    if not 0 <= debit <= deposit_cap:
        return {**empty, "conflict": True}

    wallet = bag.get("posting_wallet")
    saved_wallet = bag.get("saved_wallet")
    parsed_journal = _inspect_journal(bag.get("auction_journal"))
    conflict = False
    wallet_created = {}
    journal_created_all = {}
    wallet_match = None
    wallet_consecutive = False
    wallet_single_ok = False
    wallet_changed_at = None
    journal_created_event = None
    journal_match = None

    if parsed_journal is not None:
        if parsed_journal["conflict"]:
            conflict = True
        else:
            if any(_in_window(at, after, observed_at, before) for at in parsed_journal["unidentified_created"]):
                conflict = True
            for aid, events in parsed_journal["created_signals"].items():
                journal_created_all[aid] = [ev["at"] for ev in events]
            journal_window = [
                (aid, ev)
                for aid, events in parsed_journal["created_signals"].items()
                for ev in events
                if _in_window(ev["at"], after, observed_at, before)
            ]
            if len(journal_window) > 1:
                conflict = True
            elif len(journal_window) == 1:
                aid, journal_created_event = journal_window[0]
                journal_match = (aid, journal_created_event["at"])

    if isinstance(wallet, dict):
        changes = wallet.get("changes")
        if changes is None:
            changes = []
        raw_created = wallet.get("created") or {}
        if not _valid_wallet_changes(changes) or not isinstance(raw_created, dict):
            conflict = True
            changes = []
            raw_created = {}
        wallet_created = {
            aid: at for aid, at in raw_created.items()
            if type(aid) is int and aid > 0 and type(at) is int and at > 0
        }
        window_created = [
            (aid, at) for aid, at in wallet_created.items()
            if _in_window(at, after, observed_at, before)
        ]
        if len(window_created) > 1:
            conflict = True
        if not conflict:
            if debit == 0:
                if any(_in_window(c[1], after, observed_at, before) for c in changes):
                    conflict = True
                if len(window_created) == 1:
                    wallet_match = window_created[0]
            else:
                if not changes:
                    conflict = True
                else:
                    revision, changed_at, cash = changes[-1]
                    wallet_changed_at = changed_at
                    if cash != wallet_copper or not _in_window(changed_at, after, observed_at, before):
                        conflict = True
                    elif len(changes) >= 2:
                        prior = changes[-2]
                        if revision != prior[0] + 1 or prior[2] != before_cash or prior[1] > changed_at:
                            conflict = True
                        else:
                            wallet_consecutive = True
                    else:
                        # Single wallet change since reload: never fabricate a prior revision.
                        if isinstance(saved_wallet, dict):
                            s_rev = saved_wallet.get("revision")
                            s_amt = saved_wallet.get("amount")
                            s_at = saved_wallet.get("at")
                            if (type(s_rev) is not int or s_rev < 1
                                    or type(s_amt) is not int or s_amt < 0
                                    or type(s_at) is not int or s_at < 1):
                                conflict = True
                            elif s_rev == revision - 1:
                                if s_amt == before_cash and s_at <= changed_at:
                                    wallet_consecutive = True
                                else:
                                    conflict = True
                            elif s_rev == revision:
                                if s_amt == cash and s_at >= changed_at:
                                    wallet_single_ok = True
                                else:
                                    conflict = True
                            elif s_rev < revision - 1 and s_at <= changed_at:
                                wallet_single_ok = True
                            else:
                                conflict = True
                        else:
                            wallet_single_ok = True
                    if not conflict and len(window_created) == 1:
                        aid, created_at = window_created[0]
                        if abs(created_at - changed_at) <= 2:
                            wallet_match = (aid, created_at)
                        else:
                            conflict = True
    elif wallet is not None:
        conflict = True

    if wallet_match and journal_match:
        if wallet_match[0] != journal_match[0] or abs(wallet_match[1] - journal_match[1]) > 2:
            conflict = True
    elif wallet_match is None and journal_match and debit > 0 and wallet_changed_at is not None:
        if abs(journal_match[1] - wallet_changed_at) > 2:
            conflict = True

    proof = None
    pending = None
    if not conflict:
        if debit > 0:
            if wallet_consecutive:
                if wallet_match:
                    proof = wallet_match
                    pending = wallet_match
                elif journal_match:
                    proof = journal_match
                    pending = journal_match
            elif wallet_single_ok:
                pending = wallet_match or journal_match
            elif wallet is None and journal_match:
                pending = journal_match
        else:
            if journal_match:
                proof = journal_match
                pending = journal_match
            elif wallet_match:
                pending = wallet_match

    return {
        "proof": proof,
        "pending": pending,
        "conflict": conflict,
        "wallet_match": wallet_match,
        "wallet_created": wallet_created,
        "journal_created_all": journal_created_all,
        "wallet_consecutive": wallet_consecutive,
        "wallet_changed_at": wallet_changed_at,
        "journal_created_event": journal_created_event,
        "parsed_journal": parsed_journal,
    }


def created_posting(bag, after, before_cash, deposit_cap, *, before=None):
    """Match one new auction signal to corroborated wallet or journal creation proof."""
    return _creation_evidence(bag, after, before_cash, deposit_cap, before=before)["proof"]


def pending_creation_signal(bag, after, before_cash, deposit_cap, *, before=None):
    """Return a truthful uncontradicted creation signal for bounded wait or reconciliation."""
    return _creation_evidence(bag, after, before_cash, deposit_cap, before=before)["pending"]


def rejection_snapshot(bag, item, quantity, before_cash, after, rejected_after):
    """Check whether fresh telemetry still agrees with a reported UI rejection."""
    wallet = bag.get("posting_wallet") if bag else None
    if (not wallet or not (bag.get("faction") or bag.get("owned_checkpoint"))
            or bag["observed_at"] <= rejected_after
            or bag["wallet_copper"] != before_cash or bag["quantities"].get(item, 0) < quantity):
        return None
    changes = wallet["changes"]
    if (not changes or changes[-1][2] != before_cash or changes[-1][1] >= after
            or any(created >= after for created in wallet["created"].values())):
        return None
    parsed_journal = _inspect_journal(bag.get("auction_journal"))
    if parsed_journal is not None:
        if parsed_journal["conflict"]:
            return None
        if any(at >= after for at in parsed_journal["unidentified_created"]):
            return None
        if any(
            ev["at"] >= after
            for events in parsed_journal["created_signals"].values()
            for ev in events
        ):
            return None
    return bag["observed_at"]


def _valid_snapshot_lot(rows, *, item, quantity, unit_price):
    if (not rows
            or any(row.get("item") != item or row.get("unit_price_copper") != unit_price
                   or type(row.get("status")) is not int or row["status"] not in (0, 1)
                   or type(row.get("quantity")) is not int or row["quantity"] < 1
                   for row in rows)):
        return None
    active = [row for row in rows if row["status"] == 0]
    if len(active) > 1 or sum(row["quantity"] for row in rows) != quantity:
        return None
    if not active:
        return (False, None)
    expiry = active[0].get("expires_at")
    if not _valid_expiry(expiry):
        return None
    return (True, expiry)


def _match_owned_snapshot(snapshot, *, item, quantity, unit_price, hours, after, before, creation_proof):
    lots = {}
    for row in snapshot["rows"]:
        lots.setdefault(row["auctionID"], []).append(row)
    matches = []
    for aid, rows in lots.items():
        lot = _valid_snapshot_lot(rows, item=item, quantity=quantity, unit_price=unit_price)
        if lot is None:
            continue
        has_active, expiry = lot
        if not has_active:
            if (creation_proof and creation_proof[0] == aid and creation_proof[1] <= snapshot["at"]
                    and (before is None or creation_proof[1] < before)):
                matches.append((aid, creation_proof[1], False))
            continue
        inferred = expiry - hours * 3600
        if creation_proof and creation_proof[0] == aid:
            created_at = creation_proof[1]
            if (after <= created_at <= snapshot["at"] and (before is None or created_at < before)
                    and abs(inferred - created_at) <= 2):
                matches.append((aid, created_at, True))
            continue
        if after <= inferred <= snapshot["at"] and (before is None or inferred < before):
            matches.append((aid, inferred, True))
    if len(matches) > 1:
        return {"status": "ambiguous_listing"}
    if not matches:
        return None
    aid, listed_at, duration_observed = matches[0]
    return {
        "auction_id": aid, "listed_at": listed_at, "duration_observed": duration_observed,
        "auction_observed_at": snapshot["at"],
    }


def _snapshot_contradicts_lot(snapshot, *, aid, item, quantity, unit_price, hours, listed_at, newer_than_match):
    rows = [row for row in snapshot["rows"] if row["auctionID"] == aid]
    if not rows:
        return newer_than_match
    lot = _valid_snapshot_lot(rows, item=item, quantity=quantity, unit_price=unit_price)
    if lot is None:
        return True
    has_active, expiry = lot
    if has_active and abs((expiry - hours * 3600) - listed_at) > 2:
        return True
    return False


def _valid_journal_lot_event(event, *, item, unit_price, max_quantity, hours, listed_at, exact_quantity=None):
    if event.get("item") != item:
        return False
    ev_price = event.get("unitPrice")
    qty = event.get("quantity")
    status = event.get("status")
    total = event.get("total")
    if (type(ev_price) is not int or ev_price != unit_price
            or type(qty) is not int or not 0 < qty <= max_quantity
            or (exact_quantity is not None and qty != exact_quantity)
            or type(status) is not int or status not in (0, 1)
            or type(total) is not int or total != qty * ev_price):
        return False
    raw_buyout = event.get("rawBuyout")
    if raw_buyout is not None and (type(raw_buyout) is not int or raw_buyout not in (ev_price, total)):
        return False
    ends = event.get("endsAt")
    if status == 0:
        if not _valid_expiry(ends) or abs((ends - hours * 3600) - listed_at) > 2:
            return False
    elif ends is not None and not _valid_expiry(ends):
        return False
    return True


def _journal_contradicts_lot(
    parsed_journal, *, aid, item, quantity, unit_price, hours, after, observed_at, before, listed_at,
):
    if parsed_journal is None:
        return False
    if parsed_journal["conflict"]:
        return True
    created_events = parsed_journal["created_signals"].get(aid, ())
    if len(created_events) > 1:
        return True
    created_event = created_events[0] if created_events else None
    if created_event is not None:
        at = created_event["at"]
        if not _in_window(at, after, observed_at, before) or abs(at - listed_at) > 2:
            return True
    for event in parsed_journal["events"]:
        if event.get("auctionID") != aid:
            continue
        kind = event.get("kind")
        at = event["at"]
        if kind == "appeared":
            if at < after:
                return True
            if created_event is not None:
                if at < created_event["at"]:
                    return True
                if parsed_journal["has_seq"] and event["seq"] <= created_event["seq"]:
                    return True
            if at <= observed_at and not _valid_journal_lot_event(
                event, item=item, unit_price=unit_price, max_quantity=quantity,
                hours=hours, listed_at=listed_at,
            ):
                return True
        elif kind in ("price_change", "quantity_increase"):
            if after <= at <= observed_at:
                return True
        elif kind == "sold_status" and after <= at <= observed_at:
            if not _valid_journal_lot_event(
                event, item=item, unit_price=unit_price, max_quantity=quantity,
                hours=hours, listed_at=listed_at,
            ):
                return True
    return False


def _match_journal_listing(
    parsed_journal, *, item, quantity, unit_price, hours, observed_at, creation_proof, created_event,
):
    if (parsed_journal is None or parsed_journal["conflict"] or not creation_proof or created_event is None
            or not parsed_journal["has_seq"] or type(parsed_journal["epoch"]) is not int):
        return None
    aid, created_at = creation_proof
    if (created_event.get("auctionID") != aid
            or len(parsed_journal["created_signals"].get(aid, ())) != 1
            or abs(created_event["at"] - created_at) > 2):
        return None
    appeared = []
    for event in parsed_journal["events"]:
        if event.get("auctionID") != aid:
            continue
        kind = event.get("kind")
        if kind == "created_signal":
            if event is not created_event:
                return None
            continue
        if any(created_event.get(k) != event.get(k) for k in ("character", "realm", "house", "market")):
            return None
        if kind == "appeared":
            if (event["epoch"] != created_event["epoch"]
                    or event["seq"] <= created_event["seq"]
                    or event["at"] < created_event["at"]):
                return None
            if event["at"] <= observed_at:
                appeared.append(event)
        elif kind in ("price_change", "quantity_increase"):
            return None
        elif kind == "sold_status":
            if (event["epoch"] != created_event["epoch"]
                    or event["seq"] <= created_event["seq"]
                    or event["at"] < created_event["at"]):
                return None
            if event["at"] <= observed_at and not _valid_journal_lot_event(
                event, item=item, unit_price=unit_price, max_quantity=quantity,
                hours=hours, listed_at=created_at,
            ):
                return None
    if not appeared:
        return None
    first = appeared[0]
    if not _valid_journal_lot_event(
        first, item=item, unit_price=unit_price, max_quantity=quantity,
        exact_quantity=quantity, hours=hours, listed_at=created_at,
    ):
        return None
    for event in appeared[1:]:
        if not _valid_journal_lot_event(
            event, item=item, unit_price=unit_price, max_quantity=quantity,
            hours=hours, listed_at=created_at,
        ):
            return None
    return {
        "auction_id": aid, "listed_at": created_at, "duration_observed": first["status"] == 0,
        "auction_observed_at": first["at"],
    }


def matching_auction(bag, *, item, quantity, unit_price, hours, after, before_cash, deposit_cap, before=None):
    if not bag:
        return None
    observed_at = bag.get("observed_at")
    wallet_copper = bag.get("wallet_copper")
    if type(observed_at) is not int or type(wallet_copper) is not int:
        return None
    debit = before_cash - wallet_copper
    if not 0 <= debit <= deposit_cap:
        return None

    creation = _creation_evidence(bag, after, before_cash, deposit_cap, before=before)
    if creation["conflict"]:
        return None
    creation_proof = creation["proof"]
    pending = creation["pending"]

    snapshots = []
    for name in ("owned_checkpoint", "faction"):
        snap = bag.get(name)
        if isinstance(snap, dict) and type(snap.get("at")) is int and after <= snap["at"] <= observed_at:
            snapshots.append((name, snap))
    snapshots.sort(key=lambda pair: (pair[1]["at"], pair[0] == "owned_checkpoint"), reverse=True)

    matched = None
    snapshot_matches = []
    for name, snap in snapshots:
        result = _match_owned_snapshot(
            snap, item=item, quantity=quantity, unit_price=unit_price, hours=hours,
            after=after, before=before, creation_proof=creation_proof,
        )
        if result == {"status": "ambiguous_listing"}:
            return result
        if result is not None:
            snapshot_matches.append((name, snap, result))

    if snapshot_matches:
        auction_ids = {result["auction_id"] for _, _, result in snapshot_matches}
        if len(auction_ids) > 1:
            return {"status": "ambiguous_listing"}
        usable_matches = [
            entry for entry in snapshot_matches
            if entry[0] == "faction" or debit == 0 or (
                creation["wallet_consecutive"]
                and creation["wallet_changed_at"] is not None
                and abs(entry[2]["listed_at"] - creation["wallet_changed_at"]) <= 2
            )
        ]
        if not usable_matches:
            return None
        _, matched_snap, matched = usable_matches[0]
        for _, other_snap in snapshots:
            if other_snap is matched_snap:
                continue
            if _snapshot_contradicts_lot(
                other_snap, aid=matched["auction_id"], item=item, quantity=quantity,
                unit_price=unit_price, hours=hours, listed_at=matched["listed_at"],
                newer_than_match=other_snap["at"] > matched["auction_observed_at"],
            ):
                return None
    else:
        journal_match = _match_journal_listing(
            creation["parsed_journal"], item=item, quantity=quantity, unit_price=unit_price,
            hours=hours, observed_at=observed_at, creation_proof=creation_proof,
            created_event=creation["journal_created_event"],
        )
        if journal_match is None:
            return None
        for _, snap in snapshots:
            if snap["at"] >= journal_match["auction_observed_at"] and _snapshot_contradicts_lot(
                snap, aid=journal_match["auction_id"], item=item, quantity=quantity,
                unit_price=unit_price, hours=hours, listed_at=journal_match["listed_at"],
                newer_than_match=True,
            ):
                return None
        matched = journal_match

    aid = matched["auction_id"]
    listed_at = matched["listed_at"]
    if pending and pending[0] != aid:
        return None
    if creation["wallet_match"] and creation["wallet_match"][0] != aid:
        return None
    if aid in creation["wallet_created"]:
        w_at = creation["wallet_created"][aid]
        if not _in_window(w_at, after, observed_at, before) or abs(w_at - listed_at) > 2:
            return None
    if _journal_contradicts_lot(
        creation["parsed_journal"], aid=aid, item=item, quantity=quantity,
        unit_price=unit_price, hours=hours, after=after, observed_at=observed_at,
        before=before, listed_at=listed_at,
    ):
        return None

    duration_observed = matched["duration_observed"]
    return {
        "status": "listing_observed", "auction_id": aid, "item": item, "quantity": quantity,
        "unit_price_copper": unit_price, "listing_hours": hours if duration_observed else None,
        "listed_at": listed_at, "auction_observed_at": matched["auction_observed_at"],
        "wallet_observed_at": observed_at, "wallet_copper": wallet_copper,
        "wallet_debit_copper": debit,
        **({} if duration_observed else {"sold_units": quantity, "requested_listing_hours": hours}),
    }


def _reconcile_followup(args, cfg, *, pending):
    running = args.next_watch_units is not None
    followup = {
        "read_only": True,
        "duplicate_post_authorized": False,
        "pending_creation": pending is not None,
        "preserve_running_queue": running,
        "requires_idle_collection": True,
    }
    if live_posting_enabled(cfg):
        bound = str(max(args.after, pending[1] if pending else int(time.time())))
        if running:
            argv = _live_claim_checkpoint_argv("auction_house", args.claim_id, bound)
            argv.extend(["--live-ledger-after", bound])
            followup["after_queue_idle"] = {
                "requires_native_queue_idle": True,
                "capture_transport": "passive_character_feed",
                "game_command": "/wqcheckpoint",
                "command_argv": argv,
                "record_idle_and_collect_argv": [*argv, "--record-native-idle-at", "VERIFIED_IDLE_EPOCH"],
                "checks": [
                    "Verify that the native craft queue is idle and note the observation time.",
                    "Run game_command, then record_idle_and_collect_argv with the verified idle epoch.",
                ],
            }
        else:
            followup["game_command"] = "/wqcheckpoint"
            followup["collect_argv"] = ["./wowq", "collect", "--receipt", "--station", "auction_house",
                                       "--live-owned-after", bound, "--live-ledger-after", bound]
    elif not running:
        followup["collect_argv"] = ["./wowq", "collect", "--receipt", "--station", "auction_house"]
    return followup


def _collect_observed_listing(cfg, args, receipt):
    from .__main__ import live_post_receipt

    evidence = argparse.Namespace(
        config=None, live_post_after=args.after,
        confirm_post=(receipt["auction_id"], receipt["item"], receipt["quantity"],
                      receipt["unit_price_copper"], receipt["listed_at"],
                      args.wallet_before, receipt["wallet_copper"]),
        native_idle_claim=None, live_bags_after=None, live_ledger_after=None,
        live_scan_after=None, scan_item=None,
    )
    claim = {"expected_claim": (args.claim_id, args.ticket)} if args.claim_id else {}
    result = live_post_receipt(evidence, cfg, evidence_wait_seconds=POST_COLLECTION_WAIT_SECONDS, **claim)
    receipt["live_collection"] = result
    if "live_post" in result:
        receipt.pop("command_argv", None)
        receipt["next_step"] = result["next_step"]
        receipt["recheck_argv"] = result["recheck_argv"]
    else:
        receipt["command_argv"] = result["recheck_argv"]
        if "recheck_game_command" in result:
            receipt["recheck_game_command"] = result["recheck_game_command"]


def _matches_pending_executor_post(sessions, args, receipt):
    try:
        _, state = _session_state(sessions)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    pending = state.get("pending_post")
    if (not isinstance(pending, dict) or state.get("queue_status") != "idle"
            or state.get("station") != "auction_house" or state.get("verified_station") != "auction_house"
            or any(state.get(key) for key in ("native_trip_in_flight", "scan_in_flight", "owner_control"))):
        return False
    stamp = pending.get("at")
    if type(stamp) is not int or not args.after <= receipt["listed_at"] <= stamp <= int(time.time()):
        return False
    expected = {
        "claim_id": args.claim_id, "ticket_key": args.ticket, "item": receipt["item"],
        "quantity": receipt["quantity"], "price": receipt["unit_price_copper"], "hours": args.hours,
        "wallet_before": args.wallet_before, "wallet_after": receipt["wallet_copper"],
    }
    return all(pending.get(key) == value for key, value in expected.items())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    listing_source = parser.add_mutually_exclusive_group(required=True)
    listing_source.add_argument("--claim-id")
    listing_source.add_argument("--item", type=int, help="Observe an owned-stock listing outside a craft claim")
    parser.add_argument("--ticket")
    parser.add_argument("--quantity", type=int, required=True)
    parser.add_argument("--unit-price", type=int, required=True)
    parser.add_argument("--hours", type=int, choices=(2, 8, 24), required=True)
    parser.add_argument("--after", type=int, required=True)
    parser.add_argument("--before", type=int, help="Exclusive expiry of the owned-stock posting decision")
    parser.add_argument("--wallet-before", type=int, required=True)
    parser.add_argument("--deposit-cap", type=int, required=True)
    parser.add_argument("--next-watch-units", type=int)
    parser.add_argument("--next-watch-deadline", type=int)
    parser.add_argument("--next-watch-prepare-quote-refresh", action="store_true")
    parser.add_argument("--next-watch-queue-completion", type=int, nargs=2, metavar=("ITEM", "REMAINING_UNITS"))
    parser.add_argument("--follow-watch", action="store_true",
                        help="Stream the listing receipt, then keep this process for its craft checkpoint")
    parser.add_argument("--collect-live", action="store_true",
                        help="Commit a confirmed listing using live snapshots at an idle station")
    parser.add_argument("--native-rejected", action="store_true",
                        help="The in-game submission was visibly rejected; confirm that before resuming the watcher")
    parser.add_argument("--wait-seconds", type=int, default=20,
                        help="Wait up to 30 seconds for passive evidence. Zero checks once.")
    args = parser.parse_args(argv)
    owned = args.item is not None
    if owned:
        if args.item < 1 or args.before is None or args.before <= args.after:
            parser.error("An owned listing requires a positive item and a decision expiry after the listing window opens")
        if args.ticket is not None or args.next_watch_units is not None or args.next_watch_deadline is not None:
            parser.error("A ticket and a craft checkpoint require a craft claim")
    elif not args.ticket or args.before is not None:
        parser.error("A craft claim requires its ticket and uses its own checkpoint deadlines")
    if not 0 <= args.wait_seconds <= 30:
        parser.error("--wait-seconds must be between 0 and 30")
    if min(args.quantity, args.unit_price, args.after) < 1 or not 0 <= args.deposit_cap <= args.wallet_before:
        parser.error("Require a positive listing and a deposit cap covered by the starting wallet")
    if (args.next_watch_units is not None or args.next_watch_deadline is not None) and (
        args.next_watch_units is None or args.next_watch_units < 1
        or args.next_watch_deadline is None or args.next_watch_deadline <= args.after
    ):
        parser.error("Require positive watcher units and a deadline after the listing window opens")
    if args.next_watch_prepare_quote_refresh and not args.next_watch_units:
        parser.error("A quote refresh needs a next checkpoint watcher")
    if args.follow_watch and not args.next_watch_units:
        parser.error("Following the checkpoint requires a prepared next watcher")
    if args.native_rejected and not args.follow_watch:
        parser.error("A native submission rejection requires a prepared running-queue watcher")
    if args.next_watch_queue_completion and (not args.next_watch_units or args.next_watch_queue_completion[0] < 1
                                              or args.next_watch_queue_completion[1] < 0):
        parser.error("Queue completion requires a next watcher, input item and remaining quantity")
    cfg = config()
    if args.collect_live and (args.next_watch_units or not live_posting_enabled(cfg)):
        parser.error("--collect-live requires live posting capture and an idle station")
    started = time.monotonic()
    deadline = started + args.wait_seconds
    rejected_after = int(time.time()) if args.native_rejected else None
    previous_rejection_snapshot = None
    database = ROOT / "data/research.sqlite3"
    sessions = ROOT / "data/trading-sessions"
    receipt = {"schema": "wowquant.post_observe.v1", "trade_authorized": False, "status": "listing_not_observed"}
    receipt.update({"item": args.item} if owned else {"claim_id": args.claim_id, "ticket": args.ticket})
    observed_live_post = None
    try:
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            order = None if owned else craft_claim_orders(db, args.claim_id).get(args.ticket)
            while True:
                if not _strategy_active(sessions):
                    receipt["status"] = "owner_handoff"
                    break
                if not owned and (not order or args.quantity > order["target_output_units"] or not db.execute(
                    """SELECT 1 FROM craft_execution_claims
                        WHERE id=? AND character=? AND house=? AND released_at IS NULL""",
                    (args.claim_id, cfg["character"], cfg["house"]),
                ).fetchone()):
                    receipt["status"] = "claim_changed"
                    break
                now = time.time()
                bag = _observe_bag_stock(db, cfg, int(now))
                observed = matching_auction(
                    bag, item=args.item if owned else order["item"],
                    quantity=args.quantity, unit_price=args.unit_price, hours=args.hours, after=args.after,
                    before_cash=args.wallet_before, deposit_cap=args.deposit_cap, before=args.before,
                )
                if observed:
                    receipt.update(observed)
                    expected_item = args.item if owned else order["item"]
                    live_collect_argv = (
                        _prepared_live_post_collect_argv(args, observed, item=expected_item)
                        if live_posting_enabled(cfg) else None
                    )
                    if observed["status"] == "ambiguous_listing":
                        pending = pending_creation_signal(
                            bag, args.after, args.wallet_before, args.deposit_cap, before=args.before,
                        )
                        receipt["reconcile_followup"] = _reconcile_followup(args, cfg, pending=pending)
                    if observed["status"] == "listing_observed" and not args.next_watch_units:
                        if live_collect_argv is not None:
                            receipt["command_argv"] = live_collect_argv
                        elif owned:
                            receipt.update(
                                save_game_command="/reload",
                                command_argv=["./wowq", "collect", "--receipt", "--station", "auction_house"],
                            )
                    if observed["status"] == "listing_observed" and args.next_watch_units:
                        if live_collect_argv is not None:
                            receipt["live_post_collect_argv"] = live_collect_argv
                        if (
                            args.next_watch_units <= order["target_output_units"]
                            and time.time() < args.next_watch_deadline
                        ):
                            receipt["next_checkpoint_watch_argv"] = watch_argv(
                                args.claim_id, args.ticket, args.next_watch_units,
                                observed["listed_at"], args.next_watch_deadline,
                                prepare_quote_refresh=args.next_watch_prepare_quote_refresh,
                                pending_post=(observed["auction_id"], observed["wallet_copper"], observed["quantity"])
                                if args.next_watch_prepare_quote_refresh and observed["wallet_debit_copper"] > 0 else None,
                                queue_completion=args.next_watch_queue_completion,
                            )
                            if live_collect_argv is not None:
                                observed_live_post = ObservedLivePost(
                                    claim_id=args.claim_id,
                                    ticket=args.ticket,
                                    item=expected_item,
                                    auction_id=observed["auction_id"],
                                    quantity=observed["quantity"],
                                    unit_price_copper=observed.get("unit_price_copper", args.unit_price),
                                    listed_at=observed["listed_at"],
                                    after=args.after,
                                    wallet_before=args.wallet_before,
                                    wallet_after=observed["wallet_copper"],
                                    command_argv=tuple(live_collect_argv),
                                )
                        elif live_posting_enabled(cfg):
                            receipt["reconcile_followup"] = _reconcile_followup(
                                args, cfg, pending=(observed["auction_id"], observed["listed_at"]),
                            )
                    break
                if rejected_after is not None and now < args.next_watch_deadline:
                    rejected_at = rejection_snapshot(
                        bag, order["item"], args.quantity, args.wallet_before, args.after, rejected_after,
                    )
                    if rejected_at is not None and previous_rejection_snapshot is not None and (
                        rejected_at > previous_rejection_snapshot
                    ):
                        receipt.update(
                            status="submission_rejected", observed_at=rejected_at,
                            wallet_copper=bag["wallet_copper"], bag_units=bag["quantities"][order["item"]],
                            next_checkpoint_watch_argv=watch_argv(
                                args.claim_id, args.ticket, args.quantity, args.after, args.next_watch_deadline,
                                prepare_quote_refresh=args.next_watch_prepare_quote_refresh,
                                queue_completion=args.next_watch_queue_completion,
                            ),
                        )
                        break
                    previous_rejection_snapshot = rejected_at
                timestamp = time.monotonic()
                remaining = deadline - timestamp
                pending = pending_creation_signal(
                    bag, args.after, args.wallet_before, args.deposit_cap, before=args.before,
                )
                if args.wait_seconds and pending and not args.native_rejected:
                    limit = started + POST_CAPTURE_LIMIT_SECONDS - timestamp
                    if args.next_watch_deadline is not None:
                        cutoff = args.next_watch_deadline
                        if args.next_watch_prepare_quote_refresh:
                            cutoff -= CLAIM_QUOTE_REFRESH_LEAD_SECONDS
                        limit = min(limit, cutoff - now)
                    elif owned:
                        limit = min(limit, args.before - now)
                    remaining = max(remaining, limit)
                if remaining <= 0:
                    if pending:
                        receipt["created_signal"] = {"auction_id": pending[0], "at": pending[1]}
                    receipt["reconcile_followup"] = _reconcile_followup(args, cfg, pending=pending)
                    break
                time.sleep(min(2, remaining))
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
        receipt["status"] = "recheck_evidence"
        receipt.pop("live_post_collect_argv", None)
        receipt.pop("next_checkpoint_watch_argv", None)
        receipt.pop("command_argv", None)
        observed_live_post = None
    if receipt["status"] == "listing_observed" and (
            args.collect_live or (not args.next_watch_units and live_posting_enabled(cfg)
                                  and _matches_pending_executor_post(sessions, args, receipt))):
        try:
            _collect_observed_listing(cfg, args, receipt)
        except (OSError, sqlite3.Error):
            receipt["live_collection"] = {"status": "collector_unavailable"}
    print(json.dumps(receipt), flush=True)
    if args.follow_watch and (checkpoint := receipt.get("next_checkpoint_watch_argv")):
        follow_post = observed_live_post if receipt.get("status") == "listing_observed" else None
        if follow_post is None:
            watch_checkpoint(checkpoint[2:])
        else:
            watch_checkpoint(checkpoint[2:], observed_post=follow_post)
