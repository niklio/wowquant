"""Observe claim-bound vendor checkout in passive bags and wallet telemetry."""

import argparse
from contextlib import closing
import json
import sqlite3
import time

from .craft_execution import passive_bag_stock
from .craft_watch import _strategy_active
from .executor_decision import BAG_CAPTURE_COMMAND
from .store import ROOT, config, craft_claim_orders


THURMAN_MULLBY = "Thurman Mullby"
MAX_CHAT_COMMAND_BYTES = 255
VENDOR_COLLECTION_WAIT_SECONDS = 15


def checkout_quote_step(cfg, purchases, expires_at):
    """Prepare a read-only check for a single, previously verified unlimited merchant line."""
    if len(purchases) != 1:
        return {}
    purchase = purchases[0]
    if purchase["source"] != "npc_vendor":
        return {}
    item, name, merchant = purchase["item"], purchase["name"], purchase["merchant"]
    pack, quantity = purchase["pack_units"], purchase["quantity"]
    unit_price = purchase["quoted_worst_unit_price_copper"]
    total_cap = purchase["maximum_total_cost_copper"]
    verifications = cfg.get("npc_vendor_verifications") or {}
    record = verifications.get(str(item), verifications.get(item))
    if (not isinstance(record, dict) or record.get("verified") is not True
            or record.get("unlimited_stock") is not True or record.get("merchant") != merchant
            or not isinstance(name, str) or not name.isascii() or not name.isprintable()):
        return {}
    row = record.get("merchant_item_index")
    if (any(type(value) is not int or value <= 0 for value in (
        row, pack, quantity, unit_price, total_cap, expires_at,
    )) or quantity % pack):
        return {}
    max_pack_price = min(unit_price * pack, total_cap // (quantity // pack))
    if max_pack_price <= 0:
        return {}
    # Chat commands have a byte limit. Keep the exact checks in one native read.
    game_command = (
        f"/run local q=C_MerchantFrame.GetItemInfo({row}) "
        f"print(q and q.name=={json.dumps(name)} and q.stackCount=={pack} "
        f"and q.price>0 and q.price<={max_pack_price} and q.numAvailable==-1 "
        "and q.isPurchasable==true and q.hasExtendedCost==false "
        f'and time()<{expires_at} and "WQ OK" or "WQ BLOCK")'
    )
    if len(game_command.encode()) > MAX_CHAT_COMMAND_BYTES:
        return {}
    return {"merchant_quote_check": {
        "requires_merchant_window": merchant,
        "item": item,
        "merchant_item_index": row,
        "game_command": game_command,
        "required_result": "WQ OK",
    }}


def live_checkout_enabled(cfg):
    return all(cfg.get(flag) for flag in (
        "executor_live_merchant_enabled", "executor_live_bags_enabled", "executor_live_ledger_enabled",
    ))


def vendor_observer_step(claim_id, ticket_key, purchases, bag_units, cash, after, *, cfg):
    if (
        not purchases or any(row["source"] != "npc_vendor" for row in purchases)
        or type(cash) is not int or cash < 0
    ):
        return {}
    argv = [
        "./wowq", "vendor-observe", "--claim-id", claim_id, "--ticket", ticket_key,
        "--after", str(after), "--wallet-before", str(cash),
    ]
    if all(row.get("merchant") == THURMAN_MULLBY for row in purchases):
        argv.extend(["--merchant", THURMAN_MULLBY])
        if live_checkout_enabled(cfg):
            argv.append("--collect-live")
    for row in purchases:
        item = row["item"]
        argv.extend([
            "--line", str(item), str(bag_units.get(item, 0)), str(row["quantity"]),
            str(row["quoted_worst_unit_price_copper"]),
        ])
    return {"vendor_purchase_observe_argv": argv}


def observed_checkout(bag, lines, after, wallet_before):
    if not bag or bag["observed_at"] <= after:
        return {}
    wallet_debit = wallet_before - bag["wallet_copper"]
    observed = [
        {
            "item": item, "quantity": bag["quantities"].get(item, 0) - baseline,
            "expected_quantity": quantity, "quoted_unit_cap_copper": price,
        }
        for item, baseline, quantity, price in lines
    ]
    quoted_cap = sum(row["quantity"] * row["quoted_unit_cap_copper"] for row in observed)
    evidence = {
        "observed_at": bag["observed_at"], "wallet_copper": bag["wallet_copper"],
        "wallet_debit_copper": wallet_debit, "items": observed,
        "cost_cap_for_observed_units_copper": quoted_cap,
    }
    if (
        not all(0 <= row["quantity"] <= row["expected_quantity"] for row in observed)
        or not 0 <= wallet_debit <= quoted_cap
        or (quoted_cap > 0 and wallet_debit == 0)
    ):
        return {**evidence, "status": "purchase_evidence_mismatch"}
    if all(row["quantity"] == row["expected_quantity"] for row in observed):
        return {**evidence, "status": "purchase_awaiting_confirmation"}
    if any(row["quantity"] > 0 for row in observed):
        return {**evidence, "status": "partial_purchase_observed"}
    return {**evidence, "status": "purchase_not_observed"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claim-id", required=True)
    parser.add_argument("--ticket", required=True)
    parser.add_argument("--after", type=int, required=True)
    parser.add_argument("--wallet-before", type=int, required=True)
    parser.add_argument("--merchant", choices=(THURMAN_MULLBY,))
    parser.add_argument("--line", type=int, action="append", nargs=4, required=True,
                        metavar=("ITEM", "BASELINE_UNITS", "EXPECTED_UNITS", "UNIT_PRICE"))
    parser.add_argument("--wait-seconds", type=int, default=20)
    parser.add_argument("--collect-live", action="store_true",
                        help="Commit the observed merchant checkout before returning its route")
    args = parser.parse_args(argv)
    if args.after < 1 or args.wallet_before < 0 or not 0 <= args.wait_seconds <= 30:
        parser.error("Require a valid observation cutoff, wallet and wait of zero to 30 seconds")
    if (
        len({row[0] for row in args.line}) != len(args.line)
        or any(item < 1 or baseline < 0 or quantity < 1 or price < 1
               for item, baseline, quantity, price in args.line)
        or sum(quantity * price for _, _, quantity, price in args.line) > args.wallet_before
    ):
        parser.error("Require unique positive purchase lines covered by the starting wallet")

    cfg = config()
    live_checkpoint = live_checkout_enabled(cfg)
    if args.collect_live and not (live_checkpoint and args.merchant == THURMAN_MULLBY):
        parser.error("--collect-live requires live capture at the verified merchant")
    database = ROOT / "data/research.sqlite3"
    sessions = ROOT / "data/trading-sessions"
    deadline = time.monotonic() + args.wait_seconds
    receipt = {
        "schema": "wowquant.vendor_observe.v1", "claim_id": args.claim_id,
        "ticket": args.ticket, "trade_authorized": False, "status": "purchase_not_observed",
    }
    last = {}
    try:
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            order = craft_claim_orders(db, args.claim_id).get(args.ticket)
            while True:
                if not _strategy_active(sessions):
                    receipt["status"] = "owner_handoff"
                    break
                if not order or not db.execute(
                    """SELECT 1 FROM craft_execution_claims
                       WHERE id=? AND character=? AND house=? AND released_at IS NULL""",
                    (args.claim_id, cfg["character"], cfg["house"]),
                ).fetchone():
                    receipt["status"] = "claim_changed"
                    break
                sample = observed_checkout(
                    passive_bag_stock(db, cfg, int(time.time())),
                    args.line, args.after, args.wallet_before,
                )
                if (
                    sample.get("status") == last.get("status") == "purchase_awaiting_confirmation"
                    and sample["observed_at"] > last["observed_at"]
                    and sample["wallet_copper"] == last["wallet_copper"]
                ):
                    sample["status"] = "purchase_observed"
                elif (live_checkpoint and sample.get("status") == last.get("status") == "partial_purchase_observed"
                      and sample["observed_at"] > last["observed_at"]
                      and sample["wallet_copper"] == last["wallet_copper"]
                      and sample["items"] == last["items"]):
                    sample["status"] = "partial_purchase_confirmed"
                if sample:
                    last = sample
                remaining = deadline - time.monotonic()
                if sample.get("status") in ("purchase_observed", "partial_purchase_confirmed") or remaining <= 0:
                    receipt.update(last)
                    break
                time.sleep(min(2, remaining))
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
        receipt["status"] = "recheck_evidence"
    if args.merchant == THURMAN_MULLBY and receipt["status"] in ("purchase_observed", "partial_purchase_confirmed"):
        route = {
            "before_departure": {"close_panel": "merchant"},
            "navigate_argv": ["./wowq", "navigate", "thurman_mullby", "mailbox"],
            "on_completed_arrival": {
                "station": "mailbox",
                "game_command": BAG_CAPTURE_COMMAND,
                "save_game_command": "/reload",
                "collect_argv": ["./wowq", "collect", "--receipt", "--station", "mailbox"],
            },
        }
        if live_checkpoint:
            lines = [",".join(map(str, line)) for line in args.line]
            argv = ["./wowq", "collect", "--receipt", "--station", "unknown", "--vendor-at", args.merchant,
                    "--live-vendor-after", str(args.after), "--vendor-claim", args.claim_id,
                    "--vendor-ticket", args.ticket, "--vendor-wallet", str(args.wallet_before),
                    str(receipt["wallet_copper"])]
            for line in lines:
                argv.extend(["--vendor-line", line])
            route["before_departure_collect_argv"] = argv
            route["before_departure"]["requires_receipt_status"] = "vendor_purchase_committed"
            route["on_completed_arrival"] = {
                "station": "mailbox",
                "collect_argv": ["./wowq", "collect", "--receipt", "--station", "mailbox",
                                 "--live-bags-after", str(receipt["observed_at"])],
            }
            if args.collect_live:
                from .__main__ import live_vendor_receipt

                evidence = argparse.Namespace(
                    config=None, live_vendor_after=args.after, vendor_at=args.merchant,
                    vendor_claim=args.claim_id, vendor_ticket=args.ticket,
                    vendor_wallet=(args.wallet_before, receipt["wallet_copper"]), vendor_line=lines,
                )
                try:
                    result = live_vendor_receipt(evidence, cfg, evidence_wait_seconds=VENDOR_COLLECTION_WAIT_SECONDS)
                except (OSError, sqlite3.Error):
                    result = {"status": "collector_unavailable", "recheck_argv": argv}
                receipt["live_collection"] = result
                if result["status"] == "vendor_purchase_committed":
                    route.pop("before_departure_collect_argv")
                    route["before_departure"]["receipt_status"] = result["status"]
                else:
                    route["before_departure_collect_argv"] = result["recheck_argv"]
                    if result.get("recheck_game_command"):
                        route["before_departure"]["recheck_game_command"] = result["recheck_game_command"]
        receipt["after_purchase"] = route
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
