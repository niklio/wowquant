import argparse
import fcntl
import json
import math
import sqlite3
import subprocess
import sys
import time
import uuid
from contextlib import closing, nullcontext
from datetime import datetime
from pathlib import Path
from .store import ROOT,config,connect,collect,getmeta,matching_collection_commit


DECISION_REPORT_FIELDS = (
    "new_snapshots",
    "new_prices",
    "ledger_added",
    "depth_added",
    "personal_changed",
    "auction_events_added",
)
COLLECT_RECEIPT_LOCK_WAIT_SECONDS = 15


def scheduled_report_needed(counts):
    """Return whether passive local state can change the execution decision.

    Routine public-history backfills do not belong here.  They are useful for
    future forecasts, but treating every added version as a live decision
    event made the five-minute collector launch a multi-minute portfolio
    report on every pass.  New local snapshots, balances, depth and auction
    lifecycle events still request an immediate report.
    """
    return any(bool(counts.get(field, 0)) for field in DECISION_REPORT_FIELDS)


def scheduled_market_report_needed(db, cfg, now):
    """Retry a market vintage when an earlier report was skipped or timed out."""
    from .tape import BOOK

    latest = db.execute(
        "SELECT json_extract(payload, '$.feed_ts') FROM reports WHERE ts<=? ORDER BY ts DESC LIMIT 1",
        (now,),
    ).fetchone()
    return bool(db.execute(
        """SELECT 1 FROM history_points
           WHERE provider=? AND region=? AND house=? AND ts>? AND ts<=? AND observed_at<=?
           LIMIT 1""",
        (BOOK, cfg.get("region", "us"), cfg["house"], (latest[0] or 0) if latest else 0, now, now),
    ).fetchone())


def wait_for_decision_evidence(signature, original, deadline, *, clock=time.monotonic, sleep=time.sleep):
    while (remaining := deadline - clock()) > 0 and signature() == original:
        sleep(min(2, remaining))


def sale_attribution_hold(step):
    if step.get("reason_code") != "prior_sale_unattributed" or step.get("action") != "reconcile_claim_ambiguity":
        return None
    ids = step.get("ids") or {}
    return ids.get("claim_id"), ids.get("ticket_key"), ids.get("item"), step.get("reason")


def acquire_collector_lock(lock, wait_seconds, *, clock=time.monotonic, sleep=time.sleep):
    deadline = clock() + wait_seconds
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            remaining = deadline - clock()
            if remaining <= 0:
                return False
            sleep(min(0.2, remaining))


def decision_after_commit(station, config_path, *, vendor_at=None):
    args = ["--config", str(Path(config_path).resolve())] if config_path else []
    context = ["--vendor-at", vendor_at] if vendor_at is not None else []
    argv = ["./wowq", *args, "next-decision", "--station", station, *context]
    result = {"next_step": None, "recheck_argv": argv}
    try:
        output = subprocess.check_output(
            [sys.executable, "-m", "wowquant", *argv[1:], "--include-legacy"],
            cwd=ROOT, text=True, timeout=15,
        )
        decision = json.loads(output)
        if not isinstance(decision, dict) or not decision.get("action"):
            raise ValueError("Invalid next decision")
        quote = decision.get("quote_pass") or {}
        if quote.get("handled"):
            result["next_step"] = quote
        else:
            if not decision.get("fallback_to_legacy"):
                decision.pop("legacy", None)
            result["next_step"] = decision
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return result


def collect_decision_receipt(counts, station, config_path, *, vendor_at=None):
    receipt = {
        "schema": "wowquant.executor_collect.v1",
        "status": "collector_busy" if counts is None else "collected",
        "counts": counts,
    }
    if counts is None:
        args = ["--config", str(Path(config_path).resolve())] if config_path else []
        context = ["--vendor-at", vendor_at] if vendor_at is not None else []
        receipt["next_step"] = None
        receipt["recheck_argv"] = ["./wowq", *args, "collect", "--receipt", "--station", station, *context]
        return receipt
    receipt.update(decision_after_commit(station, config_path, vendor_at=vendor_at))
    if receipt["next_step"] is None:
        receipt["status"] = "recheck_required"
    return receipt


def auction_journal_gap_fields(exc):
    from .live_auction_journal import AuctionJournalGapError

    if not isinstance(exc, AuctionJournalGapError):
        return {}
    return {
        "recheck_game_command": exc.replay_command,
        "journal_gap": {"epoch": exc.epoch, "first": exc.first, "last": exc.last},
    }


def live_mail_transfer_receipt(args, cfg):
    from .executor_handoff import scheduler_task
    from .live_inventory import await_bag_checkpoint, import_bag_checkpoint
    from .live_mail import await_mail_checkpoint
    from .live_mail_pickup import pickup_baseline, prepare_mail_pickup

    argv = ["./wowq"]
    if args.config:
        argv.extend(["--config", str(Path(args.config).resolve())])
    argv.extend(["collect", "--receipt", "--station", "mailbox"])
    receipt = {"schema": "wowquant.executor_collect.v1", "next_step": None}
    prepare, token = args.prepare_mail_pickup, args.confirm_mail_pickup
    bound = args.live_mail_after
    if token is not None:
        recheck_argv = [*argv, "--confirm-mail-pickup", token]
        path = ROOT / "data/research.sqlite3"
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            try:
                baseline = pickup_baseline(db, cfg, token)
            except ValueError as exc:
                return {**receipt, "status": "mail_pickup_unprepared", "reason": str(exc)}
        if baseline.get("receipt"):
            return {**collect_decision_receipt({}, "mailbox", args.config),
                    "mail_pickup": baseline["receipt"], "reused_pickup_receipt": True}
        bound = baseline["after"]
    elif prepare is not None:
        recheck_argv = [*argv, "--live-mail-after", str(bound), "--prepare-mail-pickup", prepare]
        for flag, values in (("--mail-item-cap", args.mail_item_cap), ("--mail-return-cap", args.mail_return_cap)):
            for pair in values or []:
                recheck_argv.extend([flag, pair])
        if args.mail_copper_cap is not None:
            recheck_argv.extend(["--mail-copper-cap", str(args.mail_copper_cap)])
        if args.mail_copper_min:
            recheck_argv.extend(["--mail-copper-min", str(args.mail_copper_min)])
    else:
        recheck_argv = [*argv, "--live-mail-after", str(bound), "--live-bags-after", str(args.live_bags_after)]

    mail = await_mail_checkpoint(cfg, bound)
    if mail is None:
        return {**receipt, "status": "live_mail_unavailable", "recheck_argv": recheck_argv}
    bags = await_bag_checkpoint(cfg, max(mail[0]["at"], args.live_bags_after or bound))
    if bags is None:
        return {**receipt, "status": "live_inventory_unavailable", "recheck_argv": recheck_argv}

    ledger = None
    needs_ledger = (baseline["specification"].get("require_live_ledger") if token is not None
                    else not prepare and cfg.get("executor_live_ledger_enabled"))
    if needs_ledger:
        from .live_ledger import await_ledger_checkpoint

        ledger = await_ledger_checkpoint(cfg, max(1, mail[0]["at"] - 10))
        if ledger is None:
            return {**receipt, "status": "live_ledger_unavailable", "recheck_argv": recheck_argv,
                    "recheck_game_command": "/wqcheckpoint ledger"}
    journal = None
    if not prepare and cfg.get("executor_live_auction_journal_enabled"):
        from .live_auction_journal import await_auction_checkpoint

        journal = await_auction_checkpoint(cfg, max(1, mail[0]["at"] - 10))
        if journal is None:
            return {**receipt, "status": "live_auction_journal_unavailable", "recheck_argv": recheck_argv,
                    "recheck_game_command": "/wqcheckpoint ledger"}
    with (ROOT / "data/collector.lock").open("a") as lock:
        if not acquire_collector_lock(lock, COLLECT_RECEIPT_LOCK_WAIT_SECONDS):
            return {**receipt, "status": "collector_busy", "recheck_argv": recheck_argv}
        with closing(connect()) as db:
            captured_at = int(time.time())
            if scheduler_task(db, cfg, captured_at, "mailbox") is not None:
                return {**receipt, "status": "owner_handoff"}
            try:
                if prepare:
                    from .live_quote import parse_integers

                    caps = {str(item): qty for item, qty in map(parse_integers, args.mail_item_cap or [])}
                    returns = {str(item): qty for item, qty in map(parse_integers, args.mail_return_cap or [])}
                    spec = {"mode": prepare, "caps": caps, "return_caps": returns,
                            "maximum_copper": args.mail_copper_cap, "minimum_copper": args.mail_copper_min,
                            "require_live_ledger": bool(cfg.get("executor_live_ledger_enabled"))}
                    staged, fresh = prepare_mail_pickup(db, cfg, (*mail, bags), spec, captured_at)
                else:
                    _, _, proof = import_bag_checkpoint(db, cfg, bags, captured_at, mail=mail, pickup_token=token,
                                                        ledger=ledger, journal=journal)
            except ValueError as exc:
                return {**receipt, "status": "mail_transfer_unverified", "reason": str(exc),
                        "recheck_argv": recheck_argv, **auction_journal_gap_fields(exc)}
    if prepare:
        return {**receipt, "status": "mail_pickup_prepared" if fresh else "mail_pickup_pending",
                "pickup_authorized": fresh, "plan": staged["plan"] if fresh else None,
                "expires_at": staged["expires_at"],
                "after_mail_pickup_argv": [*argv, "--confirm-mail-pickup", staged["token"]]}
    result = collect_decision_receipt({"personal_changed": 2}, "mailbox", args.config)
    result["live_mail"] = {"observed_at": mail[0]["at"]}
    result["live_inventory"] = {"observed_at": bags["at"]}
    if proof is not None:
        result["mail_pickup"] = proof
    return result


def live_bank_receipt(args, cfg):
    from .executor_handoff import scheduler_task
    from .live_bank import await_bank_checkpoint, prepare_bank_withdrawal, withdrawal_baseline
    from .live_inventory import await_bag_checkpoint, import_bag_checkpoint
    from .live_quote import parse_integers

    argv = ["./wowq"]
    if args.config:
        argv.extend(["--config", str(Path(args.config).resolve())])
    argv.extend(["collect", "--receipt", "--station", "bank"])
    receipt = {"schema": "wowquant.executor_collect.v1", "next_step": None}
    token, expires = args.confirm_bank_withdrawal, args.prepare_bank_withdrawal
    bound = args.live_bank_after
    if token is not None:
        path = ROOT / "data/research.sqlite3"
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            try:
                baseline = withdrawal_baseline(db, cfg, token)
            except ValueError as exc:
                return {**receipt, "status": "bank_withdrawal_unprepared", "reason": str(exc)}
        if baseline.get("receipt"):
            return {**collect_decision_receipt({}, "bank", args.config),
                    "bank_withdrawal": baseline["receipt"], "reused_withdrawal_receipt": True}
        bound = baseline["after"]
        recheck = [*argv, "--confirm-bank-withdrawal", token]
    else:
        recheck = [*argv, "--live-bank-after", str(bound)]
        if expires is not None:
            recheck.extend(["--prepare-bank-withdrawal", str(expires)])
            for row in args.bank_item or []:
                recheck.extend(["--bank-item", row])

    bank = await_bank_checkpoint(cfg, bound)
    if bank is None:
        return {**receipt, "status": "live_bank_unavailable", "recheck_argv": recheck}
    bag = await_bag_checkpoint(cfg, bank["at"])
    if bag is None:
        return {**receipt, "status": "live_inventory_unavailable", "recheck_argv": recheck}

    with (ROOT / "data/collector.lock").open("a") as lock:
        if not acquire_collector_lock(lock, COLLECT_RECEIPT_LOCK_WAIT_SECONDS):
            return {**receipt, "status": "collector_busy", "recheck_argv": recheck}
        with closing(connect()) as db:
            now = int(time.time())
            if scheduler_task(db, cfg, now, "bank") is not None:
                return {**receipt, "status": "owner_handoff"}
            try:
                if expires is not None:
                    caps = {str(item): {"quantity": qty, "reserve": keep}
                            for item, qty, keep in map(parse_integers, args.bank_item)}
                    plan, fresh = prepare_bank_withdrawal(db, cfg, bank, bag, caps, expires, now)
                else:
                    _, _, proof = import_bag_checkpoint(db, cfg, bag, now, bank=bank, withdrawal_token=token)
            except ValueError as exc:
                return {**receipt, "status": "bank_transfer_unverified", "reason": str(exc),
                        "recheck_argv": recheck}
    if expires is not None:
        return {**receipt, "status": "bank_withdrawal_prepared" if fresh else "bank_withdrawal_pending",
                "withdrawal_authorized": fresh, "expires_at": plan["expires_at"],
                "items": plan["caps"] if fresh else None,
                "after_withdrawal_argv": [*argv, "--confirm-bank-withdrawal", plan["token"]]}
    result = collect_decision_receipt({"personal_changed": 2}, "bank", args.config)
    result["live_bank"] = {"observed_at": bank["at"]}
    result["live_inventory"] = {"observed_at": bag["at"]}
    if proof is not None:
        result["bank_withdrawal"] = proof
    return result


def verified_native_idle_claim(claim_id, after, now):
    from .executor_decision import session_in_flight_state

    proof = (session_in_flight_state() or {}).get("native_idle_checkpoint")
    if proof and proof["claim_id"] == claim_id and after <= proof["observed_at"] <= now:
        return proof
    return None


def record_native_idle_for_collection(args, cfg, recheck, now):
    from .executor_handoff import record_native_craft_idle, scheduler_task

    station = "auction_house"
    receipt = {
        "schema": "wowquant.executor_collect.v1", "next_step": None,
        "recheck_argv": [*recheck, "--record-native-idle-at", str(args.record_native_idle_at)],
    }
    with (ROOT / "data/collector.lock").open("a") as lock:
        if not acquire_collector_lock(lock, COLLECT_RECEIPT_LOCK_WAIT_SECONDS):
            return {**receipt, "status": "collector_busy"}
        with closing(connect()) as db:
            if scheduler_task(db, cfg, now, station) is not None:
                return {**receipt, "status": "owner_handoff"}
            claim = db.execute(
                """SELECT claimed_at FROM craft_execution_claims
                   WHERE id=? AND character=? AND house=? AND released_at IS NULL""",
                (args.native_idle_claim, cfg["character"], cfg["house"]),
            ).fetchone()
            if not claim or claim[0] > args.live_bags_after:
                return {**receipt, "status": "native_idle_claim_changed"}
            try:
                record_native_craft_idle(ROOT / "data/trading-sessions", args.native_idle_claim,
                                         args.record_native_idle_at, now)
            except BlockingIOError:
                return {**receipt, "status": "collector_busy"}
            except (OSError, ValueError, KeyError, TypeError) as exc:
                return {**receipt, "status": "native_idle_unverified", "reason": str(exc)}
    return None


def collection_wait_budget(evidence_wait_seconds):
    deadline = None if evidence_wait_seconds is None else time.monotonic() + evidence_wait_seconds

    def wait_budget(usual):
        return usual if deadline is None else min(usual, max(0, deadline - time.monotonic()))

    return wait_budget


def live_post_receipt(args, cfg, *, evidence_wait_seconds=None, expected_claim=None):
    from .executor_decision import session_in_flight_state
    from .executor_handoff import scheduler_task
    from .live_auction_journal import await_auction_checkpoint
    from .live_auctions import await_owned_checkpoint
    from .live_inventory import await_bag_checkpoint, import_bag_checkpoint
    from .live_ledger import await_ledger_checkpoint
    from .live_quote import await_commodity_scan

    wait_budget = collection_wait_budget(evidence_wait_seconds)
    station = "auction_house"
    after = args.live_post_after
    fields = ("auction_id", "item", "quantity", "unit_price", "listed_at", "wallet_before", "wallet_after")
    posting = dict(zip(fields, args.confirm_post))
    posting["after"] = after
    argv = ["./wowq"]
    if args.config:
        argv.extend(["--config", str(Path(args.config).resolve())])
    argv.extend(["collect", "--receipt", "--station", station, "--live-post-after", str(after),
                 "--confirm-post", *map(str, args.confirm_post)])
    if args.native_idle_claim:
        argv.extend(["--native-idle-claim", args.native_idle_claim, "--live-bags-after", str(args.live_bags_after)])
    if args.live_ledger_after is not None:
        argv.extend(["--live-ledger-after", str(args.live_ledger_after)])
    if args.live_scan_after is not None:
        argv.extend(["--live-scan-after", str(args.live_scan_after)])
        for item in args.scan_item:
            argv.extend(["--scan-item", str(item)])
    receipt = {"schema": "wowquant.executor_collect.v1", "next_step": None, "recheck_argv": argv}
    idle = None
    if args.native_idle_claim:
        if getattr(args, "record_native_idle_at", None) is not None:
            failure = record_native_idle_for_collection(args, cfg, argv, int(time.time()))
            if failure is not None:
                return failure
        idle = verified_native_idle_claim(args.native_idle_claim, args.live_bags_after, int(time.time()))
        if idle is None:
            return {**receipt, "status": "native_idle_proof_required"}
    listed = posting["listed_at"]
    idle_at = idle["observed_at"] if idle else 0
    owned = await_owned_checkpoint(cfg, max(listed, idle_at, args.live_ledger_after or 0),
                                   wait_seconds=wait_budget(24))
    if owned is None:
        return {**receipt, "status": "live_owned_unavailable", "recheck_game_command": "/wqcheckpoint"}
    owned_at = owned["saved"]["at"]
    reconcile_wallet = args.live_ledger_after is not None
    # A confirmed historical deposit can be reused for the exact observed
    # listing. Full wallet reconciliation still needs a current native ledger.
    ledger = await_ledger_checkpoint(cfg, owned_at if reconcile_wallet else listed, wait_seconds=wait_budget(45),
                                      maximum_age=60 if reconcile_wallet else 2400)
    if ledger is None:
        return {**receipt, "status": "live_ledger_unavailable", "recheck_game_command": "/wqcheckpoint ledger"}
    journal = await_auction_checkpoint(cfg, owned_at if reconcile_wallet else max(listed, idle_at),
                                        wait_seconds=wait_budget(45))
    if journal is None:
        return {**receipt, "status": "live_auction_journal_unavailable", "recheck_game_command": "/wqcheckpoint ledger"}
    scan = None
    if args.live_scan_after is not None:
        scan_bound = max(args.live_scan_after, idle_at)
        if reconcile_wallet:
            scan = await_commodity_scan(cfg, scan_bound, args.scan_item, wait_seconds=0)
        else:
            scan = await_commodity_scan(cfg, scan_bound, args.scan_item, wait_seconds=wait_budget(28))
            if scan is None:
                return {**receipt, "status": "live_scan_unavailable"}
    bag_after = max(owned_at, listed + 1, idle_at + 1, ledger["at"], journal["stamp"],
                    scan["finished_at"] if scan else 0)
    bag = await_bag_checkpoint(cfg, bag_after, wait_seconds=wait_budget(12))
    if bag is None:
        return {**receipt, "status": "live_inventory_unavailable"}
    with (ROOT / "data/collector.lock").open("a") as lock:
        if not acquire_collector_lock(lock, wait_budget(COLLECT_RECEIPT_LOCK_WAIT_SECONDS)):
            return {**receipt, "status": "collector_busy"}
        with closing(connect()) as db:
            captured_at = int(time.time())
            if scheduler_task(db, cfg, captured_at, station) is not None:
                return {**receipt, "status": "owner_handoff"}
            if idle and verified_native_idle_claim(args.native_idle_claim, args.live_bags_after, captured_at) != idle:
                return {**receipt, "status": "native_idle_proof_changed"}
            if expected_claim:
                recheck = ["./wowq", "next-decision", "--station", station]
                if (session_in_flight_state() or {}).keys() - {"native_idle_checkpoint"}:
                    return {**receipt, "status": "funded_post_capture_requires_idle_station",
                            "recheck_argv": recheck}
                if not db.execute(
                    """SELECT 1 FROM craft_execution_claims AS claim
                       JOIN craft_execution_claim_orders AS orders ON orders.claim_id=claim.id
                       WHERE claim.id=? AND orders.ticket_key=? AND orders.item=? AND claim.character=?
                         AND claim.house=? AND claim.released_at IS NULL""",
                    (*expected_claim, posting["item"], cfg["character"], cfg["house"]),
                ).fetchone():
                    return {**receipt, "status": "claim_changed", "recheck_argv": recheck}
            try:
                outcome, scan_outcome, proof = import_bag_checkpoint(
                    db, cfg, bag, captured_at, scan=scan, owned=owned, ledger=ledger, journal=journal, posting=posting,
                )
            except ValueError as exc:
                return {**receipt, "status": "live_post_unverified", "reason": str(exc),
                        **auction_journal_gap_fields(exc)}
    counts = {"personal_changed": 2, "depth_added": len(scan["items"]) if scan_outcome == "ingested" else 0}
    result = {
        **collect_decision_receipt(counts, station, args.config),
        "live_post": proof,
        "live_inventory": {"observed_at": bag["at"], "outcome": outcome},
    }
    if scan is not None:
        result["live_scan"] = {"started_at": scan["started_at"], "outcome": scan_outcome}
    if reconcile_wallet:
        result["live_auction_wallet_checkpoint"] = {
            "owned_at": owned_at, "ledger_at": ledger["at"], "journal_at": journal["stamp"],
        }
    return result


def auction_checkout_receipt(args, cfg):
    from .executor_decision import session_in_flight_state
    from .executor_handoff import scheduler_task
    from .live_inventory import await_bag_checkpoint, import_bag_checkpoint
    from .live_ledger import await_ledger_checkpoint

    station = "auction_house"
    config_args = ["--config", str(Path(args.config).resolve())] if args.config else []
    argv = ["./wowq", *config_args, "checkout-capture", "--claim-id", args.claim_id,
            "--claimed-at", str(args.claimed_at)]
    receipt = {"schema": "wowquant.executor_collect.v1", "next_step": None, "recheck_argv": argv}

    def action_in_flight():
        return (session_in_flight_state() or {}).keys() - {"native_idle_checkpoint"}

    if action_in_flight():
        return {**receipt, "status": "checkout_capture_requires_idle_station"}
    ledger = await_ledger_checkpoint(cfg, args.claimed_at + 1, wait_seconds=45)
    if ledger is None:
        return {**receipt, "status": "live_ledger_unavailable", "recheck_game_command": "/wqcheckpoint ledger"}
    bags = await_bag_checkpoint(cfg, ledger["at"] + 1)
    if bags is None:
        return {**receipt, "status": "live_inventory_unavailable"}
    with (ROOT / "data/collector.lock").open("a") as lock:
        if not acquire_collector_lock(lock, COLLECT_RECEIPT_LOCK_WAIT_SECONDS):
            return {**receipt, "status": "collector_busy"}
        with closing(connect()) as db:
            captured_at = int(time.time())
            if scheduler_task(db, cfg, captured_at, station) is not None:
                return {**receipt, "status": "owner_handoff"}
            if action_in_flight():
                return {**receipt, "status": "checkout_capture_requires_idle_station"}
            if not db.execute(
                """SELECT 1 FROM craft_execution_claims
                   WHERE id=? AND character=? AND house=? AND claimed_at=? AND released_at IS NULL""",
                (args.claim_id, cfg["character"], cfg["house"], args.claimed_at),
            ).fetchone():
                return {**receipt, "status": "checkout_claim_changed"}
            try:
                outcome, _, _ = import_bag_checkpoint(db, cfg, bags, captured_at, ledger=ledger)
            except ValueError as exc:
                return {**receipt, "status": "live_inventory_conflict", "reason": str(exc)}
    return {
        **collect_decision_receipt({"personal_changed": 2}, station, args.config),
        "live_inventory": {"observed_at": bags["at"], "outcome": outcome},
        "live_checkout": {"claim_id": args.claim_id, "ledger_observed_at": ledger["at"]},
    }


def live_vendor_receipt(args, cfg, *, evidence_wait_seconds=None):
    from .executor_handoff import scheduler_task
    from .live_inventory import await_bag_checkpoint, import_bag_checkpoint
    from .live_ledger import await_ledger_checkpoint
    from .live_quote import parse_integers

    after = args.live_vendor_after
    before_cash, after_cash = args.vendor_wallet
    expected = {"claim_id": args.vendor_claim, "ticket": args.vendor_ticket, "merchant": args.vendor_at,
                "after": after, "wallet_before": before_cash, "wallet_after": after_cash,
                "lines": list(map(parse_integers, args.vendor_line))}
    argv = ["./wowq"]
    if args.config:
        argv.extend(["--config", str(Path(args.config).resolve())])
    argv.extend(["collect", "--receipt", "--station", "unknown", "--vendor-at", args.vendor_at,
                 "--live-vendor-after", str(after), "--vendor-claim", args.vendor_claim,
                 "--vendor-ticket", args.vendor_ticket, "--vendor-wallet", str(before_cash), str(after_cash)])
    for line in args.vendor_line:
        argv.extend(["--vendor-line", line])
    receipt = {"schema": "wowquant.executor_collect.v1", "next_step": None, "recheck_argv": argv}

    wait_budget = collection_wait_budget(evidence_wait_seconds)
    ledger = await_ledger_checkpoint(cfg, after, wait_seconds=wait_budget(26))
    if ledger is None:
        return {**receipt, "status": "live_ledger_unavailable", "recheck_game_command": "/wqcheckpoint"}
    bag = await_bag_checkpoint(cfg, max(after + 1, ledger["at"]), wait_seconds=wait_budget(12))
    if bag is None:
        return {**receipt, "status": "live_inventory_unavailable"}
    with (ROOT / "data/collector.lock").open("a") as lock:
        if not acquire_collector_lock(lock, wait_budget(COLLECT_RECEIPT_LOCK_WAIT_SECONDS)):
            return {**receipt, "status": "collector_busy"}
        with closing(connect()) as db:
            captured_at = int(time.time())
            if scheduler_task(db, cfg, captured_at, "unknown") is not None:
                return {**receipt, "status": "owner_handoff"}
            try:
                outcome, _, proof = import_bag_checkpoint(db, cfg, bag, captured_at, ledger=ledger, vendor=expected)
            except ValueError as error:
                return {**receipt, "status": "vendor_purchase_unverified", "reason": str(error)}
    return {**receipt, "status": "vendor_purchase_committed", "vendor_purchase": proof,
            "live_inventory": {"observed_at": bag["at"], "outcome": outcome}}


def live_merchant_sale_receipt(args, cfg):
    from .executor_decision import session_in_flight_state
    from .executor_handoff import scheduler_task
    from .live_inventory import await_bag_checkpoint, import_bag_checkpoint
    from .live_ledger import await_ledger_checkpoint
    from .live_vendor import (merchant_sale_baseline, merchant_sale_confirm_argv, pending_merchant_sale,
                              prepare_merchant_sale)

    station, merchant = "unknown", args.vendor_at
    token, fields = args.confirm_vendor_sale, args.prepare_vendor_sale
    config_args = ["--config", str(Path(args.config).resolve())] if args.config else []
    receipt = {"schema": "wowquant.executor_collect.v1", "next_step": None, "sale_authorized": False}
    if token:
        argv = merchant_sale_confirm_argv(merchant, token)
        argv[1:1] = config_args
        receipt["recheck_argv"] = argv
        database = ROOT / "data/research.sqlite3"
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
            try:
                pending = merchant_sale_baseline(db, cfg, token)
            except ValueError as exc:
                return {**receipt, "status": "vendor_sale_unprepared", "reason": str(exc)}
        if pending["plan"]["merchant"] != merchant:
            return {**receipt, "status": "vendor_sale_unverified", "reason": "Merchant differs from the prepared sale"}
        if pending.get("receipt") is not None:
            return {**collect_decision_receipt({}, station, args.config, vendor_at=merchant),
                    "vendor_sale": pending["receipt"], "reused_vendor_sale_receipt": True, "sale_authorized": False}
        after = pending["after"] + 1
    else:
        after = args.live_vendor_sale_after
        argv = ["./wowq", *config_args, "collect", "--receipt", "--station", station, "--vendor-at", merchant,
                "--live-vendor-sale-after", str(after), "--prepare-vendor-sale", *map(str, fields)]
        if args.vendor_sale_order:
            argv.extend(["--vendor-sale-order", args.vendor_sale_order])
        receipt["recheck_argv"] = argv
    receipt["recheck_game_command"] = "/wqcheckpoint"

    live_ledger = await_ledger_checkpoint(cfg, after)
    if live_ledger is None:
        return {**receipt, "status": "live_ledger_unavailable"}
    bag = await_bag_checkpoint(cfg, live_ledger["at"] + (1 if token else 0))
    if bag is None:
        return {**receipt, "status": "live_inventory_unavailable"}
    with (ROOT / "data/collector.lock").open("a") as lock:
        if not acquire_collector_lock(lock, COLLECT_RECEIPT_LOCK_WAIT_SECONDS):
            return {**receipt, "status": "collector_busy"}
        with closing(connect()) as db:
            now = int(time.time())
            if scheduler_task(db, cfg, now, station) is not None:
                return {**receipt, "status": "owner_handoff"}
            if (session_in_flight_state() or {}).keys() - {"native_idle_checkpoint"}:
                return {**receipt, "status": "native_action_in_flight"}
            try:
                if token:
                    _, _, proof = import_bag_checkpoint(
                        db, cfg, bag, now, ledger=live_ledger,
                        vendor_sale={"token": token, "merchant": merchant, "ledger_at": live_ledger["at"]},
                    )
                else:
                    pending = pending_merchant_sale(db, cfg)
                    fresh = False
                    if not pending:
                        if now >= fields[-1]:
                            return {**receipt, "status": "vendor_sale_quote_expired"}
                        limits = dict(zip(("item", "quantity", "reserve", "unit_price", "recheck_by"), fields))
                        limits["order_id"] = args.vendor_sale_order
                        import_bag_checkpoint(db, cfg, bag, now, ledger=live_ledger)
                        pending, fresh = prepare_merchant_sale(db, cfg, merchant, limits, bag, live_ledger, now)
            except ValueError as exc:
                return {**receipt, "status": "vendor_sale_unverified", "reason": str(exc)}
    if token:
        return {**collect_decision_receipt({"personal_changed": 2}, station, args.config, vendor_at=merchant),
                "vendor_sale": proof, "sale_authorized": False}
    confirm = merchant_sale_confirm_argv(pending["plan"]["merchant"], pending["token"])
    confirm[1:1] = config_args
    return {
        **receipt, "status": "vendor_sale_prepared" if fresh else "vendor_sale_pending",
        "sale_authorized": fresh, "plan": pending["plan"] if fresh else None,
        "expires_at": pending["expires_at"], "after_vendor_sale_argv": confirm,
        "execution_limits": (["Sell only the prepared, unmodified tradable lot at the stated price or better.",
                              "Keep the reserved units and run after_vendor_sale_argv before any other transaction."]
                             if fresh else []),
    }


def live_handoff_receipt(args, cfg):
    from .executor_handoff import (current_queue_path, live_capture_authority, read_json, reconcile_inventory,
                                  write_queue)
    from .live_auctions import await_owned_checkpoint
    from .live_bank import await_bank_checkpoint
    from .live_inventory import await_bag_checkpoint, import_bag_checkpoint
    from .live_mail import await_mail_checkpoint
    from .live_quote import await_commodity_scan, import_commodity_scan

    station = "auction_house" if args.station == "ah" else args.station
    place, task = args.handoff_place, args.handoff_task
    after = args.handoff_after or int(time.time())
    argv = ["./wowq", "collect", "--receipt", "--station", station, "--handoff-task", task,
            "--handoff-place", place, "--handoff-after", str(after)]
    for item in args.scan_item or ():
        argv.extend(["--scan-item", str(item)])
    receipt = {"schema": "wowquant.executor_collect.v1", "next_step": None, "recheck_argv": argv,
               "handoff_task_id": task, "trading_authorized": False}
    try:
        path = current_queue_path()
        state = live_capture_authority(read_json(path), task, after, int(time.time()), place=place)
    except (OSError, ValueError, KeyError) as exc:
        return {**receipt, "status": "handoff_capture_unavailable", "reason": str(exc)}

    preflight = state["next_task"]["kind"] == "reconcile_inventory"
    endpoints, scan, bag = {}, None, None
    bag_after = after
    if place == "bank":
        bank = await_bank_checkpoint(cfg, after)
        if bank is None:
            return {**receipt, "status": "live_bank_unavailable"}
        endpoints["bank"] = bank
        bag_after = bank["at"]
    elif place == "mail":
        mail = await_mail_checkpoint(cfg, after)
        if mail is None:
            return {**receipt, "status": "live_mail_unavailable"}
        endpoints["mail"] = mail
        bag_after = mail[0]["at"]
    elif place in ("ah", "ah_neutral"):
        market = "faction" if place == "ah" else "neutral"
        owned = await_owned_checkpoint(cfg, after, market=market)
        if owned is None:
            return {**receipt, "status": "live_owned_unavailable", "recheck_game_command": "/wqcheckpoint"}
        endpoints["owned"] = owned
        bag_after = owned["saved"]["at"]
    if place == "quote":
        scan = await_commodity_scan(cfg, after, args.scan_item)
        if scan is None:
            return {**receipt, "status": "live_scan_unavailable",
                    "recheck_game_command": "/wqscan " + " ".join(map(str, args.scan_item))}
        bag_after = scan["finished_at"]
    else:
        if not preflight and place in ("merchant", "ah", "account"):
            from .live_ledger import await_ledger_checkpoint

            ledger = await_ledger_checkpoint(cfg, bag_after)
            if ledger is None:
                game = "/wqcheckpoint ledger" if place == "account" else "/wqcheckpoint"
                return {**receipt, "status": "live_ledger_unavailable", "recheck_game_command": game}
            endpoints["ledger"] = ledger
        if not preflight and place in ("ah", "account"):
            from .live_auction_journal import await_auction_checkpoint

            journal = await_auction_checkpoint(cfg, bag_after)
            if journal is None:
                return {**receipt, "status": "live_auction_journal_unavailable",
                        "recheck_game_command": "/wqcheckpoint ledger"}
            endpoints["journal"] = journal
        bag_after = max(bag_after, endpoints.get("ledger", {}).get("at", 0),
                        endpoints.get("journal", {}).get("stamp", 0))
        bag = await_bag_checkpoint(cfg, bag_after)
        if bag is None:
            return {**receipt, "status": "live_inventory_unavailable"}

    with (ROOT / "data/collector.lock").open("a") as collector:
        if not acquire_collector_lock(collector, COLLECT_RECEIPT_LOCK_WAIT_SECONDS):
            return {**receipt, "status": "collector_busy"}
        try:
            with path.with_suffix(".lock").open("a") as queue_lock:
                fcntl.flock(queue_lock, fcntl.LOCK_EX)
                now = int(time.time())
                if current_queue_path() != path:
                    return {**receipt, "status": "handoff_task_changed"}
                queue = read_json(path)
                validated = live_capture_authority(queue, task, after, now, place=place)
                capture = {"place": place, "observed_at": bag_after}
                with closing(connect()) as db:
                    if scan is not None:
                        if import_commodity_scan(db, cfg, scan, now) == "obsolete":
                            return {**receipt, "status": "live_scan_obsolete"}
                        capture["items"] = scan["items"]
                    else:
                        import_bag_checkpoint(db, cfg, bag, now, **endpoints)
                        capture["bags_observed_at"] = bag["at"]
                    if preflight:
                        reconciliation = reconcile_inventory(queue, db, cfg, now)
                if preflight:
                    captured = reconciliation.get("status") != "capture_inventory"
                    if captured:
                        write_queue(path, queue)
                    capture.update(missing=reconciliation.get("missing", {}), inventory_reconciled=captured)
                elif place != "quote":
                    markers = validated["next_task"].setdefault("live_captures", {})
                    previous = markers.get(place, {})
                    if capture["bags_observed_at"] >= previous.get("bags_observed_at", 0):
                        markers[place] = capture
                        write_queue(path, queue)
        except (OSError, ValueError, KeyError) as exc:
            return {**receipt, "status": "handoff_capture_unverified", "reason": str(exc),
                    **auction_journal_gap_fields(exc)}

    counts = {"depth_added": len(scan["items"])} if scan else {"personal_changed": 2}
    result = collect_decision_receipt(counts, station, None)
    return {**result, "handoff_task_id": task, "trading_authorized": False, "live_handoff": capture}



def collect_checkpoint(cfg):
    with (ROOT / "data/collector.lock").open("a") as lock:
        if not acquire_collector_lock(lock, 0):
            if not acquire_collector_lock(lock, COLLECT_RECEIPT_LOCK_WAIT_SECONDS):
                return None, False
            database = ROOT / "data/research.sqlite3"
            try:
                with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
                    db.execute("BEGIN")
                    matching = matching_collection_commit(db, cfg)
                if matching is not None:
                    return matching, True
            except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
                pass
        with closing(connect()) as db:
            return collect(db, cfg), False


def _emit_harness_upgrade_notice():
    """Once every 10 minutes on interactive executor CLI runs, advertise 1-shot `./wowq ui` tools on stderr."""
    import os
    if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("WOWQUANT_QUIET_HINTS"):
        return
    stamp_path = ROOT / "data" / "logs" / ".ui_exec_tip_seen"
    now = time.time()
    try:
        last = float(stamp_path.read_text().strip()) if stamp_path.exists() else 0.0
    except OSError:
        last = 0.0
    except ValueError:
        last = 0.0
    if now - last < 600:
        return
    try:
        stamp_path.parent.mkdir(parents=True, exist_ok=True)
        stamp_path.write_text(str(now))
    except OSError:
        pass
    sys.stderr.write(
        "[HARNESS UPGRADE] Fast 1-shot atomic CLI commands are live (replaces multi-turn wow_ui + printf + checkpoint + screenshot loops):\n"
        "  - ./wowq ui scan --items 279981 --bags --owned  (now auto-sends /wqcheckpoint so live bags+owned land immediately)\n"
        "  - ./wowq ui post-commit --claim-id <id> --ticket <t> --item 279981 --name \"Basic Campfire Kit\" --quantity <q> --unit-price <c> --hours <2|8|24> --wallet-before <w> --deposit-cap <q> [--auto-release] [--queue-craft Cooking 1229737 60]  (modal timing + g/s/c fixed)\n"
        "  - ./wowq ui craft --profession Cooking --recipe 1229737 --count 60\n"
        "  - ./wowq ui checkpoint --station auction_house [--confirm-cancel <aid>]\n"
        "  - ./wowq ui mail-gold --copper-cap <cap> [--open-mailbox]\n"
        "  - ./wowq ui go <from> <to>  (closes UI, navigates, auto-runs start_recovery on refusal, opens target UI)\n"
        "  - ./wowq ui chat \"/wqscan 279981\"  (bulletproof: unfocuses AH + uses `/` without Escape)\n"
        "  - ./wowq ui relog --open-ah  (1-shot stuck AH throttle recovery)\n"
        "  - Warm ./wowq report now stays cached (~6s) after forecast_service BrokenPipe fix.\n"
    )


def main():
    if sys.argv[1:2] in (["collect"], ["next-decision"], ["next-task"], ["craft-batch-claim"], ["craft-claim"]):
        _emit_harness_upgrade_notice()
    if sys.argv[1:2] == ["navigate"]:
        from navigation.go_station import main as navigate
        raise SystemExit(navigate(sys.argv[2:]))
    if sys.argv[1:2] == ["station-ui"]:
        from navigation.station_ui import main as station_ui
        raise SystemExit(station_ui(sys.argv[2:]))
    if sys.argv[1:2] == ["route-recovery"]:
        from navigation.route_recovery import main as route_recovery
        raise SystemExit(route_recovery(sys.argv[2:]))
    if sys.argv[1:2] == ["craft-watch"]:
        from .craft_watch import main as craft_watch
        raise SystemExit(craft_watch(sys.argv[2:]))
    if sys.argv[1:2] == ["post-observe"]:
        from .post_observe import main as post_observe
        raise SystemExit(post_observe(sys.argv[2:]))
    if sys.argv[1:2] == ["vendor-observe"]:
        from .vendor_observe import main as vendor_observe
        raise SystemExit(vendor_observe(sys.argv[2:]))
    if sys.argv[1:2] == ["ui"]:
        from .ui_exec import main as ui_exec
        raise SystemExit(ui_exec(sys.argv[2:]))
    parser=argparse.ArgumentParser(description="Continuous WoW auction forecasting and fee-aware risk allocation.")
    parser.add_argument("--config")
    subs=parser.add_subparsers(dest="command",required=True)
    subs.add_parser("navigate", help="travel between the mailbox, Auction House and forge")
    subs.add_parser("station-ui", help="observe a usable station window")
    subs.add_parser("route-recovery", help="interpret a signed runner receipt read-only")
    subs.add_parser("craft-watch", help="wait for a passive craft checkpoint")
    subs.add_parser("post-observe", help="observe one expected auction listing")
    subs.add_parser("vendor-observe", help="observe claim-bound merchant purchases")
    subs.add_parser("ui", help="atomic UI + harness execution helpers (chat, scan, post-commit, checkpoint)")
    collector = subs.add_parser("collect", help="Import saved auction and inventory observations")
    collector.add_argument("--receipt", action="store_true", help="Return collection counts and the next executor decision")
    collector.add_argument("--station", choices=("unknown","mailbox","auction_house","ah","forge","bank"),
                           default="unknown", help="Current verified station for the receipt")
    collector.add_argument("--vendor-at", help="Verified open merchant window for the next decision in the receipt")
    collector.add_argument("--handoff-task")
    collector.add_argument("--handoff-place", choices=("bags", "bank", "mail", "ah", "ah_neutral", "merchant", "quote", "account"))
    collector.add_argument("--handoff-after", type=int)
    collector.add_argument("--live-vendor-sale-after", type=int)
    collector.add_argument("--prepare-vendor-sale", type=int, nargs=5,
                           metavar=("ITEM", "UNITS", "RESERVE", "UNIT_MIN", "EXPIRES"))
    collector.add_argument("--confirm-vendor-sale")
    collector.add_argument("--vendor-sale-order")
    collector.add_argument("--live-vendor-after", type=int, help="Collect an observed claim-bound vendor purchase")
    collector.add_argument("--vendor-claim")
    collector.add_argument("--vendor-ticket")
    collector.add_argument("--vendor-wallet", type=int, nargs=2, metavar=("BEFORE", "AFTER"))
    collector.add_argument("--vendor-line", action="append", metavar="ITEM,BASELINE,UNITS,UNIT_CAP")
    collector.add_argument("--live-scan-after", type=int, help="Collect the expected live quote scan at or after this time")
    collector.add_argument("--scan-item", type=int, action="append", help="Expected live quote item, in scan order")
    collector.add_argument("--live-mail-after", type=int, help="Collect the complete live inbox snapshot at or after this time")
    collector.add_argument("--prepare-mail-pickup", choices=("buyer", "returned", "mixed", "proceeds"))
    collector.add_argument("--confirm-mail-pickup")
    collector.add_argument("--mail-item-cap", action="append")
    collector.add_argument("--mail-return-cap", action="append")
    collector.add_argument("--mail-copper-cap", type=int)
    collector.add_argument("--mail-copper-min", type=int, default=0)
    collector.add_argument("--live-bank-after", type=int, help="Collect complete personal bank stock at or after this time")
    collector.add_argument("--prepare-bank-withdrawal", type=int, metavar="RECHECK_BY")
    collector.add_argument("--confirm-bank-withdrawal")
    collector.add_argument("--bank-item", action="append", metavar="ITEM,UNITS,RESERVE")
    collector.add_argument("--live-ledger-after", type=int, help="Collect a native transaction checkpoint at or after this time")
    collector.add_argument("--live-bags-after", type=int, help="Collect complete live bags at or after this time")
    collector.add_argument("--native-idle-claim", help="Require a verified native queue stop for this claim")
    collector.add_argument("--record-native-idle-at", type=int, metavar="VERIFIED_IDLE_EPOCH",
                           help="Record the executor's verified native idle observation before collecting")
    collector.add_argument("--live-owned-after", type=int, help="Collect a complete My Auctions observation at or after this time")
    collector.add_argument("--live-post-after", type=int, help="Collect an observed auction posting without a UI reload")
    collector.add_argument("--confirm-post", type=int, nargs=7,
                           metavar=("AUCTION", "ITEM", "UNITS", "UNIT_PRICE", "LISTED_AT", "CASH_BEFORE", "CASH_AFTER"))
    collector.add_argument("--confirm-cancel", type=int, nargs=5, metavar=("AUCTION", "ITEM", "UNITS", "UNIT_PRICE", "BEFORE"),
                           help="Require native cancellation evidence for the selected listing and quote window")
    checkout_capture = subs.add_parser("checkout-capture", help="Collect live bags and ledger after an auction checkout")
    checkout_capture.add_argument("--claim-id", required=True)
    checkout_capture.add_argument("--claimed-at", type=int, required=True)
    for name in ("run","status","walkforward","forward","tick"):
        subs.add_parser(name)
    report_cmd = subs.add_parser("report", help="Build the portfolio report")
    report_cmd.add_argument("--receipt", action="store_true", help="Wait for one terminal scheduler receipt")
    report_cmd.add_argument("--station", choices=("unknown","mailbox","auction_house","ah","forge","bank"),
                            default="unknown")
    report_cmd.add_argument("--vendor-at")
    report_cmd.add_argument("--await-publication", type=int, metavar="REPORT_TS",
                            help="Wait for the active build to publish a newer report without starting another build")
    claim = subs.add_parser("craft-claim",help="Claim one verified opening craft and its net purchase cap")
    claim.add_argument("--report-ts",type=int,required=True)
    claim.add_argument("--ticket",required=True)
    claim.add_argument("--after-scan",type=int,help="Revalidate against the named completed depth scan.")
    claim.add_argument("--max-batches",type=int,help="Claim a smaller affordable partial craft lot (1..craft_batches).")
    batch = subs.add_parser("craft-batch-claim",help="Claim one combined auction-house basket for several crafts")
    batch.add_argument("--report-ts",type=int,required=True)
    batch.add_argument("--ticket",action="append",required=True,help="Include a checked craft ticket. Repeat for each ticket.")
    batch.add_argument("--after-scan",type=int,help="Revalidate against the named completed depth scan.")
    release = subs.add_parser("craft-release",help="Release an opening craft claim after fresh reconciliation")
    release.add_argument("--claim-id",required=True)
    release.add_argument("--receipt", action="store_true", help="Return the next executor decision after release")
    release.add_argument("--station", choices=("unknown", "mailbox", "auction_house", "ah", "forge", "bank"),
                         default="unknown", help="Current verified station for the receipt")
    release.add_argument("--after-adverse-checkpoint", action="store_true",
                         help="Revalidate the adverse partial-claim decision before releasing")
    progress = subs.add_parser("craft-progress", help="Read recent released-claim progress from saved evidence")
    progress.add_argument("--claim-id", required=True)
    reconcile_post = subs.add_parser(
        "craft-reconcile-posting",
        help="Record one immutable, corroborated external posting receipt for an active craft claim order",
    )
    reconcile_post.add_argument("--claim-id",required=True)
    reconcile_post.add_argument("--ticket",required=True)
    reconcile_post.add_argument("--auction-id",type=int,required=True)
    reconcile_post.add_argument("--receipt",required=True,help="Path to the immutable external posting receipt JSON file")
    reconcile_post.add_argument("--note",default="",help="Optional audit note for provenance")
    task = subs.add_parser("next-task",help="Select one next executor task from current recorded state")
    task.add_argument("--station",choices=("unknown","mailbox","auction_house","ah","forge","bank"),default="unknown",
                      help="Current verified station, or unknown if position is uncertain")
    task.add_argument("--vendor-at",help="Name of the merchant whose in-game window is currently open")
    task.add_argument("--forecast-pending", type=int, help=argparse.SUPPRESS)
    task.add_argument("--compact",action="store_true",
                      help="Attach additive wowquant.executor_decision.v1 compact_decision field")
    task.add_argument("--canary",
                      help="Override canary switches: 'all', 'none', or comma-separated subset of craft_claim,checkout,posting,mailbox")
    task.add_argument("--in-flight",
                      help="Fail closed for an active or unknown in-flight action label")
    compact_cmd = subs.add_parser(
        "next-decision",
        help="Return one compact deterministic executor decision (wowquant.executor_decision.v1)",
    )
    compact_cmd.add_argument("--station",choices=("unknown","mailbox","auction_house","ah","forge","bank"),default="unknown",
                             help="Current verified station, or unknown if position is uncertain")
    compact_cmd.add_argument("--vendor-at",help="Name of the merchant whose in-game window is currently open")
    compact_cmd.add_argument("--canary",
                             help="Override canary switches: 'all', 'none', or comma-separated subset of craft_claim,checkout,posting,mailbox")
    compact_cmd.add_argument("--in-flight",
                             help="Fail closed for an active or unknown in-flight action label")
    compact_cmd.add_argument("--include-legacy",action="store_true",
                             help="Include the full legacy wowquant.next_task.v1 payload under 'legacy'")
    compact_cmd.add_argument("--wait-seconds", type=int, default=0,
                             help="Wait up to one minute for new evidence on a sale reconciliation hold")
    for decision_cmd in (task, compact_cmd):
        decision_cmd.add_argument("--ordinary-free-slots", type=int,
                                  help="Current verified ordinary bag space for a mailbox pickup tranche")
    sale = subs.add_parser("skillup-sale", help="Enroll owned, finished Blacksmithing skill-up stock for sale")
    sale.add_argument("--item", type=int, required=True, help="Exact tradable item ID")
    sale.add_argument("--quantity", type=int, required=True, help="Maximum units authorized for sale")
    sale.add_argument("--keep", type=int, help="Personal units to reserve in verified stock")
    sale.add_argument("--basis-copper", type=int, help="Cost of materials and crafting per finished unit")
    sale.add_argument("--hours", type=int, default=72, help="Sale target window, measured from enrollment")
    sale.add_argument("--receipt", help="Stable completed-craft receipt identifier, required to add more of an enrolled SKU")
    subs.add_parser(
        "acquisition",
        help="Build the blocked, research-only frontier for recipes not yet known",
    )
    history=subs.add_parser("history",help="Backfill/refresh public hourly quotes; cached for six hours")
    history.add_argument("--limit",type=int,default=None,help="Maximum item requests this run")
    back=subs.add_parser("backtest",help="Run the legacy fixed-hour replay with historical market flow and cash accounting")
    back.add_argument("--hour-utc",type=int,choices=range(24),metavar="0..23",help="Daily UTC market snapshot hour, default is latest available hour")
    back.add_argument("--start-gold",type=float,help="Flat test capital, default is recorded cash plus receivables")
    back.add_argument("--compare-hour-utc",type=int,choices=range(24),metavar="0..23",help="Replay a second daily session time with independent account balances")
    mark=subs.add_parser("mark",help="Record reconciled strategy NAV in GOLD, after the daily session")
    for k in ("cash","inventory","deposits","receivables"):
        mark.add_argument("--"+k,type=float)
    mark.add_argument('--external-flow',type=float,required=True)
    mark.add_argument('--from-addon',action='store_true',help='Read NAV components from recorded addon data')
    mark.add_argument("--day",default=None);mark.add_argument("--note",required=True)
    fill=subs.add_parser("fill",help="Log an actually executed fill; amounts in GOLD")
    fill.add_argument("--item",type=int,required=True);fill.add_argument("--side",choices=["buy","post","sell","craft","cancel","expire"],required=True)
    fill.add_argument("--qty",type=float,required=True);fill.add_argument("--price",type=float,required=True,help="Gross unit price in gold. For upstream craft, use actual material cost per produced unit.")
    fill.add_argument("--fee",type=float,default=0);fill.add_argument("--deposit",type=float,default=0)
    fill.add_argument("--strategy",default="manual");fill.add_argument("--report-ts",type=int)
    fill.add_argument("--post-in",type=int,choices=(0,24),help="Upstream posting delay in hours if the saved wallet and after-mail tickets differ")
    fill.add_argument("--note",required=True)
    args=parser.parse_args();cfg=config(args.config);now=int(time.time())
    if args.command == "collect" and args.record_native_idle_at is not None:
        if (not args.native_idle_claim or args.live_bags_after is None
                or not 0 < args.live_bags_after <= args.record_native_idle_at <= now):
            parser.error("Recording native idle requires a claim, a current verified observation, and live bag collection")
    if args.command == "checkout-capture":
        if (not 0 < args.claimed_at <= now
                or not (cfg.get("executor_live_bags_enabled") and cfg.get("executor_live_ledger_enabled"))):
            parser.error("Auction checkout capture requires a valid claim timestamp and live bags and ledger")
        print(json.dumps(auction_checkout_receipt(args, cfg), allow_nan=False))
        return
    if args.command == "craft-progress":
        from .claim_progress import released_claim_progress

        database = ROOT / "data/research.sqlite3"
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")
            receipt = released_claim_progress(db, cfg, args.claim_id, now)
        print(json.dumps(receipt, allow_nan=False))
        return
    if args.command in ("next-task","next-decision"):
        from .executor_handoff import scheduler_task
        from .next_task import MAX_EXECUTOR_WAIT_SECONDS, next_task
        wait_seconds = getattr(args, "wait_seconds", 0)
        if not 0 <= wait_seconds <= MAX_EXECUTOR_WAIT_SECONDS:
            parser.error(f"--wait-seconds must be between 0 and {MAX_EXECUTOR_WAIT_SECONDS}")
        if args.ordinary_free_slots is not None and (args.station != "mailbox" or args.ordinary_free_slots < 0):
            parser.error("--ordinary-free-slots requires a nonnegative verified count at the mailbox")
        compact_requested = (args.command == "next-decision" or getattr(args, "compact", False)
                             or args.canary is not None or args.ordinary_free_slots is not None)
        compact_enabled = (cfg.get("executor_decision_canaries") or {}).get("enabled", False)
        quote_enabled = cfg.get("executor_quote_pass_enabled", False)
        canary_overrides = None
        if compact_requested or compact_enabled or quote_enabled:
            from .executor_decision import parse_canary_flag, session_in_flight_state
            try:
                canary_overrides = parse_canary_flag(args.canary)
            except ValueError as exc:
                parser.error(str(exc))
        path = ROOT / "data/research.sqlite3"
        station = "auction_house" if args.station == "ah" else args.station
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row

            def read_decision(as_of):
                in_flight = None
                if args.config is None and (compact_requested or compact_enabled or quote_enabled):
                    in_flight = session_in_flight_state()
                if args.in_flight:
                    in_flight = {**(in_flight or {}), "unknown_action": args.in_flight}
                db.execute("BEGIN")
                try:
                    handoff = scheduler_task(db, cfg, as_of, station) if args.config is None else None
                    decision = next_task(
                        db, cfg, as_of, station=station, vendor_at=args.vendor_at,
                        include_compact=compact_requested, handoff_task=handoff,
                        canaries=canary_overrides, in_flight=in_flight,
                        ordinary_free_slots=args.ordinary_free_slots,
                        pending_forecast_ts=getattr(args, "forecast_pending", None),
                    )
                    if quote_enabled and handoff is None and not ((in_flight or {}).keys() - {"native_idle_checkpoint"}):
                        from .quote_pass import plan_quote_pass_from_db, selected_quote_task
                        if selected_quote_task(decision)["kind"] in ("refresh_books", "refresh_report"):
                            quote_pass = plan_quote_pass_from_db(db, cfg, decision, now=as_of)
                            if args.config is not None and quote_pass.get("capture_transport") == "passive_character_feed":
                                for key in ("on_completed_arrival_argv", "after_completed_scan_argv", "command_argv"):
                                    if key in quote_pass:
                                        argv = quote_pass[key]
                                        quote_pass[key] = [argv[0], "--config", args.config, *argv[1:]]
                            decision["quote_pass"] = quote_pass
                finally:
                    db.rollback()
                return decision, handoff

            def evidence_signature():
                revision = db.execute("PRAGMA data_version").fetchone()[0]
                if args.config is not None:
                    return revision, None, None
                return revision, session_in_flight_state(), scheduler_task(db, cfg, int(time.time()), station)

            original = evidence_signature() if wait_seconds else None
            decision, handoff = read_decision(now)
            compact = decision.get("compact_decision", {})
            pending_sale = sale_attribution_hold(compact) if wait_seconds else None
            if pending_sale is not None:
                remaining = min(wait_seconds, compact["recheck_at"] - time.time())
                deadline = time.monotonic() + remaining
                while True:
                    wait_for_decision_evidence(evidence_signature, original, deadline)
                    original = evidence_signature()
                    cfg = config(args.config)
                    quote_enabled = cfg.get("executor_quote_pass_enabled", False)
                    decision, handoff = read_decision(int(time.time()))
                    current_sale = sale_attribution_hold(decision.get("compact_decision", {}))
                    if current_sale != pending_sale or time.monotonic() >= deadline:
                        break
            if args.command == "next-decision":
                legacy = decision
                decision = legacy.pop("compact_decision")
                if "quote_pass" in legacy:
                    decision["quote_pass"] = legacy["quote_pass"]
                if args.include_legacy:
                    decision["legacy"] = legacy
            elif compact_enabled or quote_enabled:
                task = decision["task"]
                compact = decision.get("compact_decision", {})
                quote_pass = decision.get("quote_pass", {})
                if quote_pass.get("handled"):
                    checks = quote_pass if quote_pass.get("capture_transport") == "passive_character_feed" else task
                    task["checks"] = ["Use quote_pass for this scan or report step.", *checks.get("checks", [])]
                    if task["kind"] == "refresh_report" and quote_pass["action"] == "run_report":
                        report_argv = list(quote_pass["command_argv"])
                        if args.config is not None:
                            report_argv[1:1] = ["--config", args.config]
                        if args.vendor_at:
                            report_argv.extend(["--vendor-at", args.vendor_at])
                        task["command_argv"] = report_argv
                elif compact.get("status") in ("ready", "wait", "exception") and handoff is None:
                    task["checks"] = ["Use compact_decision for the exact next step or reconciliation hold.",
                                      *task.get("checks", [])]
            print(json.dumps(decision,indent=2,allow_nan=False))
        return
    if args.command == "report" and args.await_publication is not None and (
            not args.receipt or args.await_publication < 0):
        parser.error("--await-publication requires --receipt and a nonnegative report timestamp")
    if args.command == "report" and args.receipt:
        from .executor_report import report_receipt
        receipt = report_receipt(args.station, args.vendor_at, args.config, await_publication=args.await_publication)
        print(json.dumps(receipt, allow_nan=False))
        return
    if args.command == "collect" and any(value is not None for value in (
            args.handoff_task, args.handoff_place, args.handoff_after)):
        from .executor_handoff import HANDOFF_CAPTURE_STATIONS, live_handoff_enabled

        station = "auction_house" if args.station == "ah" else args.station
        if (not args.receipt or args.config or not live_handoff_enabled(cfg)
                or not args.handoff_task or not args.handoff_place
                or (args.handoff_after is not None and not 0 < args.handoff_after <= now)
                or (args.handoff_place == "quote" and (not args.handoff_after or not args.scan_item
                    or len(args.scan_item) > 25 or min(args.scan_item) <= 0
                    or len(set(args.scan_item)) != len(args.scan_item)))
                or (args.handoff_place != "quote" and args.scan_item is not None)
                or station != (HANDOFF_CAPTURE_STATIONS.get(args.handoff_place) or station)
                or any(value is not None for value in (
                    args.vendor_at, args.live_vendor_sale_after, args.prepare_vendor_sale, args.confirm_vendor_sale,
                    args.vendor_sale_order, args.live_vendor_after, args.vendor_claim, args.vendor_ticket,
                    args.vendor_wallet, args.vendor_line, args.live_scan_after, args.live_post_after,
                    args.confirm_post, args.live_ledger_after, args.live_owned_after, args.confirm_cancel,
                    args.live_mail_after, args.live_bags_after, args.live_bank_after, args.prepare_mail_pickup,
                    args.confirm_mail_pickup, args.prepare_bank_withdrawal, args.confirm_bank_withdrawal,
                    args.native_idle_claim,
                ))):
            parser.error("Handback collection requires one live observation at the verified station")
        print(json.dumps(live_handoff_receipt(args, cfg), allow_nan=False))
        return
    if args.command == "collect" and any(value is not None for value in (
            args.live_vendor_sale_after, args.prepare_vendor_sale, args.confirm_vendor_sale, args.vendor_sale_order)):
        from .next_task import SKILLUP_SALE_MERCHANT

        if (not args.receipt or args.station != "unknown" or args.vendor_at != SKILLUP_SALE_MERCHANT
                or any(value is not None for value in (
                    args.live_vendor_after, args.vendor_claim, args.vendor_ticket, args.vendor_wallet, args.vendor_line,
                    args.live_scan_after, args.scan_item, args.live_post_after, args.confirm_post,
                    args.live_ledger_after, args.live_owned_after, args.confirm_cancel, args.live_mail_after,
                    args.live_bags_after, args.live_bank_after, args.prepare_mail_pickup, args.confirm_mail_pickup,
                    args.prepare_bank_withdrawal, args.confirm_bank_withdrawal, args.native_idle_claim,
                ))):
            parser.error("Merchant sales require one scoped receipt and a verified merchant")
        if args.confirm_vendor_sale is not None:
            if (args.prepare_vendor_sale is not None or args.live_vendor_sale_after is not None
                    or args.vendor_sale_order is not None or len(args.confirm_vendor_sale) != 32
                    or any(c not in "0123456789abcdef" for c in args.confirm_vendor_sale)):
                parser.error("Merchant sale confirmation requires only the prepared token")
        else:
            if args.prepare_vendor_sale is None or not 0 < (args.live_vendor_sale_after or 0) <= now:
                parser.error("Merchant sale preparation requires a live observation bound")
            item, units, reserve, unit_price, expires = args.prepare_vendor_sale
            if min(item, units, unit_price) <= 0 or reserve < 0 or expires <= now:
                parser.error("Merchant sale needs a positive lot and payout within the approved quote window")
        print(json.dumps(live_merchant_sale_receipt(args, cfg), allow_nan=False))
        return
    if args.command == "collect" and any(value is not None for value in (
            args.live_vendor_after, args.vendor_claim, args.vendor_ticket, args.vendor_wallet, args.vendor_line)):
        from .live_quote import parse_integers
        from .vendor_observe import THURMAN_MULLBY

        if (not args.receipt or args.station != "unknown" or args.vendor_at != THURMAN_MULLBY
                or not (args.vendor_claim and args.vendor_ticket and args.vendor_wallet and args.vendor_line)
                or not 0 < (args.live_vendor_after or 0) <= now
                or any(value is not None for value in (
                    args.live_scan_after, args.scan_item, args.live_post_after, args.confirm_post,
                    args.live_ledger_after, args.live_owned_after, args.confirm_cancel, args.live_mail_after,
                    args.live_bags_after, args.live_bank_after, args.prepare_mail_pickup,
                    args.confirm_mail_pickup, args.prepare_bank_withdrawal, args.confirm_bank_withdrawal,
                    args.native_idle_claim,
                ))):
            parser.error("Merchant collection requires a verified claim, open Thurman Mullby window, and one receipt")
        try:
            lines = [parse_integers(value) for value in args.vendor_line]
            before, after = args.vendor_wallet
            if (len(lines) > 16 or len({row[0] for row in lines}) != len(lines) or not 0 <= after < before
                    or any(item <= 0 or quantity <= 0 or unit_cap <= 0 for item, _, quantity, unit_cap in lines)
                    or sum(quantity * unit_cap for _, _, quantity, unit_cap in lines) > before):
                raise ValueError("Invalid merchant lines")
        except ValueError:
            parser.error("Require distinct positive merchant lines and a covered wallet debit")
        print(json.dumps(live_vendor_receipt(args, cfg), allow_nan=False))
        return
    if args.command == "collect" and (args.live_post_after is not None or args.confirm_post is not None):
        if (not args.receipt or args.station not in ("auction_house", "ah")
                or args.confirm_post is None or not 0 < (args.live_post_after or 0) <= now
                or any(value is not None for value in (
                    args.vendor_at, args.live_owned_after, args.confirm_cancel, args.live_mail_after,
                    args.live_bank_after, args.prepare_mail_pickup, args.confirm_mail_pickup,
                    args.prepare_bank_withdrawal, args.confirm_bank_withdrawal,
                ))):
            parser.error("A posting checkpoint requires one Auction House receipt and a verified listing observation")
        if args.native_idle_claim:
            if args.config or not 0 < (args.live_bags_after or 0) <= now:
                parser.error("Combined posting collection requires a verified native idle claim and live bags")
            if args.live_ledger_after is not None and not 0 < args.live_ledger_after <= now:
                parser.error("Combined wallet collection requires a valid live ledger bound")
            if args.live_scan_after is not None or args.scan_item is not None:
                if not (args.live_scan_after and 0 < args.live_scan_after <= now and args.scan_item
                        and len(args.scan_item) <= 25 and len(set(args.scan_item)) == len(args.scan_item)
                        and min(args.scan_item) > 0):
                    parser.error("Combined posting and quote collection requires an exact Auction House scan")
        elif any(value is not None for value in (args.live_bags_after, args.live_ledger_after,
                                                  args.live_scan_after, args.scan_item)):
            parser.error("Collecting a posting with bags, quotes, or wallet requires a native idle claim")
        auction, item, units, price, posted, before_cash, after_cash = args.confirm_post
        if (min(auction, item, units, price) <= 0 or not args.live_post_after <= posted <= now
                or not 0 <= after_cash <= before_cash):
            parser.error("Posting identity, clock, and wallet inputs are invalid")
        print(json.dumps(live_post_receipt(args, cfg), allow_nan=False))
        return
    if args.command == "collect" and any(value is not None for value in (
            args.live_bank_after, args.prepare_bank_withdrawal, args.confirm_bank_withdrawal, args.bank_item)):
        from .live_quote import parse_integers

        if (not args.receipt or args.station != "bank"
                or any(value is not None for value in (
                    args.live_scan_after, args.scan_item, args.live_ledger_after, args.live_owned_after,
                    args.confirm_cancel, args.vendor_at, args.native_idle_claim, args.live_bags_after,
                    args.live_mail_after, args.prepare_mail_pickup, args.confirm_mail_pickup,
                ))
                or (args.confirm_bank_withdrawal and (args.live_bank_after is not None or args.prepare_bank_withdrawal is not None))
                or (not args.confirm_bank_withdrawal and not 0 < (args.live_bank_after or 0) <= now)
                or bool(args.bank_item) != (args.prepare_bank_withdrawal is not None)):
            parser.error("Bank collection requires a bank receipt and one valid collection phase")
        try:
            limits = [parse_integers(value) for value in args.bank_item or []]
            if (len(limits) > 16 or len({item for item, _, _ in limits}) != len(limits)
                    or any(item <= 0 or not 0 < qty <= 100_000 or reserve > 100_000 for item, qty, reserve in limits)
                    or (limits and not now < args.prepare_bank_withdrawal)):
                raise ValueError("Invalid bank withdrawal limits")
        except ValueError:
            parser.error("A bank withdrawal requires a current quote window and distinct item,quantity,reserve limits")
        print(json.dumps(live_bank_receipt(args, cfg), allow_nan=False))
        return
    if args.command == "collect" and (args.prepare_mail_pickup or args.confirm_mail_pickup
                                       or (args.live_mail_after is not None and args.live_bags_after is not None)):
        from .live_quote import parse_integers

        if (not args.receipt or args.station != "mailbox"
                or any(value is not None for value in (args.live_scan_after, args.scan_item, args.live_ledger_after,
                                                      args.live_owned_after, args.confirm_cancel, args.vendor_at,
                                                      args.native_idle_claim))
                or (args.confirm_mail_pickup and (args.prepare_mail_pickup or args.live_mail_after is not None
                                                   or args.live_bags_after is not None))
                or (not args.confirm_mail_pickup and not 0 < (args.live_mail_after or 0) <= now)
                or (args.live_bags_after is not None and not 0 < args.live_bags_after <= now)
                or args.mail_copper_min < 0):
            parser.error("Mailbox pickup requires a mailbox receipt and one valid collection phase")
        try:
            for values in (args.mail_item_cap, args.mail_return_cap):
                caps = [parse_integers(value) for value in values or []]
                if (len(caps) > 16 or len({item for item, _ in caps}) != len(caps)
                        or any(item <= 0 or not 0 < qty <= 100_000 for item, qty in caps)):
                    raise ValueError("Invalid item caps")
        except ValueError:
            parser.error("Mailbox item caps must be distinct positive item,quantity pairs")
        if args.prepare_mail_pickup == "proceeds":
            if args.mail_item_cap or args.mail_return_cap or not args.mail_copper_cap or not 0 <= args.mail_copper_min <= args.mail_copper_cap:
                parser.error("Proceeds pickup requires a positive copper cap")
        elif args.mail_copper_cap is not None or args.mail_copper_min:
            parser.error("Copper limits require proceeds preparation")
        elif (bool(args.mail_item_cap) != (args.prepare_mail_pickup in ("buyer", "returned", "mixed"))
              or bool(args.mail_return_cap) != (args.prepare_mail_pickup == "mixed")):
            parser.error("Mailbox item limits must match the class of attachments authorized for pickup")
        print(json.dumps(live_mail_transfer_receipt(args, cfg), allow_nan=False))
        return
    if args.command == "collect" and args.confirm_cancel is not None and args.live_owned_after is None:
        parser.error("--confirm-cancel requires --live-owned-after")
    if args.command == "collect" and args.live_owned_after is not None:
        reconcile_wallet = args.live_ledger_after is not None
        if (not args.receipt or args.station not in ("auction_house", "ah") or not 0 < args.live_owned_after <= now
                or any(value is not None for value in (args.live_bags_after, args.live_mail_after,
                                                      args.live_scan_after, args.scan_item, args.vendor_at, args.native_idle_claim))):
            parser.error("Live My Auctions collection requires an Auction House receipt and a positive observation bound")
        if reconcile_wallet:
            from .live_posting import live_posting_enabled

            if (not 0 < args.live_ledger_after <= now or args.confirm_cancel is not None
                    or not live_posting_enabled(cfg)):
                parser.error("Combined live auction reconciliation requires an enabled ledger bound and a capture-only receipt")
        from .executor_decision import session_in_flight_state
        from .executor_handoff import scheduler_task
        from .live_auction_journal import await_auction_checkpoint
        from .live_auctions import await_owned_checkpoint, import_owned_checkpoint
        from .live_inventory import await_bag_checkpoint, import_bag_checkpoint
        from .live_ledger import await_ledger_checkpoint

        station = "auction_house"
        after = args.live_owned_after
        cancellation = None
        argv = ["./wowq"]
        if args.config:
            argv.extend(["--config", str(Path(args.config).resolve())])
        argv.extend(["collect", "--receipt", "--station", station, "--live-owned-after", str(after)])
        if reconcile_wallet:
            argv.extend(["--live-ledger-after", str(args.live_ledger_after)])
        if args.confirm_cancel is not None:
            if any(value <= 0 for value in args.confirm_cancel) or args.confirm_cancel[-1] < after:
                parser.error("Invalid cancellation identity or quote window")
            cancellation = dict(zip(("id", "item", "quantity", "unit_price", "before"), args.confirm_cancel))
            cancellation["after"] = after
            argv.extend(["--confirm-cancel", *map(str, args.confirm_cancel)])
        receipt = {"schema": "wowquant.executor_collect.v1", "status": "live_owned_unavailable",
                   "next_step": None, "recheck_argv": argv}
        if reconcile_wallet and args.config is None and (
                (session_in_flight_state() or {}).keys() - {"native_idle_checkpoint"}):
            print(json.dumps({**receipt, "status": "live_auction_capture_requires_idle_station"}))
            return
        owned = await_owned_checkpoint(cfg, max(after, args.live_ledger_after or 0), cancellation=cancellation)
        if owned is None:
            if cancellation:
                receipt["status"] = "cancel_confirmation_pending"
            elif reconcile_wallet:
                receipt["recheck_game_command"] = "/wqcheckpoint"
            print(json.dumps(receipt))
            return
        owned_at = owned["saved"]["at"]
        ledger, journal, bag, bag_outcome = None, None, None, None
        if reconcile_wallet:
            ledger = await_ledger_checkpoint(cfg, owned_at, wait_seconds=45)
            if ledger is None:
                print(json.dumps({**receipt, "status": "live_ledger_unavailable",
                                  "recheck_game_command": "/wqcheckpoint ledger"}))
                return
            journal = await_auction_checkpoint(cfg, owned_at)
            if journal is None:
                print(json.dumps({**receipt, "status": "live_auction_journal_unavailable",
                                  "recheck_game_command": "/wqcheckpoint ledger"}))
                return
        if cancellation is not None or reconcile_wallet:
            bag = await_bag_checkpoint(cfg, max(owned_at, (ledger or {}).get("at", 0),
                                               (journal or {}).get("stamp", 0)))
            if bag is None:
                print(json.dumps({**receipt, "status": "live_inventory_unavailable"}))
                return
        collected = False
        proof = None
        with (ROOT / "data/collector.lock").open("a") as lock:
            if not acquire_collector_lock(lock, COLLECT_RECEIPT_LOCK_WAIT_SECONDS):
                receipt["status"] = "collector_busy"
            else:
                with closing(connect()) as db:
                    captured_at = int(time.time())
                    if scheduler_task(db, cfg, captured_at, station) is not None:
                        receipt["status"] = "owner_handoff"
                    elif reconcile_wallet and args.config is None and (
                            (session_in_flight_state() or {}).keys() - {"native_idle_checkpoint"}):
                        receipt["status"] = "live_auction_capture_requires_idle_station"
                    else:
                        try:
                            if bag is None:
                                import_owned_checkpoint(db, cfg, owned, captured_at)
                            else:
                                bag_outcome, _, proof = import_bag_checkpoint(
                                    db, cfg, bag, captured_at, owned=owned,
                                    cancellation=cancellation, ledger=ledger, journal=journal,
                                )
                            collected = True
                        except ValueError as exc:
                            receipt.update(status="live_owned_conflict", reason=str(exc),
                                           **auction_journal_gap_fields(exc))
        if collected:
            receipt = collect_decision_receipt({"personal_changed": 2}, station, args.config)
            receipt["live_owned"] = {"observed_at": owned["saved"]["at"], "rows": len(owned["saved"]["rows"])}
            if proof is not None:
                receipt["cancel_confirmation"] = proof
            if reconcile_wallet:
                receipt["live_inventory"] = {"observed_at": bag["at"], "outcome": bag_outcome}
                receipt["live_auction_wallet_checkpoint"] = {
                    "owned_at": owned_at, "ledger_at": ledger["at"], "journal_at": journal["stamp"],
                }
        print(json.dumps(receipt, allow_nan=False))
        return
    if args.command == "collect" and args.native_idle_claim and args.live_bags_after is None:
        parser.error("--native-idle-claim requires --live-bags-after")
    if args.command == "collect" and args.live_bags_after is not None:
        reconcile_auctions = args.live_ledger_after is not None
        if (not args.receipt or not 0 < args.live_bags_after <= now or args.live_mail_after is not None
                or (reconcile_auctions and (not args.native_idle_claim or not 0 < args.live_ledger_after <= now))
                or (args.vendor_at is not None and (args.station != "unknown" or args.live_scan_after is not None))
                or (args.native_idle_claim and (args.config or args.station not in ("auction_house", "ah")))):
            parser.error("Live inventory collection requires a receipt, a positive bound, and a verified station for claim checkpoints")
        if args.live_scan_after is not None or args.scan_item is not None:
            if not (args.station in ("auction_house", "ah") and args.live_scan_after
                    and 0 < args.live_scan_after <= now and args.scan_item and len(args.scan_item) <= 25
                    and len(set(args.scan_item)) == len(args.scan_item) and min(args.scan_item) > 0):
                parser.error("Combined inventory and quote collection also requires an exact Auction House scan")
        from .executor_decision import session_in_flight_state
        from .executor_handoff import scheduler_task
        from .live_inventory import await_bag_checkpoint, import_bag_checkpoint
        from .live_quote import await_commodity_scan

        station = "auction_house" if args.station == "ah" else args.station
        recheck = ["./wowq"]
        if args.config:
            recheck.extend(["--config", str(Path(args.config).resolve())])
        recheck.extend(["collect", "--receipt", "--station", station, "--live-bags-after", str(args.live_bags_after)])
        if args.vendor_at is not None:
            recheck.extend(["--vendor-at", args.vendor_at])
        if args.live_scan_after is not None:
            recheck.extend(["--live-scan-after", str(args.live_scan_after)])
            for item in args.scan_item:
                recheck.extend(["--scan-item", str(item)])
        if args.native_idle_claim:
            recheck.extend(["--native-idle-claim", args.native_idle_claim])
        if reconcile_auctions:
            recheck.extend(["--live-ledger-after", str(args.live_ledger_after)])
        receipt = {"schema": "wowquant.executor_collect.v1", "status": "live_inventory_unavailable",
                   "next_step": None, "recheck_argv": recheck}
        if args.record_native_idle_at is not None:
            failure = record_native_idle_for_collection(args, cfg, recheck, now)
            if failure is not None:
                print(json.dumps(failure))
                return
        proof = None
        if args.native_idle_claim:
            proof = verified_native_idle_claim(args.native_idle_claim, args.live_bags_after, now)
            if proof is None:
                print(json.dumps({**receipt, "status": "native_idle_proof_required"}))
                return
        after = max(args.live_bags_after, proof["observed_at"] + 1) if proof else args.live_bags_after
        owned, ledger, journal, scan = None, None, None, None
        if reconcile_auctions:
            receipt["recheck_game_command"] = "/wqcheckpoint"
            from .live_auction_journal import await_auction_checkpoint
            from .live_auctions import await_owned_checkpoint
            from .live_ledger import await_ledger_checkpoint

            auction_after = max(proof["observed_at"], args.live_ledger_after)
            owned = await_owned_checkpoint(cfg, auction_after)
            if owned is None:
                print(json.dumps({**receipt, "status": "live_owned_unavailable"}))
                return
            owned_at = owned["saved"]["at"]
            ledger = await_ledger_checkpoint(cfg, owned_at, wait_seconds=45)
            if ledger is None:
                print(json.dumps({**receipt, "status": "live_ledger_unavailable",
                                  "recheck_game_command": "/wqcheckpoint ledger"}))
                return
            journal = await_auction_checkpoint(cfg, owned_at)
            if journal is None:
                print(json.dumps({**receipt, "status": "live_auction_journal_unavailable",
                                  "recheck_game_command": "/wqcheckpoint ledger"}))
                return
            after = max(after, ledger["at"], journal["stamp"])
        if args.live_scan_after is not None:
            scan_after = max(args.live_scan_after, proof["observed_at"]) if proof else args.live_scan_after
            if reconcile_auctions:
                scan = await_commodity_scan(cfg, scan_after, args.scan_item, wait_seconds=0)
            else:
                scan = await_commodity_scan(cfg, scan_after, args.scan_item)
                if scan is None:
                    print(json.dumps({**receipt, "status": "live_scan_unavailable"}))
                    return
            if scan is not None:
                after = max(after, scan["finished_at"])
        bag = await_bag_checkpoint(cfg, after)
        outcome = None
        if bag is not None:
            with (ROOT / "data/collector.lock").open("a") as lock:
                if not acquire_collector_lock(lock, COLLECT_RECEIPT_LOCK_WAIT_SECONDS):
                    receipt["status"] = "collector_busy"
                else:
                    with closing(connect()) as db:
                        captured_at = int(time.time())
                        if scheduler_task(db, cfg, captured_at, station) is not None:
                            receipt["status"] = "owner_handoff"
                        elif proof and (session_in_flight_state() or {}).get("native_idle_checkpoint") != proof:
                            receipt["status"] = "native_idle_proof_changed"
                        else:
                            try:
                                outcome = import_bag_checkpoint(db, cfg, bag, captured_at, scan=scan,
                                                                owned=owned, ledger=ledger, journal=journal)
                            except ValueError as exc:
                                receipt.update(status="live_inventory_conflict", reason=str(exc),
                                               **auction_journal_gap_fields(exc))
        if outcome is not None:
            bag_outcome, scan_outcome, _ = outcome
            counts = {"personal_changed": 2 if bag_outcome == "ingested" or reconcile_auctions else 0,
                      "depth_added": len(scan["items"]) if scan_outcome == "ingested" else 0}
            receipt = collect_decision_receipt(counts, station, args.config, vendor_at=args.vendor_at)
            receipt["live_inventory"] = {"observed_at": bag["at"], "outcome": bag_outcome}
            if reconcile_auctions:
                receipt["live_auction_wallet_checkpoint"] = {
                    "owned_at": owned["saved"]["at"], "ledger_at": ledger["at"], "journal_at": journal["stamp"],
                }
            if scan is not None:
                receipt["live_scan"] = {"started_at": scan["started_at"], "outcome": scan_outcome}
        print(json.dumps(receipt, allow_nan=False))
        return
    if args.command == "collect" and args.live_ledger_after is not None:
        if (not args.receipt or args.station not in ("auction_house", "ah", "mailbox", "forge", "bank")
                or not 0 < args.live_ledger_after <= now or args.live_scan_after is not None
                or args.live_mail_after is not None or args.scan_item is not None or args.vendor_at is not None):
            parser.error("Live ledger collection requires a receipt, a trading station, and a positive observation bound")
        from .executor_handoff import scheduler_task
        from .live_ledger import await_ledger_checkpoint, import_ledger_checkpoint

        station = "auction_house" if args.station == "ah" else args.station
        observed = await_ledger_checkpoint(cfg, args.live_ledger_after)
        retry_config = ["--config", str(Path(args.config).resolve())] if args.config else []
        receipt = {"schema": "wowquant.executor_collect.v1", "status": "live_ledger_unavailable",
                   "next_step": None, "recheck_argv": ["./wowq", *retry_config, "collect", "--receipt",
                                                       "--station", station, "--live-ledger-after",
                                                       str(args.live_ledger_after)]}
        if observed is None:
            receipt["recheck_game_command"] = "/wqcheckpoint ledger"
        if observed is not None:
            with (ROOT / "data/collector.lock").open("a") as lock:
                if not acquire_collector_lock(lock, COLLECT_RECEIPT_LOCK_WAIT_SECONDS):
                    receipt["status"] = "collector_busy"
                else:
                    with closing(connect()) as db:
                        captured_at = int(time.time())
                        if scheduler_task(db, cfg, captured_at, station) is not None:
                            receipt["status"] = "owner_handoff"
                        else:
                            try:
                                outcome, added = import_ledger_checkpoint(db, observed, captured_at)
                            except ValueError as exc:
                                receipt.update(status="live_ledger_conflict", reason=str(exc))
                            else:
                                receipt.update(status="live_ledger_recorded", live_ledger={"observed_at": observed["at"],
                                               "outcome": outcome, "ledger_added": added})
        print(json.dumps(receipt, allow_nan=False))
        return
    if args.command == "collect" and args.live_mail_after is not None:
        if (not args.receipt or args.station != "mailbox" or not 0 < args.live_mail_after <= now
                or args.live_scan_after is not None or args.scan_item is not None or args.vendor_at is not None):
            parser.error("Live inbox collection requires a receipt, the mailbox, and a positive observation bound")
        from .executor_handoff import scheduler_task
        from .live_mail import await_mail_checkpoint, import_mail_checkpoint

        station = "mailbox"
        observed = await_mail_checkpoint(cfg, args.live_mail_after)
        retry_config = ["--config", str(Path(args.config).resolve())] if args.config else []
        recheck = ["./wowq", *retry_config, "collect", "--receipt", "--station", station,
                   "--live-mail-after", str(args.live_mail_after)]
        if observed is None:
            receipt = {"schema": "wowquant.executor_collect.v1", "status": "live_mail_unavailable",
                       "next_step": None, "recheck_argv": recheck}
        else:
            outcome = None
            conflict = None
            with (ROOT / "data/collector.lock").open("a") as lock:
                busy = not acquire_collector_lock(lock, COLLECT_RECEIPT_LOCK_WAIT_SECONDS)
                if not busy:
                    with closing(connect()) as db:
                        captured_at = int(time.time())
                        if scheduler_task(db, cfg, captured_at, station) is None:
                            try:
                                outcome = import_mail_checkpoint(db, cfg, *observed, captured_at)
                            except ValueError as exc:
                                conflict = str(exc)
            if busy:
                receipt = collect_decision_receipt(None, station, args.config)
                receipt["recheck_argv"].extend(["--live-mail-after", str(args.live_mail_after)])
            elif conflict is not None:
                receipt = {"schema": "wowquant.executor_collect.v1", "status": "live_mail_conflict",
                           "next_step": None, "reason": conflict, "recheck_argv": recheck}
            elif outcome is None:
                receipt = {"schema": "wowquant.executor_collect.v1", "status": "owner_handoff",
                           **decision_after_commit(station, args.config)}
            else:
                counts = {"personal_changed": 2 if outcome == "ingested" else 0}
                receipt = collect_decision_receipt(counts, station, args.config)
                receipt["live_mail"] = {"observed_at": observed[0]["at"], "outcome": outcome}
        print(json.dumps(receipt, allow_nan=False))
        return
    if args.command == "collect" and (args.live_scan_after is not None or args.scan_item is not None):
        if not (args.receipt and args.station in ("auction_house", "ah") and args.live_scan_after
                and args.live_scan_after <= now and args.scan_item and len(args.scan_item) <= 25
                and len(set(args.scan_item)) == len(args.scan_item) and min(args.scan_item) > 0):
            parser.error("Live scan collection requires a receipt, the Auction House, a start bound, and ordered item IDs")
        from .executor_handoff import scheduler_task
        from .live_quote import await_commodity_scan, import_commodity_scan

        scan = await_commodity_scan(cfg, args.live_scan_after, args.scan_item)
        station = "auction_house"
        retry_config = ["--config", str(Path(args.config).resolve())] if args.config else []
        recheck = ["./wowq", *retry_config, "collect", "--receipt", "--station", station,
                   "--live-scan-after", str(args.live_scan_after)]
        for item in args.scan_item:
            recheck.extend(["--scan-item", str(item)])
        if scan is None:
            receipt = {"schema": "wowquant.executor_collect.v1", "status": "live_scan_unavailable",
                       "next_step": None, "recheck_argv": recheck,
                       "recheck_game_command": "/wqscan " + " ".join(map(str, args.scan_item))}
        else:
            outcome = None
            conflict = None
            with (ROOT / "data/collector.lock").open("a") as lock:
                busy = not acquire_collector_lock(lock, COLLECT_RECEIPT_LOCK_WAIT_SECONDS)
                if not busy:
                    with closing(connect()) as db:
                        captured_at = int(time.time())
                        handoff = scheduler_task(db, cfg, captured_at, station)
                        if handoff is None:
                            try:
                                outcome = import_commodity_scan(db, cfg, scan, captured_at)
                            except ValueError as exc:
                                conflict = str(exc)
            if busy:
                receipt = collect_decision_receipt(None, station, args.config)
                receipt["recheck_argv"].extend(["--live-scan-after", str(args.live_scan_after)])
                for item in args.scan_item:
                    receipt["recheck_argv"].extend(["--scan-item", str(item)])
            elif conflict is not None:
                receipt = {"schema": "wowquant.executor_collect.v1", "status": "live_scan_conflict",
                           "next_step": None, "reason": conflict, "recheck_argv": recheck}
            elif outcome is None:
                receipt = {"schema": "wowquant.executor_collect.v1", "status": "owner_handoff",
                           **decision_after_commit(station, args.config)}
            else:
                counts = {"depth_added": len(scan["items"]) if outcome == "ingested" else 0}
                receipt = collect_decision_receipt(counts, station, args.config)
                receipt["live_scan"] = {"started_at": scan["started_at"], "outcome": outcome}
        print(json.dumps(receipt, allow_nan=False))
        return
    if args.command == "collect" and args.vendor_at is not None and not args.receipt:
        parser.error("--vendor-at requires collect --receipt")
    if args.command == "collect" and args.receipt:
        counts, reused = collect_checkpoint(cfg)
        receipt = collect_decision_receipt(counts, args.station, args.config, vendor_at=args.vendor_at)
        if reused:
            receipt["reused_collection"] = True
        print(json.dumps(receipt, allow_nan=False))
        return
    db=connect()
    if args.command=="skillup-sale":
        from .skillup_sales import enroll
        try:
            lot = enroll(db, cfg, now, item=args.item, quantity=args.quantity, keep=args.keep,
                         basis=args.basis_copper, hours=args.hours, receipt=args.receipt)
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(lot, indent=2))
        return
    if args.command=="craft-batch-claim":
        from .craft_batch import claim_craft_batch
        result=claim_craft_batch(db,cfg,args.report_ts,now,ticket_keys=args.ticket,after_scan=args.after_scan)
        print(json.dumps(result,indent=2,allow_nan=False))
        if result["status"]!="CLAIMED":
            raise SystemExit(2)
        return
    if args.command in ("craft-claim","craft-release"):
        from .craft_execution import claim_craft, release_craft
        result = (claim_craft(db,cfg,args.report_ts,args.ticket,now,
                              after_scan=args.after_scan,max_batches=args.max_batches)
                  if args.command=="craft-claim" else release_craft(
                      db, cfg, args.claim_id, now, after_adverse_checkpoint=args.after_adverse_checkpoint,
                  ))
        if args.command == "craft-release" and result["status"] == "RELEASED" and (
                args.receipt or args.after_adverse_checkpoint):
            station = "auction_house" if args.after_adverse_checkpoint else args.station
            result.update(decision_after_commit(station, args.config))
            config_argv = ["--config", str(Path(args.config).resolve())] if args.config else []
            result["progress_argv"] = ["./wowq", *config_argv, "craft-progress", "--claim-id", args.claim_id]
        print(json.dumps(result,indent=2,allow_nan=False))
        if result["status"]=="BLOCKED":
            raise SystemExit(2)
        return
    if args.command=="craft-reconcile-posting":
        from .craft_execution import reconcile_craft_posting_receipt
        result = reconcile_craft_posting_receipt(
            db, cfg, args.claim_id, args.ticket, args.auction_id, args.receipt, now, note=args.note,
        )
        print(json.dumps(result,indent=2,allow_nan=False))
        if result["status"]!="RECONCILED":
            raise SystemExit(2)
        return
    tick_report=False
    if args.command in ("collect","run","tick"):
        with (ROOT/"data/collector.lock").open("a") as lock:
            if not acquire_collector_lock(lock, 0):
                print("Another collector is running; skipped.")
                return
            counts = collect(db, cfg)
            print(json.dumps(counts))
            tick_report=(scheduled_report_needed(counts)
                         or db.execute("SELECT 1 FROM reports LIMIT 1").fetchone() is None)
    if args.command in ("history","tick","run"):
        from .history import refresh
        if args.command=="history" and args.limit is not None and args.limit<1:
            parser.error('--limit must be positive')
        def progress(p):
            if p['completed']%20==0 or p['completed']==p['due']:
                print(json.dumps(p),flush=True)
        h=refresh(db,cfg,max_requests=args.limit if args.command=="history" else cfg.get('history_requests_per_tick',20),
                  max_seconds=None if args.command=="history" else 60,progress=progress if args.command=="history" else None)
        print(json.dumps({'history':h}),flush=True)
        from .tape import refresh_tape
        flow=refresh_tape(db,cfg,limit=(args.limit if args.command=="history" else
                                       cfg.get("flow_history_requests_per_tick",12)),
                          seconds=None if args.command=="history" else 28)
        print(json.dumps({'market_flow':flow}),flush=True)
        tick_report=(tick_report
                     or bool(flow.get("overview_snapshot_changed",False)))
        if cfg.get("tsm_enabled",False):
            from .tsm import refresh as refresh_tsm
            tsm=refresh_tsm(db,cfg)
            print(json.dumps({'tsm':tsm}),flush=True)
        now=int(time.time())
        if args.command == "tick" and not tick_report:
            tick_report = scheduled_market_report_needed(db, cfg, now)
    if args.command in ("report","run","history") or (args.command=="tick" and tick_report):
        from .executor_report import inherits_report_lock, report_lock
        from .model import research
        from .report import write_report
        inherited = inherits_report_lock()
        with (nullcontext() if inherited else report_lock(blocking=args.command != "tick")) as lock:
            if not inherited and lock is None:
                print("Another report is running; skipped.")
                return
            workers = cfg.get("live_forecast_workers", 1)
            r=None
            if args.config is None and cfg.get("prepared_forecast_service",False):
                from multiprocessing import AuthenticationError
                from .forecast_service import resident_report
                try:
                    r=resident_report()
                except (OSError,AuthenticationError):
                    pass
            if r is None:
                r=research(db,cfg,forecast_workers=workers)
            path=write_report(db,r)
            db.close()
        print(f"Report: {path}")
        from .working_inventory import WORKING_INVENTORY
        allocated=sum(t.get("strategy")!=WORKING_INVENTORY for t in r["plan"])
        research_buffers=sum(t.get("strategy")==WORKING_INVENTORY for t in r["plan"])
        suffix=(f" / {research_buffers} research-only buffers" if research_buffers else "")
        print(f"{allocated} allocated{suffix} / {sum(t.get('execution_status')=='READY' for t in r['plan'])} ready for execution.")
    elif args.command=="acquisition":
        from .acquisition import research as acquisition_research, write_acquisition
        result=acquisition_research(db,cfg,now)
        markdown,jason=write_acquisition(result)
        print(json.dumps({
            "research_only":True,
            "execution_authorized":False,
            "evaluated_recipes":result["universe"]["evaluated_recipes"],
            "positive_recipe_families":result["universe"]["positive_recipe_families"],
            "acquisition_fdr_pass_families":result["universe"]["acquisition_fdr_pass_families"],
            "markdown":str(markdown),
            "json":str(jason),
        },indent=2))
    elif args.command=="backtest":
        from .backtest import compare_session_hour,replay,write_replay
        if args.start_gold is not None and (not math.isfinite(args.start_gold) or args.start_gold<=0):
            parser.error('--start-gold must be positive and finite')
        result=replay(db,cfg,now,args.start_gold,args.hour_utc)
        if args.compare_hour_utc is not None:
            compare_session_hour(db,cfg,result,now,args.start_gold,args.compare_hour_utc)
        path=write_replay(result)
        print(json.dumps({"sessions":result["sessions"],"status":result["status"],
                          "simulated_pnl_gold":{k:v["pnl_gold"] for k,v in result.get("policies",{}).items()},
                          "ledger":str(path)},indent=2))
    elif args.command=="forward":
        from .forward import prospective,write_forward
        result=prospective(db,now);path=write_forward(result)
        print(json.dumps({"daily_vintages":result["scores"]["daily_vintages"],
                          "complete_blocks":result["scores"]["complete_decision_blocks"],
                          "alpha_evidence":result["alpha_evidence"],"ledger":str(path)},indent=2))
    elif args.command=="status":
        print(json.dumps({"last_collection":getmeta(db,"last_collection"),"snapshots":[dict(r) for r in db.execute("SELECT house,count(*) AS snapshots,min(ts) AS first,max(ts) AS latest FROM snapshots GROUP BY house")],
                         "daily_days":db.execute("SELECT count(distinct day) FROM daily").fetchone()[0],
                         "tsm_prior_rows":db.execute("SELECT count(*) FROM tsm_prices").fetchone()[0],
                         "tsm_latest_event":db.execute("SELECT max(updated_at) FROM tsm_prices").fetchone()[0],
                         "ledger_records":db.execute("SELECT count(*) FROM ledger").fetchone()[0],
                         "captured_books":db.execute("SELECT count(*) FROM depth").fetchone()[0],
                         "history":getmeta(db,"history_refresh"),
                         "capture":getmeta(db,"capture_status")},indent=2))
    elif args.command=="walkforward":
        from .performance import walk_forward
        print(json.dumps(walk_forward(db,cfg,now),indent=2))
    elif args.command=="mark":
        day=args.day or datetime.now().strftime("%Y-%m-%d")
        datetime.strptime(day,"%Y-%m-%d")
        if args.from_addon:
            from .model import research
            b=research(db,cfg,now).get('balance_sheet')
            if not b or b['blocking_reasons']:
                parser.error('Addon balances require refresh/reconciliation: '+str(b and b['blocking_reasons']))
            args.cash,args.inventory,args.deposits,args.receivables=[b[k]/10000 for k in ('cash','inventory_mark','refundable_deposits','receivables')]
        values=[args.cash,args.inventory,args.deposits,args.receivables,args.external_flow]
        if any(x is None for x in values):parser.error('Use --from-addon or provide all four NAV components')
        if any(not math.isfinite(x) for x in values) or any(x<0 for x in values[:4]):
            parser.error("NAV components must be finite and nonnegative; external flows can be signed")
        with db:
            db.execute("INSERT INTO marks VALUES (?,?,?,?,?,?,?,?)",(day,now,*[x*10000 for x in values],args.note))
        print("NAV mark recorded. Same-day marks cannot be silently overwritten.")
    elif args.command=="fill":
        if args.qty<=0 or any(not math.isfinite(x) or x<0 for x in (args.qty,args.price,args.fee,args.deposit)):
            parser.error("Invalid fill quantities or prices")
        from .seasonality import WEEK, saved_deferred_ticket, saved_tickets, scheduled_positions
        from .crowding import CROWD
        from .upstream import UPSTREAM
        scheduled=False
        production_ticket=None
        if args.strategy==UPSTREAM and args.side!="buy":
            choices={t["forecast"].get("post_delay_hours",0):t for t in saved_tickets(db,args.report_ts,args.item,UPSTREAM)}
            if args.post_in is None and len(choices)>1:
                parser.error("The saved wallet and after-mail tickets post at different times. Use --post-in 0 or 24 for the trade actually taken.")
            production_ticket=next(iter(choices.values()),None) if args.post_in is None else choices.get(args.post_in)
            if not production_ticket or not args.qty.is_integer() or (args.side=="craft" and args.price<=0):
                parser.error("Use the actual upstream ticket, produced item, whole units and --side craft with material cost per unit")
            scheduled="scheduled_post_hour" in production_ticket["forecast"]
        elif args.strategy in (WEEK,CROWD):
            scheduled=True
            if not args.qty.is_integer() or args.side=="craft" or not saved_deferred_ticket(db,args.report_ts,args.item,args.strategy):
                parser.error("A deferred sale needs whole units and the --report-ts of its actual scheduled ticket")
        if scheduled:
            positions=scheduled_positions(db,now,(args.strategy,))
            lot=next((p for p in positions if p["item"]==args.item and p["report_ts"]==args.report_ts),{})
            held,posted=lot.get("held",0),lot.get("posted",0)
            available={"post":held,"sell":held+posted,"cancel":posted,"expire":posted}
            if args.side in available and args.qty>available[args.side]:
                parser.error("Quantity exceeds the recorded units available for this event")
        with db:
            ident=str(uuid.uuid4())
            db.execute("INSERT INTO executions VALUES (?,?,?,?,?,?,?,?,?,?,?)",(ident,now,args.report_ts,args.strategy,args.item,args.side,args.qty,args.price*10000,args.fee*10000,args.deposit*10000,args.note))
            if production_ticket:
                db.execute("INSERT INTO execution_schedules VALUES (?,?)",(ident,production_ticket["forecast"].get("scheduled_post_hour")))
        print("Manual execution recorded. No game action was performed.")

if __name__=="__main__":
    main()
