"""Wait for a passive craft checkpoint and return one observation."""

import argparse
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import sys
import time

from .craft_execution import passive_bag_stock
from .executor_decision import (
    CLAIM_POST_CHECKPOINT_UNITS, CLAIM_QUOTE_REFRESH_LEAD_SECONDS, KNOWN_IN_FLIGHT_QUEUE_STATES,
    _compute_decision_key, next_decision, session_in_flight_state,
)
from .executor_handoff import handoff_status, queue_file, read_json, scheduler_task
from .live_posting import live_posting_enabled
from .store import ROOT, config, craft_claim_orders
from .watch_runtime import refresh_on_release


@dataclass(frozen=True)
class ObservedLivePost:
    claim_id: str
    ticket: str
    item: int
    auction_id: int
    quantity: int
    unit_price_copper: int
    listed_at: int
    after: int
    wallet_before: int
    wallet_after: int
    command_argv: tuple[str, ...]


def live_post_collect_argv(
    after, auction_id, item, quantity, unit_price_copper, listed_at, wallet_before, wallet_after,
):
    return [
        "./wowq", "collect", "--receipt", "--station", "auction_house",
        "--live-post-after", str(after), "--confirm-post",
        str(auction_id), str(item), str(quantity), str(unit_price_copper),
        str(listed_at), str(wallet_before), str(wallet_after),
    ]


def watch_argv(claim, ticket, minimum, after, deadline, *, prepare_quote_refresh=False,
               pending_post=None, queue_completion=None):
    argv = [
        "./wowq", "craft-watch", "--claim-id", claim, "--ticket", ticket,
        "--minimum-bag-units", str(minimum), "--after", str(after),
        "--deadline", str(deadline),
    ]
    if prepare_quote_refresh:
        argv.append("--prepare-quote-refresh")
    if pending_post:
        argv.extend(["--pending-post", *map(str, pending_post)])
    if queue_completion:
        argv.extend(["--queue-completion", *map(str, queue_completion)])
    return argv


def _session_state(sessions):
    session = Path(read_json(sessions / "current-executor-session.json")["session"])
    if not session.resolve().is_relative_to(sessions.resolve()):
        raise ValueError("Executor session is outside the trading sessions directory")
    state = read_json(session / "EXECUTOR_STATE.json")
    if not isinstance(state, dict):
        raise ValueError("Executor state must be a JSON object")
    return session, state


def _strategy_active(sessions):
    session, state = _session_state(sessions)
    phase = handoff_status(read_json(queue_file(session, state)))["phase"]
    return phase in {"strategy", "unmanaged"} and not state.get("owner_control")


def _active_claim(db, cfg, claim_id):
    return db.execute(
        """SELECT 1 FROM craft_execution_claims
            WHERE id=? AND character=? AND house=? AND released_at IS NULL""",
        (claim_id, cfg["character"], cfg["house"]),
    ).fetchone() is not None


def _queue_input_used(bag, queue_completion):
    return bool(queue_completion and bag["quantities"].get(queue_completion[0], 0) == queue_completion[1])


def wait_for_checkpoint(db, cfg, claim_id, ticket, minimum, after, deadline, *,
                        strategy_active, prepare_quote_refresh=False, queue_completion=None,
                        on_runtime_change=None, now=time.time, sleep=time.sleep):
    """Wake on fresh bag evidence; leave native queue and trade checks to the API."""
    def finish(status, **evidence):
        return {
            "schema": "wowquant.craft_watch.v1", "status": status,
            "claim_id": claim_id, "ticket": ticket, "trade_authorized": False,
            **evidence,
        }

    order = craft_claim_orders(db, claim_id).get(ticket)
    if (not order or minimum < 1 or minimum > order["target_output_units"]
            or after < 1 or deadline <= after):
        return finish("invalid_checkpoint")
    item = order["item"]
    checkpoint = {}
    wake_at = max(after + 1, deadline - CLAIM_QUOTE_REFRESH_LEAD_SECONDS) if prepare_quote_refresh else deadline
    while True:
        stamp = int(now())
        if not strategy_active():
            return finish("owner_handoff")
        if not _active_claim(db, cfg, claim_id):
            return finish("claim_changed")
        if on_runtime_change:
            on_runtime_change()
        if stamp >= deadline:
            return finish("deadline_elapsed", **checkpoint)
        if stamp >= wake_at:
            return finish("quote_recheck_due", **checkpoint)
        bag = passive_bag_stock(db, cfg, stamp)
        if bag and bag["observed_at"] > after:
            quantity = bag["quantities"].get(item, 0)
            checkpoint = {"item": item, "observed_at": bag["observed_at"], "bag_units": quantity}
            if _queue_input_used(bag, queue_completion):
                return finish("queue_target_observed", **checkpoint)
            if quantity >= minimum:
                return finish("checkpoint_observed", **checkpoint)
        sleep(min(3, wake_at - stamp))


def _posting_queue_state(sessions):
    _, state = _session_state(sessions)
    if (state.get("verified_station") != "auction_house" or state.get("station") != "auction_house"
            or state.get("scan_in_flight")):
        return None
    in_flight = session_in_flight_state(sessions) or {}
    if (in_flight.get("queue_status") not in KNOWN_IN_FLIGHT_QUEUE_STATES
            or in_flight.get("native_trip_in_flight") or in_flight.get("unknown_action")):
        return None
    return in_flight


def recovered_queue_completion(sessions, claim_id, ticket, after, deadline):
    in_flight = _posting_queue_state(sessions) or {}
    plan = in_flight.get("running_craft_checkpoint") or {}
    if (plan.get("claim_id") == claim_id and plan.get("ticket_key") == ticket
            and plan["planned_at"] <= after < plan["quote_expires_at"] == deadline):
        return plan["completion"]
    return None


def _resume_observed_post_watch(sessions, args):
    """Use the observer's prepared checkpoint after a successful post recheck."""
    if args.pending_post or not args.prepare_quote_refresh or not args.queue_completion:
        return None
    if _posting_queue_state(sessions) is None:
        return None

    _, state = _session_state(sessions)
    receipt = state.get("pending_post")
    if (not isinstance(receipt, dict) or receipt.get("schema") != "wowquant.post_observe.v1"
            or receipt.get("status") != "listing_observed" or receipt.get("trade_authorized") is not False
            or receipt.get("claim_id") != args.claim_id or receipt.get("ticket") != args.ticket):
        return None
    listed_at = receipt.get("listed_at")
    pending = tuple(receipt.get(name) for name in ("auction_id", "wallet_copper", "quantity"))
    if (type(listed_at) is not int or not args.after <= listed_at < args.deadline
            or any(type(value) is not int for value in pending)
            or pending[0] < 1 or pending[1] < 0 or pending[2] < 1):
        return None

    saved_watch = receipt.get("next_checkpoint_watch_argv")
    if not isinstance(saved_watch, list):
        return None
    # Require the observer's exact watch for the same claim, queue and quote window.
    for minimum in range(1, min(args.minimum_bag_units, CLAIM_POST_CHECKPOINT_UNITS + 1)):
        candidate = watch_argv(
            args.claim_id, args.ticket, minimum, listed_at, args.deadline, prepare_quote_refresh=True,
            pending_post=pending, queue_completion=args.queue_completion,
        )
        if saved_watch == candidate:
            return candidate[2:]
    return None


def _checkpoint_posting_step(db, cfg, sessions, receipt, deadline, *, queue_completion=None):
    """Return the verified posting step or the claim's wallet reconciliation hold."""
    status = receipt["status"]
    if status not in {"checkpoint_observed", "queue_target_observed", "quote_recheck_due", "deadline_elapsed"}:
        return None
    if not _strategy_active(sessions):
        return None
    in_flight = _posting_queue_state(sessions)
    if in_flight is None:
        return None
    station = "auction_house"
    now = int(time.time())
    if status != "checkpoint_observed":
        in_flight = {**in_flight, "claim_quote_checkpoint": {
            "claim_id": receipt["claim_id"], "ticket": receipt["ticket"], "observed_cutoff": deadline,
        }}
        if status == "queue_target_observed" and queue_completion:
            in_flight["claim_quote_checkpoint"]["queue_completion"] = [*queue_completion, receipt["observed_at"]]
    db.execute("BEGIN")
    try:
        step = next_decision(
            db, cfg, now, station=station, in_flight=in_flight,
            handoff_task=scheduler_task(db, cfg, now, station),
        )
    finally:
        db.rollback()
    ids = step["ids"]
    limits = step["limits"]
    checked_at = time.time()
    if ids.get("claim_id") != receipt["claim_id"] or not _strategy_active(sessions):
        return None
    if (step["status"] == "wait" and step["action"] == "capture_claim_checkpoint_after_queue"
            and step.get("after_queue_idle", {}).get("requires_native_queue_idle") is True):
        return step
    if status != "checkpoint_observed" or checked_at >= deadline:
        return None
    if (step["status"] == "ready" and step["action"] == "post_claim_output"
            and ids.get("ticket_key") == receipt["ticket"]
            and ids.get("item") == receipt["item"] and 0 < limits["quantity"] <= receipt["bag_units"]
            and (step["evidence"].get("bags_observed_at") or 0) >= receipt["observed_at"]
            and limits.get("start_new_craft_authorized") is False and limits.get("travel_authorized") is False
            and step["recheck_by"] > checked_at):
        if queue_completion:
            watcher = limits.get("checkpoint_watch_argv")
            if watcher and "--queue-completion" not in watcher:
                watcher.extend(["--queue-completion", *map(str, queue_completion)])
            for key in ("post_observe_argv", "post_observe_and_watch_argv", "post_rejection_observe_argv"):
                observer = step.get(key, [])
                if "--next-watch-units" in observer and "--next-watch-queue-completion" not in observer:
                    observer.extend(["--next-watch-queue-completion", *map(str, queue_completion)])
        return step
    return None


def _observed_pending_post(bag, item, after, pending_post):
    auction_id, expected_wallet, expected_quantity = pending_post
    if not bag or bag["wallet_copper"] != expected_wallet:
        return False
    owned = max(
        (snapshot for snapshot in (bag.get("owned_checkpoint"), bag.get("faction"))
         if snapshot and after <= snapshot["at"] <= bag["observed_at"]),
        key=lambda snapshot: snapshot["at"], default=None,
    )
    if owned is None:
        return False
    rows = [row for row in owned["rows"] if row["auctionID"] == auction_id]
    return (
        bool(rows) and all(row["item"] == item and row["status"] in (0, 1) for row in rows)
        and sum(row["quantity"] for row in rows) == expected_quantity
    )


def wait_for_posting_evidence(db, cfg, sessions, result, step, *, pending_post,
                              after, deadline, queue_completion=None, on_runtime_change=None,
                              now=time.time, sleep=time.sleep):
    """Keep the verified pending listing in one watcher until evidence or quote recheck."""
    if not step or step["reason_code"] != "wallet_drift_unreconciled" or result["status"] != "checkpoint_observed":
        return result, step
    item = result["item"]
    cutoff = max(after + 1, deadline - CLAIM_QUOTE_REFRESH_LEAD_SECONDS)
    options = {"include_post_evidence": True} if cfg.get("executor_live_owned_enabled") else {}
    bag = passive_bag_stock(db, cfg, int(now()), **options)
    if not _observed_pending_post(bag, item, after, pending_post):
        return result, step

    def evidence_signature(sample):
        wallet = sample.get("posting_wallet")
        return (db.execute("PRAGMA data_version").fetchone()[0], wallet,
                sample.get("owned_checkpoint"), sample.get("faction"))

    previous = evidence_signature(bag)
    while True:
        stamp = int(now())
        if not _strategy_active(sessions):
            return {**result, "status": "owner_handoff"}, None
        if not _active_claim(db, cfg, result["claim_id"]):
            return {**result, "status": "claim_changed"}, None
        if _posting_queue_state(sessions) is None:
            return {**result, "status": "recheck_evidence"}, None
        if on_runtime_change:
            on_runtime_change()
        status = "deadline_elapsed" if stamp >= deadline else "quote_recheck_due"
        if stamp >= cutoff:
            terminal = {**result, "status": status, "wallet_hold_until": stamp}
            return terminal, _checkpoint_posting_step(db, cfg, sessions, terminal, deadline, queue_completion=queue_completion)

        sleep(min(5, cutoff - stamp))
        bag = passive_bag_stock(db, cfg, int(now()), **options)
        if not _observed_pending_post(bag, item, after, pending_post):
            # A new debit, credit or auction change needs a fresh scheduler check.
            return result, _checkpoint_posting_step(db, cfg, sessions, result, deadline, queue_completion=queue_completion)
        if bag["observed_at"] > after and _queue_input_used(bag, queue_completion):
            terminal = {**result, "status": "queue_target_observed", "observed_at": bag["observed_at"],
                        "bag_units": bag["quantities"].get(item, 0)}
            return terminal, _checkpoint_posting_step(db, cfg, sessions, terminal, deadline, queue_completion=queue_completion)
        signature = evidence_signature(bag)
        if signature != previous:
            latest = {**result, "bag_units": bag["quantities"].get(item, 0), "observed_at": bag["observed_at"]}
            step = _checkpoint_posting_step(db, cfg, sessions, latest, deadline, queue_completion=queue_completion)
            if not step or step["reason_code"] != "wallet_drift_unreconciled":
                return latest, step
            result, previous = latest, signature


def _verified_live_post_collection_step(
    db, cfg, sessions, args, result, step, observed_post, deadline, *, now=None,
):
    """Upgrade a same-claim wallet hold to the queue-safe live-post collector."""
    if not isinstance(observed_post, ObservedLivePost) or not isinstance(step, dict) or not live_posting_enabled(cfg):
        return None
    if (
        result.get("status") != "checkpoint_observed" or result.get("trade_authorized") is not False
        or result.get("claim_id") != args.claim_id or result.get("ticket") != args.ticket
        or result.get("item") != observed_post.item
        or step.get("status") != "wait" or step.get("action") != "capture_claim_checkpoint_after_queue"
        or step.get("reason_code") != "wallet_drift_unreconciled"
        or (step.get("ids") or {}).get("claim_id") != args.claim_id
        or (step.get("after_queue_idle") or {}).get("requires_native_queue_idle") is not True
    ):
        return None
    now_ts = int(time.time() if now is None else now())
    if (
        deadline != args.deadline or observed_post.claim_id != args.claim_id or observed_post.ticket != args.ticket
        or any(type(v) is not int for v in (
            observed_post.item, observed_post.auction_id, observed_post.quantity, observed_post.unit_price_copper,
            observed_post.listed_at, observed_post.after, observed_post.wallet_before, observed_post.wallet_after,
        ))
        or min(observed_post.item, observed_post.auction_id, observed_post.quantity, observed_post.unit_price_copper) < 1
        or not 0 < observed_post.after <= observed_post.listed_at <= now_ts < deadline
        or observed_post.listed_at != args.after
        or not 0 <= observed_post.wallet_after < observed_post.wallet_before
    ):
        return None
    if args.pending_post and tuple(args.pending_post) != (
        observed_post.auction_id, observed_post.wallet_after, observed_post.quantity,
    ):
        return None
    expected_argv = live_post_collect_argv(
        observed_post.after, observed_post.auction_id, observed_post.item, observed_post.quantity,
        observed_post.unit_price_copper, observed_post.listed_at,
        observed_post.wallet_before, observed_post.wallet_after,
    )
    if not isinstance(observed_post.command_argv, tuple) or list(observed_post.command_argv) != expected_argv:
        return None
    if (
        not _strategy_active(sessions) or not _active_claim(db, cfg, args.claim_id)
        or _posting_queue_state(sessions) is None
        or scheduler_task(db, cfg, now_ts, "auction_house") is not None
    ):
        return None
    order = craft_claim_orders(db, args.claim_id).get(args.ticket)
    if not order or order.get("item") != observed_post.item or observed_post.quantity > order["target_output_units"]:
        return None
    bag = passive_bag_stock(db, cfg, now_ts)
    wallet = bag.get("wallet_copper") if isinstance(bag, dict) else None
    if wallet is not None and (type(wallet) is not int or wallet != observed_post.wallet_after):
        return None

    action, reason_code, game_command = "collect_observed_live_post", "wallet_drift_unreconciled", "/wqcheckpoint"
    ids = {
        **(step.get("ids") or {}),
        "claim_id": observed_post.claim_id, "ticket_key": observed_post.ticket,
        "item": observed_post.item, "auction_id": observed_post.auction_id,
    }
    limits = {
        **(step.get("limits") or {}),
        "capture_only": True, "preserve_running_queue": True, "requires_native_queue_idle": False,
        "start_new_craft_authorized": False, "travel_authorized": False,
        "trading_authorized": False, "extra_purchase_authorized": False,
    }
    upgraded = {k: v for k, v in step.items() if k != "after_queue_idle"}
    upgraded.update(
        status="ready", action=action, reason_code=reason_code,
        reason="Collect the observed live listing while the craft queue keeps running.",
        station_target="auction_house", navigate_argv=None, command_argv=expected_argv,
        game_command=game_command, recheck_at=None, recheck_by=deadline, ids=ids, limits=limits,
        checks=["Keep the native craft queue running; run command_argv to collect the observed listing."],
    )
    if "character" in upgraded and "house" in upgraded and isinstance(upgraded.get("evidence"), dict):
        upgraded["decision_key"] = _compute_decision_key(
            character=upgraded["character"], house=upgraded["house"],
            station=upgraded.get("station", "auction_house"),
            workflow=upgraded.get("workflow", "in_flight"),
            status="ready", action=action, reason_code=reason_code, ids=ids, limits=limits,
            evidence=upgraded["evidence"], station_target="auction_house",
            command_argv=expected_argv, game_command=game_command,
            unsupported_branch=upgraded.get("unsupported_branch"),
        )
    if isinstance(upgraded.get("event"), dict):
        upgraded["event"] = {
            **upgraded["event"], "event_type": "decision_ready", "status": "ready",
            "action": action, "reason_code": reason_code,
            **({"decision_key": upgraded["decision_key"]} if "decision_key" in upgraded else {}),
        }
    return upgraded


def main(argv=None, *, observed_post=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claim-id", required=True)
    parser.add_argument("--ticket", required=True)
    parser.add_argument("--minimum-bag-units", type=int, required=True)
    parser.add_argument("--after", type=int, required=True)
    parser.add_argument("--deadline", type=int, required=True)
    parser.add_argument("--prepare-quote-refresh", action="store_true")
    parser.add_argument("--pending-post", type=int, nargs=3, metavar=("AUCTION_ID", "WALLET", "QUANTITY"))
    parser.add_argument("--queue-completion", type=int, nargs=2, metavar=("ITEM", "REMAINING_UNITS"))
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    if args.pending_post and (not args.prepare_quote_refresh or args.pending_post[0] < 1
                              or args.pending_post[1] < 0 or args.pending_post[2] < 1):
        parser.error("A known pending auction requires a quote checkpoint, auction ID, wallet and quantity")
    if args.queue_completion and (args.queue_completion[0] < 1 or args.queue_completion[1] < 0):
        parser.error("Queue completion requires a valid input item and remaining quantity")
    cfg = config()
    database = ROOT / "data/research.sqlite3"
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        sessions = ROOT / "data/trading-sessions"
        deadline = min(args.deadline, int(time.time() + 60 * cfg["max_depth_age_minutes"]))
        queue_completion = args.queue_completion
        try:
            resumed = _resume_observed_post_watch(sessions, args)
            if resumed:
                argv = resumed
                args = parser.parse_args(argv)
                observed_post = None
            on_runtime_change = None
            if queue_completion is None:
                queue_completion = recovered_queue_completion(sessions, args.claim_id, args.ticket, args.after, deadline)
            if deadline == args.deadline:
                session, _ = _session_state(sessions)
                on_runtime_change = refresh_on_release(ROOT, session / "source-backups", argv)
            result = wait_for_checkpoint(
                db, cfg, args.claim_id, args.ticket, args.minimum_bag_units, args.after, deadline,
                strategy_active=lambda: _strategy_active(sessions),
                prepare_quote_refresh=args.prepare_quote_refresh and deadline == args.deadline,
                queue_completion=queue_completion,
                on_runtime_change=on_runtime_change,
                now=time.time, sleep=time.sleep,
            )
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
            result = {"schema": "wowquant.craft_watch.v1", "status": "recheck_evidence",
                      "trade_authorized": False}
        try:
            step = _checkpoint_posting_step(db, cfg, sessions, result, deadline, queue_completion=queue_completion)
            live_post_step = _verified_live_post_collection_step(
                db, cfg, sessions, args, result, step, observed_post, deadline,
            )
            if live_post_step is not None:
                step = live_post_step
            elif args.pending_post and deadline == args.deadline:
                result, step = wait_for_posting_evidence(
                    db, cfg, sessions, result, step, pending_post=args.pending_post, after=args.after, deadline=deadline,
                    queue_completion=queue_completion,
                    on_runtime_change=on_runtime_change,
                    now=time.time, sleep=time.sleep,
                )
            if step:
                result["next_step"] = step
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
            pass
    print(json.dumps(result))


if __name__ == "__main__":
    main()
