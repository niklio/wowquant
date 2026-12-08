"""Deterministic, fail-closed compact executor decisions with canary controls.

Pure read-side decision layer built directly on top of `_Decision`, active
`craft_execution` claim baselines/receipts, `addon_balance`, and
`executor_handoff`. Never mutates SQLite, never performs game actions, never
makes network calls, and never alters portfolio forecasts or strategy.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .balance import (
    CASH_MISSING,
    CASH_STALE,
    IDENTITY_ALIAS_INVALID,
    OWNED_AUCTIONS_EXPIRED,
    OWNED_AUCTIONS_MISSING,
    OWNED_AUCTIONS_STALE,
    RECEIVABLES_OUT_OF_SYNC,
    addon_balance,
)
from .character_identity import (
    query_ledger_rows,
    resolve_auctions_by_char,
    resolve_character_identities,
    resolve_inventory_entry,
)
from .craft_execution import _extract_owned_auction_entry, _order_caps_from_claim_report, passive_bag_stock
from .forecasts import unit_deposit
from .live import continuous_live_target
from .live_posting import live_posting_enabled
from .next_task import (
    IDLE_BOOK_RESCAN_SECONDS,
    MARKET_CAPTURE_SECONDS,
    MAX_EXECUTOR_WAIT_SECONDS,
    OWNED_VENDOR_EXIT,
    _competing_ask,
    _fresh,
    _number,
)
from .skillup_sales import STRATEGY as SKILLUP_SALE
from .store import ROOT, craft_claim_grant, table_get

SCHEMA = "wowquant.executor_decision.v1"
EVENT_SCHEMA = "wowquant.executor_decision_event.v1"
BAG_CAPTURE_COMMAND = "/run ForeverProfiteer.Inventory:ReadBags()"
STOP_REPEAT_COMMAND = "/run C_TradeSkillUI.StopRecipeRepeat()"
CANARY_WORKFLOWS = ("craft_claim", "checkout", "posting", "mailbox")
ALLOWED_CANARY_KEYS = ("enabled", *CANARY_WORKFLOWS)
DEFAULT_CANARIES = {key: False for key in ALLOWED_CANARY_KEYS}

HANDOFF_PREFLIGHT_KINDS = ("reconcile_inventory", "verify_inventory_dashboard")
HANDOFF_CLEANUP_KINDS = (
    "bank_quest_items",
    "vendor_junk",
    "auction_crafting_materials",
    "resume_paused_execution",
)
HANDOFF_KINDS = ("owner_control", *HANDOFF_PREFLIGHT_KINDS, *HANDOFF_CLEANUP_KINDS)

CLAIM_QUOTE_REFRESH_LEAD_SECONDS = 90
CLAIM_QUEUE_START_ALLOWANCE_SECONDS = 30
CLAIM_POST_CHECKPOINT_UNITS = 20
CLAIM_QUEUE_CAST_ALLOWANCE_RATIO = 1.15
LIVE_CANCEL_SNAPSHOT_MAX_AGE_SECONDS = 60
KNOWN_IN_FLIGHT_QUEUE_STATES = frozenset({"crafting", "running", "active", "busy"})

# Guaranteed stable schema keys for every decision/exception telemetry event.
DECISION_EVENT_KEYS = (
    "event_schema",
    "event_type",
    "workflow",
    "canary",
    "canary_enabled",
    "status",
    "action",
    "reason_code",
    "decision_key",
    "legacy_task_kind",
    "fallback_to_legacy",
    "unsupported_branch",
    "as_of",
)

_STATUS_TO_EVENT_TYPE = {
    "ready": "decision_ready",
    "wait": "decision_wait",
    "exception": "decision_exception",
    "fallback": "decision_fallback",
}


def resolve_canaries(cfg, *, overrides=None):
    """Resolve and validate per-workflow canary switches from config and overrides."""
    resolved = dict(DEFAULT_CANARIES)
    raw_cfg = (cfg or {}).get("executor_decision_canaries")
    if raw_cfg is not None:
        if not isinstance(raw_cfg, dict):
            raise ValueError("executor_decision_canaries must be an object")
        unknown = sorted(set(raw_cfg) - set(ALLOWED_CANARY_KEYS))
        if unknown:
            raise ValueError(f"Unknown executor_decision_canaries keys: {', '.join(unknown)}")
        for key, value in raw_cfg.items():
            if not isinstance(value, bool):
                raise ValueError(f"executor_decision_canaries.{key} must be true or false")
            resolved[key] = value
    if overrides is not None:
        if not isinstance(overrides, dict):
            raise ValueError("canary overrides must be a mapping")
        unknown = sorted(set(overrides) - set(ALLOWED_CANARY_KEYS))
        if unknown:
            raise ValueError(f"Unknown canary override keys: {', '.join(unknown)}")
        any_workflow_enabled = False
        for key, value in overrides.items():
            if not isinstance(value, bool):
                raise ValueError(f"Canary override {key} must be a boolean")
            resolved[key] = value
            if key in CANARY_WORKFLOWS and value:
                any_workflow_enabled = True
        if any_workflow_enabled and "enabled" not in overrides:
            resolved["enabled"] = True
    return resolved


def parse_canary_flag(spec):
    """Parse CLI --canary spec ('all', 'none', or comma-separated workflow names)."""
    if spec is None:
        return None
    tokens = [part.strip() for part in str(spec).split(",") if part.strip()]
    if not tokens:
        raise ValueError("--canary must name 'all', 'none', or one or more canary workflows")
    if tokens == ["all"]:
        return {key: True for key in ALLOWED_CANARY_KEYS}
    if tokens == ["none"]:
        return {key: False for key in ALLOWED_CANARY_KEYS}
    unknown = sorted(set(tokens) - set(CANARY_WORKFLOWS))
    if unknown:
        raise ValueError(
            f"Unknown --canary workflow(s): {', '.join(unknown)} "
            f"(expected 'all', 'none', or subset of {', '.join(CANARY_WORKFLOWS)})"
        )
    return {
        "enabled": True,
        **{name: (name in tokens) for name in CANARY_WORKFLOWS},
    }


def _canary_active(canaries, workflow):
    return bool(canaries.get("enabled") and canaries.get(workflow))


def _arrived_panel_checkpoint(trace, trip):
    """Bind a read-only panel check to this trip's authenticated release."""
    from navigation.go_station import STATION_INTERACTIONS
    from navigation.route_recovery import parse_runner_events, recommend_route_recovery

    started_at = trip.get("started_at")
    if type(started_at) is not int:
        return None
    try:
        events = parse_runner_events(trace.read_text())
    except (OSError, ValueError):
        return None
    launches = [event.get("started_at_epoch_ms") for event in events
                if event["event"] == "station_route_started"]
    if len(launches) != 1 or type(launches[0]) is not int or launches[0] < started_at * 1000:
        return None
    route = recommend_route_recovery(events=events, enabled=True)
    if route.get("station_panel_argv") and route["terminal_release"]["confirmed"]:
        station = route["route"]["to"]
        result = {"station": station, "command_argv": route["station_panel_argv"],
                  "outcome": route["outcome"]}
        if route["outcome"] == "destination_ready":
            ready = next((e for e in reversed(events)
                          if e["event"] == "station_route_interaction_ready" and e.get("station") == station), {})
            handoff_id = ready.get("handoff_id")
            prep = next((e for e in reversed(events)
                         if e["event"] == "station_route_interaction_prepared"
                         and handoff_id and e.get("handoff_id") == handoff_id and e.get("to") == station), {})
            interaction = prep.get("interaction")
            expected = STATION_INTERACTIONS.get(station)
            if expected and isinstance(interaction, dict) and all(interaction.get(k) == v for k, v in expected.items()):
                prepared_interaction = dict(expected)
                if expected["kind"] == "named_npc":
                    prepared_interaction["target_command"] = f"/targetexact {expected['name']}"
                    if station == "bank":
                        prepared_interaction.update(
                            interact="right_click_in_range",
                            dialog_option="I would like to check my deposit box.",
                        )
                    else:
                        prepared_interaction["interact_key"] = "F10"
                result["interaction"] = prepared_interaction
                result["interaction_expires_at_ms"] = route["destination_readiness"]["usable_until_epoch_ms"]
        return result
    return None


def _route_continuation_step(trace, trip):
    if any(canonical in trip and recorded in trip and trip[canonical] != trip[recorded]
           for canonical, recorded in (("source", "from"), ("destination", "to"))):
        return None
    source = trip.get("source", trip.get("from"))
    target = trip.get("destination", trip.get("to"))
    if target not in ("thurman_mullby", "mailbox", "auction_house"):
        return None
    from navigation.route_recovery import is_capture_timeout_stop, parse_runner_events, recommend_route_recovery
    from .route_continuation import start_refusal

    try:
        events = parse_runner_events(trace.read_text())
        started = [event for event in events if event["event"] == "station_route_started"]
        if any(event.get("to") != target or (source is not None and event.get("from") != source)
               for event in started):
            return None
        started_at = trip.get("started_at")
        if refusal := start_refusal(events, target):
            _, refused = refusal
            stamp = refused["finished_at_epoch_ms"]
            if ((type(started_at) is int and stamp < started_at * 1000)
                    or (source is not None and source != refused["from"])):
                return None
            directory = trace.with_name(f"{trace.stem}-start-recovery-{stamp}")
            return {"destination": target, "start_refusal": True, "command_argv": [
                "./.venv/bin/python", "-m", "wowquant.route_continuation", "--start-refusal",
                "--prior-trace", str(trace), "--destination", target, "--output-dir", str(directory),
            ]}
        ended = [event for event in events if event["event"] == "collision_roundtrip_attempt_finished"]
        if len(ended) != 1:
            return None
        end = ended[0]
        stamp, proof = end.get("finished_at_epoch_ms"), end.get("collision_roundtrip_proof")
        if (end.get("outcome") != "failed" or type(stamp) is not int or stamp <= 0
                or not isinstance(proof, str) or not Path(proof).is_absolute()):
            return None
        if type(started_at) is int and stamp < started_at * 1000:
            return None
        started_sources = {event.get("from") for event in started}
        leg_source = source or (next(iter(started_sources)) if len(started_sources) == 1 else None)
        if target == "auction_house" and leg_source not in ("mailbox", "mailbox_route_start"):
            return None
        recovery = recommend_route_recovery(events=events, enabled=True)
        release = recovery["terminal_release"]
        allowed = (
            {"continuity_failure", "endpoint_failure"}
            if target == "thurman_mullby"
            or (target == "mailbox" and leg_source in ("auction_house_route_start", "mailbox_route_stop"))
            or (target == "auction_house" and leg_source in ("mailbox", "mailbox_route_start"))
            else {"continuity_failure"}
        )
        capture_timeout_stop = (
            recovery["outcome"] == "stale_telemetry" and is_capture_timeout_stop(events)
        )
        if ((recovery["outcome"] not in allowed and not capture_timeout_stop)
                or not release["confirmed"] or release["method"] != "terminal_receipt"):
            return None
    except (OSError, ValueError):
        return None

    directory = trace.with_name(f"{trace.stem}-continuation-{stamp}")
    return {"destination": target, "command_argv": [
        "./.venv/bin/python", "-m", "wowquant.route_continuation",
        "--prior-trace", str(trace), "--prior-proof", proof, "--destination", target, "--output-dir", str(directory),
    ]}


def _running_craft_checkpoint(session, state):
    """Recover the bounded native batch target from its original scheduler receipt."""
    if (state.get("station") != "auction_house" or state.get("verified_station") != "auction_house"
            or state.get("scan_in_flight")):
        return None
    candidates = []
    for queue_field, claim_field, expiry_field in (
        ("active_queue", "active_claim_id", "quote_expires_at"),
        ("current_craft_queue", "active_claim", "quote_expires"),
    ):
        active = state.get(queue_field)
        if not isinstance(active, dict) or not active.get("claim_id") or active["claim_id"] != state.get(claim_field):
            continue
        status = active.get("status", "running")
        if not isinstance(status, str) or status not in KNOWN_IN_FLIGHT_QUEUE_STATES:
            continue
        verified_at = active.get("native_verified_at")
        if queue_field == "current_craft_queue" and type(verified_at) is not int:
            continue
        plan = _bound_queue_checkpoint(session, active, active.get(expiry_field), verified_at)
        if plan:
            candidates.append(plan)
    return max(candidates, key=lambda plan: plan["planned_at"], default=None)


def _bound_queue_checkpoint(session, active, expected_expiry, verified_at):
    try:
        path = (session / active["receipt"]).resolve()
        if path.suffix != ".json" or not path.is_relative_to((session / "receipts").resolve()):
            return None
        receipt = json.loads(path.read_text())
        if receipt.get("schema") == "wowquant.executor_collect.v1" and receipt.get("status") == "collected":
            receipt = receipt["next_step"]
        ids, limits = receipt["ids"], receipt["limits"]
        after, expiry = receipt["as_of"], receipt["recheck_by"]
        if (
            receipt.get("schema") != "wowquant.executor_decision.v1" or receipt.get("status") != "ready"
            or receipt.get("action") != "craft_claim_order" or receipt.get("station") != "auction_house"
            or receipt["decision_key"] != active["decision_key"] or ids["claim_id"] != active["claim_id"]
            or ids["item"] != active["item"] or ids["recipe"] != str(active["recipe"])
            or limits["native_queue_batches"] != active["native_queue_batches"]
            or type(after) is not int or type(expiry) is not int or not 0 < after < expiry
            or expiry != expected_expiry
            or (verified_at is not None and (type(verified_at) is not int or not after <= verified_at < expiry))
        ):
            return None
        argv = limits["checkpoint_watch_argv"]
        marker = argv.index("--queue-completion")
        item, remaining = map(int, argv[marker + 1:marker + 3])
        recorded_finish = active.get("raw_finish_target", remaining)
        if (argv[:2] != ["./wowq", "craft-watch"] or item < 1 or remaining < 0
                or type(recorded_finish) is not int or recorded_finish != remaining):
            return None
        return {"claim_id": ids["claim_id"], "ticket_key": ids["ticket_key"], "planned_at": after,
                "quote_expires_at": expiry, "completion": (item, remaining)}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def session_in_flight_state(sessions_dir=None):
    """Read-only inspection of current executor session for in-flight actions."""
    base = Path(sessions_dir) if sessions_dir is not None else (ROOT / "data/trading-sessions")
    pointer = base / "current-executor-session.json"
    if not pointer.exists():
        return None
    try:
        session_info = json.loads(pointer.read_text())
        session_path = Path(session_info["session"])
        state_path = session_path / "EXECUTOR_STATE.json"
        if not state_path.exists():
            return None
        checkpoint = json.loads(state_path.read_text())
    except (OSError, ValueError, KeyError, TypeError):
        return {"unknown_action": "unreadable_executor_state"}
    if not isinstance(checkpoint, dict):
        return {"unknown_action": "malformed_executor_state"}
    in_flight = {}
    queue_status = checkpoint.get("queue_status")
    if queue_status not in (None, "idle"):
        in_flight["queue_status"] = queue_status
    if queue_status in KNOWN_IN_FLIGHT_QUEUE_STATES and not checkpoint.get("native_trip_in_flight"):
        if plan := _running_craft_checkpoint(session_path, checkpoint):
            in_flight["running_craft_checkpoint"] = plan
    if (queue_status == "idle" and checkpoint.get("station") == "auction_house"
            and checkpoint.get("verified_station") == "auction_house"
            and not (checkpoint.get("scan_in_flight") or checkpoint.get("native_trip_in_flight")
                     or checkpoint.get("owner_control"))):
        active = checkpoint.get("active_queue")
        if isinstance(active, dict) and active.get("status") == "completed":
            claim = active.get("claim_id")
            observed_at = active.get("native_idle_verified_at")
            if claim and claim == checkpoint.get("active_claim_id") and type(observed_at) is int:
                in_flight["native_idle_checkpoint"] = {"claim_id": claim, "observed_at": observed_at}
    native_trip = checkpoint.get("native_trip_in_flight")
    if native_trip:
        in_flight["native_trip_in_flight"] = True
        trace_ref = (native_trip.get("trace") or native_trip.get("log")) if isinstance(native_trip, dict) else None
        if isinstance(trace_ref, str):
            trace = Path(trace_ref)
            if not trace.is_absolute():
                trace = (ROOT if trace.parts[:2] == ("data", "trading-sessions") else session_path) / trace
            trace = trace.resolve()
            if trace.suffix == ".jsonl" and trace.is_relative_to((session_path / "navigation").resolve()):
                in_flight["route_wait_argv"] = [
                    "./wowq", "route-recovery", "--enable-route-pass",
                    "--events", str(trace), "--wait-seconds", "60",
                ]
                if native_trip.get("handoff_dir") == str(Path(trace_ref).with_suffix("")):
                    handoff_dir = trace.with_suffix("").resolve()
                    if handoff_dir.is_relative_to((session_path / "navigation").resolve()):
                        in_flight["route_wait_argv"].extend(["--handoff-dir", str(handoff_dir)])
                if panel := _arrived_panel_checkpoint(trace, native_trip):
                    in_flight["arrived_panel_checkpoint"] = panel
                elif continuation := _route_continuation_step(trace, native_trip):
                    in_flight["route_continuation"] = continuation
    return in_flight or None


def _navigate_argv(station, destination):
    if destination and station != "unknown" and station != destination:
        next_stop = "mailbox" if {station, destination} == {"forge", "bank"} else destination
        return ["./wowq", "navigate", station, next_stop]
    return None


def _evidence_snapshot(decision, *, book_observed_at=None, posting_balance=None):
    mail = decision.ensure_mailbox_state()
    bag = decision.progress_bag if decision.progress_bag is not None else decision.bag
    balance = decision.balance if posting_balance is None else posting_balance
    return {
        "report_ts": decision.report_ts,
        "bags_status": bag.get("status"),
        "bags_source": bag.get("source") or ("saved_variables" if bag.get("status") == "VERIFIED" else None),
        "bags_observed_at": bag.get("observed_at"),
        "bags_fingerprint": bag.get("fingerprint"),
        "saved_bags_status": decision.bag.get("status"),
        "saved_bags_observed_at": decision.bag.get("observed_at"),
        "wallet_observed_at": balance.get("cash_at") or None,
        "spendable_cash_copper": balance["cash"],
        "pending_receivables_copper": balance["receivables"],
        "estimated_collectible_copper": mail["estimated_collectible_copper"],
        "mailbox_observed_at": mail["mailbox_at"],
        "mailbox_complete": mail["complete"],
        "owned_auctions_observed_at": balance.get("auction_at") or None,
        "book_observed_at": book_observed_at,
        "funding_blockers": list(balance["blocking_reasons"]),
    }


def _compute_decision_key(
    *, character, house, station, workflow, status, action, reason_code,
    ids, limits, evidence, station_target, command_argv, game_command,
    unsupported_branch,
):
    """Stable idempotency key independent of wall-clock `as_of`."""
    evidence_anchor = {
        "report_ts": evidence.get("report_ts"),
        "bags_observed_at": evidence.get("bags_observed_at"),
        "bags_fingerprint": evidence.get("bags_fingerprint"),
        "saved_bags_observed_at": evidence.get("saved_bags_observed_at"),
        "wallet_observed_at": evidence.get("wallet_observed_at"),
        "spendable_cash_copper": evidence.get("spendable_cash_copper"),
        "pending_receivables_copper": evidence.get("pending_receivables_copper"),
        "mailbox_observed_at": evidence.get("mailbox_observed_at"),
        "owned_auctions_observed_at": evidence.get("owned_auctions_observed_at"),
        "book_observed_at": evidence.get("book_observed_at"),
        "funding_blockers": evidence.get("funding_blockers"),
    }
    payload = {
        "character": character,
        "house": house,
        "station": station,
        "workflow": workflow,
        "status": status,
        "action": action,
        "reason_code": reason_code,
        "ids": ids,
        "limits": limits,
        "evidence": evidence_anchor,
        "station_target": station_target,
        "command_argv": command_argv,
        "game_command": game_command,
        "unsupported_branch": unsupported_branch,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()[:16]
    return f"{workflow}:{action}:{digest}"


def _make_decision(
    decision,
    *,
    legacy_task_kind,
    workflow,
    canary,
    canary_enabled,
    status,
    action,
    reason_code,
    reason,
    station_target=None,
    command_argv=None,
    game_command=None,
    recheck_at=None,
    recheck_by=None,
    ids=None,
    limits=None,
    blockers=None,
    book_observed_at=None,
    posting_balance=None,
    unsupported_branch=None,
    fallback_to_legacy=False,
    extra=None,
):
    if status not in _STATUS_TO_EVENT_TYPE:
        raise ValueError(f"Unsupported compact decision status: {status!r}")
    ids = dict(ids or {})
    limits = dict(limits or {})
    blockers = list(blockers or [])
    if status == "ready" and canary_enabled and station_target == "mailbox":
        live_pickup = all(decision.cfg.get(flag) for flag in (
            "executor_live_mail_enabled", "executor_live_bags_enabled", "executor_live_ledger_enabled",
        ))
        if live_pickup and action in ("collect_mail_proceeds", "collect_claim_materials_mail", "collect_returned_mail_item"):
            prefix = ["./wowq", "collect", "--receipt", "--station", "mailbox",
                      "--live-mail-after", str(decision.now)]
            caps = {}
            mode, money = None, 0
            if action == "collect_claim_materials_mail":
                caps = (limits.get("pickup_tranche") or {}).get("pickup_caps") or {}
                mode = "buyer"
            elif action == "collect_returned_mail_item":
                caps = {ids["item"]: limits["quantity"]}
                mode = "returned"
            else:
                mode = "proceeds"
                money = limits.get("estimated_collectible_copper", 0)
            if caps or money:
                prepare = [*prefix, "--prepare-mail-pickup", mode]
                for item, qty in sorted(caps.items()):
                    prepare.extend(["--mail-item-cap", f"{item},{qty}"])
                if money:
                    prepare.extend(["--mail-copper-cap", str(money), "--mail-copper-min",
                                    str(limits.get("minimum_collect_copper", 0))])
                extra = {**(extra or {}), "before_mail_pickup_argv": prepare}
                command_argv = None
                reason = "Open the mailbox and prepare the verified pickup before taking any attachments or gold."
            elif mode == "buyer" and limits.get("items_in_mail") and _mail_pickup_free_slots(decision) is not None:
                status, reason_code = "wait", "no_verified_mail_pickup_tranche"
                command_argv = None
                reason = "No authorized attachment tranche fits the verified bag space."
                limits.update(collect_items=False, collect_money=False)
            else:
                action, reason_code = "inspect_mailbox", "live_mail_pickup_precheck"
                reason = "Verify the complete inbox and available bag space before taking mail."
                limits.update(capture_only=True, collect_items=False, collect_money=False)
    if (canary_enabled and decision.cfg.get("executor_live_bags_enabled") and command_argv == ["./wowq", "collect"]
            and action in ("refresh_wallet", "refresh_bags", "capture_fresh_bags", "collect_post_claim_capture")):
        command_argv = ["./wowq", "collect", "--receipt", "--station", decision.station or "unknown",
                        "--live-bags-after", str(decision.now)]
        reason = ("Collect the fresh live wallet before rechecking."
                  if action == "refresh_wallet" else "Collect complete live bags before rechecking.")
    evidence = _evidence_snapshot(decision, book_observed_at=book_observed_at, posting_balance=posting_balance)
    if (status == "ready" and canary_enabled and action == "inspect_mailbox"
            and station_target == "mailbox" and limits.get("capture_only") is True
            and decision.cfg.get("executor_live_mail_enabled")):
        command_argv = ["./wowq", "collect", "--receipt", "--station", "mailbox",
                        "--live-mail-after", str(decision.now)]
        if decision.cfg.get("executor_live_bags_enabled"):
            command_argv.extend(["--live-bags-after", str(decision.now)])
    if (status == "ready" and canary_enabled and action == "refresh_owned_auctions"
            and decision.cfg.get("executor_live_owned_enabled")):
        command_argv = ["./wowq", "collect", "--receipt", "--station", "auction_house",
                        "--live-owned-after", str(decision.now)]
        extra = {key: value for key, value in (extra or {}).items() if key != "save_game_command"}
        reason = "Refresh My Auctions, then collect the complete live rows."
    navigate_argv = _navigate_argv(decision.station, station_target)
    decision_key = _compute_decision_key(
        character=decision.character,
        house=decision.cfg["house"],
        station=decision.station,
        workflow=workflow,
        status=status,
        action=action,
        reason_code=reason_code,
        ids=ids,
        limits=limits,
        evidence=evidence,
        station_target=station_target,
        command_argv=command_argv,
        game_command=game_command,
        unsupported_branch=unsupported_branch,
    )
    event = {
        "event_schema": EVENT_SCHEMA,
        "event_type": _STATUS_TO_EVENT_TYPE[status],
        "workflow": workflow,
        "canary": canary,
        "canary_enabled": bool(canary_enabled),
        "status": status,
        "action": action,
        "reason_code": reason_code,
        "decision_key": decision_key,
        "legacy_task_kind": legacy_task_kind,
        "fallback_to_legacy": bool(fallback_to_legacy),
        "unsupported_branch": unsupported_branch,
        "as_of": decision.now,
    }
    result = {
        "schema": SCHEMA,
        "as_of": decision.now,
        "character": decision.character,
        "house": decision.cfg["house"],
        "station": decision.station,
        "workflow": workflow,
        "canary": canary,
        "canary_enabled": bool(canary_enabled),
        "status": status,
        "action": action,
        "reason_code": reason_code,
        "reason": reason,
        "decision_key": decision_key,
        "station_target": station_target,
        "navigate_argv": navigate_argv,
        "command_argv": command_argv,
        "game_command": game_command,
        "recheck_at": recheck_at,
        "recheck_by": recheck_by,
        "ids": ids,
        "limits": limits,
        "evidence": evidence,
        "blockers": blockers,
        "unsupported_branch": unsupported_branch,
        "fallback_to_legacy": bool(fallback_to_legacy),
        "event": event,
    }
    if extra:
        result.update(extra)
    return result


def _evaluate_handoff(decision, task):
    kind = task["kind"]
    task_id = task.get("task_id")
    if kind == "owner_control":
        return _make_decision(
            decision,
            legacy_task_kind=kind,
            workflow="handoff",
            canary="always_on",
            canary_enabled=True,
            status="wait",
            action="hold_owner_control",
            reason_code="owner_control_active",
            reason="Owner control is active; hold all automated execution.",
            station_target=None,
            ids={"task_id": task_id},
            limits={"preflight_required": False, "trading_authorized": False},
        )
    if kind in HANDOFF_PREFLIGHT_KINDS:
        action = (
            "handoff_reconcile_inventory"
            if kind == "reconcile_inventory"
            else "handoff_verify_dashboard"
        )
        return _make_decision(
            decision,
            legacy_task_kind=kind,
            workflow="handoff",
            canary="always_on",
            canary_enabled=True,
            status="ready",
            action=action,
            reason_code="handoff_preflight_required",
            reason=task.get("reason") or "Complete post-handback preflight before resuming strategy.",
            station_target=task.get("station"),
            command_argv=task.get("command_argv"), game_command=task.get("game_command"),
            ids={"task_id": task_id},
            extra={key: task[key] for key in ("place", "window") if key in task},
            limits={"preflight_required": True, "trading_authorized": False},
            blockers=[kind],
        )
    return _make_decision(
        decision,
        legacy_task_kind=kind,
        workflow="handoff",
        canary="always_on",
        canary_enabled=True,
        status="fallback",
        action=kind,
        reason_code="handoff_cleanup_required",
        reason=task.get("reason") or "Complete queued post-handback cleanup step before strategy.",
        station_target=task.get("station"),
        command_argv=task.get("command_argv"),
        ids={"task_id": task_id},
        limits={"preflight_required": False, "trading_authorized": False},
        unsupported_branch=f"handoff_{kind}",
        fallback_to_legacy=True,
    )


def _evaluate_in_flight(decision, legacy_task, in_flight, *, allow_claim_post=False):
    if in_flight is None or in_flight == {}:
        return None
    legacy_kind = legacy_task["kind"]
    if not isinstance(in_flight, dict):
        return _make_decision(
            decision,
            legacy_task_kind=legacy_kind,
            workflow="in_flight",
            canary="always_on",
            canary_enabled=True,
            status="exception",
            action="halt_unknown_in_flight",
            reason_code="unknown_in_flight_action",
            reason="Malformed in-flight state; halt until reconciled.",
            limits={"trading_authorized": False},
            blockers=["malformed_in_flight_state"],
        )
    unknown_action = in_flight.get("unknown_action")
    queue_status = in_flight.get("queue_status")
    native_trip = in_flight.get("native_trip_in_flight")
    explicit_action = in_flight.get("action")
    route_queue = queue_status == "navigation" and native_trip and in_flight.get("route_wait_argv")
    if unknown_action or (
        queue_status is not None
        and queue_status != "idle"
        and queue_status not in KNOWN_IN_FLIGHT_QUEUE_STATES
        and not route_queue
    ):
        detail = str(unknown_action or queue_status)
        return _make_decision(
            decision,
            legacy_task_kind=legacy_kind,
            workflow="in_flight",
            canary="always_on",
            canary_enabled=True,
            status="exception",
            action="halt_unknown_in_flight",
            reason_code="unknown_in_flight_action",
            reason=f"Unknown in-flight action ({detail}); reconcile before issuing any new step.",
            ids={"in_flight_action": detail},
            limits={"trading_authorized": False},
            blockers=[f"unknown_in_flight:{detail}"],
        )
    if native_trip or (queue_status in KNOWN_IN_FLIGHT_QUEUE_STATES) or explicit_action:
        if native_trip and (panel := in_flight.get("arrived_panel_checkpoint")) and not explicit_action:
            interaction = panel.get("interaction")
            return _make_decision(
                decision, legacy_task_kind=legacy_kind, workflow="in_flight", canary="always_on",
                canary_enabled=True, status="ready",
                action="open_arrived_station" if interaction else "verify_arrived_station",
                reason_code=panel["outcome"],
                reason=("Use the prepared interaction at the signed destination, then verify the panel."
                        if interaction else "The signed route released movement at arrival. Verify the destination panel."),
                ids={"arrived_station": panel["station"]},
                command_argv=panel["command_argv"],
                limits={
                    "trading_authorized": False, "travel_authorized": False,
                    **({"interaction": interaction,
                        "interaction_expires_at_ms": panel["interaction_expires_at_ms"]} if interaction else {}),
                },
            )
        if (native_trip and not explicit_action and queue_status not in KNOWN_IN_FLIGHT_QUEUE_STATES
                and (continuation := in_flight.get("route_continuation"))):
            target = continuation["destination"]
            route = (
                "merchant" if target == "thurman_mullby"
                else ("auction_house" if target == "auction_house" else "mailbox")
            )
            start_refused = continuation.get("start_refusal")
            return _make_decision(
                decision,
                legacy_task_kind=legacy_kind,
                workflow="in_flight",
                canary="always_on",
                canary_enabled=True,
                status="ready",
                action="prepare_station_start_recovery" if start_refused else f"prepare_{route}_route_continuation",
                reason_code="station_start_refused_before_movement" if start_refused else
                f"{route}_route_stopped_with_keys_released",
                reason=("Prepare the signed route from the verified stationary start." if start_refused else
                        f"Prepare a continuation from a fresh stationary pose using the released {route.replace('_', ' ')} route."),
                command_argv=continuation["command_argv"],
                ids={"destination": target},
                limits={"trading_authorized": False, "travel_authorized": False},
            )
        if (not native_trip and not explicit_action and legacy_kind == "continue_claim"
                and decision.station == "auction_house"
                and any(order.get("craft_workflow", {}).get("list_while_crafting")
                        for order in legacy_task.get("orders", []))):
            ctx = decision.active_claim_context
            orders = legacy_task["orders"]
            wallet_drift = any(
                order["progress"]["status"] == "ambiguous"
                and _classify_ambiguity_reason(order["progress"].get("reason")) == "wallet_drift_unreconciled"
                for order in orders
            )
            reconcile_auctions = wallet_drift and live_posting_enabled(decision.cfg)
            if allow_claim_post and ctx and (ctx.get("claim_terms") or {}).get("valid"):
                claim = ctx["claim"]
                portable = [o for o in orders if o["craft_workflow"].get("list_while_crafting")]
                plan = in_flight.get("running_craft_checkpoint") or {}
                if (plan.get("claim_id") != claim["id"]
                        or not plan["planned_at"] <= decision.now < plan["quote_expires_at"]):
                    plan = {}
                if plan:
                    target_order = next((o for o in portable if o["ticket_key"] == plan["ticket_key"]), None)
                    bag = decision.progress_bag or decision.bag
                    if (target_order and bag.get("source") == "passive_character_feed"
                            and _queue_completion_matches(decision, ctx, target_order,
                                                          (*plan["completion"], plan["planned_at"] + 1))):
                        return _queue_quote_checkpoint(decision, claim, [target_order], queue_target_observed=True,
                                                       reconcile_auctions=reconcile_auctions)
                checkpoint = in_flight.get("claim_quote_checkpoint") or {}
                if checkpoint.get("claim_id") == claim["id"]:
                    order = next((o for o in portable if o["ticket_key"] == checkpoint.get("ticket")), None)
                    if order and type(checkpoint.get("observed_cutoff")) is int:
                        completion = checkpoint.get("queue_completion")
                        if completion and _queue_completion_matches(decision, ctx, order, completion):
                            return _queue_quote_checkpoint(decision, claim, [order], queue_target_observed=True,
                                                           reconcile_auctions=reconcile_auctions)
                        book = decision.book(order["item"])
                        if not book or (
                            book["ts"] + decision.max_age <= min(
                                checkpoint["observed_cutoff"], decision.now + CLAIM_QUOTE_REFRESH_LEAD_SECONDS,
                            )
                        ):
                            return _queue_quote_checkpoint(decision, claim, [order],
                                                           reconcile_auctions=reconcile_auctions)
                if all(order["progress"]["status"] == "verified" for order in orders):
                    post = _evaluate_claim_output_posting_decision(
                        decision, claim, ctx, portable,
                        {"claim_id": claim["id"], "report_ts": claim["report_ts"]},
                        running_queue=True, running_checkpoint=plan,
                    )
                    if post and post["action"] == "post_claim_output":
                        return post
                    if post and post["action"] == "refresh_books":
                        items = {row["item"] for row in post["limits"]["items"]}
                        return _queue_quote_checkpoint(decision, claim, [o for o in portable if o["item"] in items])
                    if post and post["action"] == "inspect_mailbox":
                        return _queue_receivables_checkpoint(decision, post)
            if wallet_drift and ctx:
                after_idle = {
                    "requires_native_queue_idle": True,
                    "game_command": BAG_CAPTURE_COMMAND,
                    "save_game_command": "/reload",
                    "command_argv": ["./wowq", "collect", "--receipt", "--station", decision.station],
                }
                limits = {
                    "start_new_craft_authorized": False, "travel_authorized": False,
                    "trading_authorized": False,
                }
                reason = "Once the native craft queue is idle, use after_queue_idle to save the wallet and auction records."
                if (ctx.get("claim_terms") or {}).get("valid"):
                    stale_orders = []
                    for order in orders:
                        if not order["craft_workflow"]["list_while_crafting"]:
                            continue
                        book = decision.book(order["item"])
                        if not book or not _fresh(book.get("ts"), decision.now, decision.max_age):
                            stale_orders.append(order)
                    if stale_orders:
                        items, scan = _claim_quote_pass(decision, stale_orders)
                        limits["items"] = items
                        after_idle.update(quote_game_command=scan, requires_completed_scan=False)
                        reason = ("Once the native craft queue is idle, attempt the exact output quote once, "
                                  "then save the wallet and auction records in the same checkpoint.")
                if reconcile_auctions:
                    scan_items = (limits.get("items", []) if decision.cfg.get("executor_live_quote_enabled")
                                  else [])
                    after_idle = _live_queue_checkpoint(decision, ctx["claim"]["id"], scan_items=scan_items,
                                                        reconcile_auctions=True)
                    reason = "At native queue idle, refresh My Auctions and reconcile the live wallet and ledger."
                    if scan_items:
                        reason = "At native queue idle, attempt the output quote, then reconcile live auction and wallet records."
                return _make_decision(
                    decision, legacy_task_kind=legacy_kind, workflow="in_flight", canary="always_on",
                    canary_enabled=True, status="wait", action="capture_claim_checkpoint_after_queue",
                    reason_code="wallet_drift_unreconciled", reason=reason,
                    recheck_at=decision.now + MAX_EXECUTOR_WAIT_SECONDS,
                    ids={"claim_id": ctx["claim"]["id"]},
                    limits=limits,
                    blockers=["wallet_drift_unreconciled"],
                    extra={"after_queue_idle": after_idle},
                )
            return _make_decision(
                decision, legacy_task_kind=legacy_kind, workflow="in_flight", canary="always_on",
                canary_enabled=True, status="fallback", action="continue_claim",
                reason_code="parallel_posting_checkpoint",
                reason="Keep the active queue running. Use the existing claim workflow to verify and post completed lots.",
                limits={"start_new_craft_authorized": False, "travel_authorized": False},
                fallback_to_legacy=True,
            )
        active_labels = []
        if queue_status in KNOWN_IN_FLIGHT_QUEUE_STATES:
            active_labels.append(f"queue:{queue_status}")
        if native_trip:
            active_labels.append("native_trip_in_flight")
        if explicit_action:
            active_labels.append(f"action:{explicit_action}")
        return _make_decision(
            decision,
            legacy_task_kind=legacy_kind,
            workflow="in_flight",
            canary="always_on",
            canary_enabled=True,
            status="wait",
            action="wait_in_flight_action",
            reason_code="in_flight_action_active",
            reason="Wait for the active in-flight executor action to reach a safe stopping point.",
            command_argv=in_flight.get("route_wait_argv") if native_trip else None,
            recheck_at=decision.now + 15,
            ids={"in_flight": active_labels},
            limits={"trading_authorized": False},
            blockers=active_labels,
        )
    return None


def _classify_ambiguity_reason(reason_text):
    text = str(reason_text or "")
    if "Multiple orders in this claim share the same output item" in text:
        return "duplicate_output_item_in_claim"
    if "Character identity alias validation failed" in text:
        return "identity_alias_invalid"
    if "Manual execution records exist" in text:
        return "manual_execution_conflict"
    if "Non-posting ledger event (sale)" in text:
        return "prior_sale_unattributed"
    if "Non-posting ledger event" in text:
        return "non_posting_ledger_event"
    if "Auction lifecycle event" in text:
        return "disqualifying_auction_event"
    if "Reconciled posting receipt" in text:
        return "posting_receipt_validation_failed"
    if "Live wallet differs" in text:
        return "wallet_drift_unreconciled"
    if (
        "Uncollected post-claim listings" in text
        or "exceed recorded posting deposits" in text
        or "without posting deposit records" in text
        or "without attributable posting quantities" in text
    ):
        return "missing_posting_receipt_or_deposit"
    if "without a claim-time auction baseline" in text or "No claim-time auction baseline" in text:
        return "missing_auction_baseline"
    if "below the claim-time bag baseline" in text:
        return "bag_below_claim_baseline"
    if "batch size" in text:
        return "batch_alignment_mismatch"
    return "claim_progress_ambiguous"


def _unit_post_deposit_copper(decision, item_id, trade, listing_hours, quantity):
    """Reuse existing deposit calculation; fail closed if unbounded."""
    if type(quantity) is not int or quantity <= 0:
        return None
    if isinstance(trade, dict):
        dep = trade.get("deposit")
        out = trade.get("output")
        if (
            type(dep) in (int, float) and math.isfinite(dep) and dep > 0
            and type(out) in (int, float) and math.isfinite(out) and out > 0
        ):
            return math.ceil(quantity * dep / out)
    vendor = None
    info = decision.account.get("itemCache", {}).get(str(item_id))
    if isinstance(info, (dict, list)):
        cached = table_get(info, 6)
        if not isinstance(cached, bool) and isinstance(cached, (int, float)) and math.isfinite(cached) and cached >= 0:
            vendor = float(cached)
    if vendor is None:
        row = decision.db.execute("SELECT vendor FROM items WHERE item=?", (item_id,)).fetchone()
        if row is not None and row[0] is not None and not isinstance(row[0], bool):
            val = float(row[0])
            if math.isfinite(val) and val >= 0:
                vendor = val
    if vendor is None or listing_hours not in (2, 8, 24):
        return None
    return quantity * unit_deposit(vendor, listing_hours, decision.cfg)


def _resolved_claim_order_terms(ctx, key):
    claim_terms = ctx.get("claim_terms")
    if not isinstance(claim_terms, dict):
        return None, "missing_claim_grant_terms", "Claim order granted terms could not be verified."
    if not claim_terms.get("valid"):
        return (
            None,
            claim_terms.get("error_code") or "invalid_claim_grant",
            claim_terms.get("error") or "Claim order granted terms failed validation.",
        )
    order_terms = (claim_terms.get("orders") or {}).get(key)
    if not isinstance(order_terms, dict):
        return None, "missing_claim_grant_terms", "Claim order granted terms are missing for this order."
    return order_terms, None, None


def _evaluate_claim_order_posting(decision, claim, ctx, order):
    """Evaluate exact posting authorization for one verified claim order."""
    key = order["ticket_key"]
    item_id = order["item"]
    persisted = ctx["persisted_orders"].get(key)
    ticket = ctx["report_tickets"].get(key)
    trade = ctx["report_plans"].get(key)
    locked_units = ctx["locked_units"]
    progress = order["progress"]
    bag_units = progress.get("bag_output_units")
    posted_units = progress.get("posted_output_units") or 0

    if persisted is None:
        return {"state": "exception", "reason_code": "unpersisted_claim_baseline",
                "reason": "Persisted claim order baseline is missing.", "order": order}
    if item_id in decision.quest_protected:
        return {"state": "exception", "reason_code": "claim_uses_protected_item",
                "reason": "Claim output item is protected for questing.", "order": order}

    baseline_bag = persisted["baseline_bag_output_units"]
    owned_authorized = persisted["owned_output_units"]

    if bag_units is None or bag_units == 0:
        qty_cap, deposit_cap, cap_err = _order_caps_from_claim_report(decision.db, claim, persisted)
        if not cap_err and qty_cap is not None and posted_units > qty_cap:
            return {"state": "exception", "reason_code": "posted_exceeds_order_cap",
                    "reason": "Posted units exceed the original claim order quantity cap.", "order": order}
        return {"state": "none", "postable_units": 0, "order": order}

    # Fail closed on mixed ownership or protected/reserved stock overlap.
    if baseline_bag != owned_authorized:
        return {
            "state": "exception",
            "reason_code": "mixed_ownership_stock",
            "reason": (
                f"Bag stock for {order['name']} mixes pre-claim non-claim units "
                f"(baseline={baseline_bag}, owned_authorized={owned_authorized}); fail closed."
            ),
            "order": order,
            "details": {
                "baseline_bag_output_units": baseline_bag,
                "owned_output_units": owned_authorized,
                "bag_output_units": bag_units,
            },
        }
    if item_id in locked_units or item_id in decision.reserved_sale_items:
        return {
            "state": "exception",
            "reason_code": "protected_or_reserved_stock_overlap",
            "reason": f"Item {order['name']} overlaps locked or reserved stock; fail closed.",
            "order": order,
        }

    qty_cap, deposit_cap, cap_err = _order_caps_from_claim_report(decision.db, claim, persisted)
    if cap_err or qty_cap is None or deposit_cap is None:
        return {
            "state": "exception",
            "reason_code": "missing_claim_order_caps",
            "reason": cap_err or "Claim order quantity/deposit caps could not be verified.",
            "order": order,
        }
    remaining_post_cap = qty_cap - posted_units
    if remaining_post_cap < 0:
        return {
            "state": "exception",
            "reason_code": "posted_exceeds_order_cap",
            "reason": "Posted units exceed the original claim order quantity cap.",
            "order": order,
        }
    if bag_units > remaining_post_cap:
        return {
            "state": "exception",
            "reason_code": "bag_stock_exceeds_remaining_post_cap",
            "reason": (
                f"Verified bag units ({bag_units}) exceed remaining claim post cap "
                f"({remaining_post_cap}); possible mixed stock."
            ),
            "order": order,
            "details": {"bag_output_units": bag_units, "remaining_post_cap": remaining_post_cap},
        }

    if ticket is None or trade is None:
        return {
            "state": "exception",
            "reason_code": "missing_claim_report_ticket",
            "reason": "Original claim report ticket or plan row could not be loaded.",
            "order": order,
        }
    order_terms, terms_err_code, terms_err_reason = _resolved_claim_order_terms(ctx, key)
    if order_terms is None:
        return {
            "state": "exception",
            "reason_code": terms_err_code,
            "reason": terms_err_reason,
            "order": order,
        }
    if order_terms.get("post_deposit_copper") != deposit_cap:
        return {
            "state": "exception",
            "reason_code": "invalid_claim_grant",
            "reason": "Granted claim order deposit cap contradicts verified claim report cap.",
            "order": order,
        }

    # Check account funding blockers before authorizing any new deposit spend.
    posting_balance = decision.balance
    if posting_balance["blocking_reasons"] == [RECEIVABLES_OUT_OF_SYNC]:
        posting_balance = addon_balance(
            decision.db, decision.cfg, [], decision.now,
            allow_auction_purchase_reconciliation=True,
            allow_vendor_purchase_reconciliation=True,
            allow_seller_invoice_reconciliation=True,
        )
    blockers = posting_balance["blocking_reasons"]
    if blockers:
        if IDENTITY_ALIAS_INVALID in blockers:
            return {"state": "exception", "reason_code": "identity_alias_invalid",
                    "reason": "Character identity alias validation failed.", "order": order}
        return {"state": "funding_blocker", "blockers": list(blockers), "order": order}
    if decision.passive_posting is not None:
        posting_balance = {
            **posting_balance, "cash": decision.passive_posting["cash_copper"],
            "cash_at": decision.progress_bag["observed_at"], "cash_source": "Matched live posting debits",
        }

    book = decision.book(item_id)
    if not book or not _fresh(book.get("ts"), decision.now, decision.max_age):
        return {"state": "refresh_book", "order": order}

    ask = _competing_ask(book)
    approved_target = order_terms.get("target_copper")
    listing_hours = order_terms.get("listing_hours")
    if not ask or type(approved_target) is not int or approved_target <= 0 or listing_hours not in (2, 8, 24):
        return {
            "state": "exception",
            "reason_code": "missing_posting_quote_bounds",
            "reason": "Current book or claim ticket lacks valid posting price or duration bounds.",
            "order": order,
            "book_observed_at": book.get("ts"),
        }
    live_target = continuous_live_target(trade, ask)
    dep_evidence = ctx.get("order_deposit_evidence", {}).get(key) or {}
    paid_deposits = (
        int(dep_evidence.get("ledger_deposit_copper", 0))
        + int(dep_evidence.get("reconciled_deposit_copper", 0))
        + int(dep_evidence.get("passive_deposit_copper", 0))
    )
    remaining_deposit_cap = deposit_cap - paid_deposits
    if remaining_deposit_cap < 0:
        return {
            "state": "exception",
            "reason_code": "posting_deposit_cap_exceeded",
            "reason": (
                f"Paid deposits ({paid_deposits}c) exceed original claim deposit cap "
                f"({deposit_cap}c)."
            ),
            "order": order,
            "book_observed_at": book.get("ts"),
            "details": {
                "remaining_deposit_cap_copper": remaining_deposit_cap,
                "deposit_cap_copper": deposit_cap,
                "already_paid_deposit_copper": paid_deposits,
            },
        }
    if live_target < approved_target:
        return {
            "state": "adverse_price_breach",
            "reason_code": "output_price_below_approved_target",
            "reason": (
                f"Live target ({live_target}c) is below claim-approved floor "
                f"({approved_target}c) for {order['name']}."
            ),
            "order": order,
            "book_observed_at": book.get("ts"),
            "details": {
                "live_target_copper": live_target,
                "approved_target_copper": approved_target,
                "competing_ask_copper": ask,
                "quantity": bag_units,
                "remaining_post_cap_units": remaining_post_cap,
                "remaining_deposit_cap_copper": remaining_deposit_cap,
            },
        }

    required_deposit = _unit_post_deposit_copper(decision, item_id, trade, listing_hours, bag_units)
    if required_deposit is None:
        return {
            "state": "exception",
            "reason_code": "deposit_estimate_unavailable",
            "reason": "Cannot verify exact deposit cost for this claim output lot.",
            "order": order,
            "book_observed_at": book.get("ts"),
        }
    if required_deposit > remaining_deposit_cap:
        return {
            "state": "exception",
            "reason_code": "posting_deposit_cap_exceeded",
            "reason": (
                f"Required deposit ({required_deposit}c) exceeds remaining claim deposit cap "
                f"({remaining_deposit_cap}c)."
            ),
            "order": order,
            "book_observed_at": book.get("ts"),
            "details": {
                "required_deposit_copper": required_deposit,
                "remaining_deposit_cap_copper": remaining_deposit_cap,
                "deposit_cap_copper": deposit_cap,
                "already_paid_deposit_copper": paid_deposits,
            },
        }

    spendable_cash = posting_balance["cash"]
    usable_cash = decision.unreserved_cash(report_cfg=ctx.get("claim_report_cfg") or None)
    usable_cash -= decision.balance["cash"] - spendable_cash
    effective_cash = min(spendable_cash, usable_cash)
    if required_deposit > effective_cash:
        shortfall = math.ceil(required_deposit - effective_cash)
        mail = decision.ensure_mailbox_state()
        if mail["mail_due"] and mail["estimated_collectible_copper"] >= shortfall:
            return {
                "state": "collect_mail_for_deposit",
                "shortfall": shortfall,
                "required_deposit_copper": required_deposit,
                "order": order,
                "book_observed_at": book.get("ts"),
            }
        return {
            "state": "exception",
            "reason_code": "insufficient_spendable_cash_for_deposit",
            "reason": (
                f"Spendable cash ({spendable_cash}c, unreserved {usable_cash}c) cannot cover "
                f"posting deposit ({required_deposit}c); pending proceeds are not spendable."
            ),
            "order": order,
            "book_observed_at": book.get("ts"),
            "details": {
                "required_deposit_copper": required_deposit,
                "spendable_cash_copper": spendable_cash,
                "unreserved_cash_copper": usable_cash,
                "pending_proceeds_spendable": False,
            },
        }

    progress_bag = decision.progress_bag or decision.bag
    recheck_by = min(book["ts"] + decision.max_age, progress_bag["observed_at"] + decision.max_age)
    if recheck_by <= decision.now:
        return {"state": "stale_window", "order": order, "book_observed_at": book.get("ts")}

    return {
        "state": "ready",
        "order": order,
        "posting_balance": posting_balance,
        "book_observed_at": book["ts"],
        "recheck_by": recheck_by,
        "limits": {
            "quantity": bag_units,
            "unit_price_copper": live_target,
            "minimum_target_copper": approved_target,
            "competing_ask_copper": ask,
            "listing_hours": listing_hours,
            "maximum_deposit_copper": required_deposit,
            "remaining_deposit_cap_copper": remaining_deposit_cap,
            "remaining_post_cap_units": remaining_post_cap,
            "spendable_cash_copper": spendable_cash,
            "pending_proceeds_spendable": False,
        },
    }


def _funding_blocker_decision(
    decision, *, legacy_task_kind, workflow, canary, ids, reason_code, blockers, extra=None,
):
    if IDENTITY_ALIAS_INVALID in blockers:
        return _make_decision(
            decision,
            legacy_task_kind=legacy_task_kind,
            workflow=workflow,
            canary=canary,
            canary_enabled=True,
            status="exception",
            action="halt_identity_alias_invalid",
            reason_code="identity_alias_invalid",
            reason="Character identity alias validation failed.",
            ids=ids,
            blockers=blockers,
            extra=extra,
        )
    if any(b in (CASH_MISSING, CASH_STALE) for b in blockers):
        return _make_decision(
            decision,
            legacy_task_kind=legacy_task_kind,
            workflow=workflow,
            canary=canary,
            canary_enabled=True,
            status="ready",
            action="refresh_wallet",
            reason_code=reason_code,
            reason="Capture a fresh spendable wallet before continuing.",
            station_target=None,
            command_argv=["./wowq", "collect"],
            ids=ids,
            limits={"pending_proceeds_spendable": False},
            blockers=blockers,
            extra=extra,
        )
    if any(b in (OWNED_AUCTIONS_MISSING, OWNED_AUCTIONS_STALE, OWNED_AUCTIONS_EXPIRED) for b in blockers):
        return _make_decision(
            decision,
            legacy_task_kind=legacy_task_kind,
            workflow=workflow,
            canary=canary,
            canary_enabled=True,
            status="ready",
            action="refresh_owned_auctions",
            reason_code=reason_code,
            reason="Refresh My Auctions before continuing.",
            station_target="auction_house",
            command_argv=["./wowq", "collect"],
            ids=ids,
            blockers=blockers,
            extra=extra,
        )
    if RECEIVABLES_OUT_OF_SYNC in blockers:
        command = ["./wowq", "collect"]
        if workflow == "craft_claim":
            command.extend(["--receipt", "--station", "mailbox"])
        return _make_decision(
            decision,
            legacy_task_kind=legacy_task_kind,
            workflow=workflow,
            canary=canary,
            canary_enabled=True,
            status="ready",
            action="inspect_mailbox",
            reason_code=reason_code,
            reason="Capture complete inbox and wallet to reconcile receivables before continuing.",
            station_target="mailbox",
            command_argv=command,
            ids=ids,
            limits={"capture_only": True, "collect_money": False, "collect_items": False,
                    "pending_proceeds_spendable": False},
            blockers=blockers,
            extra=extra,
        )
    return _make_decision(
        decision,
        legacy_task_kind=legacy_task_kind,
        workflow=workflow,
        canary=canary,
        canary_enabled=True,
        status="exception",
        action="reconcile_funding_blockers",
        reason_code="funding_blockers_unresolved",
        reason="Unresolved funding blockers prevent authorization.",
        ids=ids,
        blockers=blockers,
        extra=extra,
    )


def _claim_input_receipts_reconciled(decision, claim, ctx, orders):
    """Verify no uncollected or unreconciled claim input receipts remain before adverse release."""
    all_inputs = set()
    ah_inputs = set()
    for order in orders:
        key = order["ticket_key"]
        trade = ctx["report_plans"].get(key) or {}
        ticket = ctx["report_tickets"].get(key) or {}
        vendor_sources = (trade.get("forecast") or {}).get("vendor_input_sources") or {}
        raw_inputs = trade.get("inputs") or {}
        if isinstance(raw_inputs, dict):
            for raw_item in raw_inputs:
                try:
                    ing = int(raw_item)
                except (TypeError, ValueError):
                    continue
                if ing > 0:
                    all_inputs.add(ing)
                    if ing not in vendor_sources and str(ing) not in vendor_sources:
                        ah_inputs.add(ing)
        for row in ticket.get("ingredients") or []:
            ing = row.get("item")
            if type(ing) is int and ing > 0:
                all_inputs.add(ing)
                if ing not in vendor_sources and str(ing) not in vendor_sources:
                    ah_inputs.add(ing)
    if not all_inputs:
        return True, None, None
    all_ev = _inspect_claim_material_evidence(
        decision, claim, ctx, [{"item": item_id} for item_id in sorted(all_inputs)],
    )
    if not all_ev["valid"]:
        return False, IDENTITY_ALIAS_INVALID, all_ev["error"]
    if all_ev["items_in_mail"]:
        return (
            False,
            "uncollected_claim_inputs_in_mail",
            "Claim input materials remain uncollected in the mailbox; reconcile before release.",
        )
    if ah_inputs:
        ah_ev = _inspect_claim_material_evidence(
            decision, claim, ctx, [{"item": item_id} for item_id in sorted(ah_inputs)],
        )
        if not ah_ev["valid"]:
            return False, IDENTITY_ALIAS_INVALID, ah_ev["error"]
        if (
            ah_ev["latest_buyer_mail_ts"] > ah_ev["effective_mail_at"]
            or ah_ev["latest_purchase_ts"] > ah_ev["effective_mail_at"]
        ):
            return (
                False,
                "unreconciled_claim_input_receipts",
                "Recorded claim input purchases have not been reconciled at the mailbox yet.",
            )
    return True, None, None


def _claim_quote_pass(decision, orders):
    from .quote_pass import DEFAULT_MAX_ITEMS_PER_PASS

    budget = min(DEFAULT_MAX_ITEMS_PER_PASS, max(1, decision.max_age // (3 * MARKET_CAPTURE_SECONDS)))
    items = list({o["item"]: {"item": o["item"], "name": o["name"]} for o in orders}.values())[:budget]
    return items, "/wqscan " + " ".join(str(row["item"]) for row in items)


def _queue_completion_matches(decision, ctx, order, completion):
    item, units, observed_at = completion
    key = order["ticket_key"]
    bag = decision.progress_bag or decision.bag
    inputs = decision._recipe_inputs(ctx["report_plans"].get(key), ctx["report_tickets"].get(key))
    return (item in inputs and bag["status"] == "VERIFIED" and bag["observed_at"] >= observed_at
            and bag["quantities"].get(item, 0) == units)


def _live_claim_checkpoint_argv(station, claim_id, after):
    return ["./wowq", "collect", "--receipt", "--station", station,
            "--native-idle-claim", claim_id, "--live-bags-after", str(after)]


def _live_queue_checkpoint(decision, claim_id, *, stop_repeat=False, scan_items=(), reconcile_auctions=False):
    after_idle = {
        "requires_native_queue_idle": True,
        "capture_transport": "passive_character_feed",
        "publish_native_idle_checkpoint": {
            "queue_status": "idle",
            "active_queue": {"claim_id": claim_id, "status": "completed",
                             "native_idle_verified_at": "integer epoch from verified idle observation"},
        },
    }
    if stop_repeat:
        after_idle["stop_repeat_game_command"] = STOP_REPEAT_COMMAND
    bound = str(decision.now)
    argv = _live_claim_checkpoint_argv(decision.station, claim_id, bound)
    if reconcile_auctions:
        after_idle["game_command"] = "/wqcheckpoint"
        argv.extend(["--live-ledger-after", bound])
    if scan_items:
        after_idle["quote_game_command"] = "/wqscan " + " ".join(str(row["item"]) for row in scan_items)
        after_idle["requires_completed_scan"] = not reconcile_auctions
        argv.extend(["--live-scan-after", bound])
        for row in scan_items:
            argv.extend(["--scan-item", str(row["item"])])
    after_idle["command_argv"] = argv
    after_idle["record_idle_and_collect_argv"] = [*argv, "--record-native-idle-at", "VERIFIED_IDLE_EPOCH"]
    after_idle["checks"] = [
        "After the native queue stops, verify its idle state and record the observation time.",
        "Run the supplied quote and auction capture commands, then use record_idle_and_collect_argv with the verified idle epoch.",
        "On a missing-evidence receipt, use recheck_game_command when supplied and rerun recheck_argv.",
    ]
    return after_idle


def _queue_quote_checkpoint(decision, claim, orders, *, queue_target_observed=False, reconcile_auctions=False):
    items, scan = _claim_quote_pass(decision, orders)
    reason = (
        "The planned input use was observed. Verify the queue is idle, then capture the output quote and bags."
        if queue_target_observed else
        "Stop the recipe repeat and finish the current cast. At idle, capture the output quote and bags."
    )
    after_idle = {
        **({} if queue_target_observed else {"stop_repeat_game_command": STOP_REPEAT_COMMAND}),
        "requires_native_queue_idle": True,
        "quote_game_command": scan,
        "requires_completed_scan": True,
        "game_command": BAG_CAPTURE_COMMAND,
        "save_game_command": "/reload",
        "command_argv": ["./wowq", "collect", "--receipt", "--station", "auction_house"],
    }
    if decision.cfg.get("executor_live_bags_enabled") and decision.cfg.get("executor_live_quote_enabled"):
        after_idle = _live_queue_checkpoint(decision, claim["id"], stop_repeat=not queue_target_observed,
                                            scan_items=items, reconcile_auctions=reconcile_auctions)
        prefix = "" if queue_target_observed else "Stop the recipe repeat and finish the current cast. "
        reason = prefix + "At verified idle, follow after_queue_idle and run its live collect command."
    return _make_decision(
        decision, legacy_task_kind="continue_claim", workflow="in_flight", canary="always_on",
        canary_enabled=True, status="wait", action="capture_claim_checkpoint_after_queue",
        reason_code="claim_queue_target_observed" if queue_target_observed else "claim_output_quote_recheck_due",
        reason=reason,
        ids={"claim_id": claim["id"], "ticket_key": orders[0]["ticket_key"]},
        limits={"items": items, "start_new_craft_authorized": False,
                "travel_authorized": False, "trading_authorized": False},
        extra={"after_queue_idle": after_idle},
    )


def _queue_receivables_checkpoint(decision, posting_step):
    after_idle = {
        "stop_repeat_game_command": STOP_REPEAT_COMMAND,
        "requires_native_queue_idle": True,
        "game_command": BAG_CAPTURE_COMMAND,
        "save_game_command": "/reload",
        "command_argv": ["./wowq", "collect", "--receipt", "--station", "auction_house"],
    }
    reason = "Stop the repeat after the current cast and save the bags and wallet for a fresh posting decision."
    if decision.cfg.get("executor_live_bags_enabled") and decision.cfg.get("executor_live_mail_enabled"):
        after_idle = _live_queue_checkpoint(decision, posting_step["ids"]["claim_id"], stop_repeat=True)
        reason = "Stop the repeat after the current cast and collect live bags and wallet before checking mail."
    return _make_decision(
        decision, legacy_task_kind="continue_claim", workflow="in_flight", canary="always_on",
        canary_enabled=True, status="wait", action="capture_claim_checkpoint_after_queue",
        reason_code="claim_posting_receivables_out_of_sync", reason=reason,
        ids=posting_step["ids"], blockers=posting_step["blockers"],
        limits={"start_new_craft_authorized": False, "travel_authorized": False, "trading_authorized": False},
        extra={"after_queue_idle": after_idle},
    )


def _watch_prepares_quote_refresh(decision, order, recheck_by, book_at):
    work = order["progress"].get("remaining_craft_work_seconds")
    return (type(book_at) is int and book_at + decision.max_age == recheck_by
            and type(work) in (int, float) and decision.now + work > recheck_by)


def _post_observation_step(decision, claim_id, order, limits, *, next_units=0, recheck_by=None,
                           book_at=None, queue_completion=None, collect_live=False):
    if decision.station != "auction_house" or type(limits["spendable_cash_copper"]) is not int:
        return {}
    argv = [
        "./wowq", "post-observe", "--claim-id", claim_id, "--ticket", order["ticket_key"],
        "--quantity", str(limits["quantity"]), "--unit-price", str(limits["unit_price_copper"]),
        "--hours", str(limits["listing_hours"]), "--after", str(decision.now),
        "--wallet-before", str(limits["spendable_cash_copper"]),
        "--deposit-cap", str(limits["maximum_deposit_copper"]),
    ]
    if next_units:
        argv.extend([
            "--next-watch-units", str(_checkpoint_bag_units(next_units)),
            "--next-watch-deadline", str(recheck_by),
        ])
        if _watch_prepares_quote_refresh(decision, order, recheck_by, book_at):
            argv.append("--next-watch-prepare-quote-refresh")
        if queue_completion:
            argv.extend(["--next-watch-queue-completion", *map(str, queue_completion)])
        return {
            "post_observe_argv": argv,
            "post_observe_and_watch_argv": [*argv, "--follow-watch"],
            "post_rejection_observe_argv": [*argv, "--follow-watch", "--native-rejected"],
        }
    if collect_live and live_posting_enabled(decision.cfg):
        argv.append("--collect-live")
    return {"post_observe_argv": argv}


def _evaluate_claim_output_posting_decision(
    decision, claim, ctx, orders, base_ids, *, extra=None, allow_adverse_release=False,
    running_queue=False, running_checkpoint=None, partial_release_idle_at=None,
):
    """Evaluate verified claim orders for eligible output posting or fail-closed posting blockers."""
    evaluations = [_evaluate_claim_order_posting(decision, claim, ctx, order) for order in orders]
    # Fail closed first if any order has a structural/safety/grant/cap exception.
    for ev in evaluations:
        if ev["state"] == "exception":
            o = ev["order"]
            return _make_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                canary_enabled=True,
                status="exception",
                action="reconcile_claim_posting_exception",
                reason_code=ev["reason_code"],
                reason=ev["reason"],
                station_target=None,
                ids={**base_ids, "ticket_key": o["ticket_key"], "item": o["item"]},
                limits={**(ev.get("details") or {}), "extra_purchase_authorized": False,
                        "pending_proceeds_spendable": False},
                book_observed_at=ev.get("book_observed_at"),
                blockers=[ev["reason_code"]],
                extra=extra,
            )
    # Resolve account funding blockers before routing any order.
    for ev in evaluations:
        if ev["state"] == "funding_blocker":
            o = ev["order"]
            order_ids = {**base_ids, "ticket_key": o["ticket_key"], "item": o["item"]}
            return _funding_blocker_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                ids=order_ids,
                reason_code="funding_blocker_before_claim_post",
                blockers=ev["blockers"],
                extra=extra,
            )
    # Route safely authorized orders first so a valid adverse-floor sibling never blocks them.
    for ev in evaluations:
        o = ev["order"]
        order_ids = {**base_ids, "ticket_key": o["ticket_key"], "item": o["item"]}
        if ev["state"] == "refresh_book":
            items, scan = _claim_quote_pass(
                decision, [e["order"] for e in evaluations if e["state"] == "refresh_book"],
            )
            return _make_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                canary_enabled=True,
                status="ready",
                action="refresh_books",
                reason_code="refresh_output_book_before_claim_post",
                reason="Refresh the completed claim output books before posting.",
                station_target="auction_house",
                game_command=scan,
                ids=order_ids,
                limits={
                    "items": items,
                    "extra_purchase_authorized": False,
                },
                extra=extra,
            )
        if ev["state"] == "collect_mail_for_deposit":
            mail = decision.ensure_mailbox_state()
            return _make_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                canary_enabled=True,
                status="ready",
                action="collect_mail_proceeds",
                reason_code="collect_proceeds_for_claim_deposit",
                reason=(
                    f"Collect at least {ev['shortfall']}c in auction proceeds to fund the "
                    f"posting deposit for {o['name']}."
                ),
                station_target="mailbox",
                command_argv=["./wowq", "collect"],
                ids=order_ids,
                limits={
                    "minimum_collect_copper": ev["shortfall"],
                    "required_deposit_copper": ev["required_deposit_copper"],
                    "estimated_collectible_copper": mail["estimated_collectible_copper"],
                    "spendable_cash_copper": decision.balance["cash"],
                    "extra_purchase_authorized": False,
                    "pending_proceeds_spendable": False,
                },
                book_observed_at=ev.get("book_observed_at"),
                extra=extra,
            )
        if ev["state"] == "stale_window":
            return _make_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                canary_enabled=True,
                status="wait",
                action="capture_fresh_bags",
                reason_code="stale_claim_inventory",
                reason="Refresh bags and book before posting completed claim output.",
                station_target=None,
                command_argv=["./wowq", "collect"],
                recheck_at=decision.now + 15,
                ids=order_ids,
                limits={"extra_purchase_authorized": False, "pending_proceeds_spendable": False},
                book_observed_at=ev.get("book_observed_at"),
                extra=extra,
            )
        if ev["state"] == "ready":
            queue_limits = {}
            next_units = (o["materials"].get("authorized_output_units_now") or 0) if running_queue else 0
            completion = None
            if (running_checkpoint and running_checkpoint["ticket_key"] == o["ticket_key"]
                    and ev["recheck_by"] <= running_checkpoint["quote_expires_at"]):
                inputs = decision._recipe_inputs(
                    ctx["report_plans"].get(o["ticket_key"]), ctx["report_tickets"].get(o["ticket_key"]),
                )
                if running_checkpoint["completion"][0] in inputs:
                    completion = running_checkpoint["completion"]
            observation = _post_observation_step(
                decision, claim["id"], o, ev["limits"], next_units=next_units, recheck_by=ev["recheck_by"],
                book_at=ev["book_observed_at"], queue_completion=completion, collect_live=not running_queue,
            )
            if running_queue:
                queue_limits.update(start_new_craft_authorized=False, travel_authorized=False)
                queue_limits.update(_checkpoint_watch_limits(
                    decision, claim["id"], o, next_units, ev["recheck_by"], book_at=ev["book_observed_at"],
                    queue_completion=completion,
                ))
            return _make_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                canary_enabled=True,
                status="ready",
                action="post_claim_output",
                reason_code="claim_output_ready_to_post",
                reason=(
                    f"Post {ev['limits']['quantity']} × {o['name']} at "
                    f"{ev['limits']['unit_price_copper']}c for {ev['limits']['listing_hours']}h."
                ),
                station_target="auction_house",
                recheck_by=ev["recheck_by"],
                ids=order_ids,
                limits={
                    **ev["limits"], "extra_purchase_authorized": False,
                    **queue_limits,
                },
                book_observed_at=ev["book_observed_at"],
                posting_balance=ev["posting_balance"],
                extra={**(extra or {}), **observation},
            )

    adverse_evals = [ev for ev in evaluations if ev["state"] == "adverse_price_breach"]
    if not adverse_evals:
        return None

    first = adverse_evals[0]
    first_order = first["order"]

    def adverse_exception(*, extra_blockers=(), reason=None):
        blockers = [first["reason_code"], *extra_blockers]
        return _make_decision(
            decision,
            legacy_task_kind="continue_claim",
            workflow="craft_claim",
            canary="craft_claim",
            canary_enabled=True,
            status="exception",
            action="reconcile_claim_posting_exception",
            reason_code=first["reason_code"],
            reason=reason or first["reason"],
            station_target=None,
            ids={**base_ids, "ticket_key": first_order["ticket_key"], "item": first_order["item"]},
            limits={**(first.get("details") or {}), "extra_purchase_authorized": False,
                    "pending_proceeds_spendable": False},
            book_observed_at=first.get("book_observed_at"),
            blockers=blockers,
            extra=extra,
        )

    if not allow_adverse_release and partial_release_idle_at is None:
        return adverse_exception()

    partial_release = partial_release_idle_at is not None
    if (
        not (ctx.get("claim_terms") or {}).get("valid")
        or (not partial_release and any(
            o["progress"].get("status") != "verified"
            or o["progress"].get("remaining_craft_units") != 0
            or o["progress"].get("remaining_craft_batches") != 0
            or o["materials"].get("status") != "complete"
            for o in orders
        ))
    ):
        return adverse_exception()

    inputs_ok, input_err_code, input_err_reason = _claim_input_receipts_reconciled(
        decision, claim, ctx, orders,
    )
    if not inputs_ok:
        if input_err_code == IDENTITY_ALIAS_INVALID:
            return _make_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                canary_enabled=True,
                status="exception",
                action="halt_identity_alias_invalid",
                reason_code="identity_alias_invalid",
                reason=f"Character identity alias validation failed ({input_err_reason}).",
                ids=base_ids,
                limits={"extra_purchase_authorized": False, "pending_proceeds_spendable": False},
                blockers=[IDENTITY_ALIAS_INVALID],
                extra=extra,
            )
        return adverse_exception(
            extra_blockers=[input_err_code],
            reason=f"{first['reason']} {input_err_reason}",
        )

    claimed_at = claim["claimed_at"]
    blockers = decision.balance["blocking_reasons"]
    if blockers:
        return _funding_blocker_decision(
            decision,
            legacy_task_kind="continue_claim",
            workflow="craft_claim",
            canary="craft_claim",
            ids=base_ids,
            reason_code="release_requires_reconciled_balance",
            blockers=list(blockers),
            extra=extra,
        )
    if (decision.balance["cash_at"] <= claimed_at
            or (partial_release and decision.balance["cash_at"] < partial_release_idle_at)):
        return _make_decision(
            decision,
            legacy_task_kind="continue_claim",
            workflow="craft_claim",
            canary="craft_claim",
            canary_enabled=True,
            status="ready",
            action="refresh_wallet",
            reason_code="release_requires_post_claim_wallet",
            reason="Save and collect a post-claim wallet snapshot before releasing the claim.",
            station_target=None,
            command_argv=["./wowq", "collect"],
            ids=base_ids,
            blockers=["wallet_predates_claim"],
            extra=extra,
        )
    saved_quantities = decision.bag.get("quantities") or {}
    saved_lags_progress = any(
        saved_quantities.get(o["item"], 0) != (o["progress"].get("bag_output_units") or 0)
        for o in orders
    )
    if partial_release:
        key = first_order["ticket_key"]
        inputs = decision._recipe_inputs(ctx["report_plans"].get(key), ctx["report_tickets"].get(key))
        progress_quantities = (decision.progress_bag or decision.bag).get("quantities") or {}
        saved_lags_progress = saved_lags_progress or any(
            saved_quantities.get(item, 0) != progress_quantities.get(item, 0) for item in inputs
        )
    if (
        decision.bag["status"] != "VERIFIED"
        or (decision.bag.get("observed_at") or 0) <= claimed_at
        or (partial_release and (decision.bag.get("observed_at") or 0) < partial_release_idle_at)
        or saved_lags_progress
    ):
        return _make_decision(
            decision,
            legacy_task_kind="continue_claim",
            workflow="craft_claim",
            canary="craft_claim",
            canary_enabled=True,
            status="ready",
            action="refresh_bags",
            reason_code="release_requires_post_claim_bags",
            reason="Save and collect post-claim SavedVariables bags before releasing the claim.",
            station_target=None,
            command_argv=["./wowq", "collect"],
            ids=base_ids,
            blockers=list(
                decision.bag.get("blockers")
                or (["saved_bags_lag_progress_bags"] if saved_lags_progress else ["saved_bags_predate_claim"])
            ),
            extra=extra,
        )

    book_times = [ev["book_observed_at"] for ev in adverse_evals if type(ev.get("book_observed_at")) is int]
    min_book_at = min(book_times) if book_times else None
    recheck_by = min(
        [decision.bag["observed_at"] + decision.max_age, *(ts + decision.max_age for ts in book_times)]
    )
    if recheck_by <= decision.now:
        return _make_decision(
            decision,
            legacy_task_kind="continue_claim",
            workflow="craft_claim",
            canary="craft_claim",
            canary_enabled=True,
            status="wait",
            action="capture_fresh_bags",
            reason_code="stale_claim_inventory",
            reason="Refresh bags and book before releasing adverse claim output into owned recovery.",
            station_target=None,
            command_argv=["./wowq", "collect"],
            recheck_at=decision.now + 15,
            ids=base_ids,
            limits={"extra_purchase_authorized": False, "pending_proceeds_spendable": False},
            book_observed_at=min_book_at,
            extra=extra,
        )

    adverse_summary = [
        {
            "ticket_key": ev["order"]["ticket_key"],
            "item": ev["order"]["item"],
            "name": ev["order"]["name"],
            "quantity": ev["details"]["quantity"],
            "live_target_copper": ev["details"]["live_target_copper"],
            "approved_target_copper": ev["details"]["approved_target_copper"],
            "competing_ask_copper": ev["details"]["competing_ask_copper"],
            "book_observed_at": ev["book_observed_at"],
        }
        for ev in adverse_evals
    ]
    return _make_decision(
        decision,
        legacy_task_kind="continue_claim",
        workflow="craft_claim",
        canary="craft_claim",
        canary_enabled=True,
        status="ready",
        action="release_claim",
        reason_code="partial_claim_adverse_price_ready_to_release" if partial_release else "claim_adverse_price_ready_to_release",
        reason=(
            "The native queue is idle. Release this reconciled partial claim for owned recovery."
            if partial_release else "All planned units are crafted and reconciled, safe orders are cleared, and remaining "
            "claim output is below its validated grant floor; release the claim for owned recovery."
        ),
        station_target=None,
        command_argv=["./wowq", "craft-release", "--claim-id", claim["id"],
                      *(["--after-adverse-checkpoint"] if partial_release else
                        ["--receipt", "--station", decision.station])],
        recheck_by=recheck_by,
        ids=base_ids,
        limits={
            "extra_purchase_authorized": False,
            "further_crafting_authorized": False,
            "pending_proceeds_spendable": False,
            "original_grant_validated": True,
            "release_for_owned_exit": True,
            "adverse_orders": adverse_summary,
            "live_target_copper": adverse_summary[0]["live_target_copper"],
            "approved_target_copper": adverse_summary[0]["approved_target_copper"],
            "competing_ask_copper": adverse_summary[0]["competing_ask_copper"],
        },
        book_observed_at=min_book_at,
        extra=extra,
    )


def _inspect_claim_material_evidence(decision, claim, ctx, shortages):
    """Inspect mailbox inventory, purchase events, and buy ledger for missing inputs."""
    shortage_ids = sorted({row["item"] for row in shortages})
    persisted_orders = ctx["persisted_orders"]
    cutoffs = [
        p["inventory_observed_at"] for p in persisted_orders.values()
        if isinstance(p, dict) and type(p.get("inventory_observed_at")) is int
    ]
    min_cutoff = min(cutoffs) if cutoffs else claim["claimed_at"]
    claimed_at = claim["claimed_at"]

    resolution = resolve_character_identities(decision.cfg, decision.account)
    if not resolution.valid or not resolution.short_names:
        return {"valid": False, "error": resolution.error or "identity alias validation failed"}

    # Check complete mailbox inventory snapshot.
    _, inv_entry = resolve_inventory_entry(decision.account, decision.cfg, decision.now, place="mail")
    inv_entry = inv_entry or {}
    mail_inv_at = (inv_entry.get("at") or {}).get("mail")
    mail_places = (inv_entry.get("places") or {}).get("mail") or {}
    mail_state = decision.ensure_mailbox_state()
    complete_mail_at = mail_state["mailbox_at"] if mail_state["known_mailbox"] else None
    post_claim_complete_mail = (
        complete_mail_at is not None
        and complete_mail_at > claimed_at
        and type(mail_inv_at) is int
        and claimed_at < mail_inv_at <= decision.now
    )
    mail_inv_fresh_after_cutoff = (
        complete_mail_at is not None
        and type(mail_inv_at) is int
        and min_cutoff < mail_inv_at <= decision.now
    )

    items_in_mail = {}
    if mail_inv_fresh_after_cutoff and isinstance(mail_places, dict):
        for item_id in shortage_ids:
            raw_qty = mail_places.get(str(item_id), mail_places.get(item_id, 0))
            if type(raw_qty) is int and raw_qty > 0:
                items_in_mail[item_id] = raw_qty

    # Check post-cutoff purchase / buyer_mail_arrival telemetry and ledger buy rows.
    short_names = resolution.short_names
    sp = ",".join("?" for _ in short_names)
    ip = ",".join("?" for _ in shortage_ids)
    ev_rows = decision.db.execute(
        f"""SELECT kind, item, quantity, event_ts
              FROM personal_auction_events
             WHERE character IN ({sp}) AND house=? AND (item IN ({ip}) OR item IS NULL)
               AND event_ts>? AND event_ts<=? AND observed_at<=?
               AND kind IN ('purchase_succeeded','commodity_purchase_succeeded','buyer_mail_arrival')
             ORDER BY event_ts ASC""",
        (*short_names, decision.cfg["house"], *shortage_ids, min_cutoff, decision.now, decision.now),
    ).fetchall()

    latest_purchase_ts = 0
    latest_buyer_mail_ts = 0
    bought_by_item = {}
    for ev in ev_rows:
        ts = ev["event_ts"]
        item_id = ev["item"]
        qty = ev["quantity"]
        if ev["kind"] == "buyer_mail_arrival":
            latest_buyer_mail_ts = max(latest_buyer_mail_ts, ts)
        else:
            latest_purchase_ts = max(latest_purchase_ts, ts)
            if item_id is not None and type(qty) is int and qty > 0:
                bought_by_item[item_id] = bought_by_item.get(item_id, 0) + qty

    ledger_res, buy_rows = query_ledger_rows(
        decision.db, decision.cfg, account=decision.account,
        after_ts=min_cutoff, until_ts=decision.now, kinds=("buy",),
    )
    if not ledger_res.valid:
        return {"valid": False, "error": ledger_res.error or "ledger identity alias validation failed"}
    ledger_bought = {}
    for row in buy_rows:
        item_id = row["item"]
        if item_id not in shortage_ids:
            continue
        ts = row["ts"]
        qty = row["qty"]
        if type(ts) is int and min_cutoff < ts <= decision.now:
            latest_purchase_ts = max(latest_purchase_ts, ts)
        if type(qty) in (int, float) and math.isfinite(qty) and qty > 0 and int(qty) == qty:
            ledger_bought[item_id] = ledger_bought.get(item_id, 0) + int(qty)
    for item_id, qty in ledger_bought.items():
        bought_by_item[item_id] = max(bought_by_item.get(item_id, 0), qty)

    effective_mail_at = min(complete_mail_at, mail_inv_at) if (
        complete_mail_at is not None and type(mail_inv_at) is int
    ) else 0
    attachment_layout_at = complete_mail_at if (
        effective_mail_at and abs(complete_mail_at - mail_inv_at) <= 1
    ) else None
    return {
        "valid": True,
        "items_in_mail": items_in_mail,
        "latest_purchase_ts": latest_purchase_ts,
        "latest_buyer_mail_ts": latest_buyer_mail_ts,
        "bought_by_item": bought_by_item,
        "effective_mail_at": effective_mail_at,
        "attachment_layout_at": attachment_layout_at,
        "post_claim_complete_mail": post_claim_complete_mail,
    }


def _checkpoint_bag_units(new_units, *, held_units=0):
    return held_units + min(CLAIM_POST_CHECKPOINT_UNITS, new_units)


def _checkpoint_watch_limits(decision, claim_id, order, new_units, recheck_by, *, held_units=0,
                             book_at=None, queue_completion=None):
    if not new_units:
        return {}
    from .craft_watch import watch_argv

    bag = decision.progress_bag or decision.bag
    minimum = _checkpoint_bag_units(new_units, held_units=held_units)
    return {"checkpoint_watch_argv": watch_argv(
        claim_id, order["ticket_key"], minimum, bag["observed_at"], recheck_by,
        prepare_quote_refresh=_watch_prepares_quote_refresh(decision, order, recheck_by, book_at),
        queue_completion=queue_completion,
    )}


def _native_quote_batch(decision, order, trade, ticket, bag, quote_expires):
    """Bound the next native repeat to the remaining quote window."""
    batches = order["materials"]["authorized_batches_now"]
    cast_seconds = order["progress"].get("craft_cast_time_seconds")
    if type(cast_seconds) not in (int, float) or not math.isfinite(cast_seconds) or cast_seconds <= 0:
        return None
    finish_by = quote_expires - CLAIM_QUOTE_REFRESH_LEAD_SECONDS
    work_window = finish_by - decision.now - CLAIM_QUEUE_START_ALLOWANCE_SECONDS
    fit = math.floor(work_window / (cast_seconds * CLAIM_QUEUE_CAST_ALLOWANCE_RATIO))
    queue_batches = max(0, min(batches, fit))
    inputs = decision._recipe_inputs(trade, ticket)
    for item, per_batch in sorted(inputs.items(), key=lambda row: (-row[1], row[0])):
        units = bag["quantities"].get(item, 0)
        if item != order["item"] and units >= per_batch * max(1, queue_batches):
            return queue_batches, (item, units - per_batch * queue_batches)
    return None


def _mail_pickup_free_slots(decision):
    if decision.station != "mailbox":
        return None
    free = decision.ordinary_free_slots
    if free is not None:
        return free
    capacity = decision.bag.get("ordinary_bag_capacity") or {}
    progress = decision.progress_bag or decision.bag
    if (capacity and decision.bag["fingerprint"] == progress.get("fingerprint")
            and 0 <= decision.now - capacity["observed_at"] <= 30):
        return capacity["ordinary_free_slots"]
    if decision.cfg.get("executor_live_bags_enabled") and progress.get("status") == "VERIFIED":
        from .live_inventory import await_bag_checkpoint

        bags = await_bag_checkpoint(decision.cfg, progress["observed_at"], wait_seconds=0)
        if bags and bags["capacity"] and 0 <= decision.now - bags["at"] <= 25:
            physical = json.dumps([decision.character, sorted(bags["counts"].items())], separators=(",", ":")).encode()
            cash = progress.get("wallet_copper", decision.balance["cash"])
            if hashlib.sha256(physical).hexdigest() == progress["fingerprint"] and bags["wallet"]["amount"] == cash:
                return bags["capacity"]["ordinaryFreeSlots"]
    return None


def _claim_mail_pickup_plan(decision, ctx, orders, evidence, free):
    if type(free) is not int or free < 0 or not decision.ensure_mailbox_state()["fresh_mailbox"]:
        return None
    from .mail_pickup import claim_mail_pickup, exact_pickup_attachments

    paid = evidence["bought_by_item"]
    mail = {item: min(quantity, paid.get(item, 0)) for item, quantity in evidence["items_in_mail"].items()}
    stacks = {}
    for item in mail:
        row = decision.db.execute("SELECT stack FROM items WHERE item=?", (item,)).fetchone()
        if row and type(row[0]) is int and row[0] > 0:
            stacks[item] = row[0]
    bag = (decision.progress_bag or decision.bag).get("quantities") or {}
    unlocked = {item: max(0, qty - ctx["locked_units"].get(item, 0)) for item, qty in bag.items()}
    pending = []
    for order in orders:
        key = order["ticket_key"]
        remaining = order["progress"]["remaining_craft_batches"]
        inputs = decision._recipe_inputs(ctx["report_plans"].get(key), ctx["report_tickets"].get(key))
        if inputs and remaining:
            pending.append((key, inputs, remaining))
    pickup = claim_mail_pickup(pending, unlocked, mail, stacks, free)
    layout_at = evidence.get("attachment_layout_at")
    if pickup and type(layout_at) is int and 0 <= decision.now - layout_at <= 120:
        captured = decision.capture.get("mailboxes", {}).get(decision.character.split("-", 1)[0], {})
        attachments = exact_pickup_attachments(
            captured, decision.character, decision.cfg["house"], layout_at,
            evidence["items_in_mail"], pickup["pickup_caps"],
        )
        if attachments:
            pickup["attachment_plan"] = attachments
    return pickup


def _claim_mail_pickup_decision(decision, ctx, orders, ids, shortages, evidence, *, extra=None):
    free_slots = _mail_pickup_free_slots(decision)
    pickup = _claim_mail_pickup_plan(decision, ctx, orders, evidence, free_slots)
    return _make_decision(
        decision, legacy_task_kind="continue_claim", workflow="craft_claim", canary="craft_claim",
        canary_enabled=True, status="ready", action="collect_claim_materials_mail",
        reason_code="purchased_inputs_in_mailbox", reason="Collect verified claim materials from the mailbox.",
        station_target="mailbox", command_argv=["./wowq", "collect"], ids=ids,
        limits={
            "items_in_mail": evidence["items_in_mail"], "shortages": shortages,
            **({"pickup_tranche": pickup} if free_slots is not None else {}),
            "extra_purchase_authorized": False, "pending_proceeds_spendable": False,
        },
        extra=extra,
    )


def _paid_sibling_next_step(decision, claim, ctx, orders, held_order, base_ids, extra):
    if not decision.ensure_mailbox_state()["fresh_mailbox"]:
        return None
    needs_quotes = []
    for order in orders:
        if order is held_order or not order["materials"].get("shortages"):
            continue
        key = order["ticket_key"]
        shortages = [{**row, "ticket_key": key} for row in order["materials"]["shortages"]]
        trade = ctx["report_plans"].get(key)
        inputs = decision._recipe_inputs(trade, ctx["report_tickets"].get(key))
        terms, _, _ = _resolved_claim_order_terms(ctx, key)
        floor = (terms or {}).get("target_copper")
        if not trade or not inputs or type(floor) is not int:
            continue
        evidence = _inspect_claim_material_evidence(decision, claim, ctx, shortages)
        if not evidence["valid"]:
            continue
        paid = {
            item: min(quantity, evidence["bought_by_item"][item])
            for item, quantity in evidence["items_in_mail"].items() if evidence["bought_by_item"].get(item, 0) > 0
        }
        if not paid or any(row["in_bags"] + paid.get(row["item"], 0) < inputs[row["item"]]
                           for row in shortages):
            continue
        book = decision.book(order["item"])
        if not book or not _fresh(book.get("ts"), decision.now, decision.max_age):
            needs_quotes.append(order)
            continue
        ask = _competing_ask(book)
        target = continuous_live_target(trade, ask) if ask else None
        if target is not None and target >= floor:
            return _claim_mail_pickup_decision(
                decision, ctx, [order], {**base_ids, "ticket_key": key, "item": order["item"]}, shortages,
                {**evidence, "items_in_mail": paid}, extra=extra,
            )
    if needs_quotes:
        items, scan = _claim_quote_pass(decision, needs_quotes)
        return _make_decision(
            decision, legacy_task_kind="continue_claim", workflow="craft_claim", canary="craft_claim",
            canary_enabled=True, status="ready", action="refresh_books",
            reason_code="refresh_output_book_before_paid_mail_pickup",
            reason="Refresh the output books for orders with paid materials awaiting pickup.",
            station_target="auction_house", game_command=scan, ids=base_ids,
            limits={"items": items, "extra_purchase_authorized": False}, extra=extra,
        )
    return None


def _evaluate_expired_unused_claim_checkout(
    decision, claim, ctx, orders, base_ids, shortages, mat_ev, *,
    extra=None, native_queue_idle_verified=False,
):
    """Recognize an expired positive claim checkout with no recorded buy/mail evidence."""
    claim_terms = ctx.get("claim_terms")
    if (
        not isinstance(claim_terms, dict)
        or claim_terms.get("valid") is not True
        or claim_terms.get("source") != "persisted_grant"
    ):
        return None
    claimed_at = claim.get("claimed_at")
    if type(claimed_at) is not int:
        return None
    found, grant = craft_claim_grant(decision.db, claim["id"])
    if not found or not isinstance(grant, dict):
        return None
    cap_until = grant.get("purchase_cap_valid_until")
    input_cash_cap = grant.get("new_input_cash_copper")
    quoted_input_cash = grant.get("quoted_new_input_cash_copper")
    if (
        type(cap_until) is not int
        or not claimed_at < cap_until <= decision.now
        or type(input_cash_cap) is not int
        or input_cash_cap <= 0
        or (
            quoted_input_cash is not None
            and (type(quoted_input_cash) is not int or not 0 <= quoted_input_cash <= input_cash_cap)
        )
    ):
        return None

    if not orders or any(
        o["progress"].get("status") != "verified"
        or o["materials"].get("can_craft_now")
        or (o["progress"].get("bag_output_units") or 0) > 0
        for o in orders
    ):
        return None
    incomplete_orders = [o for o in orders if (o["progress"].get("remaining_craft_units") or 0) > 0]
    if not incomplete_orders or any(
        o["materials"].get("status") != "waiting_for_materials" or not o["materials"].get("shortages")
        for o in incomplete_orders
    ):
        return None
    if any(
        (o["progress"].get("remaining_craft_units") or 0) == 0
        and (o["progress"].get("remaining_craft_batches") != 0 or o["materials"].get("status") != "complete")
        for o in orders
    ):
        return None

    if (
        mat_ev["items_in_mail"]
        or mat_ev["latest_buyer_mail_ts"] > 0
        or mat_ev["latest_purchase_ts"] > 0
        or mat_ev["bought_by_item"]
    ):
        return None
    shortage_ids = {row["item"] for row in shortages if type(row.get("item")) is int and row["item"] > 0}
    incomplete_inputs = set(shortage_ids)
    for order in incomplete_orders:
        key = order["ticket_key"]
        incomplete_inputs.update(
            decision._recipe_inputs(ctx["report_plans"].get(key), ctx["report_tickets"].get(key))
        )
    if incomplete_inputs - shortage_ids:
        full_ev = _inspect_claim_material_evidence(
            decision, claim, ctx, [{"item": item_id} for item_id in sorted(incomplete_inputs)],
        )
        if (
            not full_ev["valid"]
            or full_ev["items_in_mail"]
            or full_ev["latest_buyer_mail_ts"] > 0
            or full_ev["latest_purchase_ts"] > 0
            or full_ev["bought_by_item"]
        ):
            return None
    cutoffs = [
        p["inventory_observed_at"] for p in ctx["persisted_orders"].values()
        if isinstance(p, dict) and type(p.get("inventory_observed_at")) is int
    ]
    min_cutoff = min(cutoffs) if cutoffs else claimed_at
    vbuy_res, vbuy_rows = query_ledger_rows(
        decision.db, decision.cfg, account=decision.account,
        after_ts=min_cutoff, until_ts=decision.now, kinds=("vbuy",),
    )
    if not vbuy_res.valid or any(row["item"] in incomplete_inputs for row in vbuy_rows):
        return None
    if incomplete_inputs:
        ip = ",".join("?" for _ in incomplete_inputs)
        if decision.db.execute(
            f"SELECT 1 FROM executions WHERE side='buy' AND item IN ({ip}) AND ts>? AND ts<=? LIMIT 1",
            (*sorted(incomplete_inputs), min_cutoff, decision.now),
        ).fetchone():
            return None
    inputs_ok, _, _ = _claim_input_receipts_reconciled(decision, claim, ctx, orders)
    if not inputs_ok:
        return None

    release_blockers = list(decision.balance["blocking_reasons"])
    cash_at = decision.balance.get("cash_at")
    if type(cash_at) is not int or cash_at <= claimed_at:
        release_blockers.append("wallet_predates_claim")
    saved_quantities = decision.bag.get("quantities") or {}
    progress_quantities = (decision.progress_bag or decision.bag).get("quantities") or {}
    saved_lags_progress = (
        any(saved_quantities.get(o["item"], 0) != (o["progress"].get("bag_output_units") or 0) for o in orders)
        or any(saved_quantities.get(item, 0) != progress_quantities.get(item, 0) for item in incomplete_inputs)
    )
    bag_at = decision.bag.get("observed_at")
    if decision.bag["status"] != "VERIFIED" or type(bag_at) is not int or bag_at <= claimed_at or saved_lags_progress:
        release_blockers.extend(
            decision.bag.get("blockers")
            or (["saved_bags_lag_progress_bags"] if saved_lags_progress else ["saved_bags_predate_claim"])
        )
    if not native_queue_idle_verified:
        release_blockers.append("native_queue_idle_unverified")
    release_blockers = list(dict.fromkeys(release_blockers))
    release_evidence_ready = not release_blockers

    decision_extra = dict(extra or {})
    if release_evidence_ready:
        decision_extra["conditional_release_option"] = {
            "command_argv": [
                "./wowq", "craft-release", "--claim-id", claim["id"],
                "--receipt", "--station", decision.station,
            ],
            "required_executor_checks": [
                "Confirm no input buy or pending order was submitted for this claim.",
                "Confirm no crafting, posting, or other in-flight action is active.",
                "Never buy under the expired quote; reconcile any submitted buy instead of releasing.",
            ],
        }
    reason = (
        "The input quote expired and no purchase or buyer mail has been recorded. "
        "Check if a buy was submitted; if submitted, reconcile it; "
        "if none and all guards hold, release and reprice."
        if release_evidence_ready else
        "The input quote expired and no purchase or buyer mail has been recorded. "
        "Check if a buy was submitted; if submitted, reconcile it; "
        "if none, clear the release blockers so all guards hold before releasing and repricing."
    )
    return _make_decision(
        decision,
        legacy_task_kind="continue_claim",
        workflow="craft_claim",
        canary="craft_claim",
        canary_enabled=True,
        status="exception",
        action="reconcile_expired_claim_checkout",
        reason_code="expired_claim_checkout_no_recorded_purchase",
        reason=reason,
        station_target=None,
        command_argv=None,
        ids=base_ids,
        limits={
            "shortages": shortages,
            "incomplete_ticket_keys": [o["ticket_key"] for o in incomplete_orders],
            "purchase_cap_valid_until": cap_until,
            "new_input_cash_copper": input_cash_cap,
            "post_claim_complete_mail": bool(mat_ev["post_claim_complete_mail"]),
            "release_evidence_ready": release_evidence_ready,
            "trading_authorized": False,
            "extra_purchase_authorized": False,
            "further_crafting_authorized": False,
            "travel_authorized": False,
            "pending_proceeds_spendable": False,
        },
        blockers=["expired_claim_purchase_cap", *release_blockers],
        extra=decision_extra or None,
    )


def _evaluate_craft_claim(decision, task, *, native_idle_checkpoint=None):
    claim = task.get("claim") or {}
    claim_id = claim.get("id")
    craft_gate = task.get("craft_gate")
    orders = task.get("orders") or []
    base_ids = {
        "claim_id": claim_id,
        "report_ts": claim.get("report_ts"),
        "ticket_keys": claim.get("ticket_keys") or ([claim["ticket_key"]] if claim.get("ticket_key") else []),
    }

    if craft_gate == "quest_protected":
        return _make_decision(
            decision,
            legacy_task_kind="continue_claim",
            workflow="craft_claim",
            canary="craft_claim",
            canary_enabled=True,
            status="exception",
            action="halt_protected_stock",
            reason_code="claim_uses_protected_item",
            reason="Active craft claim references a quest-protected item; stop and reconcile before release.",
            station_target=None,
            ids=base_ids,
            limits={"trading_authorized": False, "extra_purchase_authorized": False},
            blockers=["quest_protected"],
        )

    ctx = decision.active_claim_context
    if not orders or ctx is None:
        return _make_decision(
            decision,
            legacy_task_kind="continue_claim",
            workflow="craft_claim",
            canary="craft_claim",
            canary_enabled=True,
            status="exception",
            action="reconcile_claim_exception",
            reason_code="claim_orders_unavailable",
            reason="Active craft claim lacks structured order progress context.",
            station_target=None,
            ids=base_ids,
            limits={"trading_authorized": False, "extra_purchase_authorized": False},
            blockers=["missing_claim_order_context"],
        )

    idle = native_idle_checkpoint or {}
    idle_at = idle.get("observed_at")
    matching_idle = (
        decision.station == "auction_house" and idle.get("claim_id") == claim_id
        and type(idle_at) is int and claim["claimed_at"] < idle_at <= decision.now
        and decision.now - idle_at <= decision.max_age
    )
    if not (len(orders) == 1 and matching_idle and orders[0]["progress"]["status"] == "verified"
            and orders[0]["progress"].get("bag_output_units")):
        idle_at = None

    # 1. Fail closed / wait on unverified claim progress evidence.
    if craft_gate == "waiting_for_evidence":
        statuses = {o["progress"]["status"] for o in orders}
        affected = [
            {
                "ticket_key": o["ticket_key"],
                "item": o["item"],
                "progress_status": o["progress"]["status"],
                "reason": o["progress"].get("reason"),
            }
            for o in orders
            if o["progress"]["status"] != "verified"
        ]
        if "unpersisted_claim" in statuses:
            return _make_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                canary_enabled=True,
                status="exception",
                action="manual_reconcile_legacy_claim",
                reason_code="unpersisted_claim_baseline",
                reason="Claim predates persisted order baselines; manual reconciliation is required.",
                station_target=None,
                ids=base_ids,
                limits={"trading_authorized": False, "extra_purchase_authorized": False},
                blockers=affected,
                unsupported_branch="unpersisted_legacy_claim",
            )
        if "ambiguous" in statuses:
            ambiguous_orders = [o for o in orders if o["progress"]["status"] == "ambiguous"]
            first = ambiguous_orders[0]
            first_reason = first["progress"].get("reason")
            code = _classify_ambiguity_reason(first_reason)
            order_ids = {**base_ids, "ticket_key": first["ticket_key"], "item": first["item"]}
            if code == "prior_sale_unattributed":
                persisted = ctx["persisted_orders"].get(first["ticket_key"]) or {}
                cutoff = persisted.get("inventory_observed_at")
                if type(cutoff) is int:
                    identity, sales = query_ledger_rows(
                        decision.db, decision.cfg, account=decision.account, item=first["item"],
                        after_ts=cutoff, until_ts=decision.now, kinds=("sale",),
                    )
                    _, saved_auctions = resolve_auctions_by_char(
                        decision.account, decision.cfg, decision.now, market_key="f",
                    )
                    _, captured, _ = _extract_owned_auction_entry(
                        decision.capture, identity.short_names, decision.cfg["house"],
                        decision.character.partition("-")[2], first["item"],
                        observed_at=decision.now, require_complete=True,
                    )
                    auction_at = max((saved_auctions or {}).get("at", 0), (captured or {}).get("at", 0))
                    if identity.valid and any(sale["ts"] > auction_at for sale in sales):
                        return _make_decision(
                            decision, legacy_task_kind="continue_claim", workflow="craft_claim",
                            canary="craft_claim", canary_enabled=True, status="ready",
                            action="refresh_owned_auctions", reason_code="owned_auctions_predate_claim_sale",
                            reason="Capture current My Auctions to obtain auction-ID evidence for the recorded sale.",
                            station_target="auction_house",
                            command_argv=["./wowq", "collect", "--receipt", "--station", "auction_house"],
                            ids=order_ids,
                            limits={"capture_only": True, "trading_authorized": False,
                                    "extra_purchase_authorized": False}, blockers=affected,
                        )
                if "Post-baseline sale occurred at or after post-claim listing activity" in (first_reason or ""):
                    attempted = decision.recent_scan_attempts()
                    quote_orders = [
                        order for order in orders
                        if order["progress"]["status"] == "verified" and order["item"] not in attempted
                        and (order["progress"].get("bag_output_units") or order["materials"].get("ready_batches"))
                        and (decision.book(order["item"]) or {}).get("ts", 0) <= decision.now - IDLE_BOOK_RESCAN_SECONDS
                    ]
                    held_item = first["item"]
                    bag = decision.progress_bag or decision.bag
                    held_quote_due = (
                        decision.station == "auction_house" and bag["status"] == "VERIFIED"
                        and bag["quantities"].get(held_item, 0) > 0 and held_item not in decision.quest_protected
                        and held_item not in attempted
                        and not _fresh((decision.book(held_item) or {}).get("ts"), decision.now, decision.max_age)
                    )
                    if held_quote_due:
                        quote_orders.append(first)
                    if quote_orders:
                        items, scan = _claim_quote_pass(decision, quote_orders)
                        return _make_decision(
                            decision, legacy_task_kind="continue_claim", workflow="craft_claim", canary="craft_claim",
                            canary_enabled=True, status="ready", action="refresh_books",
                            reason_code=("quote_held_stock_during_sale_reconciliation" if held_quote_due else
                                         "quote_verified_orders_during_sale_reconciliation"),
                            reason=("Refresh the held output quote while the sale remains unreconciled." if held_quote_due else
                                    "Refresh the verified sibling orders' quotes while the sale remains unreconciled."),
                            station_target="auction_house", game_command=scan, ids=order_ids,
                            limits={"items": items, "capture_only": True, "trading_authorized": False,
                                    "extra_purchase_authorized": False}, blockers=affected,
                        )
            if code == "wallet_drift_unreconciled" and matching_idle and live_posting_enabled(decision.cfg):
                bound = str(idle["observed_at"])
                argv = _live_claim_checkpoint_argv(decision.station, claim_id, bound)
                argv.extend(["--live-ledger-after", bound])
                return _make_decision(
                    decision, legacy_task_kind="continue_claim", workflow="craft_claim", canary="craft_claim",
                    canary_enabled=True, status="ready", action="reconcile_claim_ambiguity",
                    reason_code=code, reason="Refresh My Auctions and collect the live wallet and ledger at verified idle.",
                    station_target="auction_house", game_command="/wqcheckpoint", command_argv=argv,
                    ids=order_ids, limits={"capture_only": True, "trading_authorized": False,
                                           "extra_purchase_authorized": False}, blockers=affected,
                )
            return _make_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                canary_enabled=True,
                status="exception",
                action="reconcile_claim_ambiguity",
                reason_code=code,
                reason=first_reason or "Claim progress evidence is ambiguous; reconcile before acting.",
                station_target=None,
                command_argv=(
                    ["./wowq", "next-decision", "--station", decision.station,
                     "--wait-seconds", str(MAX_EXECUTOR_WAIT_SECONDS)]
                    if code == "prior_sale_unattributed" else None
                ),
                recheck_at=decision.now + MAX_EXECUTOR_WAIT_SECONDS if code == "prior_sale_unattributed" else None,
                ids=order_ids,
                limits={"trading_authorized": False, "extra_purchase_authorized": False},
                blockers=affected,
            )
        if "awaiting_post_claim_capture" in statuses:
            return _make_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                canary_enabled=True,
                status="wait",
                action="collect_post_claim_capture",
                reason_code="awaiting_post_claim_capture",
                reason="Collect a post-claim bag snapshot before authorizing further claim actions.",
                station_target=None,
                command_argv=["./wowq", "collect"],
                recheck_at=decision.now + 15,
                ids=base_ids,
                limits={"trading_authorized": False, "extra_purchase_authorized": False},
                blockers=affected,
            )
        return _make_decision(
            decision,
            legacy_task_kind="continue_claim",
            workflow="craft_claim",
            canary="craft_claim",
            canary_enabled=True,
            status="wait",
            action="capture_fresh_bags",
            reason_code="stale_claim_inventory",
            reason="Capture fresh bags and run ./wowq collect before authorizing further claim actions.",
            station_target=None,
            command_argv=["./wowq", "collect"],
            recheck_at=decision.now + 15,
            ids=base_ids,
            limits={"trading_authorized": False, "extra_purchase_authorized": False},
            blockers=affected,
        )

    # 2. All orders verified -> craft_ready branch.
    if craft_gate == "ready":
        target_order = next((o for o in orders if o["materials"].get("can_craft_now")), None)
        if target_order is None:
            return _make_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                canary_enabled=True,
                status="exception",
                action="reconcile_claim_exception",
                reason_code="claim_ready_without_craftable_order",
                reason="Claim gate reported ready without an authorized craftable order.",
                ids=base_ids,
                limits={"trading_authorized": False, "extra_purchase_authorized": False},
            )
        key = target_order["ticket_key"]
        item_id = target_order["item"]
        recipe = target_order["recipe"]
        order_ids = {**base_ids, "ticket_key": key, "item": item_id, "recipe": recipe}
        ticket = ctx["report_tickets"].get(key)
        trade = ctx["report_plans"].get(key)
        if ticket is None or trade is None:
            return _make_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                canary_enabled=True,
                status="exception",
                action="reconcile_claim_exception",
                reason_code="missing_claim_report_ticket",
                reason="Cannot verify live craft target without the claim report ticket.",
                ids=order_ids,
                limits={"trading_authorized": False, "extra_purchase_authorized": False},
            )
        order_terms, terms_err_code, terms_err_reason = _resolved_claim_order_terms(ctx, key)
        if order_terms is None:
            return _make_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                canary_enabled=True,
                status="exception",
                action="reconcile_claim_exception",
                reason_code=terms_err_code,
                reason=terms_err_reason,
                station_target=None,
                ids=order_ids,
                limits={"trading_authorized": False, "extra_purchase_authorized": False},
                blockers=[terms_err_code],
            )
        book = decision.book(item_id)
        if not book or not _fresh(book.get("ts"), decision.now, decision.max_age):
            needs_quotes = [target_order]
            for order in orders:
                if order is target_order or not (
                    order["materials"].get("can_craft_now") or order["progress"].get("bag_output_units")
                ):
                    continue
                other_book = decision.book(order["item"])
                if not other_book or not _fresh(other_book.get("ts"), decision.now, decision.max_age):
                    needs_quotes.append(order)
            items, scan = _claim_quote_pass(decision, needs_quotes)
            return _make_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                canary_enabled=True,
                status="ready",
                action="refresh_books",
                reason_code="claim_output_book_stale_before_craft",
                reason="Refresh the funded claim output books before crafting or posting.",
                station_target="auction_house",
                game_command=scan,
                ids=order_ids,
                limits={"items": items, "extra_purchase_authorized": False},
            )
        ask = _competing_ask(book)
        approved_target = order_terms.get("target_copper")
        live_target = continuous_live_target(trade, ask) if ask else None
        if not ask or type(approved_target) is not int or live_target is None or live_target < approved_target:
            extra = {"held_craft": {
                "ticket_key": key, "item": item_id, "reason_code": "output_price_below_approved_target",
                "live_target_copper": live_target, "approved_target_copper": approved_target,
            }}
            if any(order is not target_order and order["progress"].get("bag_output_units") for order in orders):
                posting = _evaluate_claim_output_posting_decision(
                    decision, claim, ctx, orders, base_ids, extra=extra,
                )
                if posting and posting["action"] in {"post_claim_output", "refresh_books"}:
                    return posting
            paid_work = _paid_sibling_next_step(decision, claim, ctx, orders, target_order, base_ids, extra)
            if paid_work:
                return paid_work
            if idle_at is not None and live_target is not None:
                exit_step = _evaluate_claim_output_posting_decision(
                    decision, claim, ctx, orders, base_ids, extra=extra, partial_release_idle_at=idle_at,
                )
                if exit_step is not None:
                    return exit_step
            return _make_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                canary_enabled=True,
                status="exception",
                action="halt_craft_price_breach",
                reason_code="output_price_below_approved_target",
                reason=(
                    f"Live output target ({live_target}c) is below claim floor "
                    f"({approved_target}c) for {target_order['name']}; halt crafting."
                ),
                station_target=None,
                ids=order_ids,
                book_observed_at=book.get("ts"),
                limits={
                    "live_target_copper": live_target,
                    "approved_target_copper": approved_target,
                    "competing_ask_copper": ask,
                    "extra_purchase_authorized": False,
                },
                blockers=["output_price_below_approved_target"],
            )
        station_target = target_order["craft_workflow"].get("station")
        if station_target is None:
            return _make_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                canary_enabled=True,
                status="exception",
                action="reconcile_claim_exception",
                reason_code="craft_station_unknown",
                reason=f"Craft station could not be determined for {target_order['name']}.",
                ids=order_ids,
                book_observed_at=book.get("ts"),
                limits={"trading_authorized": False, "extra_purchase_authorized": False},
            )
        mat = target_order["materials"]
        prog = target_order["progress"]
        progress_bag = decision.progress_bag or decision.bag
        recheck_by = min(book["ts"] + decision.max_age, progress_bag["observed_at"] + decision.max_age)
        limits = {
            "authorized_batches_now": mat["authorized_batches_now"],
            "authorized_output_units_now": mat["authorized_output_units_now"],
            "remaining_craft_batches": prog["remaining_craft_batches"],
            "remaining_craft_units": prog["remaining_craft_units"],
            "list_while_crafting": bool(target_order["craft_workflow"].get("list_while_crafting")),
            "live_target_copper": live_target,
            "approved_target_copper": approved_target,
            "listing_hours": order_terms.get("listing_hours"),
            "partial_materials": mat["status"] == "partial",
            "shortages": mat.get("shortages") or [],
            "extra_purchase_authorized": False,
            "pending_proceeds_spendable": False,
        }
        if prog.get("craft_cast_time_seconds") is not None:
            limits["craft_cast_time_seconds"] = prog["craft_cast_time_seconds"]
            limits["remaining_craft_work_seconds"] = prog.get("remaining_craft_work_seconds")
        posting_eval = {}
        if limits["list_while_crafting"] and (prog.get("bag_output_units") or 0) > 0:
            posting_eval = _evaluate_claim_order_posting(decision, claim, ctx, target_order)
            if (posting_eval["state"] == "funding_blocker"
                    and posting_eval["blockers"] == [RECEIVABLES_OUT_OF_SYNC]):
                return _funding_blocker_decision(
                    decision, legacy_task_kind="continue_claim", workflow="craft_claim", canary="craft_claim",
                    ids=order_ids, reason_code="funding_blocker_before_claim_post",
                    blockers=posting_eval["blockers"],
                )
        queue_completion = None
        native_batches = mat["authorized_batches_now"]
        if (limits["list_while_crafting"] and decision.station == "auction_house"
                and recheck_by == book["ts"] + decision.max_age):
            native = _native_quote_batch(decision, target_order, trade, ticket, progress_bag, recheck_by)
            if native is not None:
                native_batches, queue_completion = native
                if native_batches == 0:
                    items, scan = _claim_quote_pass(decision, [target_order])
                    return _make_decision(
                        decision, legacy_task_kind="continue_claim", workflow="craft_claim", canary="craft_claim",
                        canary_enabled=True, status="ready", action="refresh_books",
                        reason_code="claim_quote_too_short_for_native_queue",
                        reason="Refresh the output quote before starting another native craft queue.",
                        station_target="auction_house", game_command=scan, ids=order_ids,
                        limits={"items": items, "extra_purchase_authorized": False},
                    )
                limits["native_queue_batches"] = native_batches
                recipe = order_ids["recipe"]
                if recipe.isascii() and recipe.isdecimal() and int(recipe) > 0:
                    limits["native_queue_start"] = {
                        "recipe": recipe,
                        "recipe_name": target_order["name"],
                        "requires_recipe_selected": True,
                        "requires_native_queue_idle": True,
                        "game_command": (
                            f"/run if time()<{recheck_by} then "
                            f"C_TradeSkillUI.CraftRecipe({int(recipe)},{native_batches}) "
                            'else print("WowQuant quote expired") end'
                        ),
                    }
        native_units = native_batches * mat["authorized_output_units_now"] // mat["authorized_batches_now"]
        if limits["list_while_crafting"] and prog.get("bag_output_units") is not None:
            limits.update(_checkpoint_watch_limits(
                decision, claim_id, target_order,
                native_units, recheck_by, held_units=prog["bag_output_units"], book_at=book["ts"],
                queue_completion=queue_completion,
            ))
        # If list_while_crafting and clean completed units already exist in bags, attach verified posting limits.
        observation = {}
        posting_balance = None
        if (posting_eval.get("state") == "ready"
                and prog["bag_output_units"] >= CLAIM_POST_CHECKPOINT_UNITS):
            limits["parallel_posting_authorized"] = posting_eval["limits"]
            posting_balance = posting_eval["posting_balance"]
            observation = _post_observation_step(
                decision, claim_id, target_order, posting_eval["limits"],
                next_units=native_units,
                recheck_by=min(recheck_by, posting_eval["recheck_by"]),
                book_at=posting_eval["book_observed_at"],
                queue_completion=queue_completion,
            )
        partial = mat["status"] == "partial"
        return _make_decision(
            decision,
            legacy_task_kind="continue_claim",
            workflow="craft_claim",
            canary="craft_claim",
            canary_enabled=True,
            status="ready",
            action="craft_claim_order",
            reason_code="claim_craft_ready_partial" if partial else "claim_craft_ready",
            reason=(
                f"Select {target_order['name']} first, then start {native_batches} casts using native_queue_start."
                if "native_queue_start" in limits else
                f"Craft {native_batches} verified partial batches of {target_order['name']} ({native_units} units)."
                if partial
                else f"Craft {native_batches} authorized batches of {target_order['name']} ({native_units} units)."
            ),
            station_target=station_target,
            recheck_by=recheck_by,
            ids=order_ids,
            limits=limits,
            book_observed_at=book.get("ts"),
            posting_balance=posting_balance,
            extra=observation,
        )

    # 3. All orders verified -> waiting_for_materials branch.
    if craft_gate == "waiting_for_materials":
        shortages = []
        for order in orders:
            for row in order["materials"].get("shortages") or []:
                shortages.append({**row, "ticket_key": order["ticket_key"]})
        if not shortages:
            return _make_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                canary_enabled=True,
                status="exception",
                action="reconcile_claim_exception",
                reason_code="waiting_for_materials_without_shortages",
                reason="Claim is waiting for materials but no concrete shortages were recorded.",
                ids=base_ids,
                limits={"extra_purchase_authorized": False},
            )
        mat_ev = _inspect_claim_material_evidence(decision, claim, ctx, shortages)
        if not mat_ev["valid"]:
            return _make_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                canary_enabled=True,
                status="exception",
                action="halt_identity_alias_invalid",
                reason_code="identity_alias_invalid",
                reason=f"Character identity alias validation failed ({mat_ev['error']}).",
                ids=base_ids,
                limits={"extra_purchase_authorized": False},
                blockers=[IDENTITY_ALIAS_INVALID],
            )
        extra = (
            {"followup_price_check": task["followup_price_check"]}
            if task.get("followup_price_check")
            else None
        )
        if mat_ev["items_in_mail"]:
            return _claim_mail_pickup_decision(
                decision, ctx, orders, base_ids, shortages, mat_ev, extra=extra,
            )
        if mat_ev["latest_buyer_mail_ts"] > mat_ev["effective_mail_at"]:
            return _make_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                canary_enabled=True,
                status="ready",
                action="collect_claim_materials_mail",
                reason_code="purchase_delivery_awaiting_mail_collection",
                reason="Buyer mail arrival was observed; collect purchased claim inputs at the mailbox.",
                station_target="mailbox",
                command_argv=["./wowq", "collect"],
                ids=base_ids,
                limits={
                    "shortages": shortages,
                    "recorded_bought_by_item": mat_ev["bought_by_item"],
                    "extra_purchase_authorized": False,
                    "pending_proceeds_spendable": False,
                },
                extra=extra,
            )
        if mat_ev["latest_purchase_ts"] > mat_ev["effective_mail_at"]:
            return _make_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                canary_enabled=True,
                status="ready",
                action="collect_claim_materials_mail",
                reason_code="purchased_inputs_pending_mail_check",
                reason="Recorded input purchase has not been reconciled at the mailbox yet.",
                station_target="mailbox",
                command_argv=["./wowq", "collect"],
                ids=base_ids,
                limits={
                    "shortages": shortages,
                    "recorded_bought_by_item": mat_ev["bought_by_item"],
                    "extra_purchase_authorized": False,
                    "pending_proceeds_spendable": False,
                },
                extra=extra,
            )
        posting_decision = _evaluate_claim_output_posting_decision(
            decision, claim, ctx, orders, base_ids, extra=extra, partial_release_idle_at=idle_at,
        )
        if posting_decision is not None:
            return posting_decision
        if mat_ev["latest_purchase_ts"] > 0 or mat_ev["bought_by_item"]:
            return _make_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                canary_enabled=True,
                status="exception",
                action="halt_partial_fill_shortage",
                reason_code="partial_fill_shortage_no_extra_purchase",
                reason=(
                    "Claim materials remain short after post-purchase mailbox check; "
                    "extra purchases are never authorized from partial evidence."
                ),
                station_target=None,
                ids=base_ids,
                limits={
                    "shortages": shortages,
                    "recorded_bought_by_item": mat_ev["bought_by_item"],
                    "extra_purchase_authorized": False,
                    "pending_proceeds_spendable": False,
                },
                blockers=["partial_fill_shortage"],
                extra=extra,
            )
        expired_checkout = _evaluate_expired_unused_claim_checkout(
            decision, claim, ctx, orders, base_ids, shortages, mat_ev,
            extra=extra, native_queue_idle_verified=matching_idle,
        )
        if expired_checkout is not None:
            return expired_checkout
        if mat_ev["post_claim_complete_mail"]:
            return _make_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                canary_enabled=True,
                status="exception",
                action="reconcile_missing_claim_materials",
                reason_code="claim_materials_missing_after_mail_check",
                reason=(
                    "Required claim materials are absent from both bags and post-claim mailbox; "
                    "post-claim purchase re-authorization is unsupported."
                ),
                station_target=None,
                ids=base_ids,
                limits={"shortages": shortages, "extra_purchase_authorized": False},
                blockers=["missing_claim_materials"],
                unsupported_branch="post_claim_purchase_reauthorization_not_persisted",
                extra=extra,
            )
        return _make_decision(
            decision,
            legacy_task_kind="continue_claim",
            workflow="craft_claim",
            canary="craft_claim",
            canary_enabled=True,
            status="wait",
            action="await_claim_materials",
            reason_code="waiting_for_claim_materials",
            reason=(
                "Required materials are not yet verified in bags; check mailbox or collect fresh "
                "state without authorizing extra purchases."
            ),
            station_target="mailbox",
            recheck_at=decision.now + 30,
            ids=base_ids,
            limits={"shortages": shortages, "extra_purchase_authorized": False},
            unsupported_branch="post_claim_purchase_reauthorization_not_persisted",
            extra=extra,
        )

    # 4. All orders verified and crafted -> post completed claim output OR release claim!
    if craft_gate == "complete":
        posting_decision = _evaluate_claim_output_posting_decision(
            decision, claim, ctx, orders, base_ids, allow_adverse_release=True,
        )
        if posting_decision is not None:
            return posting_decision

        # All crafted AND 0 unlisted bag units remaining -> check exact release_craft preconditions!
        claimed_at = claim["claimed_at"]
        blockers = decision.balance["blocking_reasons"]
        if blockers:
            return _funding_blocker_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                ids=base_ids,
                reason_code="release_requires_reconciled_balance",
                blockers=list(blockers),
            )
        if decision.balance["cash_at"] <= claimed_at:
            return _make_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                canary_enabled=True,
                status="ready",
                action="refresh_wallet",
                reason_code="release_requires_post_claim_wallet",
                reason="Save and collect a post-claim wallet snapshot before releasing the claim.",
                station_target=None,
                command_argv=["./wowq", "collect"],
                ids=base_ids,
                blockers=["wallet_predates_claim"],
            )
        if decision.bag["status"] != "VERIFIED" or (decision.bag.get("observed_at") or 0) <= claimed_at:
            return _make_decision(
                decision,
                legacy_task_kind="continue_claim",
                workflow="craft_claim",
                canary="craft_claim",
                canary_enabled=True,
                status="ready",
                action="refresh_bags",
                reason_code="release_requires_post_claim_bags",
                reason="Save and collect post-claim SavedVariables bags before releasing the claim.",
                station_target=None,
                command_argv=["./wowq", "collect"],
                ids=base_ids,
                blockers=list(decision.bag.get("blockers") or ["saved_bags_predate_claim"]),
            )
        return _make_decision(
            decision,
            legacy_task_kind="continue_claim",
            workflow="craft_claim",
            canary="craft_claim",
            canary_enabled=True,
            status="ready",
            action="release_claim",
            reason_code="claim_ready_to_release",
            reason="All planned units are accounted for and post-claim bags/wallet are verified; release the claim.",
            station_target=None,
            command_argv=["./wowq", "craft-release", "--claim-id", claim_id,
                          "--receipt", "--station", decision.station],
            ids=base_ids,
            limits={"extra_purchase_authorized": False},
        )

    return _make_decision(
        decision,
        legacy_task_kind="continue_claim",
        workflow="craft_claim",
        canary="craft_claim",
        canary_enabled=True,
        status="exception",
        action="reconcile_claim_exception",
        reason_code="unknown_craft_gate",
        reason=f"Unsupported craft_gate value: {craft_gate!r}.",
        ids=base_ids,
        unsupported_branch=f"craft_gate_{craft_gate}",
    )


def _evaluate_checkout(decision, task):
    kind = task["kind"]
    recheck_by = task.get("recheck_by")
    max_input_cash = _number(task.get("maximum_new_input_cash_copper"), 0)
    post_deposit = _number(task.get("post_deposit_copper"), 0)
    total_cash_cap = math.ceil(max_input_cash + post_deposit)
    spendable_cash = decision.balance["cash"]

    # Collect referenced items for protected/reserved fail-closed verification.
    referenced_items = set()
    if type(task.get("item")) is int:
        referenced_items.add(task["item"])
    for row in task.get("orders") or []:
        if type(row.get("item")) is int:
            referenced_items.add(row["item"])
    for row in task.get("shopping_list") or []:
        if type(row.get("item")) is int:
            referenced_items.add(row["item"])

    ids = {"report_ts": decision.report_ts}
    if task.get("ticket_key"):
        ids["ticket_key"] = task["ticket_key"]
    if task.get("ticket_keys"):
        ids["ticket_keys"] = list(task["ticket_keys"])
    if task.get("item") is not None:
        ids["item"] = task["item"]
    if task.get("recipe") is not None:
        ids["recipe"] = task["recipe"]
    if task.get("after_scan") is not None:
        ids["after_scan"] = task["after_scan"]
    if task.get("merchant"):
        ids["merchant"] = task["merchant"]

    if referenced_items & (decision.quest_protected | decision.reserved_sale_items):
        return _make_decision(
            decision,
            legacy_task_kind=kind,
            workflow="checkout",
            canary="checkout",
            canary_enabled=True,
            status="exception",
            action="halt_protected_checkout",
            reason_code="checkout_uses_protected_item",
            reason="Checkout task references quest-protected or reserved stock; fail closed.",
            ids=ids,
            limits={"trading_authorized": False},
            blockers=["protected_or_reserved_item"],
        )
    if decision.balance["blocking_reasons"]:
        return _funding_blocker_decision(
            decision,
            legacy_task_kind=kind,
            workflow="checkout",
            canary="checkout",
            ids=ids,
            reason_code="checkout_funding_blocked",
            blockers=list(decision.balance["blocking_reasons"]),
        )
    if decision.bag["status"] != "VERIFIED":
        return _make_decision(
            decision,
            legacy_task_kind=kind,
            workflow="checkout",
            canary="checkout",
            canary_enabled=True,
            status="exception",
            action="halt_unverified_bags_checkout",
            reason_code="checkout_bags_unverified",
            reason="Bags are not verified; refuse checkout authorization.",
            ids=ids,
            blockers=list(decision.bag.get("blockers") or ["bags_unverified"]),
        )
    if type(recheck_by) is not int or recheck_by <= decision.now:
        return _make_decision(
            decision,
            legacy_task_kind=kind,
            workflow="checkout",
            canary="checkout",
            canary_enabled=True,
            status="exception",
            action="halt_expired_checkout_quote",
            reason_code="checkout_quote_expired",
            reason="Checkout quote window has expired; refresh quotes before claiming.",
            ids=ids,
            recheck_by=recheck_by,
            blockers=["checkout_quote_expired"],
        )
    if total_cash_cap > spendable_cash:
        return _make_decision(
            decision,
            legacy_task_kind=kind,
            workflow="checkout",
            canary="checkout",
            canary_enabled=True,
            status="exception",
            action="halt_insufficient_spendable_cash",
            reason_code="checkout_exceeds_spendable_cash",
            reason=(
                f"Checkout cap ({total_cash_cap}c) exceeds spendable cash ({spendable_cash}c); "
                "pending proceeds are never spendable."
            ),
            ids=ids,
            limits={
                "total_cash_cap_copper": total_cash_cap,
                "spendable_cash_copper": spendable_cash,
                "pending_proceeds_spendable": False,
            },
            blockers=["insufficient_spendable_cash"],
        )

    if kind == "prepare_vendor":
        merchant = task["merchant"]
        station_target = None
        travel = {}
        if merchant == "Thurman Mullby":
            if decision.station == "auction_house":
                station_target = "mailbox"
                travel = {
                    "navigate_argv": ["./wowq", "navigate", "auction_house", "mailbox", "--merchant-staging"],
                    "on_completed_arrival_argv": ["./wowq", "next-decision", "--station", "mailbox"],
                }
            elif decision.station == "mailbox":
                station_target = "thurman_mullby"
        travel["on_verified_merchant_argv"] = [
            "./wowq", "collect", "--receipt", "--station", "unknown", "--vendor-at", merchant,
        ]
        if decision.cfg.get("executor_live_bags_enabled") and decision.cfg.get("executor_live_merchant_enabled"):
            travel["on_verified_merchant_argv"].extend(["--live-bags-after", str(decision.now)])
        return _make_decision(
            decision,
            legacy_task_kind=kind,
            workflow="checkout",
            canary="checkout",
            canary_enabled=True,
            status="ready",
            action="open_merchant_window",
            reason_code="merchant_window_required_before_claim",
            reason=f"Open merchant {merchant} and verify the input quote before claiming.",
            station_target=station_target,
            command_argv=[
                "./wowq", "next-decision", "--station", "unknown", "--vendor-at", merchant,
            ],
            recheck_by=recheck_by,
            ids=ids,
            limits={
                "batches": task.get("batches"),
                "estimated_net_buy_units": task.get("estimated_net_buy_units"),
                "quoted_new_input_cash_copper": task.get("quoted_new_input_cash_copper"),
                "maximum_new_input_cash_copper": max_input_cash,
                "post_deposit_copper": post_deposit,
                "total_cash_cap_copper": total_cash_cap,
                "target_copper": task.get("target_copper"),
                "listing_hours": task.get("listing_hours"),
                **({"merchant_depart_by": task["merchant_depart_by"]} if "merchant_depart_by" in task else {}),
                "spendable_cash_copper": spendable_cash,
                "pending_proceeds_spendable": False,
            },
            extra=travel,
        )

    if kind == "claim_craft_batch":
        compact_orders = [
            {
                "ticket_key": o["ticket_key"],
                "item": o["item"],
                "name": o["name"],
                "recipe": o.get("recipe"),
                "craft_batches": o.get("craft_batches"),
                "craft_output_units": o.get("craft_output_units"),
                "target_copper": o.get("target_copper"),
                "listing_hours": o.get("listing_hours"),
                "craft_station": (o.get("craft_workflow") or {}).get("station"),
                "list_while_crafting": bool((o.get("craft_workflow") or {}).get("list_while_crafting")),
            }
            for o in task.get("orders") or []
        ]
        return _make_decision(
            decision,
            legacy_task_kind=kind,
            workflow="checkout",
            canary="checkout",
            canary_enabled=True,
            status="ready",
            action="claim_craft_batch",
            reason_code="craft_batch_ready_to_claim",
            reason=f"Claim verified craft batch ({len(compact_orders)} orders) within exact shopping caps.",
            station_target=task.get("station"),
            command_argv=list(task["command_argv"]),
            recheck_by=recheck_by,
            ids={**ids, "orders": compact_orders},
            limits={
                "quoted_new_input_cash_copper": task.get("quoted_new_input_cash_copper"),
                "maximum_new_input_cash_copper": max_input_cash,
                "post_deposit_copper": post_deposit,
                "total_cash_cap_copper": total_cash_cap,
                "spendable_cash_copper": spendable_cash,
                "shopping_list": task.get("shopping_list") or [],
                "pending_proceeds_spendable": False,
            },
        )

    # Single claim_craft.
    return _make_decision(
        decision,
        legacy_task_kind=kind,
        workflow="checkout",
        canary="checkout",
        canary_enabled=True,
        status="ready",
        action="claim_craft",
        reason_code="craft_ticket_ready_to_claim",
        reason=f"Claim verified craft ticket for {task.get('name')} ({task.get('batches')} batches).",
        station_target=task.get("station"),
        command_argv=list(task["command_argv"]),
        recheck_by=recheck_by,
        ids=ids,
        limits={
            "batches": task.get("batches"),
            "estimated_net_buy_units": task.get("estimated_net_buy_units"),
            "quoted_new_input_cash_copper": task.get("quoted_new_input_cash_copper"),
            "maximum_new_input_cash_copper": max_input_cash,
            "post_deposit_copper": post_deposit,
            "total_cash_cap_copper": total_cash_cap,
            "target_copper": task.get("target_copper"),
            "listing_hours": task.get("listing_hours"),
            "list_while_crafting": bool((task.get("craft_workflow") or {}).get("list_while_crafting")),
            "spendable_cash_copper": spendable_cash,
            "pending_proceeds_spendable": False,
        },
        book_observed_at=task.get("book_observed_at"),
    )


def _cancel_listing_quantity_change(decision, auction_id, item_id, saved_qty, listing):
    if decision.station != "auction_house":
        return None
    bag = passive_bag_stock(decision.db, decision.cfg, decision.now)
    faction = (bag or {}).get("faction")
    if not faction or not _fresh(faction["at"], decision.now, min(LIVE_CANCEL_SNAPSHOT_MAX_AGE_SECONDS, decision.max_age)):
        return None
    saved_at = max(listing["observed_at"], decision.balance.get("auction_at") or 0)
    if not saved_at < faction["at"] <= bag["observed_at"]:
        return None
    rows = [row for row in faction["rows"] if row["auctionID"] == auction_id]
    if not rows or any(row["item"] != item_id or row["status"] not in (0, 1)
                       or row["unit_price_copper"] != listing["target_copper"] for row in rows):
        return None
    active = [row["quantity"] for row in rows if row["status"] == 0]
    active_units = sum(active)
    sold_units = sum(row["quantity"] for row in rows if row["status"] == 1)
    if len(active) > 1 or active_units >= saved_qty:
        return None
    return {"owned_observed_at": faction["at"], "active_quantity": active_units,
            "sold_quantity": sold_units, "previous_active_quantity": saved_qty}


def _evaluate_posting(decision, task):
    kind = task["kind"]
    item_id = task.get("item")
    recheck_by = task.get("recheck_by")
    book_at = task.get("book_observed_at")
    spendable_cash = decision.balance["cash"]

    ids = {"item": item_id, "name": task.get("name")}
    for field in ("action_id", "order_id", "strategy", "auction_id", "recipe"):
        if task.get(field) is not None:
            ids[field] = task[field]

    if item_id in decision.quest_protected:
        return _make_decision(
            decision,
            legacy_task_kind=kind,
            workflow="posting",
            canary="posting",
            canary_enabled=True,
            status="exception",
            action="halt_protected_stock",
            reason_code="posting_uses_protected_item",
            reason="Target item is protected for questing; fail closed.",
            ids=ids,
            book_observed_at=book_at,
            blockers=["quest_protected"],
        )

    if kind == "post_stock":
        if decision.balance["blocking_reasons"]:
            return _funding_blocker_decision(
                decision,
                legacy_task_kind=kind,
                workflow="posting",
                canary="posting",
                ids=ids,
                reason_code="posting_funding_blocked",
                blockers=list(decision.balance["blocking_reasons"]),
            )
        if decision.bag["status"] != "VERIFIED":
            return _make_decision(
                decision,
                legacy_task_kind=kind,
                workflow="posting",
                canary="posting",
                canary_enabled=True,
                status="exception",
                action="halt_unverified_bags_posting",
                reason_code="posting_bags_unverified",
                reason="Verified bag snapshot is required before posting.",
                ids=ids,
                book_observed_at=book_at,
                blockers=list(decision.bag.get("blockers") or ["bags_unverified"]),
            )
        qty = task.get("quantity")
        reserved_qty = task.get("reserved_quantity", 0) or 0
        target = task.get("target_copper")
        hours = task.get("listing_hours")
        deposit = task.get("maximum_deposit_copper")
        if (
            type(qty) is not int or qty <= 0
            or type(target) is not int or target <= 0
            or type(hours) is not int or hours not in (2, 8, 24)
            or type(deposit) not in (int, float) or not math.isfinite(deposit) or deposit < 0
            or not task.get("action_id")
        ):
            return _make_decision(
                decision,
                legacy_task_kind=kind,
                workflow="posting",
                canary="posting",
                canary_enabled=True,
                status="exception",
                action="halt_invalid_posting_bounds",
                reason_code="invalid_posting_bounds",
                reason="Posting task lacks valid exact quantity, price, duration, deposit, or action_id.",
                ids=ids,
                book_observed_at=book_at,
                blockers=["invalid_posting_bounds"],
            )
        book = decision.book(item_id)
        if (
            not book
            or not _fresh(book.get("ts"), decision.now, decision.max_age)
            or (book_at is not None and book.get("ts") != book_at)
        ):
            return _make_decision(
                decision,
                legacy_task_kind=kind,
                workflow="posting",
                canary="posting",
                canary_enabled=True,
                status="exception",
                action="halt_stale_posting_book",
                reason_code="posting_book_stale_or_changed",
                reason="Order book is stale or changed since posting quote was computed.",
                ids=ids,
                book_observed_at=book.get("ts") if book else None,
                blockers=["posting_book_stale_or_changed"],
            )
        if type(recheck_by) is not int or recheck_by <= decision.now:
            return _make_decision(
                decision,
                legacy_task_kind=kind,
                workflow="posting",
                canary="posting",
                canary_enabled=True,
                status="exception",
                action="halt_expired_posting_quote",
                reason_code="posting_quote_expired",
                reason="Posting quote window has expired; refresh before listing.",
                ids=ids,
                recheck_by=recheck_by,
                book_observed_at=book.get("ts"),
                blockers=["posting_quote_expired"],
            )
        if deposit > spendable_cash:
            return _make_decision(
                decision,
                legacy_task_kind=kind,
                workflow="posting",
                canary="posting",
                canary_enabled=True,
                status="exception",
                action="halt_insufficient_spendable_cash",
                reason_code="insufficient_spendable_cash_for_deposit",
                reason="Posting deposit exceeds spendable cash; pending proceeds are not spendable.",
                ids=ids,
                limits={
                    "maximum_deposit_copper": deposit,
                    "spendable_cash_copper": spendable_cash,
                    "pending_proceeds_spendable": False,
                },
                book_observed_at=book.get("ts"),
                blockers=["insufficient_spendable_cash"],
            )
        bag_qty = decision.quantities.get(item_id, 0)
        if bag_qty < qty:
            return _make_decision(
                decision,
                legacy_task_kind=kind,
                workflow="posting",
                canary="posting",
                canary_enabled=True,
                status="exception",
                action="halt_insufficient_bag_stock",
                reason_code="insufficient_bag_stock_for_posting",
                reason=f"Bags hold {bag_qty} units, fewer than authorized posting quantity {qty}.",
                ids=ids,
                limits={"bag_units": bag_qty, "quantity": qty, "reserved_quantity": reserved_qty},
                book_observed_at=book.get("ts"),
                blockers=["insufficient_bag_stock"],
            )
        is_skillup = task.get("strategy") == SKILLUP_SALE
        if is_skillup:
            matching_lot = next(
                (lot for lot in decision.skillup_sales if lot.get("order_id") == task.get("order_id")),
                None,
            )
            if matching_lot is None or matching_lot.get("available_bags", 0) < qty:
                return _make_decision(
                    decision,
                    legacy_task_kind=kind,
                    workflow="posting",
                    canary="posting",
                    canary_enabled=True,
                    status="exception",
                    action="halt_skillup_reserve_breach",
                    reason_code="skillup_posting_exceeds_available_after_reserve",
                    reason="Skill-up posting quantity exceeds verified unreserved bag stock.",
                    ids=ids,
                    limits={"bag_units": bag_qty, "quantity": qty, "reserved_quantity": reserved_qty},
                    book_observed_at=book.get("ts"),
                    blockers=["skillup_reserve_breach"],
                )
        observation = {}
        if decision.station == "auction_house" and type(spendable_cash) is int:
            observation = {"post_observe_argv": [
                "./wowq", "post-observe", "--item", str(item_id),
                "--quantity", str(qty), "--unit-price", str(target), "--hours", str(hours),
                "--after", str(decision.now), "--before", str(recheck_by),
                "--wallet-before", str(spendable_cash), "--deposit-cap", str(math.floor(deposit)),
                *(["--collect-live"] if live_posting_enabled(decision.cfg) else []),
            ]}
        elif decision.station not in ("unknown", "auction_house") and live_posting_enabled(decision.cfg):
            observation = {"on_completed_arrival_argv": ["./wowq", "next-decision", "--station", "auction_house"]}
        return _make_decision(
            decision,
            legacy_task_kind=kind,
            workflow="posting",
            canary="posting",
            canary_enabled=True,
            status="ready",
            action="post_stock",
            reason_code="skillup_stock_ready_to_post" if is_skillup else "owned_stock_ready_to_post",
            reason=f"Post {qty} × {task.get('name')} at {target}c for {hours}h.",
            station_target="auction_house",
            recheck_by=recheck_by,
            ids=ids,
            limits={
                "quantity": qty,
                "reserved_quantity": reserved_qty,
                "target_copper": target,
                "listing_hours": hours,
                "maximum_deposit_copper": deposit,
                "spendable_cash_copper": spendable_cash,
                "pending_proceeds_spendable": False,
            },
            book_observed_at=book.get("ts"),
            extra=observation,
        )

    if kind == "cancel_listing":
        auction_id = task.get("auction_id")
        qty = task.get("quantity")
        review_action = task.get("review_action") or {}
        if decision.balance["blocking_reasons"]:
            return _funding_blocker_decision(
                decision,
                legacy_task_kind=kind,
                workflow="posting",
                canary="posting",
                ids=ids,
                reason_code="cancel_funding_blocked",
                blockers=list(decision.balance["blocking_reasons"]),
            )
        active_entry = decision.auctions.get(auction_id)
        if not active_entry or (active_entry[0], active_entry[1]) != (item_id, qty):
            return _make_decision(
                decision,
                legacy_task_kind=kind,
                workflow="posting",
                canary="posting",
                canary_enabled=True,
                status="exception",
                action="halt_missing_cancel_listing",
                reason_code="cancel_auction_not_active",
                reason=f"Auction {auction_id} no longer matches active owned listing; fail closed.",
                ids=ids,
                book_observed_at=book_at,
                blockers=["cancel_auction_not_active"],
            )
        if change := _cancel_listing_quantity_change(decision, auction_id, item_id, qty, active_entry[2]):
            return _make_decision(
                decision,
                legacy_task_kind=kind,
                workflow="posting",
                canary="posting",
                canary_enabled=True,
                status="ready",
                action="refresh_owned_auctions",
                reason_code="cancel_listing_changed_since_saved_capture",
                reason="The live auction has fewer active units. Save My Auctions and request a new decision.",
                station_target="auction_house",
                command_argv=["./wowq", "collect", "--receipt", "--station", "auction_house"],
                ids=ids,
                limits={**change, "capture_only": True, "trading_authorized": False,
                        "pending_proceeds_spendable": False},
                extra={"save_game_command": "/reload"},
            )
        book = decision.book(item_id)
        if not book or not _fresh(book.get("ts"), decision.now, decision.max_age) or book.get("ts") != book_at:
            return _make_decision(
                decision,
                legacy_task_kind=kind,
                workflow="posting",
                canary="posting",
                canary_enabled=True,
                status="exception",
                action="halt_stale_cancel_book",
                reason_code="posting_book_stale_or_changed",
                reason="Order book is stale or changed since cancel-relist quote.",
                ids=ids,
                book_observed_at=book.get("ts") if book else None,
                blockers=["posting_book_stale_or_changed"],
            )
        if type(recheck_by) is not int or recheck_by <= decision.now:
            return _make_decision(
                decision,
                legacy_task_kind=kind,
                workflow="posting",
                canary="posting",
                canary_enabled=True,
                status="exception",
                action="halt_expired_cancel_quote",
                reason_code="posting_quote_expired",
                reason="Cancel-relist quote window has expired.",
                ids=ids,
                recheck_by=recheck_by,
                book_observed_at=book.get("ts"),
                blockers=["posting_quote_expired"],
            )
        relist_deposit = _number(review_action.get("maximum_new_cash_copper"), math.inf)
        if not math.isfinite(relist_deposit) or relist_deposit > spendable_cash:
            return _make_decision(
                decision,
                legacy_task_kind=kind,
                workflow="posting",
                canary="posting",
                canary_enabled=True,
                status="exception",
                action="halt_insufficient_spendable_cash",
                reason_code="insufficient_spendable_cash_for_deposit",
                reason="Relist deposit exceeds spendable cash; pending proceeds are not spendable.",
                ids=ids,
                book_observed_at=book.get("ts"),
                blockers=["insufficient_spendable_cash"],
            )
        after_cancel = {
            "save_game_command": "/reload",
            "command_argv": ["./wowq", "collect", "--receipt", "--station", "auction_house"],
        }
        if decision.cfg.get("executor_live_owned_enabled") and decision.cfg.get("executor_live_bags_enabled"):
            after_cancel = {"command_argv": [
                "./wowq", "collect", "--receipt", "--station", "auction_house", "--live-owned-after", str(decision.now),
                "--confirm-cancel", str(auction_id), str(item_id), str(qty),
                str(active_entry[2]["target_copper"]), str(recheck_by),
            ]}
        return _make_decision(
            decision,
            legacy_task_kind=kind,
            workflow="posting",
            canary="posting",
            canary_enabled=True,
            status="ready",
            action="cancel_listing",
            reason_code="listing_ready_to_cancel",
            reason=f"Cancel auction {auction_id} ({qty} × {task.get('name')}) using its My Auctions row menu.",
            station_target="auction_house",
            recheck_by=recheck_by,
            ids={**ids, "action_id": review_action.get("action_id")},
            limits={
                "quantity": qty,
                "return_from_mail": task.get("return_from_mail"),
                "new_target_copper": review_action.get("target_copper"),
                "new_listing_hours": review_action.get("listing_hours"),
                "maximum_relist_deposit_copper": relist_deposit,
                "spendable_cash_copper": spendable_cash,
                "pending_proceeds_spendable": False,
            },
            book_observed_at=book.get("ts"),
            extra={
                "cancel_ui": {
                    "panel": "My Auctions",
                    "row_match": {
                        "auction_id": auction_id,
                        "item": item_id,
                        "quantity": qty,
                        "unit_price_copper": active_entry[2]["target_copper"],
                    },
                    "row_menu_action": "Cancel Auction",
                    "confirmation_button": "Accept",
                },
                "after_confirmed_cancel": after_cancel,
            },
        )

    # finish_owned_craft
    owned_reagents = task.get("owned_reagents") or {}
    if (
        decision.bag["status"] != "VERIFIED"
        or any(int(r) in decision.quest_protected or int(r) in decision.reserved_sale_items for r in owned_reagents)
        or any(decision.quantities.get(int(r), 0) < qty for r, qty in owned_reagents.items())
    ):
        return _make_decision(
            decision,
            legacy_task_kind=kind,
            workflow="posting",
            canary="posting",
            canary_enabled=True,
            status="exception",
            action="halt_owned_craft_reagents",
            reason_code="owned_craft_reagents_invalid",
            reason="Owned craft reagents are unverified, insufficient, or protected.",
            ids=ids,
            book_observed_at=book_at,
            blockers=["owned_craft_reagents_invalid"],
        )
    if type(recheck_by) is not int or recheck_by <= decision.now or task.get("station") is None:
        return _make_decision(
            decision,
            legacy_task_kind=kind,
            workflow="posting",
            canary="posting",
            canary_enabled=True,
            status="exception",
            action="halt_owned_craft_invalid",
            reason_code="owned_craft_window_or_station_invalid",
            reason="Owned craft quote expired or craft station is unknown.",
            ids=ids,
            recheck_by=recheck_by,
            book_observed_at=book_at,
            blockers=["owned_craft_window_or_station_invalid"],
        )
    after_craft = task.get("after_craft")
    reason = f"Craft {task.get('batches')} verified owned batches of {task.get('name')}."
    if after_craft:
        reason += " At verified native idle, run after_craft.command_argv for live bags and the next decision."
    return _make_decision(
        decision,
        legacy_task_kind=kind,
        workflow="posting",
        canary="posting",
        canary_enabled=True,
        status="ready",
        action="finish_owned_craft",
        reason_code="owned_craft_ready",
        reason=reason,
        station_target=task.get("station"),
        recheck_by=recheck_by,
        ids=ids,
        limits={
            "batches": task.get("batches"),
            "quantity": task.get("quantity"),
            "owned_reagents": owned_reagents,
            "list_while_crafting": bool((task.get("craft_workflow") or {}).get("list_while_crafting")),
            "craft_cast_time_seconds": task.get("craft_cast_time_seconds"),
            "craft_work_seconds": task.get("craft_work_seconds"),
            "extra_purchase_authorized": False,
        },
        book_observed_at=book_at,
        extra={"after_craft": after_craft} if after_craft else None,
    )


def _evaluate_mailbox(decision, task):
    kind = task["kind"]
    mail = decision.ensure_mailbox_state()
    if IDENTITY_ALIAS_INVALID in decision.balance["blocking_reasons"]:
        return _make_decision(
            decision,
            legacy_task_kind=kind,
            workflow="mailbox",
            canary="mailbox",
            canary_enabled=True,
            status="exception",
            action="halt_identity_alias_invalid",
            reason_code="identity_alias_invalid",
            reason="Character identity alias validation failed.",
            blockers=[IDENTITY_ALIAS_INVALID],
        )

    base_limits = {
        "spendable_cash_copper": decision.balance["cash"],
        "pending_receivables_copper": decision.balance["receivables"],
        "estimated_collectible_copper": mail["estimated_collectible_copper"],
        "confirmed_inbox_ah_money_copper": mail["seen_ah_money_copper"],
        "matured_sale_deliveries_copper": mail["due_sale_deliveries_copper"],
        "future_sale_deliveries_copper": mail["future_sale_deliveries_copper"],
        "next_delivery_at": mail["next_delivery_at"],
        "has_unknown_sale_delivery": mail["has_unknown_sale_delivery"],
        "pending_proceeds_spendable": False,
    }

    if kind == "collect_mail":
        if task.get("strategy") == SKILLUP_SALE:
            item_id = task.get("item")
            if item_id in decision.quest_protected:
                return _make_decision(
                    decision,
                    legacy_task_kind=kind,
                    workflow="mailbox",
                    canary="mailbox",
                    canary_enabled=True,
                    status="exception",
                    action="halt_protected_stock",
                    reason_code="mailbox_item_protected",
                    reason="Returned mailbox item is protected for questing.",
                    ids={"item": item_id, "order_id": task.get("order_id"), "strategy": SKILLUP_SALE},
                    blockers=["quest_protected"],
                )
            return _make_decision(
                decision,
                legacy_task_kind=kind,
                workflow="mailbox",
                canary="mailbox",
                canary_enabled=True,
                status="ready",
                action="collect_returned_mail_item",
                reason_code="skillup_return_ready_to_collect",
                reason=f"Collect 1 returned {task.get('name')} for authorized skill-up order.",
                station_target="mailbox",
                command_argv=["./wowq", "collect"],
                ids={"item": item_id, "name": task.get("name"),
                     "order_id": task.get("order_id"), "strategy": SKILLUP_SALE},
                limits={**base_limits, "quantity": task.get("quantity", 1),
                        "collect_money": False, "collect_items": True},
            )
        if task.get("funds_task"):
            shortfall = task.get("cash_shortfall_copper")
            if (
                type(shortfall) is not int
                or shortfall <= 0
                or mail["estimated_collectible_copper"] < shortfall
            ):
                return _make_decision(
                    decision,
                    legacy_task_kind=kind,
                    workflow="mailbox",
                    canary="mailbox",
                    canary_enabled=True,
                    status="exception",
                    action="halt_insufficient_collectible_mail",
                    reason_code="collectible_mail_below_shortfall",
                    reason="Verified collectible auction proceeds do not cover the stated cash shortfall.",
                    ids={
                        "funds_task": task.get("funds_task"),
                        "item": task.get("item"),
                        "ticket_key": task.get("ticket_key"),
                    },
                    limits={**base_limits, "minimum_collect_copper": shortfall},
                    blockers=["collectible_mail_below_shortfall"],
                )
            return _make_decision(
                decision,
                legacy_task_kind=kind,
                workflow="mailbox",
                canary="mailbox",
                canary_enabled=True,
                status="ready",
                action="collect_mail_proceeds",
                reason_code="collect_proceeds_for_funding_gap",
                reason=(
                    f"Collect at least {shortfall}c in verified auction proceeds to fund "
                    f"{task.get('funds_task')} for {task.get('name')}."
                ),
                station_target="mailbox",
                command_argv=["./wowq", "collect"],
                ids={
                    "funds_task": task.get("funds_task"),
                    "item": task.get("item"),
                    "name": task.get("name"),
                    "ticket_key": task.get("ticket_key"),
                },
                limits={
                    **base_limits,
                    "minimum_collect_copper": shortfall,
                    "collect_money": True,
                    "collect_items": False,
                },
            )
        if not mail["mail_due"]:
            return _make_decision(
                decision,
                legacy_task_kind=kind,
                workflow="mailbox",
                canary="mailbox",
                canary_enabled=True,
                status="exception",
                action="halt_unverified_mail_due",
                reason_code="no_verified_due_mail",
                reason="No verified collectible auction mail is due.",
                limits=base_limits,
                blockers=["no_verified_due_mail"],
            )
        return _make_decision(
            decision,
            legacy_task_kind=kind,
            workflow="mailbox",
            canary="mailbox",
            canary_enabled=True,
            status="ready",
            action="collect_mail_proceeds",
            reason_code="auction_mail_due",
            reason=(
                f"Collect due auction proceeds (~{mail['estimated_collectible_copper']}c) "
                "and capture updated inbox and wallet."
            ),
            station_target="mailbox",
            command_argv=["./wowq", "collect"],
            limits={**base_limits, "collect_money": True, "collect_items": False},
        )

    if kind == "inspect_mail":
        if task.get("strategy") == SKILLUP_SALE:
            return _make_decision(
                decision,
                legacy_task_kind=kind,
                workflow="mailbox",
                canary="mailbox",
                canary_enabled=True,
                status="ready",
                action="inspect_mailbox",
                reason_code="reconcile_skillup_missing_listing",
                reason=f"Capture complete inbox to reconcile missing skill-up listing for {task.get('name')}.",
                station_target="mailbox",
                command_argv=["./wowq", "collect"],
                ids={"item": task.get("item"), "name": task.get("name"),
                     "order_id": task.get("order_id"), "strategy": SKILLUP_SALE},
                limits={**base_limits, "capture_only": True, "collect_money": False, "collect_items": False},
            )
        return _make_decision(
            decision,
            legacy_task_kind=kind,
            workflow="mailbox",
            canary="mailbox",
            canary_enabled=True,
            status="ready",
            action="inspect_mailbox",
            reason_code="reconcile_unsynced_receivables",
            reason="Capture complete inbox and wallet without spending pending proceeds.",
            station_target="mailbox",
            command_argv=["./wowq", "collect"],
            ids={
                "funds_task": task.get("funds_task"),
                "item": task.get("item"),
                "name": task.get("name"),
                **({"ticket_keys": task["ticket_keys"]} if task.get("ticket_keys") else {}),
            },
            limits={**base_limits, "capture_only": True, "collect_money": False, "collect_items": False},
            blockers=list(task.get("blockers") or [RECEIVABLES_OUT_OF_SYNC]),
        )

    # Imminent future mail wait.
    return _make_decision(
        decision,
        legacy_task_kind=kind,
        workflow="mailbox",
        canary="mailbox",
        canary_enabled=True,
        status="wait",
        action="wait_for_mail_delivery",
        reason_code="wait_for_imminent_mail_delivery",
        reason="Wait for imminent auction sale mail delivery; pending proceeds are not spendable yet.",
        station_target=task.get("station"),
        recheck_at=task.get("recheck_at"),
        limits=base_limits,
    )


def _classify_workflow(decision, task):
    kind = task["kind"]
    if kind == "continue_claim":
        return "craft_claim"
    if kind in ("claim_craft", "claim_craft_batch"):
        return "checkout"
    if kind == "prepare_vendor" and task.get("strategy") not in (SKILLUP_SALE, OWNED_VENDOR_EXIT):
        return "checkout"
    if kind in ("post_stock", "cancel_listing", "finish_owned_craft"):
        return "posting"
    if kind in ("collect_mail", "inspect_mail"):
        return "mailbox"
    if (
        kind == "wait"
        and decision.only_future_mail
        and decision.receipt_candidates
        and decision.mail_times
        and min(decision.mail_times) <= decision.now + MAX_EXECUTOR_WAIT_SECONDS
    ):
        return "mailbox"
    if kind in ("check_bank_stock", "withdraw_bank_stock"):
        return "bank"
    if kind == "refresh_books":
        return "quotes"
    return "unsupported"


def build_compact_decision(decision, legacy_task, *, handoff_task=None, canaries=None, in_flight=None):
    """Build one compact, deterministic decision from an already-evaluated `_Decision`."""
    resolved_canaries = resolve_canaries(decision.cfg, overrides=canaries)

    # 1. Handoff / post-handback preflight ALWAYS overrides strategy and can NEVER be bypassed.
    effective_handoff = handoff_task if handoff_task is not None else (
        legacy_task if legacy_task.get("kind") in HANDOFF_KINDS else None
    )
    if effective_handoff is not None:
        return _evaluate_handoff(decision, effective_handoff)

    # 2. In-flight / unknown action guard ALWAYS fails closed before authorizing any work.
    in_flight_decision = _evaluate_in_flight(
        decision, legacy_task, in_flight,
        allow_claim_post=_canary_active(resolved_canaries, "craft_claim"),
    )
    if in_flight_decision is not None:
        return in_flight_decision

    kind = legacy_task["kind"]
    if kind in ("refresh_wallet", "refresh_owned_auctions") and legacy_task.get("command_argv"):
        return _make_decision(
            decision, legacy_task_kind=kind, workflow="inventory", canary="always_on",
            canary_enabled=True, status="ready", action=kind,
            reason_code={
                "refresh_wallet": "live_wallet_checkpoint_required",
                "refresh_owned_auctions": "live_owned_checkpoint_required",
            }[kind],
            reason=legacy_task["reason"], station_target=legacy_task["station"],
            command_argv=legacy_task["command_argv"], game_command=legacy_task.get("game_command"),
            limits={"capture_only": True, "trading_authorized": False}, blockers=legacy_task.get("blockers"),
        )
    if kind == "refresh_bags":
        checkpoint = {
            "reason_code": "saved_bag_capture_required",
            "reason": "Capture bags in the game, save with /reload, then collect and recheck from the current station.",
            "game_command": BAG_CAPTURE_COMMAND,
            "command_argv": ["./wowq", "collect"],
            "extra": {"save_game_command": "/reload"},
        }
        if decision.cfg.get("executor_live_bags_enabled"):
            checkpoint = {
                "reason_code": "live_bag_checkpoint_required",
                "reason": "Collect the next complete live bag checkpoint from the current station.",
                "command_argv": ["./wowq", "collect", "--receipt", "--station", decision.station or "unknown",
                                 "--live-bags-after", str(decision.now)],
            }
        return _make_decision(
            decision, legacy_task_kind=kind, workflow="inventory", canary="always_on",
            canary_enabled=True, status="ready", action=kind,
            limits={"capture_only": True, "trading_authorized": False}, blockers=legacy_task.get("blockers"),
            **checkpoint,
        )

    if kind in ("prepare_vendor_sale_receipt", "confirm_vendor_sale_receipt"):
        return _make_decision(
            decision, legacy_task_kind=kind, workflow="merchant", canary="always_on", canary_enabled=True,
            status="ready", action=kind, reason_code=kind, reason=legacy_task["reason"],
            ids={"item": legacy_task["item"], "order_id": legacy_task.get("order_id")},
            command_argv=legacy_task["command_argv"], game_command=legacy_task.get("game_command"),
            recheck_by=legacy_task.get("recheck_by"),
            limits={"merchant": legacy_task["merchant"], "trading_authorized": False, "capture_only": True},
        )

    if kind == "craft_to_vendor_carry":
        return _make_decision(
            decision, legacy_task_kind=kind, workflow="merchant", canary="always_on", canary_enabled=True,
            status="ready", action="craft_to_vendor_carry", reason_code="craft_to_vendor_carry",
            reason=legacy_task["reason"], station_target="auction_house",
            ids={"item": legacy_task["item"], "merchant": legacy_task["merchant"]},
            limits={
                "batches": legacy_task["batches"],
                "output_units": legacy_task["output_units"],
                "inputs": legacy_task["inputs"],
                "spend_copper": legacy_task["spend_copper"],
                "vendor_copper_per_unit": legacy_task["vendor_copper_per_unit"],
                "gross_profit_copper": legacy_task["gross_profit_copper"],
                "merchant": legacy_task["merchant"],
                "expected_4h_regret_ratio": 0.0,
                "exit_channel": "npc_vendor",
            },
        )

    if kind in ("check_bank_stock", "withdraw_bank_stock") and decision.cfg.get("executor_live_bank_enabled"):
        preparation = legacy_task.get("before_withdrawal_argv")
        withdrawal = kind == "withdraw_bank_stock"
        return _make_decision(
            decision, legacy_task_kind=kind, workflow="bank", canary="always_on", canary_enabled=True,
            status="ready", action=kind, reason_code="live_bank_withdrawal" if withdrawal else "live_bank_check",
            reason=legacy_task["reason"], station_target="bank", command_argv=legacy_task.get("command_argv"),
            recheck_by=legacy_task.get("recheck_by"),
            limits={"items": legacy_task.get("items") or ([{
                key: legacy_task[key] for key in ("item", "quantity", "reserved_quantity")
            }] if withdrawal else []), "capture_only": not withdrawal},
            extra={"before_withdrawal_argv": preparation} if preparation else None,
        )

    # 3. Route to canaried workflow or explicit unsupported/disabled fallback.
    workflow = _classify_workflow(decision, legacy_task)
    if workflow not in CANARY_WORKFLOWS:
        branch = (
            "bank_workflow_not_in_slice" if workflow == "bank"
            else "quotes_workflow_not_in_slice" if workflow == "quotes"
            else f"{kind}_not_in_slice"
        )
        return _make_decision(
            decision,
            legacy_task_kind=kind,
            workflow=workflow,
            canary=None,
            canary_enabled=False,
            status="fallback",
            action=kind,
            reason_code="unsupported_workflow_fallback",
            reason=f"Workflow '{workflow}' ({kind}) is outside the compact slice; fall back to legacy next-task.",
            station_target=legacy_task.get("station"),
            command_argv=legacy_task.get("command_argv"),
            game_command=legacy_task.get("game_command"),
            recheck_at=legacy_task.get("recheck_at"),
            recheck_by=legacy_task.get("recheck_by"),
            unsupported_branch=branch,
            fallback_to_legacy=True,
        )

    if not _canary_active(resolved_canaries, workflow):
        return _make_decision(
            decision,
            legacy_task_kind=kind,
            workflow=workflow,
            canary=workflow,
            canary_enabled=False,
            status="fallback",
            action=kind,
            reason_code="canary_disabled",
            reason=f"Canary '{workflow}' is disabled; fall back to legacy next-task.",
            station_target=legacy_task.get("station"),
            command_argv=legacy_task.get("command_argv"),
            game_command=legacy_task.get("game_command"),
            recheck_at=legacy_task.get("recheck_at"),
            recheck_by=legacy_task.get("recheck_by"),
            fallback_to_legacy=True,
        )

    if workflow == "craft_claim":
        return _evaluate_craft_claim(
            decision, legacy_task, native_idle_checkpoint=(in_flight or {}).get("native_idle_checkpoint"),
        )
    if workflow == "checkout":
        return _evaluate_checkout(decision, legacy_task)
    if workflow == "posting":
        return _evaluate_posting(decision, legacy_task)
    return _evaluate_mailbox(decision, legacy_task)


def next_decision(
    db, cfg, now, *, station="unknown", vendor_at=None,
    handoff_task=None, canaries=None, in_flight=None, include_legacy=False,
    ordinary_free_slots=None,
):
    """Standalone read-only entry point returning one compact deterministic decision."""
    from .next_task import next_task

    legacy = next_task(
        db, cfg, now, station=station, vendor_at=vendor_at, include_compact=True,
        handoff_task=handoff_task, canaries=canaries, in_flight=in_flight,
        ordinary_free_slots=ordinary_free_slots,
    )
    compact = legacy.pop("compact_decision")
    if include_legacy:
        compact["legacy"] = legacy
    return compact
