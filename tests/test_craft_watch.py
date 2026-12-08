import json
import pytest

from wowquant import craft_watch
from wowquant.store import connect, save_craft_claim_orders


LIVE_POSTING_FLAGS = {
    "executor_live_owned_enabled": True, "executor_live_bags_enabled": True,
    "executor_live_ledger_enabled": True, "executor_live_auction_journal_enabled": True,
}


@pytest.mark.parametrize("claim, ticket, after, deadline, expected", [
    ("claim", "ticket", 105, 180, (4470, 489)),
    ("other", "ticket", 105, 180, None),
    ("claim", "other", 105, 180, None),
    ("claim", "ticket", 99, 180, None),
    ("claim", "ticket", 180, 180, None),
    ("claim", "ticket", 105, 181, None),
])
def test_restore_only_the_bound_running_queue_completion(tmp_path, monkeypatch, claim, ticket, after, deadline, expected):
    monkeypatch.setattr(craft_watch, "_posting_queue_state", lambda _: {"running_craft_checkpoint": {
        "claim_id": "claim", "ticket_key": "ticket", "planned_at": 100,
        "quote_expires_at": 180, "completion": (4470, 489),
    }})
    assert craft_watch.recovered_queue_completion(tmp_path, claim, ticket, after, deadline) == expected


@pytest.mark.parametrize(("owner", "claim_released", "threshold", "prepare", "expected"), [
    (False, False, 20, False, "checkpoint_observed"),
    (False, False, 30, False, "deadline_elapsed"),
    (False, False, 30, True, "quote_recheck_due"),
    (True, False, 20, False, "owner_handoff"),
    (False, True, 20, False, "claim_changed"),
])
def test_craft_watch_requires_fresh_evidence_and_current_claim(
    tmp_path, monkeypatch, owner, claim_released, threshold, prepare, expected,
):
    db = connect(tmp_path / "watch.sqlite3")
    cfg = {"character": "Test-?", "house": 1}
    with db:
        db.execute("INSERT INTO craft_execution_claims VALUES (?,?,?,?,?,?,?)",
                   ("claim", "Test-?", 1, 95, "ticket", 99, 101 if claim_released else None))
        save_craft_claim_orders(db, "claim", [{
            "ticket_key": "ticket", "item": 123, "name": "Output", "target_output_units": 40,
            "owned_output_units": 0, "craft_batches": 40, "craft_output_units": 40,
            "inventory_observed_at": 98, "baseline_bag_output_units": 0,
        }])
    elapsed = [100]

    def tick(seconds):
        elapsed[0] += seconds

    def bags(_db, _cfg, now):
        if now == 100:
            return {"observed_at": 100, "quantities": {123: 40}}
        return {"observed_at": now, "quantities": {123: 20}}

    monkeypatch.setattr(craft_watch, "passive_bag_stock", bags)
    receipt = craft_watch.wait_for_checkpoint(
        db, cfg, "claim", "ticket", threshold, 100, 196 if prepare else 106,
        strategy_active=lambda: not owner, now=lambda: elapsed[0], sleep=tick,
        prepare_quote_refresh=prepare,
    )
    assert receipt["status"] == expected
    assert receipt["trade_authorized"] is False
    if expected == "checkpoint_observed":
        assert elapsed[0] == 103
        assert receipt["bag_units"] == 20
    if expected == "quote_recheck_due":
        assert elapsed[0] == 106
    db.close()


def test_checkpoint_returns_only_current_same_claim_posting_step(tmp_path, monkeypatch):
    db = connect(tmp_path / "watch.sqlite3")
    state = {"station": "auction_house", "verified_station": "auction_house"}
    in_flight = {"queue_status": "running"}
    active = True
    receipt = {"status": "checkpoint_observed", "claim_id": "claim", "ticket": "ticket",
               "item": 123, "bag_units": 20, "observed_at": 100}
    posting_step = {
        "status": "ready", "action": "post_claim_output", "recheck_by": 110,
        "ids": {"claim_id": "claim", "ticket_key": "ticket", "item": 123},
        "limits": {"quantity": 20, "start_new_craft_authorized": False, "travel_authorized": False},
        "evidence": {"bags_observed_at": 100},
    }
    monkeypatch.setattr(craft_watch, "_strategy_active", lambda _: active)
    monkeypatch.setattr(craft_watch, "_session_state", lambda _: (tmp_path, state))
    monkeypatch.setattr(craft_watch, "session_in_flight_state", lambda _: in_flight)
    monkeypatch.setattr(craft_watch, "scheduler_task", lambda *_: None)
    monkeypatch.setattr(craft_watch, "next_decision", lambda *_, **__: posting_step)
    monkeypatch.setattr(craft_watch.time, "time", lambda: 101)

    def step(deadline=110):
        return craft_watch._checkpoint_posting_step(db, {}, tmp_path, receipt, deadline)

    assert step() == posting_step
    assert step(deadline=101) is None
    posting_step["ids"]["ticket_key"] = "other"
    assert step() is None
    posting_step["ids"]["ticket_key"] = "ticket"
    posting_step["evidence"]["bags_observed_at"] = 99
    assert step() is None
    posting_step["evidence"]["bags_observed_at"] = 100
    in_flight["native_trip_in_flight"] = True
    assert step() is None
    in_flight.clear()
    assert step() is None
    in_flight["queue_status"] = "running"
    posting_step.update(status="wait", action="capture_claim_checkpoint_after_queue",
                        reason_code="wallet_drift_unreconciled", blockers=["wallet_drift_unreconciled"])
    assert step() is None
    posting_step["after_queue_idle"] = {"requires_native_queue_idle": True}
    assert step() == posting_step
    receipt["status"] = "deadline_elapsed"
    assert step(deadline=101) == posting_step
    posting_step["status"] = "ready"
    posting_step["action"] = "post_claim_output"
    assert step(deadline=101) is None
    state["scan_in_flight"] = True
    assert step() is None
    state["scan_in_flight"] = False
    active = False
    assert step() is None
    db.close()


@pytest.mark.parametrize("event,expected_status,expected_action", [
    ("wallet_proof", "checkpoint_observed", "post_claim_output"),
    ("modern_owned", "checkpoint_observed", "post_claim_output"),
    ("cutoff", "quote_recheck_due", "capture_claim_checkpoint_after_queue"),
    ("unrelated_wallet", "checkpoint_observed", "capture_claim_checkpoint_after_queue"),
    ("owner_takeover", "owner_handoff", None),
])
def test_pending_listing_wait_uses_one_process_until_a_decision_changes(
    tmp_path, monkeypatch, event, expected_status, expected_action,
):
    db = connect(tmp_path / "wallet.sqlite3")
    clock = [110]
    reevaluations = []
    hold = {"action": "capture_claim_checkpoint_after_queue", "reason_code": "wallet_drift_unreconciled"}
    receipt = {"status": "checkpoint_observed", "claim_id": "claim", "ticket": "ticket",
               "item": 123, "bag_units": 20, "observed_at": 110}

    def bag(*_):
        cash = 998 if clock[0] > 110 and event == "unrelated_wallet" else 999
        sample = {
            "observed_at": clock[0], "wallet_copper": cash, "quantities": {123: 20},
            "faction": {"at": 105, "rows": [{"auctionID": 37, "item": 123, "status": 1, "quantity": 20}]},
        }
        if event == "modern_owned":
            sample["owned_checkpoint"] = {**sample["faction"], "at": clock[0]}
            sample["faction"] = {**sample["faction"], "at": 103}
        if clock[0] > 110 and event == "wallet_proof":
            sample["posting_wallet"] = {"changes": [(21, 105, 999)]}
        return sample

    def reevaluate(_, __, ___, updated, ____, **_options):
        reevaluations.append((clock[0], updated["status"]))
        if event in {"wallet_proof", "modern_owned"}:
            return {"action": "post_claim_output", "reason_code": "ready"}
        if event == "cutoff":
            return {"action": "capture_claim_checkpoint_after_queue", "reason_code": "claim_output_quote_recheck_due"}
        return hold

    def sleep(seconds):
        clock[0] += seconds

    monkeypatch.setattr(craft_watch, "passive_bag_stock", bag)
    monkeypatch.setattr(craft_watch, "_active_claim", lambda *_: True)
    monkeypatch.setattr(craft_watch, "_strategy_active", lambda _: event != "owner_takeover" or clock[0] == 110)
    monkeypatch.setattr(craft_watch, "_posting_queue_state", lambda _: {"queue_status": "running"})
    monkeypatch.setattr(craft_watch, "_checkpoint_posting_step", reevaluate)
    result, step = craft_watch.wait_for_posting_evidence(
        db, {}, tmp_path, receipt, hold, pending_post=(37, 999, 20), after=104, deadline=210,
        now=lambda: clock[0], sleep=sleep,
    )
    assert result["status"] == expected_status
    assert (step and step["action"]) == expected_action
    assert len(reevaluations) == (0 if event == "owner_takeover" else 1)
    assert clock[0] == (120 if event == "cutoff" else 115)


def test_queue_completion_watch_resumes_exact_observed_post_checkpoint(tmp_path, monkeypatch):
    from argparse import Namespace

    args = Namespace(claim_id="claim", ticket="ticket", minimum_bag_units=66, after=100,
                     deadline=210, prepare_quote_refresh=True, pending_post=None, queue_completion=[7, 0])
    checkpoint = craft_watch.watch_argv(
        "claim", "ticket", 20, 110, 210, prepare_quote_refresh=True,
        pending_post=(37, 999, 46), queue_completion=(7, 0),
    )
    receipt = {"schema": "wowquant.post_observe.v1", "status": "listing_observed",
               "trade_authorized": False, "claim_id": "claim", "ticket": "ticket",
               "listed_at": 110, "auction_id": 37, "wallet_copper": 999, "quantity": 46,
               "next_checkpoint_watch_argv": checkpoint}
    monkeypatch.setattr(craft_watch, "_session_state", lambda _: (tmp_path, {"pending_post": receipt}))
    monkeypatch.setattr(craft_watch, "_posting_queue_state", lambda _: {"queue_status": "running"})

    assert craft_watch._resume_observed_post_watch(tmp_path, args) == checkpoint[2:]
    receipt["next_checkpoint_watch_argv"] = [*checkpoint[:-1], "5"]
    assert craft_watch._resume_observed_post_watch(tmp_path, args) is None


def test_exact_planned_input_remainder_wakes_a_sub_stack_tail(tmp_path, monkeypatch):
    db = connect(tmp_path / "watch.sqlite3")
    cfg = {"character": "Test-?", "house": 1}
    with db:
        db.execute("INSERT INTO craft_execution_claims VALUES (?,?,?,?,?,?,?)",
                   ("claim", "Test-?", 1, 95, "ticket", 99, None))
        save_craft_claim_orders(db, "claim", [{
            "ticket_key": "ticket", "item": 123, "name": "Output", "target_output_units": 40,
            "owned_output_units": 0, "craft_batches": 40, "craft_output_units": 40,
            "inventory_observed_at": 98, "baseline_bag_output_units": 0,
        }])
    clock = [100]

    def sleep(seconds):
        clock[0] += seconds

    def bag(*_):
        return {"observed_at": clock[0], "quantities": {123: 4, 55: 29 if clock[0] > 100 else 30}}

    monkeypatch.setattr(craft_watch, "passive_bag_stock", bag)
    receipt = craft_watch.wait_for_checkpoint(
        db, cfg, "claim", "ticket", 20, 100, 160, strategy_active=lambda: True,
        queue_completion=(55, 29), now=lambda: clock[0], sleep=sleep,
    )
    assert receipt["status"] == "queue_target_observed"
    assert receipt["observed_at"] == 103
    assert receipt["bag_units"] == 4
    assert receipt["trade_authorized"] is False


def _make_wallet_hold_step(claim_id, *, cash=246_616, observed_at=1_796_614_250):
    return {
        "schema": "wowquant.executor_decision.v1",
        "as_of": observed_at,
        "character": "Steve-?",
        "house": 111,
        "station": "auction_house",
        "workflow": "in_flight",
        "canary": "always_on",
        "canary_enabled": True,
        "status": "wait",
        "action": "capture_claim_checkpoint_after_queue",
        "reason_code": "wallet_drift_unreconciled",
        "reason": "At native queue idle, refresh My Auctions and reconcile the live wallet and ledger.",
        "decision_key": "in_flight:capture_claim_checkpoint_after_queue:0000000000000000",
        "station_target": None,
        "navigate_argv": None,
        "command_argv": None,
        "game_command": None,
        "recheck_at": observed_at + 60,
        "recheck_by": None,
        "ids": {"claim_id": claim_id},
        "limits": {
            "start_new_craft_authorized": False,
            "travel_authorized": False,
            "trading_authorized": False,
        },
        "evidence": {
            "report_ts": 1_796_614_095,
            "bags_observed_at": observed_at,
            "bags_fingerprint": "fp",
            "saved_bags_observed_at": 1_796_614_135,
            "wallet_observed_at": 1_796_614_190,
            "spendable_cash_copper": cash,
            "pending_receivables_copper": 0,
            "mailbox_observed_at": 1_796_614_135,
            "owned_auctions_observed_at": 1_796_614_135,
            "book_observed_at": 1_796_614_145,
            "funding_blockers": [],
        },
        "blockers": ["wallet_drift_unreconciled"],
        "unsupported_branch": None,
        "fallback_to_legacy": False,
        "event": {
            "event_schema": "wowquant.executor_decision_event.v1",
            "event_type": "decision_wait",
            "workflow": "in_flight",
            "canary": "always_on",
            "canary_enabled": True,
            "status": "wait",
            "action": "capture_claim_checkpoint_after_queue",
            "reason_code": "wallet_drift_unreconciled",
            "decision_key": "in_flight:capture_claim_checkpoint_after_queue:0000000000000000",
            "legacy_task_kind": "continue_claim",
            "fallback_to_legacy": False,
            "unsupported_branch": None,
            "as_of": observed_at,
        },
        "after_queue_idle": {
            "requires_native_queue_idle": True,
            "game_command": "/wqcheckpoint",
            "command_argv": ["./wowq", "collect", "--receipt", "--station", "auction_house"],
        },
    }


def _seed_watch_env(tmp_path, *, claim_id="4edbd483f5cb4a5a8c2f888d7236ebe1",
                    ticket="craft:2581:3275", item=2581, released_at=None,
                    queue_status="running", owner_control=False):
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    db = connect(data / "research.sqlite3")
    with db:
        db.execute(
            "INSERT INTO craft_execution_claims VALUES (?,?,?,?,?,?,?)",
            (claim_id, "Steve-?", 111, 1_796_614_095, ticket, 1_796_614_145, released_at),
        )
        save_craft_claim_orders(db, claim_id, [{
            "ticket_key": ticket, "item": item, "name": "Heavy Linen Bandage",
            "target_output_units": 67, "owned_output_units": 0,
            "craft_batches": 67, "craft_output_units": 67,
            "inventory_observed_at": 1_796_614_135, "baseline_bag_output_units": 0,
        }])
    sessions = data / "trading-sessions"
    session = sessions / "active"
    session.mkdir(parents=True, exist_ok=True)
    (sessions / "current-executor-session.json").write_text(json.dumps({"session": str(session)}))
    (session / "manual-queue.json").write_text(json.dumps({"tasks": []}))
    state = {
        "station": "auction_house", "verified_station": "auction_house",
        "queue_status": queue_status, "manual_queue_path": "manual-queue.json",
    }
    if owner_control:
        state["owner_control"] = True
    (session / "EXECUTOR_STATE.json").write_text(json.dumps(state))
    return db, sessions


def _incident_observed_post(claim_id="4edbd483f5cb4a5a8c2f888d7236ebe1",
                            ticket="craft:2581:3275", item=2581, **overrides):
    fields = {
        "claim_id": claim_id,
        "ticket": ticket,
        "item": item,
        "auction_id": 392799078,
        "quantity": 20,
        "unit_price_copper": 107,
        "listed_at": 1_796_614_241,
        "after": 1_796_614_195,
        "wallet_before": 246_616,
        "wallet_after": 246_615,
    }
    fields.update(overrides)
    if "command_argv" not in fields:
        fields["command_argv"] = tuple(craft_watch.live_post_collect_argv(
            fields["after"], fields["auction_id"], fields["item"], fields["quantity"],
            fields["unit_price_copper"], fields["listed_at"],
            fields["wallet_before"], fields["wallet_after"],
        ))
    return craft_watch.ObservedLivePost(**fields)


def test_verified_live_post_collection_guards_and_fallbacks(tmp_path, monkeypatch):
    from argparse import Namespace

    claim_id = "4edbd483f5cb4a5a8c2f888d7236ebe1"
    ticket = "craft:2581:3275"
    item = 2581
    listed_at = 1_796_614_241
    now_ts = listed_at + 9
    deadline = 1_796_615_100
    db, sessions = _seed_watch_env(tmp_path, claim_id=claim_id, ticket=ticket, item=item)
    cfg = {"character": "Steve-?", "house": 111, "max_depth_age_minutes": 15, **LIVE_POSTING_FLAGS}
    base_args = Namespace(
        claim_id=claim_id, ticket=ticket, minimum_bag_units=20,
        after=listed_at, deadline=deadline, prepare_quote_refresh=True,
        pending_post=[392799078, 246_615, 20], queue_completion=[2589, 0],
    )
    base_result = {
        "schema": "wowquant.craft_watch.v1", "status": "checkpoint_observed",
        "claim_id": claim_id, "ticket": ticket, "trade_authorized": False,
        "item": item, "observed_at": now_ts, "bag_units": 20,
    }
    base_step = _make_wallet_hold_step(claim_id, observed_at=now_ts)
    base_post = _incident_observed_post(claim_id=claim_id, ticket=ticket, item=item)
    base_bag = {
        "observed_at": now_ts, "wallet_copper": 246_615, "quantities": {item: 20},
        "faction": {"at": listed_at + 1, "rows": [{
            "auctionID": 392799078, "item": item, "quantity": 20, "status": 0,
            "unit_price_copper": 107, "expires_at": listed_at + 24 * 3600,
        }]},
        "posting_wallet": {
            "changes": [(10, 1_796_614_190, 246_616), (11, listed_at, 246_615)],
            "created": {392799078: listed_at},
        },
    }
    bag_box = [base_bag]
    handoff = [None]
    monkeypatch.setattr(craft_watch, "passive_bag_stock", lambda *_, **__: bag_box[0])
    monkeypatch.setattr(craft_watch, "scheduler_task", lambda *_: handoff[0])

    def evaluate(*, post=base_post, args=base_args, result=base_result, step=base_step,
                 use_cfg=cfg, use_deadline=deadline, at=now_ts):
        return craft_watch._verified_live_post_collection_step(
            db, use_cfg, sessions, args, result, step, post, use_deadline, now=lambda: at,
        )

    # Active snapshot, partial fill, and journal-only corroboration are all eligible.
    upgraded = evaluate()
    assert upgraded is not None
    assert upgraded["status"] == "ready"
    assert upgraded["action"] == "collect_observed_live_post"
    assert upgraded["game_command"] == "/wqcheckpoint"
    assert upgraded["command_argv"] == list(base_post.command_argv)
    assert upgraded["limits"]["requires_native_queue_idle"] is False
    assert upgraded["limits"]["preserve_running_queue"] is True
    assert upgraded["limits"]["trading_authorized"] is False
    assert "after_queue_idle" not in upgraded

    bag_box[0] = {
        **base_bag,
        "faction": {"at": listed_at + 1, "rows": [
            {"auctionID": 392799078, "item": item, "quantity": 12, "status": 0, "unit_price_copper": 107},
            {"auctionID": 392799078, "item": item, "quantity": 8, "status": 1, "unit_price_copper": 107},
        ]},
    }
    assert evaluate()["command_argv"] == list(base_post.command_argv)

    bag_box[0] = {
        **base_bag,
        "faction": {"at": listed_at - 10, "rows": []},
        "auction_journal": {"stamp": now_ts, "events": [
            {"kind": "created_signal", "auctionID": 392799078, "at": listed_at},
            {"kind": "appeared", "auctionID": 392799078, "at": listed_at + 1,
             "item": item, "unitPrice": 107, "quantity": 20, "status": 0},
        ]},
    }
    assert evaluate()["game_command"] == "/wqcheckpoint"
    bag_box[0] = base_bag

    # Ineligible standalone, disabled live posting, wrong claim/ticket, stale, non-wallet, or mismatched evidence.
    assert evaluate(post=None) is None
    assert evaluate(use_cfg={**cfg, "executor_live_ledger_enabled": False}) is None
    assert evaluate(post=_incident_observed_post(claim_id="other-claim")) is None
    assert evaluate(post=_incident_observed_post(ticket="craft:2581:9999")) is None
    assert evaluate(post=_incident_observed_post(wallet_before=246_615, wallet_after=246_615)) is None
    assert evaluate(post=_incident_observed_post(command_argv=("./wowq", "collect"))) is None
    assert evaluate(args=Namespace(**{**vars(base_args), "pending_post": [392799079, 246_615, 20]})) is None
    assert evaluate(at=deadline) is None
    assert evaluate(use_deadline=deadline - 1) is None
    assert evaluate(result={**base_result, "status": "quote_recheck_due"}) is None
    assert evaluate(step={**base_step, "status": "ready", "action": "post_claim_output"}) is None
    assert evaluate(step={**base_step, "reason_code": "claim_output_quote_recheck_due"}) is None

    bag_box[0] = {**base_bag, "wallet_copper": 246_614}
    assert evaluate() is None
    # The read-only followup must still offer capture when the second sample
    # lacks auction records. The collector independently verifies them on import.
    bag_box[0] = {"observed_at": now_ts, "wallet_copper": 246_615}
    assert evaluate()["command_argv"] == list(base_post.command_argv)
    bag_box[0] = base_bag

    handoff[0] = {"kind": "owner_control"}
    assert evaluate() is None
    handoff[0] = None

    with db:
        db.execute("UPDATE craft_execution_claims SET released_at=? WHERE id=?", (now_ts, claim_id))
    assert evaluate() is None
    db.close()


def test_standalone_watcher_keeps_idle_fallback_and_waits_for_posting_evidence(tmp_path, monkeypatch, capsys):
    claim_id = "4edbd483f5cb4a5a8c2f888d7236ebe1"
    ticket = "craft:2581:3275"
    item = 2581
    listed_at = 1_796_614_241
    deadline = listed_at + 120
    db, _ = _seed_watch_env(tmp_path, claim_id=claim_id, ticket=ticket, item=item)
    db.close()

    cfg = {"character": "Steve-?", "house": 111, "max_depth_age_minutes": 15, **LIVE_POSTING_FLAGS}
    clock = [listed_at + 5]
    hold = _make_wallet_hold_step(claim_id, observed_at=listed_at + 5)

    def bag(_db, _cfg, now, **_kwargs):
        return {
            "observed_at": now, "wallet_copper": 246_615, "quantities": {item: 20},
            "faction": {"at": listed_at + 1, "rows": [{
                "auctionID": 392799078, "item": item, "quantity": 20, "status": 0,
                "unit_price_copper": 107, "expires_at": listed_at + 24 * 3600,
            }]},
        }

    def tick(seconds):
        clock[0] += seconds

    monkeypatch.setattr(craft_watch, "ROOT", tmp_path)
    monkeypatch.setattr(craft_watch, "config", lambda: cfg)
    monkeypatch.setattr(craft_watch, "passive_bag_stock", bag)
    monkeypatch.setattr(craft_watch, "scheduler_task", lambda *_: None)
    monkeypatch.setattr(craft_watch, "next_decision", lambda *_, **__: dict(hold))
    monkeypatch.setattr(craft_watch, "refresh_on_release", lambda *_: None)
    monkeypatch.setattr(craft_watch.time, "time", lambda: clock[0])
    monkeypatch.setattr(craft_watch.time, "sleep", tick)

    craft_watch.main([
        "--claim-id", claim_id, "--ticket", ticket, "--minimum-bag-units", "20",
        "--after", str(listed_at), "--deadline", str(deadline),
        "--prepare-quote-refresh", "--pending-post", "392799078", "246615", "20",
    ])
    output = json.loads(capsys.readouterr().out)
    assert output["status"] == "quote_recheck_due"
    assert output["trade_authorized"] is False
    assert clock[0] == deadline - craft_watch.CLAIM_QUOTE_REFRESH_LEAD_SECONDS
    assert output["next_step"]["action"] == "capture_claim_checkpoint_after_queue"
    assert output["next_step"]["after_queue_idle"]["requires_native_queue_idle"] is True


@pytest.mark.parametrize("scenario", ["owner_handoff", "claim_changed", "nonwallet_post", "stale_quote"])
def test_follow_watch_respects_owner_claim_stale_and_nonwallet_steps(
    tmp_path, monkeypatch, capsys, scenario,
):
    claim_id = "4edbd483f5cb4a5a8c2f888d7236ebe1"
    ticket = "craft:2581:3275"
    item = 2581
    listed_at = 1_796_614_241
    deadline = listed_at + 200
    db, _ = _seed_watch_env(
        tmp_path, claim_id=claim_id, ticket=ticket, item=item,
        released_at=listed_at + 2 if scenario == "claim_changed" else None,
        owner_control=(scenario == "owner_handoff"),
    )
    db.close()

    cfg = {"character": "Steve-?", "house": 111, "max_depth_age_minutes": 15, **LIVE_POSTING_FLAGS}
    now_ts = (deadline - craft_watch.CLAIM_QUOTE_REFRESH_LEAD_SECONDS
              if scenario == "stale_quote" else listed_at + 6)
    bag = {
        "observed_at": now_ts, "wallet_copper": 246_615, "quantities": {item: 20},
        "faction": {"at": listed_at + 1, "rows": [{
            "auctionID": 392799078, "item": item, "quantity": 20, "status": 0,
            "unit_price_copper": 107, "expires_at": listed_at + 24 * 3600,
        }]},
    }
    if scenario == "nonwallet_post":
        step_reply = {
            "status": "ready", "action": "post_claim_output",
            "reason_code": "claim_output_ready_to_post", "recheck_by": deadline,
            "ids": {"claim_id": claim_id, "ticket_key": ticket, "item": item},
            "limits": {"quantity": 20, "start_new_craft_authorized": False, "travel_authorized": False},
            "evidence": {"bags_observed_at": now_ts},
        }
    else:
        step_reply = {
            **_make_wallet_hold_step(claim_id, observed_at=now_ts),
            "reason_code": "claim_output_quote_recheck_due",
        }

    monkeypatch.setattr(craft_watch, "ROOT", tmp_path)
    monkeypatch.setattr(craft_watch, "config", lambda: cfg)
    monkeypatch.setattr(craft_watch, "passive_bag_stock", lambda *_, **__: bag)
    monkeypatch.setattr(craft_watch, "scheduler_task", lambda *_: None)
    monkeypatch.setattr(craft_watch, "next_decision", lambda *_, **__: dict(step_reply))
    monkeypatch.setattr(craft_watch, "refresh_on_release", lambda *_: None)
    monkeypatch.setattr(craft_watch.time, "time", lambda: now_ts)
    monkeypatch.setattr(craft_watch.time, "sleep", lambda _: None)

    craft_watch.main(
        [
            "--claim-id", claim_id, "--ticket", ticket, "--minimum-bag-units", "20",
            "--after", str(listed_at), "--deadline", str(deadline),
            "--prepare-quote-refresh", "--pending-post", "392799078", "246615", "20",
        ],
        observed_post=_incident_observed_post(claim_id=claim_id, ticket=ticket, item=item),
    )
    output = json.loads(capsys.readouterr().out)
    assert output["trade_authorized"] is False
    if scenario in ("owner_handoff", "claim_changed"):
        assert output["status"] == scenario
        assert "next_step" not in output
    elif scenario == "nonwallet_post":
        assert output["status"] == "checkpoint_observed"
        assert output["next_step"]["action"] == "post_claim_output"
    else:
        assert output["status"] == "quote_recheck_due"
        assert output["next_step"]["action"] == "capture_claim_checkpoint_after_queue"
        assert output["next_step"]["reason_code"] == "claim_output_quote_recheck_due"
        assert output["next_step"]["after_queue_idle"]["requires_native_queue_idle"] is True
