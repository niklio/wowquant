import json
import sqlite3
from types import SimpleNamespace

import pytest

from wowquant import post_observe
from wowquant.craft_execution import _parse_wq1_faction
from wowquant.post_observe import matching_auction


LIVE_POSTING_FLAGS = {
    "executor_live_owned_enabled": True, "executor_live_bags_enabled": True,
    "executor_live_ledger_enabled": True, "executor_live_auction_journal_enabled": True,
}


def test_unresolved_idle_listing_requests_live_capture_without_reposting():
    args = SimpleNamespace(after=10, next_watch_units=None)
    followup = post_observe._reconcile_followup(args, LIVE_POSTING_FLAGS, pending=(88, 11))
    assert followup["duplicate_post_authorized"] is False
    assert followup["requires_idle_collection"] is True
    assert followup["game_command"] == "/wqcheckpoint"
    assert followup["collect_argv"] == [
        "./wowq", "collect", "--receipt", "--station", "auction_house",
        "--live-owned-after", "11", "--live-ledger-after", "11",
    ]


def test_passive_listing_requires_exact_single_lot_and_current_wallet():
    def observe(rows, *, wallet=149_137, captured=1_796_566_913):
        packet = f"WQ1|Steve|?|111|faction|1796566877|{rows}"
        faction = _parse_wq1_faction(packet, "Steve-?", 111, captured)
        return matching_auction(
            {"observed_at": captured, "wallet_copper": wallet, "faction": faction},
            item=3478, quantity=20, unit_price=223, hours=24, after=1_796_566_838,
            before_cash=149_257, deposit_cap=120,
        )

    active = "3478,20,0,223,4460,1796653276,381309205"
    assert observe(active) == {
        "status": "listing_observed", "auction_id": 381309205, "item": 3478, "quantity": 20,
        "unit_price_copper": 223, "listing_hours": 24, "listed_at": 1_796_566_876,
        "auction_observed_at": 1_796_566_877, "wallet_observed_at": 1_796_566_913,
        "wallet_copper": 149_137, "wallet_debit_copper": 120,
    }
    assert observe(active.replace("1796653276", "1796653200")) is None
    assert observe(active, wallet=149_136) is None
    assert observe(active, captured=1_796_566_876) is None
    assert observe(f"{active};{active.replace('381309205', '381309206')}") == {"status": "ambiguous_listing"}

    reduced = active.replace("3478,20,0,223,4460", "3478,12,0,223,2676")
    settled = "3478,8,1,223,1784,1796570476,381309205"
    assert observe(f"{reduced};{settled}")["quantity"] == 20
    assert observe(f"{active};{settled.replace('223', '225')}") is None


def test_fully_sold_listing_uses_creation_signal_and_consecutive_wallet_debit():
    now = 1_796_566_920
    after = now - 60
    rows = [
        {"item": 3478, "quantity": quantity, "status": 1, "auctionID": 381309205,
         "unit_price_copper": 223, "expires_at": now + 3600 + quantity}
        for quantity in (3, 17)
    ]
    wallet = {"changes": [(8, after - 1, 149257), (9, after + 2, 149137)],
              "created": {381309205: after + 2}}
    bag = {"observed_at": now, "wallet_copper": 149137,
           "faction": {"at": now - 1, "rows": rows}, "posting_wallet": wallet}

    def observe(sample):
        return matching_auction(sample, item=3478, quantity=20, unit_price=223, hours=24,
                                after=after, before_cash=149257, deposit_cap=120)

    assert observe(bag) == {
        "status": "listing_observed", "auction_id": 381309205, "item": 3478, "quantity": 20,
        "unit_price_copper": 223, "listing_hours": None, "requested_listing_hours": 24,
        "sold_units": 20, "listed_at": after + 2, "auction_observed_at": now - 1,
        "wallet_observed_at": now, "wallet_copper": 149137, "wallet_debit_copper": 120,
    }
    assert observe({**bag, "posting_wallet": None}) is None
    assert observe({**bag, "posting_wallet": {**wallet, "created": {381309206: after + 2}}}) is None
    assert observe({**bag, "posting_wallet": {**wallet, "created": {
        381309205: after + 2, 381309206: after + 2,
    }}}) is None
    assert observe({**bag, "posting_wallet": {**wallet, "changes": [
        (7, after - 1, 149257), (9, after + 2, 149137),
    ]}}) is None
    assert observe({**bag, "faction": {**bag["faction"], "rows": rows[:1]}}) is None


@pytest.mark.parametrize("signal, capture_after, quote_cutoff, elapsed, status", [
    (True, 70, 200, 70, "listing_observed"),
    (True, 95, 200, 90, "listing_not_observed"),
    (False, 70, 200, 20, "listing_not_observed"),
    (True, 70, 43, 43, "listing_not_observed"),
])
def test_combined_observer_waits_for_delayed_capture_only_with_creation_proof(
    tmp_path, monkeypatch, capsys, signal, capture_after, quote_cutoff, elapsed, status,
):
    data = tmp_path / "data"
    data.mkdir()
    with sqlite3.connect(data / "research.sqlite3") as db:
        db.execute("CREATE TABLE craft_execution_claims (id TEXT, character TEXT, house INTEGER, released_at INTEGER)")
        db.execute("INSERT INTO craft_execution_claims VALUES ('claim','Steve-?',111,NULL)")

    start = 1_796_566_900
    clock = [0]
    following = []
    row = {"auctionID": 37, "item": 3478, "quantity": 20, "status": 1,
           "unit_price_copper": 223, "expires_at": start + 3602}

    def bags(*_):
        now = start + clock[0]
        faction = {"at": now, "rows": [row]} if clock[0] >= capture_after else {"at": start - 1, "rows": []}
        return {"observed_at": now, "wallet_copper": 149256, "faction": faction,
                "posting_wallet": {"changes": [(1, start - 3, 149257), (2, start, 149256)],
                                   "created": {37: start} if signal else {}}}

    monkeypatch.setattr(post_observe, "ROOT", tmp_path)
    monkeypatch.setattr(post_observe, "config", lambda: {"character": "Steve-?", "house": 111})
    monkeypatch.setattr(post_observe, "craft_claim_orders", lambda *_: {"ticket": {
        "item": 3478, "target_output_units": 50,
    }})
    monkeypatch.setattr(post_observe, "_strategy_active", lambda _: True)
    monkeypatch.setattr(post_observe, "passive_bag_stock", bags)
    monkeypatch.setattr(post_observe, "watch_checkpoint", following.append)
    monkeypatch.setattr(post_observe.time, "time", lambda: start + clock[0])
    monkeypatch.setattr(post_observe.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(post_observe.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    post_observe.main([
        "--claim-id", "claim", "--ticket", "ticket", "--quantity", "20", "--unit-price", "223",
        "--hours", "24", "--after", str(start), "--wallet-before", "149257", "--deposit-cap", "20",
        "--next-watch-units", "20", "--next-watch-deadline",
        str(start + quote_cutoff + post_observe.CLAIM_QUOTE_REFRESH_LEAD_SECONDS),
        "--follow-watch", "--next-watch-prepare-quote-refresh",
    ])
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == status
    assert clock[0] == elapsed
    if status == "listing_observed":
        assert receipt["sold_units"] == 20
        assert following == [receipt["next_checkpoint_watch_argv"][2:]]
    else:
        assert following == []
        assert receipt.get("created_signal") == ({"auction_id": 37, "at": start} if signal else None)


@pytest.mark.parametrize("sold", [False, True])
@pytest.mark.parametrize("within_decision", [False, True])
@pytest.mark.parametrize("collection", ["legacy", "live_missing", "live_collected"])
def test_owned_post_observes_one_listing_in_its_decision_window(
    tmp_path, monkeypatch, capsys, sold, within_decision, collection,
):
    from wowquant import __main__ as cli

    data = tmp_path / "data"
    data.mkdir()
    with sqlite3.connect(data / "research.sqlite3"):
        pass
    start = 1_796_588_640
    expiry = start + 20
    posted_at = expiry - int(within_decision)
    bag = {
        "observed_at": posted_at + 1,
        "wallet_copper": 166178,
        "faction": {"at": posted_at, "rows": [{
            "auctionID": 712, "item": 279968, "status": int(sold), "quantity": 20,
            "unit_price_copper": 73, "expires_at": None if sold else posted_at + 24 * 3600,
        }]},
        "posting_wallet": {"changes": [(1, start - 1, 166179), (2, posted_at, 166178)],
                           "created": {712: posted_at}},
    }
    monkeypatch.setattr(post_observe, "ROOT", tmp_path)
    cfg = {} if collection == "legacy" else {
        "executor_live_owned_enabled": True, "executor_live_bags_enabled": True,
        "executor_live_ledger_enabled": True, "executor_live_auction_journal_enabled": True,
    }
    monkeypatch.setattr(post_observe, "config", lambda: cfg)
    monkeypatch.setattr(post_observe, "_strategy_active", lambda _: True)
    monkeypatch.setattr(post_observe, "passive_bag_stock", lambda *_: bag)
    calls = []
    retry = [
        "./wowq", "collect", "--receipt", "--station", "auction_house",
        "--live-post-after", str(start), "--confirm-post", "712", "279968", "20", "73",
        str(posted_at), "166179", "166178",
    ]
    next_step = {"action": "wait"}

    def commit(request, supplied_cfg, *, evidence_wait_seconds):
        calls.append(request.confirm_post)
        assert request.live_post_after == start
        assert supplied_cfg is cfg and evidence_wait_seconds == post_observe.POST_COLLECTION_WAIT_SECONDS
        if collection == "live_collected":
            return {"status": "collected", "next_step": next_step, "live_post": {"auction_id": 712},
                    "recheck_argv": ["./wowq", "next-decision", "--station", "auction_house"]}
        return {"status": "live_ledger_unavailable", "next_step": None, "recheck_argv": retry,
                "recheck_game_command": "/wqcheckpoint ledger"}

    monkeypatch.setattr(cli, "live_post_receipt", commit)
    post_observe.main([
        "--item", "279968", "--quantity", "20", "--unit-price", "73", "--hours", "24",
        "--after", str(start), "--before", str(expiry), "--wallet-before", "166179",
        "--deposit-cap", "20", "--wait-seconds", "0",
        *(["--collect-live"] if collection != "legacy" else []),
    ])
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["trade_authorized"] is False
    if within_decision:
        assert receipt["status"] == "listing_observed"
        assert receipt["auction_id"] == 712
        assert receipt["wallet_debit_copper"] == 1
        if collection == "legacy":
            assert receipt["save_game_command"] == "/reload"
            assert receipt["command_argv"] == ["./wowq", "collect", "--receipt", "--station", "auction_house"]
            assert not calls
        else:
            assert calls == [(712, 279968, 20, 73, posted_at, 166179, 166178)]
            assert "save_game_command" not in receipt
            if collection == "live_collected":
                assert receipt["next_step"] == next_step
                assert receipt["live_collection"]["live_post"]["auction_id"] == 712
                assert "command_argv" not in receipt
            else:
                assert receipt["live_collection"]["status"] == "live_ledger_unavailable"
                assert receipt["command_argv"] == retry
                assert receipt["recheck_game_command"] == "/wqcheckpoint ledger"
    else:
        assert receipt["status"] == "listing_not_observed"
        assert "created_signal" not in receipt
        assert "command_argv" not in receipt
        assert not calls


@pytest.mark.parametrize("mode", ["explicit", "pending_exact", "pending_different", "pending_in_flight"])
def test_idle_funded_observer_collects_under_its_claim_identity(tmp_path, monkeypatch, capsys, mode):
    from wowquant import __main__ as cli

    path = tmp_path / "data/research.sqlite3"
    path.parent.mkdir()
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE craft_execution_claims (id, character, house, released_at)")
        db.execute("INSERT INTO craft_execution_claims VALUES ('claim', 'Steve-?', 111, NULL)")
    cfg = {
        "character": "Steve-?", "house": 111, "executor_live_owned_enabled": True,
        "executor_live_bags_enabled": True, "executor_live_ledger_enabled": True,
        "executor_live_auction_journal_enabled": True,
    }
    sessions = tmp_path / "data/trading-sessions"
    session = sessions / "active"
    session.mkdir(parents=True)
    (sessions / "current-executor-session.json").write_text(json.dumps({"session": str(session)}))
    pending = {"claim_id": "claim", "ticket_key": "ticket", "item": 7966, "quantity": 5,
               "price": 715 if mode == "pending_different" else 714, "hours": 8,
               "wallet_before": 100, "wallet_after": 99, "at": 26}
    (session / "EXECUTOR_STATE.json").write_text(json.dumps({
        "station": "auction_house", "verified_station": "auction_house",
        "queue_status": "running" if mode == "pending_in_flight" else "idle", "pending_post": pending,
    }))
    monkeypatch.setattr(post_observe, "ROOT", tmp_path)
    monkeypatch.setattr(post_observe, "config", lambda: cfg)
    monkeypatch.setattr(post_observe, "_strategy_active", lambda _: True)
    monkeypatch.setattr(post_observe, "craft_claim_orders", lambda *_: {"ticket": {"item": 7966, "target_output_units": 5}})
    monkeypatch.setattr(post_observe, "passive_bag_stock", lambda *_: {})
    monkeypatch.setattr(post_observe, "matching_auction", lambda *_, **_kw: {
        "status": "listing_observed", "auction_id": 1, "item": 7966, "quantity": 5,
        "unit_price_copper": 714, "listed_at": 25, "wallet_copper": 99,
    })

    def collect(evidence, supplied_cfg, *, evidence_wait_seconds, expected_claim):
        assert mode in ("explicit", "pending_exact")
        assert evidence.confirm_post == (1, 7966, 5, 714, 25, 100, 99)
        assert expected_claim == ("claim", "ticket") and supplied_cfg is cfg
        return {"status": "collected", "live_post": {"auction_id": 1},
                "next_step": {"action": "inspect_mailbox"}, "recheck_argv": ["recheck"]}

    monkeypatch.setattr(cli, "live_post_receipt", collect)
    post_observe.main([
        "--claim-id", "claim", "--ticket", "ticket", "--quantity", "5",
        "--unit-price", "714", "--hours", "8", "--after", "20", "--wallet-before", "100",
        "--deposit-cap", "2", "--wait-seconds", "0",
        *(["--collect-live"] if mode == "explicit" else []),
    ])
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "listing_observed"
    if mode in ("explicit", "pending_exact"):
        assert result["live_collection"]["live_post"] == {"auction_id": 1}
        assert result["next_step"]["action"] == "inspect_mailbox"
        assert "command_argv" not in result
    else:
        assert "live_collection" not in result
        assert "--confirm-post" in result["command_argv"]


@pytest.mark.parametrize("follow_watch", [False, True])
@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize(("observed", "next_deadline", "prepare", "next_watch"), [
    (None, 1796566900, False, False),
    ("listing_observed", 1796566900, False, True),
    ("listing_observed", 1796566900, True, True),
    ("listing_observed", 1796566880, False, False),
    ("ambiguous_listing", 1796566900, False, False),
])
def test_zero_wait_takes_one_sample_and_restarts_watch_only_on_proof(
    tmp_path, monkeypatch, capsys, observed, next_deadline, prepare, next_watch, follow_watch, live,
):
    data = tmp_path / "data"
    data.mkdir()
    db = sqlite3.connect(data / "research.sqlite3")
    with db:
        db.execute("CREATE TABLE craft_execution_claims (id TEXT, character TEXT, house INTEGER, released_at INTEGER)")
        db.execute("INSERT INTO craft_execution_claims VALUES ('claim','Steve-?',111,NULL)")
    db.close()

    samples = []
    following = []

    def watch(argv, *, observed_post=None):
        following.append(argv)
        print(json.dumps({"schema": "wowquant.craft_watch.v1", "status": "checkpoint_observed"}))

    def read_bags(*_):
        samples.append(True)
        return None

    active = None if observed is None else {
        "status": observed, "listed_at": 1796566876, "auction_id": 37,
        "wallet_debit_copper": 1, "wallet_copper": 149256, "quantity": 20,
    }
    monkeypatch.setattr(post_observe, "ROOT", tmp_path)
    monkeypatch.setattr(post_observe, "config", lambda: {
        "character": "Steve-?", "house": 111, **(LIVE_POSTING_FLAGS if live else {}),
    })
    monkeypatch.setattr(post_observe, "craft_claim_orders", lambda *_: {"ticket": {
        "item": 3478, "target_output_units": 20,
    }})
    monkeypatch.setattr(post_observe, "_strategy_active", lambda _: True)
    monkeypatch.setattr(post_observe, "passive_bag_stock", read_bags)
    monkeypatch.setattr(post_observe, "matching_auction", lambda *_, **__: active)
    monkeypatch.setattr(post_observe, "watch_checkpoint", watch)
    monkeypatch.setattr(post_observe.time, "time", lambda: 1796566888)
    post_observe.main([
        "--claim-id", "claim", "--ticket", "ticket", "--quantity", "20", "--unit-price", "223",
        "--hours", "24", "--after", "1796566838", "--wallet-before", "149257", "--deposit-cap", "120",
        "--next-watch-units", "14", "--next-watch-deadline", str(next_deadline),
        "--wait-seconds", "0",
        *(["--next-watch-prepare-quote-refresh"] if prepare else []),
        *(["--follow-watch", "--next-watch-queue-completion", "1002", "7"] if follow_watch else []),
    ])
    assert samples == [True]
    receipt, *checkpoints = map(json.loads, capsys.readouterr().out.splitlines())
    assert receipt["status"] == (observed or "listing_not_observed")
    assert receipt["trade_authorized"] is False
    if next_watch:
        assert receipt["next_checkpoint_watch_argv"] == [
            "./wowq", "craft-watch", "--claim-id", "claim", "--ticket", "ticket",
            "--minimum-bag-units", "14", "--after", "1796566876", "--deadline", str(next_deadline),
            *(["--prepare-quote-refresh", "--pending-post", "37", "149256", "20"] if prepare else []),
            *(["--queue-completion", "1002", "7"] if follow_watch else []),
        ]
    else:
        assert "next_checkpoint_watch_argv" not in receipt
    assert "command_argv" not in receipt
    if live and observed == "listing_observed":
        assert receipt["live_post_collect_argv"] == [
            "./wowq", "collect", "--receipt", "--station", "auction_house",
            "--live-post-after", "1796566838", "--confirm-post",
            "37", "3478", "20", "223", "1796566876", "149257", "149256",
        ]
    else:
        assert "live_post_collect_argv" not in receipt
    if live and not next_watch:
        followup = receipt["reconcile_followup"]
        assert followup["preserve_running_queue"] is True
        assert followup["duplicate_post_authorized"] is False
        assert "collect_argv" not in followup
        checkpoint = followup["after_queue_idle"]
        assert checkpoint["requires_native_queue_idle"] is True
        assert checkpoint["game_command"] == "/wqcheckpoint"
        bound = "1796566876" if observed == "listing_observed" else "1796566888"
        assert checkpoint["record_idle_and_collect_argv"] == [
            "./wowq", "collect", "--receipt", "--station", "auction_house",
            "--native-idle-claim", "claim", "--live-bags-after", bound, "--live-ledger-after", bound,
            "--record-native-idle-at", "VERIFIED_IDLE_EPOCH",
        ]
    if follow_watch and next_watch:
        assert following == [receipt["next_checkpoint_watch_argv"][2:]]
        assert checkpoints == [{"schema": "wowquant.craft_watch.v1", "status": "checkpoint_observed"}]
    else:
        assert following == checkpoints == []


@pytest.mark.parametrize("evidence, expected_status, elapsed", [
    ("unchanged", "submission_rejected", 4),
    ("one_frame", "listing_not_observed", 20),
    ("creation", "listing_not_observed", 20),
    ("wallet_revision", "listing_not_observed", 20),
    ("missing_units", "listing_not_observed", 20),
    ("matching_listing", "listing_observed", 0),
])
def test_native_rejection_preserves_queue_only_after_fresh_reconciliation(
    tmp_path, monkeypatch, capsys, evidence, expected_status, elapsed,
):
    data = tmp_path / "data"
    data.mkdir()
    with sqlite3.connect(data / "research.sqlite3") as db:
        db.execute("CREATE TABLE craft_execution_claims (id TEXT, character TEXT, house INTEGER, released_at INTEGER)")
        db.execute("INSERT INTO craft_execution_claims VALUES ('claim','Steve-?',111,NULL)")
    start = 1_796_566_900
    clock = [0]
    following = []

    def bags(*_):
        observed = start + clock[0] if evidence != "one_frame" else start + min(clock[0], 2)
        rows = []
        changes = [(7, start - 20, 149257)]
        created = {}
        if evidence == "creation":
            created[37] = start - 1
        elif evidence == "wallet_revision":
            changes.append((8, start - 1, 149257))
        elif evidence == "matching_listing":
            rows.append({"item": 3478, "auctionID": 37, "status": 0, "quantity": 20,
                         "unit_price_copper": 223, "expires_at": start - 1 + 24 * 3600})
            changes.append((8, start - 1, 149256))
            created[37] = start - 1
        return {
            "observed_at": observed, "wallet_copper": changes[-1][2],
            "quantities": {3478: 19 if evidence == "missing_units" else 25},
            "faction": {"at": observed, "rows": rows},
            "posting_wallet": {"changes": changes, "created": created},
        }

    monkeypatch.setattr(post_observe, "ROOT", tmp_path)
    monkeypatch.setattr(post_observe, "config", lambda: {"character": "Steve-?", "house": 111})
    monkeypatch.setattr(post_observe, "craft_claim_orders", lambda *_: {"ticket": {
        "item": 3478, "target_output_units": 50,
    }})
    monkeypatch.setattr(post_observe, "_strategy_active", lambda _: True)
    monkeypatch.setattr(post_observe, "passive_bag_stock", bags)
    monkeypatch.setattr(post_observe, "watch_checkpoint", following.append)
    monkeypatch.setattr(post_observe.time, "time", lambda: start + clock[0])
    monkeypatch.setattr(post_observe.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(post_observe.time, "sleep", lambda delay: clock.__setitem__(0, clock[0] + delay))
    post_observe.main([
        "--claim-id", "claim", "--ticket", "ticket", "--quantity", "20", "--unit-price", "223",
        "--hours", "24", "--after", str(start - 5), "--wallet-before", "149257", "--deposit-cap", "20",
        "--next-watch-units", "10", "--next-watch-deadline", str(start + 270),
        "--follow-watch", "--next-watch-prepare-quote-refresh", "--native-rejected",
        "--next-watch-queue-completion", "1002", "7",
    ])
    receipt = json.loads(capsys.readouterr().out)
    assert clock[0] == elapsed
    assert receipt["status"] == expected_status
    assert receipt["trade_authorized"] is False
    if expected_status == "listing_not_observed":
        assert following == []
    else:
        assert following == [receipt["next_checkpoint_watch_argv"][2:]]
        assert following[0][-3:] == ["--queue-completion", "1002", "7"]
    if expected_status == "submission_rejected":
        assert "--pending-post" not in following[0]
        assert following[0][following[0].index("--minimum-bag-units") + 1] == "20"


@pytest.mark.parametrize("partial_fill", [False, True])
def test_running_queue_follow_watch_surfaces_exact_live_post_collect_on_wallet_hold(
    tmp_path, monkeypatch, capsys, partial_fill,
):
    from wowquant import __main__ as cli
    from wowquant import craft_watch
    from wowquant.store import connect, save_craft_claim_orders

    claim_id = "4edbd483f5cb4a5a8c2f888d7236ebe1"
    ticket = "craft:2581:3275"
    item = 2581
    auction_id = 392799078
    after = 1_796_614_195
    listed_at = 1_796_614_241
    deadline = 1_796_615_100
    data = tmp_path / "data"
    data.mkdir()
    db = connect(data / "research.sqlite3")
    with db:
        db.execute(
            "INSERT INTO craft_execution_claims VALUES (?,?,?,?,?,?,?)",
            (claim_id, "Steve-?", 111, after - 100, ticket, after - 50, None),
        )
        save_craft_claim_orders(db, claim_id, [{
            "ticket_key": ticket, "item": item, "name": "Heavy Linen Bandage",
            "target_output_units": 67, "owned_output_units": 0,
            "craft_batches": 67, "craft_output_units": 67,
            "inventory_observed_at": after - 60, "baseline_bag_output_units": 0,
        }])
    db.close()

    sessions = data / "trading-sessions"
    session = sessions / "active"
    session.mkdir(parents=True)
    (sessions / "current-executor-session.json").write_text(json.dumps({"session": str(session)}))
    (session / "manual-queue.json").write_text(json.dumps({"tasks": []}))
    (session / "EXECUTOR_STATE.json").write_text(json.dumps({
        "station": "auction_house", "verified_station": "auction_house",
        "queue_status": "running", "manual_queue_path": "manual-queue.json",
    }))

    cfg = {
        "character": "Steve-?", "house": 111, "max_depth_age_minutes": 15,
        **LIVE_POSTING_FLAGS,
    }
    rows = (
        [
            {"auctionID": auction_id, "item": item, "quantity": 12, "status": 0,
             "unit_price_copper": 107, "expires_at": listed_at + 24 * 3600},
            {"auctionID": auction_id, "item": item, "quantity": 8, "status": 1,
             "unit_price_copper": 107, "expires_at": listed_at + 3600},
        ]
        if partial_fill else
        [{
            "auctionID": auction_id, "item": item, "quantity": 20, "status": 0,
            "unit_price_copper": 107, "expires_at": listed_at + 24 * 3600,
        }]
    )
    clock = [listed_at + 4]

    def bags(_db, _cfg, now, **_kwargs):
        ready = now >= listed_at + 7
        return {
            "observed_at": now,
            "wallet_copper": 246_615,
            "quantities": {item: 20 if ready else 0, 2589: 54 if ready else 94},
            "faction": {"at": listed_at + 1, "rows": rows},
            "posting_wallet": {
                "changes": [(10, after - 5, 246_616), (11, listed_at, 246_615)],
                "created": {auction_id: listed_at},
            },
        }

    hold = {
        "schema": "wowquant.executor_decision.v1",
        "as_of": listed_at + 7,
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
        "recheck_at": listed_at + 67,
        "recheck_by": None,
        "ids": {"claim_id": claim_id},
        "limits": {
            "start_new_craft_authorized": False,
            "travel_authorized": False,
            "trading_authorized": False,
        },
        "evidence": {
            "report_ts": after - 100,
            "bags_observed_at": listed_at + 7,
            "bags_fingerprint": "fp",
            "saved_bags_observed_at": after - 60,
            "wallet_observed_at": after - 5,
            "spendable_cash_copper": 246_616,
            "pending_receivables_copper": 0,
            "mailbox_observed_at": after - 60,
            "owned_auctions_observed_at": after - 60,
            "book_observed_at": after - 50,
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
            "as_of": listed_at + 7,
        },
        "after_queue_idle": {
            "requires_native_queue_idle": True,
            "game_command": "/wqcheckpoint",
            "command_argv": ["./wowq", "collect", "--receipt", "--station", "auction_house"],
        },
    }
    wait_calls = []

    def tick(seconds):
        clock[0] += seconds

    monkeypatch.setattr(post_observe, "ROOT", tmp_path)
    monkeypatch.setattr(post_observe, "config", lambda: cfg)
    monkeypatch.setattr(post_observe, "passive_bag_stock", bags)
    monkeypatch.setattr(post_observe.time, "time", lambda: clock[0])
    monkeypatch.setattr(post_observe.time, "monotonic", lambda: clock[0] - after)
    monkeypatch.setattr(post_observe.time, "sleep", tick)
    monkeypatch.setattr(craft_watch, "ROOT", tmp_path)
    monkeypatch.setattr(craft_watch, "config", lambda: cfg)
    monkeypatch.setattr(craft_watch, "passive_bag_stock", bags)
    monkeypatch.setattr(craft_watch, "scheduler_task", lambda *_: None)
    monkeypatch.setattr(craft_watch, "next_decision", lambda *_, **__: dict(hold))
    monkeypatch.setattr(craft_watch, "refresh_on_release", lambda *_: None)
    monkeypatch.setattr(craft_watch, "wait_for_posting_evidence", lambda *a, **k: wait_calls.append((a, k)))
    monkeypatch.setattr(craft_watch.time, "time", lambda: clock[0])
    monkeypatch.setattr(craft_watch.time, "sleep", tick)
    monkeypatch.setattr(cli, "live_post_receipt", lambda *_, **__: pytest.fail("read-only observer must not collect"))

    post_observe.main([
        "--claim-id", claim_id, "--ticket", ticket, "--quantity", "20", "--unit-price", "107",
        "--hours", "24", "--after", str(after), "--wallet-before", "246616", "--deposit-cap", "20",
        "--next-watch-units", "20", "--next-watch-deadline", str(deadline),
        "--next-watch-prepare-quote-refresh", "--next-watch-queue-completion", "2589", "0",
        "--follow-watch",
    ])
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(lines) == 2
    observe_receipt, watch_receipt = lines

    expected_collect = [
        "./wowq", "collect", "--receipt", "--station", "auction_house",
        "--live-post-after", str(after), "--confirm-post",
        str(auction_id), str(item), "20", "107", str(listed_at), "246616", "246615",
    ]
    assert observe_receipt["schema"] == "wowquant.post_observe.v1"
    assert observe_receipt["status"] == "listing_observed"
    assert observe_receipt["trade_authorized"] is False
    assert observe_receipt["live_post_collect_argv"] == expected_collect
    assert "command_argv" not in observe_receipt
    assert "live_collection" not in observe_receipt
    assert observe_receipt["next_checkpoint_watch_argv"] == [
        "./wowq", "craft-watch", "--claim-id", claim_id, "--ticket", ticket,
        "--minimum-bag-units", "20", "--after", str(listed_at), "--deadline", str(deadline),
        "--prepare-quote-refresh", "--pending-post", str(auction_id), "246615", "20",
        "--queue-completion", "2589", "0",
    ]

    assert wait_calls == []
    assert clock[0] == listed_at + 7
    assert watch_receipt["schema"] == "wowquant.craft_watch.v1"
    assert watch_receipt["status"] == "checkpoint_observed"
    assert watch_receipt["trade_authorized"] is False
    step = watch_receipt["next_step"]
    assert step["status"] == "ready"
    assert step["action"] == "collect_observed_live_post"
    assert step["reason_code"] == "wallet_drift_unreconciled"
    assert step["station_target"] == "auction_house"
    assert step["game_command"] == "/wqcheckpoint"
    assert step["command_argv"] == expected_collect
    assert step["recheck_by"] == deadline
    assert step["fallback_to_legacy"] is False
    assert "after_queue_idle" not in step
    assert step["ids"] == {
        "claim_id": claim_id, "ticket_key": ticket, "item": item, "auction_id": auction_id,
    }
    assert step["limits"]["capture_only"] is True
    assert step["limits"]["preserve_running_queue"] is True
    assert step["limits"]["requires_native_queue_idle"] is False
    assert step["limits"]["start_new_craft_authorized"] is False
    assert step["limits"]["travel_authorized"] is False
    assert step["limits"]["trading_authorized"] is False
    assert step["limits"]["extra_purchase_authorized"] is False
    assert step["event"]["event_type"] == "decision_ready"
    assert step["event"]["status"] == "ready"
    assert step["event"]["action"] == "collect_observed_live_post"
    assert step["event"]["decision_key"] == step["decision_key"]


@pytest.mark.parametrize("case, expected_status", [
    ("reread_confirmed", "listing_observed"),
    ("ambiguous", "ambiguous_listing"),
    ("zero_proof", "listing_not_observed"),
    ("owner_handoff", "owner_handoff"),
    ("claim_changed", "claim_changed"),
])
def test_running_queue_reread_exposes_exact_collect_only_for_unambiguous_active_proof(
    tmp_path, monkeypatch, capsys, case, expected_status,
):
    from wowquant import __main__ as cli
    from wowquant.store import connect, save_craft_claim_orders

    claim_id = "4edbd483f5cb4a5a8c2f888d7236ebe1"
    ticket = "craft:2581:3275"
    item = 2581
    after = 1_796_614_195
    listed_at = 1_796_614_241
    data = tmp_path / "data"
    data.mkdir()
    db = connect(data / "research.sqlite3")
    with db:
        db.execute(
            "INSERT INTO craft_execution_claims VALUES (?,?,?,?,?,?,?)",
            (claim_id, "Steve-?", 111, after - 100, ticket, after - 50,
             after + 1 if case == "claim_changed" else None),
        )
        save_craft_claim_orders(db, claim_id, [{
            "ticket_key": ticket, "item": item, "name": "Heavy Linen Bandage",
            "target_output_units": 67, "owned_output_units": 0,
            "craft_batches": 67, "craft_output_units": 67,
            "inventory_observed_at": after - 60, "baseline_bag_output_units": 0,
        }])
    db.close()

    rows = []
    if case == "reread_confirmed":
        rows = [{
            "auctionID": 392799078, "item": item, "quantity": 20, "status": 0,
            "unit_price_copper": 107, "expires_at": listed_at + 24 * 3600,
        }]
    elif case == "ambiguous":
        rows = [
            {"auctionID": 392799078, "item": item, "quantity": 20, "status": 0,
             "unit_price_copper": 107, "expires_at": listed_at + 24 * 3600},
            {"auctionID": 392799079, "item": item, "quantity": 20, "status": 0,
             "unit_price_copper": 107, "expires_at": listed_at + 24 * 3600},
        ]
    bag = {
        "observed_at": listed_at + 4,
        "wallet_copper": 246_615,
        "faction": {"at": listed_at + 1, "rows": rows},
    }
    monkeypatch.setattr(post_observe, "ROOT", tmp_path)
    monkeypatch.setattr(post_observe, "config", lambda: {
        "character": "Steve-?", "house": 111, **LIVE_POSTING_FLAGS,
    })
    monkeypatch.setattr(post_observe, "_strategy_active", lambda _: case != "owner_handoff")
    monkeypatch.setattr(post_observe, "passive_bag_stock", lambda *_, **__: bag)
    monkeypatch.setattr(post_observe.time, "time", lambda: listed_at + 4)
    monkeypatch.setattr(cli, "live_post_receipt", lambda *_, **__: pytest.fail("read-only reread must not collect"))

    post_observe.main([
        "--claim-id", claim_id, "--ticket", ticket, "--quantity", "20", "--unit-price", "107",
        "--hours", "24", "--after", str(after), "--wallet-before", "246616", "--deposit-cap", "20",
        "--next-watch-units", "20", "--next-watch-deadline", str(listed_at + 800),
        "--wait-seconds", "0",
    ])
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == expected_status
    assert receipt["trade_authorized"] is False
    assert "command_argv" not in receipt
    assert "live_collection" not in receipt
    if case == "reread_confirmed":
        assert receipt["live_post_collect_argv"] == [
            "./wowq", "collect", "--receipt", "--station", "auction_house",
            "--live-post-after", str(after), "--confirm-post",
            "392799078", str(item), "20", "107", str(listed_at), "246616", "246615",
        ]
        assert "next_checkpoint_watch_argv" in receipt
    else:
        assert "live_post_collect_argv" not in receipt
        assert "next_checkpoint_watch_argv" not in receipt
