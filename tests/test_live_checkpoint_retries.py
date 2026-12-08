import json
import sqlite3
from types import SimpleNamespace

import pytest

from wowquant import __main__ as cli
from wowquant import executor_decision, executor_handoff, live_auction_journal, live_auctions, live_inventory, live_ledger
from wowquant import live_mail, live_quote
from wowquant.store import connect


@pytest.mark.parametrize("missing", ("owned", "ledger", "auction_journal"))
def test_listing_receipt_requests_a_live_checkpoint_for_missing_evidence(monkeypatch, missing):
    monkeypatch.setattr(live_auctions, "await_owned_checkpoint",
                        lambda *_args, **_kwargs: None if missing == "owned" else {"saved": {"at": 25}})
    monkeypatch.setattr(live_ledger, "await_ledger_checkpoint",
                        lambda *_args, **_kwargs: None if missing == "ledger" else {"at": 25})
    monkeypatch.setattr(live_auction_journal, "await_auction_checkpoint", lambda *_args, **_kwargs: None)
    args = SimpleNamespace(config=None, live_post_after=20, confirm_post=[1, 2, 3, 4, 25, 99, 98],
                           native_idle_claim=None, live_bags_after=None, live_ledger_after=None,
                           live_scan_after=None, scan_item=None)

    retry = cli.live_post_receipt(args, {})

    assert retry["status"] == f"live_{missing}_unavailable"
    assert retry["recheck_game_command"] == ("/wqcheckpoint" if missing == "owned" else "/wqcheckpoint ledger")
    assert retry["recheck_argv"][-8:] == ["--confirm-post", "1", "2", "3", "4", "25", "99", "98"]
    assert retry["next_step"] is None


def test_inline_post_shares_one_wait_budget_across_live_reads(monkeypatch):
    elapsed = [0]
    monkeypatch.setattr(cli.time, "monotonic", lambda: elapsed[0])

    def owned(_cfg, _after, *, wait_seconds):
        assert wait_seconds == 15
        elapsed[0] += 11
        return {"saved": {"at": 25}}

    def ledger(_cfg, _after, *, wait_seconds, maximum_age):
        assert wait_seconds == 4
        assert maximum_age == 2400
        return None

    monkeypatch.setattr(live_auctions, "await_owned_checkpoint", owned)
    monkeypatch.setattr(live_ledger, "await_ledger_checkpoint", ledger)
    args = SimpleNamespace(config=None, live_post_after=20, confirm_post=[1, 2, 3, 4, 25, 99, 98],
                           native_idle_claim=None, live_bags_after=None, live_ledger_after=None,
                           live_scan_after=None, scan_item=None)
    result = cli.live_post_receipt(args, {}, evidence_wait_seconds=15)
    assert result["status"] == "live_ledger_unavailable"
    assert result["recheck_game_command"] == "/wqcheckpoint ledger"


@pytest.mark.parametrize("outcome", [
    "collected", "live_scan_unavailable", "owner_handoff", "native_idle_claim_changed", "native_idle_unverified",
])
def test_record_native_idle_and_collect_is_scoped_to_matching_queue(monkeypatch, tmp_path, capsys, outcome):
    sessions = tmp_path / "data/trading-sessions"
    session = sessions / "active"
    session.mkdir(parents=True)
    pointer = sessions / "current-executor-session.json"
    pointer.write_text(json.dumps({"session": str(session)}))
    state_file = session / "EXECUTOR_STATE.json"
    state = {
        "station": "auction_house", "verified_station": "auction_house",
        "queue_status": "running", "active_claim_id": "claim",
        "active_queue": {"claim_id": "claim", "status": "running", "native_verified_at": 20},
    }
    if outcome == "native_idle_unverified":
        state["active_queue"]["claim_id"] = "other"
    state_file.write_text(json.dumps(state))
    path = tmp_path / "data/research.sqlite3"
    with connect(path) as db:
        db.execute(
            """INSERT INTO craft_execution_claims (id,character,house,report_ts,ticket_key,claimed_at,released_at)
               VALUES ('claim','Steve-?',111,1,'ticket',20,?)""",
            (22 if outcome == "native_idle_claim_changed" else None,),
        )
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "connect", lambda: connect(path))
    monkeypatch.setattr(cli, "config", lambda _: {"character": "Steve-?", "house": 111})
    monkeypatch.setattr(executor_handoff, "scheduler_task",
                        lambda *_: {"kind": "owner_control"} if outcome == "owner_handoff" else None)
    read = executor_decision.session_in_flight_state
    monkeypatch.setattr(executor_decision, "session_in_flight_state", lambda: read(sessions))
    scan = {"started_at": 25, "finished_at": 26, "items": [7966]}
    calls = []

    def read_scan(_cfg, after, items):
        assert after == 24 and items == [7966]
        return None if outcome == "live_scan_unavailable" else scan

    def read_bags(_cfg, after):
        assert after == 26
        return {"at": 27}

    def commit(_db, _cfg, bag, _at, **evidence):
        assert bag["at"] == 27 and evidence["scan"] == scan
        calls.append("commit")
        return "ingested", "ingested", None

    monkeypatch.setattr(live_quote, "await_commodity_scan", read_scan)
    monkeypatch.setattr(live_inventory, "await_bag_checkpoint", read_bags)
    monkeypatch.setattr(live_inventory, "import_bag_checkpoint", commit)
    monkeypatch.setattr(cli, "collect_decision_receipt", lambda *_args, **_kwargs: {"status": "collected"})
    monkeypatch.setattr(
        "sys.argv", ["wowq", "collect", "--receipt", "--station", "auction_house", "--native-idle-claim", "claim",
                     "--live-bags-after", "22", "--live-scan-after", "22", "--scan-item", "7966",
                     "--record-native-idle-at", "24"],
    )
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == outcome
    current = json.loads(state_file.read_text())
    if outcome in ("collected", "live_scan_unavailable"):
        assert current["queue_status"] == "idle"
        assert current["active_queue"]["native_idle_verified_at"] == 24
        if outcome == "collected":
            assert calls == ["commit"] and result["live_scan"]["started_at"] == 25
        else:
            assert not calls and "--record-native-idle-at" not in result["recheck_argv"]
    else:
        assert current == state
        assert not calls and result["recheck_argv"][-2:] == ["--record-native-idle-at", "24"]


@pytest.mark.parametrize("outcome", ["collected", "claim_changed", "funded_post_capture_requires_idle_station"])
def test_inline_funded_post_requires_same_open_order_and_idle_queue(monkeypatch, tmp_path, outcome):
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(executor_handoff, "scheduler_task", lambda *_: None)
    active = {"queue_status": "running"} if outcome == "funded_post_capture_requires_idle_station" else None
    monkeypatch.setattr(executor_decision, "session_in_flight_state", lambda: active)
    calls = []

    def database():
        db = sqlite3.connect(":memory:")
        db.execute("CREATE TABLE craft_execution_claims (id, character, house, released_at)")
        db.execute("CREATE TABLE craft_execution_claim_orders (claim_id, ticket_key, item)")
        db.execute("INSERT INTO craft_execution_claims VALUES ('claim', 'Steve-?', 111, ?)",
                   (26 if outcome == "claim_changed" else None,))
        db.execute("INSERT INTO craft_execution_claim_orders VALUES ('claim', 'ticket', 2)")
        return db

    def commit(_db, _cfg, _bag, _at, **evidence):
        calls.append(evidence["posting"]["auction_id"])
        return "ingested", None, {"auction_id": 1}

    monkeypatch.setattr(cli, "connect", database)
    monkeypatch.setattr(live_auctions, "await_owned_checkpoint", lambda *_args, **_kw: {"saved": {"at": 25}})
    monkeypatch.setattr(live_ledger, "await_ledger_checkpoint", lambda *_args, **_kw: {"at": 25})
    monkeypatch.setattr(live_auction_journal, "await_auction_checkpoint", lambda *_args, **_kw: {"stamp": 25})
    monkeypatch.setattr(live_inventory, "await_bag_checkpoint", lambda *_args, **_kw: {"at": 26})
    monkeypatch.setattr(live_inventory, "import_bag_checkpoint", commit)
    monkeypatch.setattr(cli, "collect_decision_receipt", lambda *_: {"status": "collected"})
    args = SimpleNamespace(config=None, live_post_after=20, confirm_post=[1, 2, 3, 4, 25, 99, 98],
                           native_idle_claim=None, live_bags_after=None, live_ledger_after=None,
                           live_scan_after=None, scan_item=None)
    receipt = cli.live_post_receipt(args, {"character": "Steve-?", "house": 111},
                                    expected_claim=("claim", "ticket"))
    assert receipt["status"] == outcome
    if outcome == "collected":
        assert calls == [1] and receipt["live_post"] == {"auction_id": 1}
    else:
        assert not calls and receipt["next_step"] is None
        assert receipt["recheck_argv"] == ["./wowq", "next-decision", "--station", "auction_house"]


@pytest.mark.parametrize("outcome", ("collected", "checkout_claim_changed", "live_ledger_unavailable",
                                     "checkout_capture_requires_idle_station"))
def test_auction_checkout_captures_live_ledger_and_bags_for_its_claim(monkeypatch, tmp_path, capsys, outcome):
    path = tmp_path / "data/research.sqlite3"
    cfg = {"character": "Steve-?", "house": 111, "executor_live_ledger_enabled": True,
           "executor_live_bags_enabled": True}
    with connect(path) as db:
        db.execute(
            """INSERT INTO craft_execution_claims (id,character,house,report_ts,ticket_key,claimed_at,released_at)
               VALUES ('claim','Steve-?',111,1,'ticket',20,?)""",
            (22 if outcome == "checkout_claim_changed" else None,),
        )
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "connect", lambda: connect(path))
    monkeypatch.setattr(cli, "config", lambda _: cfg)
    monkeypatch.setattr(executor_handoff, "scheduler_task", lambda *_: None)
    states = iter((None, {"queue_status": "running"} if outcome == "checkout_capture_requires_idle_station" else None))
    monkeypatch.setattr(executor_decision, "session_in_flight_state", lambda: next(states))
    ledger, bags = {"at": 24}, {"at": 25}
    calls = []

    def read_ledger(_cfg, after, *, wait_seconds):
        assert after == 21 and wait_seconds == 45
        return None if outcome == "live_ledger_unavailable" else ledger

    def read_bags(_cfg, after):
        assert after == 25
        return bags

    def commit(_db, _cfg, physical, _at, **evidence):
        assert physical is bags and evidence == {"ledger": ledger}
        calls.append("commit")
        return "ingested", None, None

    decision = {"status": "collected", "next_step": {"action": "inspect_mailbox"}}
    monkeypatch.setattr(live_ledger, "await_ledger_checkpoint", read_ledger)
    monkeypatch.setattr(live_inventory, "await_bag_checkpoint", read_bags)
    monkeypatch.setattr(live_inventory, "import_bag_checkpoint", commit)
    monkeypatch.setattr(cli, "collect_decision_receipt", lambda *_: decision)
    monkeypatch.setattr("sys.argv", ["wowq", "checkout-capture", "--claim-id", "claim", "--claimed-at", "20"])
    cli.main()
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == outcome
    if outcome == "collected":
        assert calls == ["commit"]
        assert receipt["live_checkout"] == {"claim_id": "claim", "ledger_observed_at": 24}
        assert receipt["live_inventory"] == {"observed_at": 25, "outcome": "ingested"}
        assert receipt["next_step"] == decision["next_step"]
    else:
        assert not calls and receipt["next_step"] is None
        assert receipt["recheck_argv"] == ["./wowq", "checkout-capture", "--claim-id", "claim", "--claimed-at", "20"]
        if outcome == "live_ledger_unavailable":
            assert receipt["recheck_game_command"] == "/wqcheckpoint ledger"


@pytest.mark.parametrize("outcome", ["collected", "live_ledger_unavailable", "live_auction_capture_requires_idle_station"])
def test_owned_auction_recovery_collects_a_coherent_live_snapshot(monkeypatch, capsys, tmp_path, outcome):
    cfg = {
        "executor_live_owned_enabled": True, "executor_live_bags_enabled": True,
        "executor_live_ledger_enabled": True, "executor_live_auction_journal_enabled": True,
    }
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "config", lambda _: cfg)
    monkeypatch.setattr(cli, "connect", lambda: sqlite3.connect(":memory:"))
    monkeypatch.setattr(executor_handoff, "scheduler_task", lambda *_args: None)
    observed_session = iter((None, {"native_trip_in_flight": True}
                             if outcome == "live_auction_capture_requires_idle_station" else None))
    monkeypatch.setattr(executor_decision, "session_in_flight_state", lambda: next(observed_session))
    owned = {"saved": {"at": 25, "rows": [1, 2]}}
    ledger, journal, bag = {"at": 27}, {"stamp": 30}, {"at": 31}
    calls = []

    def read_owned(_cfg, bound, *, cancellation):
        assert bound == 21 and cancellation is None
        return owned

    def read_ledger(_cfg, bound, *, wait_seconds):
        assert bound == 25 and wait_seconds == 45
        return None if outcome == "live_ledger_unavailable" else ledger

    def read_journal(_cfg, bound):
        assert bound == 25
        return journal

    def read_bags(_cfg, bound):
        assert bound == 30
        return bag

    def commit(_db, _cfg, bags, _observed_at, **evidence):
        assert bags is bag
        assert evidence == {"owned": owned, "ledger": ledger, "journal": journal, "cancellation": None}
        calls.append("commit")
        return "ingested", None, None

    monkeypatch.setattr(live_auctions, "await_owned_checkpoint", read_owned)
    monkeypatch.setattr(live_ledger, "await_ledger_checkpoint", read_ledger)
    monkeypatch.setattr(live_auction_journal, "await_auction_checkpoint", read_journal)
    monkeypatch.setattr(live_inventory, "await_bag_checkpoint", read_bags)
    monkeypatch.setattr(live_inventory, "import_bag_checkpoint", commit)
    monkeypatch.setattr(cli, "collect_decision_receipt", lambda *_args: {"status": "collected"})
    monkeypatch.setattr("sys.argv", ["wowq", "collect", "--receipt", "--station", "auction_house",
                                     "--live-owned-after", "20", "--live-ledger-after", "21"])
    cli.main()
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == outcome
    if outcome == "collected":
        assert receipt["live_owned"] == {"observed_at": 25, "rows": 2}
        assert receipt["live_inventory"] == {"observed_at": 31, "outcome": "ingested"}
        assert receipt["live_auction_wallet_checkpoint"] == {"owned_at": 25, "ledger_at": 27, "journal_at": 30}
        assert calls == ["commit"]
    else:
        assert not calls and receipt["next_step"] is None
        assert receipt["recheck_argv"][-4:] == ["--live-owned-after", "20", "--live-ledger-after", "21"]
        if outcome == "live_ledger_unavailable":
            assert receipt["recheck_game_command"] == "/wqcheckpoint ledger"


@pytest.mark.parametrize("case", ("post_only", "idle_with_quote", "changed_idle"))
def test_live_post_receipt_includes_verified_bags(monkeypatch, tmp_path, case):
    at_idle = case != "post_only"
    current_idle = {"claim_id": "claim", "observed_at": 27}
    latest_idle = {**current_idle, "observed_at": 30} if case == "changed_idle" else current_idle
    native_proofs = iter((current_idle, latest_idle))
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "verified_native_idle_claim", lambda *_args: next(native_proofs))
    monkeypatch.setattr(cli, "connect", lambda: sqlite3.connect(":memory:"))
    monkeypatch.setattr(executor_handoff, "scheduler_task", lambda *_args: None)
    (tmp_path / "data").mkdir()

    calls = {}
    owned = {"saved": {"at": 28}}
    ledger = {"at": 26}
    journal = {"stamp": 31}
    scan = {"started_at": 29, "finished_at": 32, "items": [279981]}
    bag = {"at": 33}

    def sample(name, result):
        def read(_cfg, after, *args, **kwargs):
            calls[name] = after, args, kwargs
            return result
        return read

    monkeypatch.setattr(live_auctions, "await_owned_checkpoint", sample("owned", owned))
    monkeypatch.setattr(live_ledger, "await_ledger_checkpoint", sample("ledger", ledger))
    monkeypatch.setattr(live_auction_journal, "await_auction_checkpoint", sample("journal", journal))
    monkeypatch.setattr(live_quote, "await_commodity_scan", sample("scan", scan))
    monkeypatch.setattr(live_inventory, "await_bag_checkpoint", sample("bag", bag))

    def commit(_db, _cfg, bags, _observed_at, **evidence):
        calls["commit"] = bags, evidence
        return "ingested", "ingested" if evidence["scan"] else None, {"auction_id": 1}

    monkeypatch.setattr(live_inventory, "import_bag_checkpoint", commit)
    monkeypatch.setattr(cli, "collect_decision_receipt", lambda *_args: {"status": "collected"})
    args = SimpleNamespace(config=None, live_post_after=20, confirm_post=[1, 279981, 3, 4, 25, 99, 98],
                           native_idle_claim="claim" if at_idle else None,
                           live_bags_after=24 if at_idle else None, live_ledger_after=None,
                           live_scan_after=24 if at_idle else None, scan_item=[279981] if at_idle else None)

    result = cli.live_post_receipt(args, {})

    assert calls["owned"][0] == (27 if at_idle else 25)
    assert calls["ledger"] == (25, (), {"wait_seconds": 45, "maximum_age": 2400})
    assert calls["journal"][0] == (27 if at_idle else 25)
    assert calls["bag"][0] == (32 if at_idle else 31)
    if at_idle:
        assert calls["scan"] == (27, ([279981],), {"wait_seconds": 28})
    else:
        assert "scan" not in calls
    if case == "changed_idle":
        assert result["status"] == "native_idle_proof_changed"
        assert "commit" not in calls
    else:
        expected = {"status": "collected", "live_post": {"auction_id": 1},
                    "live_inventory": {"observed_at": 33, "outcome": "ingested"}}
        if at_idle:
            expected["live_scan"] = {"started_at": 29, "outcome": "ingested"}
        assert result == expected
        committed_bags, evidence = calls["commit"]
        assert committed_bags is bag
        assert evidence["owned"] is owned and evidence["ledger"] is ledger and evidence["journal"] is journal
        assert evidence["scan"] is (scan if at_idle else None) and evidence["posting"]["auction_id"] == 1


def test_cli_accepts_native_idle_post_and_quote_arguments(monkeypatch, capsys):
    monkeypatch.setattr(cli, "config", lambda _: {})
    monkeypatch.setattr("sys.argv", ["wowq", "collect", "--receipt", "--station", "auction_house",
                                    "--native-idle-claim", "claim", "--live-bags-after", "20",
                                    "--live-scan-after", "20", "--scan-item", "279981",
                                    "--live-post-after", "19", "--confirm-post", "1", "279981", "3", "4",
                                    "25", "99", "98"])

    def receive(args, _cfg):
        assert args.native_idle_claim == "claim"
        assert args.scan_item == [279981]
        assert args.live_post_after == 19
        return {"status": "collected"}

    monkeypatch.setattr(cli, "live_post_receipt", receive)
    cli.main()
    assert json.loads(capsys.readouterr().out) == {"status": "collected"}


@pytest.mark.parametrize("missing", ("ledger", "auction_journal"))
def test_mail_receipt_refreshes_ledger_and_journal_with_mailbox_open(monkeypatch, missing):
    monkeypatch.setattr(live_mail, "await_mail_checkpoint", lambda *_args: ({"at": 25}, {}))
    monkeypatch.setattr(live_inventory, "await_bag_checkpoint", lambda *_args: {"at": 25})
    monkeypatch.setattr(live_ledger, "await_ledger_checkpoint",
                        lambda *_args: None if missing == "ledger" else {"at": 25})
    monkeypatch.setattr(live_auction_journal, "await_auction_checkpoint", lambda *_args: None)
    args = SimpleNamespace(config=None, prepare_mail_pickup=None, confirm_mail_pickup=None,
                           live_mail_after=20, live_bags_after=21)
    cfg = {"executor_live_ledger_enabled": True, "executor_live_auction_journal_enabled": True}

    retry = cli.live_mail_transfer_receipt(args, cfg)

    assert retry["status"] == f"live_{missing}_unavailable"
    assert retry["recheck_game_command"] == "/wqcheckpoint ledger"
    assert retry["recheck_argv"][-4:] == ["--live-mail-after", "20", "--live-bags-after", "21"]
    assert retry["next_step"] is None


def test_vendor_purchase_receipt_requests_fresh_ledger_at_merchant(monkeypatch):
    monkeypatch.setattr(live_ledger, "await_ledger_checkpoint", lambda *_args, **_kwargs: None)
    args = SimpleNamespace(config=None, live_vendor_after=20, vendor_wallet=(99, 80),
                           vendor_claim="claim", vendor_ticket="ticket", vendor_at="Thurman Mullby",
                           vendor_line=["4470,3,10,1"])

    retry = cli.live_vendor_receipt(args, {})

    assert retry["status"] == "live_ledger_unavailable"
    assert retry["recheck_game_command"] == "/wqcheckpoint"
    assert retry["recheck_argv"][-2:] == ["--vendor-line", "4470,3,10,1"]
    assert retry["next_step"] is None


def test_inline_vendor_receipt_shares_wait_budget_and_uses_post_ledger_bags(monkeypatch):
    elapsed = [0]
    monkeypatch.setattr(cli.time, "monotonic", lambda: elapsed[0])

    def ledger(_cfg, after, *, wait_seconds):
        assert after == 20 and wait_seconds == 15
        elapsed[0] += 10
        return {"at": 28}

    def bags(_cfg, after, *, wait_seconds):
        assert after == 28 and wait_seconds == 5
        return None

    monkeypatch.setattr(live_ledger, "await_ledger_checkpoint", ledger)
    monkeypatch.setattr(live_inventory, "await_bag_checkpoint", bags)
    args = SimpleNamespace(config=None, live_vendor_after=20, vendor_wallet=(99, 80),
                           vendor_claim="claim", vendor_ticket="ticket", vendor_at="Thurman Mullby",
                           vendor_line=["4470,3,10,1"])
    receipt = cli.live_vendor_receipt(args, {}, evidence_wait_seconds=15)
    assert receipt["status"] == "live_inventory_unavailable"


def test_direct_ledger_retry_preserves_configuration(monkeypatch, tmp_path, capsys):
    path = tmp_path / "character.json"
    monkeypatch.setattr(cli, "config", lambda _: {})
    monkeypatch.setattr(live_ledger, "await_ledger_checkpoint", lambda *_args: None)
    monkeypatch.setattr("sys.argv", ["wowq", "--config", str(path), "collect", "--receipt",
                                    "--station", "ah", "--live-ledger-after", "20"])

    cli.main()
    retry = json.loads(capsys.readouterr().out)

    assert retry["status"] == "live_ledger_unavailable"
    assert retry["recheck_game_command"] == "/wqcheckpoint ledger"
    assert retry["recheck_argv"] == ["./wowq", "--config", str(path), "collect", "--receipt", "--station",
                                    "auction_house", "--live-ledger-after", "20"]


def test_older_ledger_evidence_still_requires_the_observed_posting_bound(monkeypatch, tmp_path):
    cache = tmp_path / "character-state.json"
    record = live_ledger.canonical_row({"type": "deposit", "char": "Steve-?", "itemID": 2, "t": 24, "amount": 1})
    packet = "WQ1|Steve|?|111|ledger_checkpoint_v1|25|1,0,1\n" + record
    cache.write_text(json.dumps({"ledger_checkpoint_v1": packet}))
    cfg = {"character": "Steve-?", "house": 111, "passive_character_state_path": str(cache)}
    monkeypatch.setattr(live_ledger.time, "time", lambda: 200)

    assert live_ledger.await_ledger_checkpoint(cfg, 24, wait_seconds=0) is None
    assert live_ledger.await_ledger_checkpoint(cfg, 26, wait_seconds=0, maximum_age=2400) is None
    assert live_ledger.await_ledger_checkpoint(cfg, 24, wait_seconds=0, maximum_age=2400)["at"] == 25


def test_journal_receipt_accepts_delivery_after_the_owned_and_ledger_packets(monkeypatch, tmp_path):
    cache = tmp_path / "character-state.json"
    cache.write_text("{}")
    cfg = {"character": "Steve-?", "house": 111, "passive_character_state_path": str(cache)}
    now = 1000.0

    def advance(seconds):
        nonlocal now
        now += seconds
        if now >= 1035:
            packet = ('WQ1|Steve|?|111|auction_journal_v1|1030|30,42,42\n'
                      '{"kind":"owned_snapshot","at":1028,"currentScope":true}')
            cache.write_text(json.dumps({"auction_journal_v1": packet}))

    monkeypatch.setattr(live_auction_journal.time, "time", lambda: now)
    monkeypatch.setattr(live_auction_journal.time, "monotonic", lambda: now)
    monkeypatch.setattr(live_auction_journal.time, "sleep", advance)

    assert live_auction_journal.await_auction_checkpoint(cfg, 1010, wait_seconds=24) is None
    now = 1000.0
    result = live_auction_journal.await_auction_checkpoint(cfg, 1010)

    assert result["stamp"] == 1030
    assert result["last"] == 42
    assert 1035 <= now < 1036
