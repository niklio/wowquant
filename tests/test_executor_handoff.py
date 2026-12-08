import json
import sqlite3
from datetime import UTC, datetime

import pytest

from wowquant import executor_handoff
from wowquant.executor_handoff import (
    STEPS,
    claim_reserves,
    give_back,
    handoff_status,
    inventory_plan,
    reconcile_inventory,
    record_pause,
    record_step,
    recover_handback,
    scan_commands,
    verify_dashboard,
)


def paused(at):
    return {"queue_status": "idle", "active_claim": "paid", "native_trip_in_flight": None,
            "pause_receipt": {"goal_controller": "paused", "active_claim": "paid", "at": at}}


def observe(db, cfg, bags_at, bank_at=112, mail_at=112, ah_at=112, complete=True, auction_ends=500):
    db.execute("CREATE TABLE IF NOT EXISTS personal (source PRIMARY KEY, payload)")
    name, _, realm = cfg["character"].partition("-")
    account = {"inventory": {cfg["character"]: {
        "at": {"bags": bags_at, "bank": bank_at, "mail": mail_at},
        "places": {"bags": {str(item): 2 for item in (1, 2, 3, 4, 5, 6, 7, 8, 2901)},
                   "bank": {"4": 3}, "mail": {"5": 4}},
    }}, "auctionsByChar": {cfg["character"]: {"f": {"at": ah_at, "rows": [
        {"1": 4, "2": 5, "4": "active", "5": auction_ends, "6": 2001},
        {"1": 4, "2": 7, "4": "sold", "5": 500, "6": 2001},
    ]}}}}
    capture = {"mailboxes": {name: {"at": mail_at, "complete": complete, "total": 1,
                                   "loaded": int(complete), "house": cfg["house"], "realm": realm}}}
    db.executemany("INSERT OR REPLACE INTO personal VALUES (?, ?)",
                   ((key, json.dumps(value)) for key, value in [("account", account), ("capture", capture)]))


def dashboard(at, baseline=None):
    value = datetime.fromtimestamp(at, tz=UTC).isoformat()
    return {"inventory": {"available": True, "handoff_observations": baseline, "locations": {
        place: {"as_of": value} for place in ("bags", "bank", "mail", "ah")
    }}}


def finish_preflight(queue):
    db = sqlite3.connect(":memory:")
    cfg = {"character": "Steve-Realm", "house": 1}
    observe(db, cfg, 112)
    reconcile_inventory(queue, db, cfg, 115)
    verify_dashboard(queue, dashboard(112, queue["tasks"][0]["receipt"]["observations"]), 115)


def test_one_ordered_cleanup_for_each_takeover():
    old = {"id": "existing", "status": "queued"}
    queue = {"tasks": [old]}
    with pytest.raises(ValueError, match="No recorded owner takeover"):
        give_back(queue, 100)
    record_pause(queue, paused(100), 100)
    assert handoff_status(queue)["next_task"] is None
    assert queue["tasks"] == [old]
    give_back(queue, 110)
    give_back(queue, 111)
    record_pause(queue, paused(100), 112)
    assert [t["kind"] for t in queue["tasks"][:6]] == [s[0] for s in STEPS]
    assert len(queue["tasks"]) == 7
    finish_preflight(queue)
    for task in queue["tasks"][2:6]:
        receipt = {"task_id": task["id"], "observed_at": 115, "items": [], "exceptions": []}
        record_step(queue, receipt, 115)
        record_step(queue, receipt, 116)
    assert handoff_status(queue)["phase"] == "strategy"
    assert queue["tasks"][-1] == old
    give_back(queue, 119)
    assert len(queue["tasks"]) == 7
    record_pause(queue, paused(120), 120)
    give_back(queue, 125)
    assert len(queue["tasks"]) == 13


def test_interrupted_cleanup_supersedes_only_unfinished_steps():
    queue = {"tasks": []}
    record_pause(queue, paused(100), 100)
    give_back(queue, 110)
    finish_preflight(queue)
    bank, vendor = queue["tasks"][2:4]
    with pytest.raises(ValueError, match="current queued handoff task"):
        record_step(queue, {"task_id": vendor["id"]}, 115)
    with pytest.raises(ValueError, match="fresh observed_at"):
        record_step(queue, {"task_id": bank["id"], "observed_at": 110, "items": [], "exceptions": []}, 115)
    record_step(queue, {"task_id": bank["id"], "observed_at": 115, "items": [], "exceptions": []}, 115)
    with pytest.raises(ValueError, match="stopped executor"):
        record_pause(queue, {**paused(120), "native_trip_in_flight": True}, 120)
    record_pause(queue, paused(120), 120)
    assert bank["status"] == "completed"
    assert vendor["status"] == "superseded"
    assert handoff_status(queue)["phase"] == "owner"


def test_inventory_uses_fresh_bags_and_protects_all_open_claim_members():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE items (item, name, quality, vendor, class, bind_type);
        INSERT INTO items VALUES (1,'quest',0,10,12,4), (2,'future guide reagent',1,10,7,0),
          (3,'junk',0,11,0,0), (4,'reagent',1,14,7,0), (5,'input',1,14,7,0),
          (6,'bound',1,14,7,1), (7,'personal',1,14,7,0), (8,'other input',1,15,7,0),
          (2901,'Mining Pick',0,2,7,0);
        CREATE TABLE craft_execution_claims (id, report_ts, ticket_key, character, house, released_at);
        INSERT INTO craft_execution_claims VALUES ('paid', 80, 'craft:99:15', 'Steve-Realm', 1, NULL);
        CREATE TABLE craft_execution_claim_members (claim_id, ticket_key);
        INSERT INTO craft_execution_claim_members VALUES ('paid', 'craft:98:16');
        CREATE TABLE reports (ts, payload);
    """)
    db.execute("INSERT INTO reports VALUES (?, ?)", (80, json.dumps({"plan": [
        {"key": "craft:99:15", "item": 99, "inputs": {"5": 2}},
        {"key": "craft:98:16", "item": 98, "inputs": {"8": 1}},
    ]})))
    cfg = {"character": "Steve-Realm", "house": 1, "restedxp_fallback_items": (2, 2901),
           "inventory_exclusions": [7]}
    assert claim_reserves(db, cfg) == ("paid", {5, 8, 98, 99})
    queue = {"tasks": []}
    record_pause(queue, paused(100), 100)
    give_back(queue, 110)
    observe(db, cfg, 112)
    reconcile_inventory(queue, db, cfg, 113)
    verify_dashboard(queue, dashboard(112, queue["tasks"][0]["receipt"]["observations"]), 113)
    observe(db, cfg, 110)
    assert inventory_plan(db, cfg, handoff_status(queue), 112)["status"] == "capture_bags"
    observe(db, cfg, 112)
    for expected in ([1, 2], [3], [4]):
        plan = inventory_plan(db, cfg, handoff_status(queue), 113)
        assert [row["item"] for row in plan["items"]] == expected
        receipt = {"task_id": plan["task_id"], "observed_at": 112, "items": plan["items"], "exceptions": []}
        record_step(queue, receipt, 113)
    assert plan["game_commands"] == ["/wqscan 4"]


def test_preflight_refuses_stale_bank_incomplete_mail_and_lagging_dashboard():
    db = sqlite3.connect(":memory:")
    cfg = {"character": "Steve-Realm", "house": 1}
    queue = {"tasks": []}
    record_pause(queue, paused(100), 100)
    give_back(queue, 110)
    observe(db, cfg, 114, bank_at=100, complete=False)
    pending = reconcile_inventory(queue, db, cfg, 118)
    assert set(pending["missing"]) == {"bank", "mail"}
    with pytest.raises(ValueError, match="verify the preflight"):
        record_step(queue, {"task_id": pending["task_id"], "observed_at": 115, "items": [], "exceptions": []}, 118)
    observe(db, cfg, 114)
    ready = reconcile_inventory(queue, db, cfg, 118)
    assert ready["next_task"]["kind"] == "verify_inventory_dashboard"
    baseline = queue["tasks"][0]["receipt"]
    assert baseline["total_units_by_item"]["4"] == 10
    assert baseline["places"]["ah"]["quantities"] == {"4": 5}
    assert verify_dashboard(queue, dashboard(112), 118)["missing"] == ["bags"]
    assert not verify_dashboard(queue, dashboard(114), 118)["baseline_published"]
    assert verify_dashboard(queue, dashboard(114, baseline["observations"]), 118)["next_task"]["kind"] == "bank_quest_items"


def test_recovery_prepends_preflight_without_replacing_existing_cleanup_ids():
    workflow = "owner_inventory_cleanup_dec05_100"
    bank = {"kind": "bank_quest_items", "id": "existing_bank", "status": "queued", "workflow_id": workflow}
    queue = {"tasks": [bank]}
    recover_handback(queue, paused(100), 110, 120)
    recover_handback(queue, paused(100), 110, 121)
    assert len(queue["tasks"]) == 3
    assert handoff_status(queue)["next_task"]["kind"] == "reconcile_inventory"
    assert bank["id"] == "existing_bank" and bank["depends_on"] == [queue["tasks"][1]["id"]]


def test_auction_expiration_and_older_bags_require_targeted_recapture():
    db = sqlite3.connect(":memory:")
    cfg = {"character": "Steve-Realm", "house": 1}
    queue = {"tasks": []}
    record_pause(queue, paused(100), 100)
    give_back(queue, 110)
    observe(db, cfg, 114, auction_ends=116)
    assert set(reconcile_inventory(queue, db, cfg, 118)["missing"]) == {"ah", "mail"}
    observe(db, cfg, 114, bank_at=117)
    assert set(reconcile_inventory(queue, db, cfg, 118)["missing"]) == {"bags"}


def test_scheduler_prioritizes_missing_bank_before_ordinary_tasks(tmp_path, monkeypatch):
    session = tmp_path / "current"
    session.mkdir()
    monkeypatch.setattr(executor_handoff, "SESSIONS", tmp_path)
    (tmp_path / "current-executor-session.json").write_text(json.dumps({"session": str(session)}))
    (session / "EXECUTOR_STATE.json").write_text("{}")
    queue = {"tasks": []}
    record_pause(queue, paused(100), 100)
    give_back(queue, 110)
    (session / "manual-queue.json").write_text(json.dumps(queue))
    db = sqlite3.connect(":memory:")
    cfg = {"character": "Steve-Realm", "house": 1}
    observe(db, cfg, 114, bank_at=100)
    task = executor_handoff.scheduler_task(db, cfg, 118, "mailbox")
    assert task["kind"] == "reconcile_inventory"
    assert task["navigate_argv"] == ["./wowq", "navigate", "mailbox", "bank"]
    assert task["reason"] == "Post-handoff inventory needs bank."


def test_long_market_pass_keeps_each_command_short_and_in_order():
    items = [{"item": item} for item in range(279900, 279960)]
    commands = scan_commands(items)
    assert len(commands) > 1
    assert all(len(command) <= 200 for command in commands)
    assert [int(item) for command in commands for item in command.split()[1:]] == [row["item"] for row in items]
