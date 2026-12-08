import json
import sqlite3
from pathlib import Path

import pytest

from wowquant import executor_handoff
from wowquant.executor_passes import (
    PassFlags,
    SCHEMA as ADAPTER_SCHEMA,
    attach_executor_passes,
    main as adapter_main,
    resolve_routine_decision,
)
from wowquant.quote_pass import (
    SCHEMA as QUOTE_SCHEMA,
    main as quote_main,
    plan_quote_pass,
    plan_quote_pass_from_db,
)


NOW = 1_796_500_000
REPORT_TS = NOW - 120
CHARACTER = "Steve-Stormwind"
HOUSE = 111


def _decision(
    task: dict,
    *,
    station: str = "auction_house",
    as_of: int = NOW,
    report_ts: int | None = REPORT_TS,
    bags_status: str = "VERIFIED",
) -> dict:
    return {
        "schema": "wowquant.next_task.v1",
        "as_of": as_of,
        "report_ts": report_ts,
        "character": CHARACTER,
        "house": HOUSE,
        "station": station,
        "task": task,
        "account": {
            "spendable_cash_copper": 250_000,
            "receivables_copper": 0,
            "estimated_collectible_copper": 0,
            "funding_blockers": [],
            "active_listings": 2,
            "bags_status": bags_status,
        },
    }


def _refresh_books_task(items, *, capture_bags=False, scan_purpose=None, navigate_argv=None):
    task = {
        "kind": "refresh_books",
        "station": "auction_house",
        "reason": "Refresh the prices needed to authorize the combined shopping list.",
        "items": items,
        "game_command": "/wqscan " + " ".join(str(r["item"]) for r in items),
        "checks": [
            *(["Capture complete current bags during this visit."] if capture_bags else []),
            "With the Auction House open, enter the game command once and wait for the depth scan to finish.",
        ],
    }
    if scan_purpose is not None:
        task["scan_purpose"] = scan_purpose
    if navigate_argv is not None:
        task["navigate_argv"] = navigate_argv
    return task


def test_quote_pass_disabled_is_noop():
    dec = _decision(_refresh_books_task([{"item": 2835, "name": "Rough Stone"}]))
    res = plan_quote_pass(dec, now=NOW, enabled=False)
    assert res["schema"] == QUOTE_SCHEMA
    assert res["enabled"] is False
    assert res["handled"] is False
    assert res["action"] == "pass_through"


def test_funding_quote_saves_fresh_bags_in_the_same_pass():
    items = [{"item": 2835, "name": "Rough Stone"}, {"item": 2840, "name": "Copper Bar"}]
    task = {**_refresh_books_task(items), "ticket_keys": ["craft:2862:2660"]}
    result = plan_quote_pass(_decision(task), now=NOW)
    assert result["capture_bags"] is True
    assert result["bag_capture_game_command"] == "/run ForeverProfiteer.Inventory:ReadBags()"
    scan, capture, collect = result["checks"]
    assert result["next_game_command"] in scan
    assert result["bag_capture_game_command"] in capture
    assert "./wowq collect" in collect

    idle_scan = plan_quote_pass(_decision({**task, "scan_purpose": "idle"}), now=NOW)
    assert idle_scan["capture_bags"] is False
    assert "bag_capture_game_command" not in idle_scan


def test_refresh_books_builds_short_grouped_passes_and_independent_coverage():
    items = [{"item": 279900 + i, "name": f"Item {i}"} for i in range(9)]
    dec = _decision(_refresh_books_task(items))
    # One item has an older pre-decision book (scheduler intentionally requested refresh); must NOT suppress it.
    books = {279900: {"item": 279900, "ts": NOW - 700, "complete": True, "house": HOUSE}}
    res = plan_quote_pass(dec, books=books, now=NOW, max_items_per_pass=4)
    assert res["handled"] is True
    assert res["status"] == "ready_to_scan"
    assert res["action"] == "run_scan_pass"
    assert res["duplicate_suppressed"] is False
    assert res["pass_count"] == 3
    assert [p["items"] for p in res["passes"]] == [
        [279900, 279901, 279902, 279903],
        [279904, 279905, 279906, 279907],
        [279908],
    ]
    assert all(len(p["game_command"]) <= executor_handoff.SCAN_COMMAND_CHARS for p in res["passes"])
    assert res["next_game_command"] == "/wqscan 279900 279901 279902 279903"
    # Never invents markets: exact equality with scheduler items.
    assert [c["item"] for c in res["item_coverage"]] == [r["item"] for r in items]
    assert res["item_coverage"][0]["status"] == "stale_or_refresh_requested"
    assert res["item_coverage"][0]["quote_valid_until"] == (NOW - 700) + 900
    assert res["item_coverage"][1]["status"] == "missing"


def test_in_flight_scan_suppresses_duplicate_and_rejects_unauthenticated_or_timed_out():
    items = [{"item": 2835, "name": "Rough Stone"}, {"item": 2840, "name": "Copper Bar"}]
    dec = _decision(_refresh_books_task(items))

    # Full authenticated in-flight scan -> suppress duplicate
    full = plan_quote_pass(
        dec,
        runtime_state={
            "queue_status": "idle",
            "in_flight_scan": {
                "character": "Steve",
                "house": HOUSE,
                "startedAt": NOW - 20,
                "status": "running",
                "items": {"1": 2835, "2": 2840},
            },
        },
        now=NOW,
    )
    assert full["status"] == "scan_in_flight"
    assert full["action"] == "wait_for_scan"
    assert full["duplicate_suppressed"] is True
    assert full["remaining_items"] == []

    # Partial authenticated in-flight scan -> wait, do not collide
    partial = plan_quote_pass(
        dec,
        capture={
            "depthScan": {
                "character": "Steve",
                "house": HOUSE,
                "startedAt": NOW - 15,
                "finishedAt": None,
                "items": [2835],
            }
        },
        now=NOW,
    )
    assert partial["status"] == "scan_in_flight_partial"
    assert partial["action"] == "wait_for_scan"
    assert partial["remaining_items"] == [2840]

    # Unauthenticated runtime in-flight scan (wrong house) -> fail closed exception
    unauth = plan_quote_pass(
        dec,
        runtime_state={
            "in_flight_scan": {
                "character": "Steve",
                "house": 999,
                "startedAt": NOW - 10,
                "items": [2835, 2840],
            }
        },
        now=NOW,
    )
    assert unauth["status"] == "unauthenticated_in_flight_scan"
    assert unauth["action"] == "exception"

    # Timed-out in-flight scan -> fail closed exception
    timed_out = plan_quote_pass(
        dec,
        runtime_state={
            "in_flight_scan": {
                "character": "Steve",
                "house": HOUSE,
                "startedAt": NOW - 300,
                "items": [2835, 2840],
            }
        },
        now=NOW,
    )
    assert timed_out["status"] == "scan_in_flight_timed_out"
    assert timed_out["action"] == "exception"

    # Foreign character's SavedVariables depthScan does NOT suppress Steve's scan
    foreign = plan_quote_pass(
        dec,
        capture={
            "depthScan": {
                "character": "OtherAlt",
                "house": HOUSE,
                "startedAt": NOW - 10,
                "finishedAt": None,
                "items": [2835, 2840],
            }
        },
        now=NOW,
    )
    assert foreign["status"] == "ready_to_scan"
    assert foreign["action"] == "run_scan_pass"


def test_completed_scan_suppresses_duplicate_and_handles_partial_stopped_or_failed_cooldown():
    items = [{"item": 2835, "name": "Rough Stone"}, {"item": 2840, "name": "Copper Bar"}]
    dec = _decision(_refresh_books_task(items), as_of=NOW - 30)

    # Completed Lua-table depthScan matches all items -> collect instead of rescanning!
    done = plan_quote_pass(
        dec,
        capture={
            "depthScan": {
                "character": "Steve",
                "house": HOUSE,
                "startedAt": NOW - 25,
                "finishedAt": NOW - 5,
                "status": "finished",
                "items": {"1": 2835, "2": 2840},
                "passed": {"1": 2835, "2": 2840},
                "failed": {},
            }
        },
        now=NOW,
    )
    assert done["status"] == "scan_completed_collect_state"
    assert done["action"] == "collect_and_recheck"
    assert done["duplicate_suppressed"] is True

    # Completed scan + capture_bags required + unverified bags -> capture_bags_and_collect
    dec_bags = _decision(_refresh_books_task(items, capture_bags=True), as_of=NOW - 30, bags_status="STALE")
    bags_res = plan_quote_pass(
        dec_bags,
        capture={
            "depthScan": {
                "character": "Steve",
                "house": HOUSE,
                "startedAt": NOW - 25,
                "finishedAt": NOW - 5,
                "status": "finished",
                "items": [2835, 2840],
                "passed": [2835, 2840],
            }
        },
        now=NOW,
    )
    assert bags_res["action"] == "capture_bags_and_collect"
    assert bags_res["duplicate_suppressed"] is True

    # Fresh complete books already collected post-decision -> reprice_or_recheck
    fresh = plan_quote_pass(
        dec,
        books={
            2835: {"item": 2835, "ts": NOW - 5, "complete": True, "house": HOUSE},
            2840: {"item": 2840, "ts": NOW - 4, "complete": True, "house": HOUSE},
        },
        now=NOW,
    )
    assert fresh["status"] == "quotes_already_fresh"
    assert fresh["action"] == "reprice_or_recheck"
    assert fresh["duplicate_suppressed"] is True
    assert fresh["command_argv"] == ["./wowq", "report", "--receipt", "--station", "auction_house"]

    # Stopped-early scan (e.g. concurrent browse): item 2835 passed, item 2840 missed -> scan ONLY 2840
    stopped = plan_quote_pass(
        dec,
        capture={
            "depthScan": {
                "character": "Steve",
                "house": HOUSE,
                "startedAt": NOW - 25,
                "finishedAt": NOW - 5,
                "status": "stopped: browse",
                "items": [2835, 2840],
                "passed": [2835],
                "failed": [],
            }
        },
        books={2835: {"item": 2835, "ts": NOW - 10, "complete": True, "house": HOUSE}},
        now=NOW,
    )
    assert stopped["status"] == "ready_to_scan_remaining"
    assert stopped["action"] == "run_scan_pass"
    assert stopped["next_game_command"] == "/wqscan 2840"
    assert stopped["missing_items"] == [2840]

    # Recent failed scan within 60s cooldown -> wait_recheck, do not spam
    failed = plan_quote_pass(
        dec,
        capture={
            "depthScan": {
                "character": "Steve",
                "house": HOUSE,
                "startedAt": NOW - 25,
                "finishedAt": NOW - 20,
                "status": "finished",
                "items": [2835, 2840],
                "passed": [2835],
                "failed": [2840],
            }
        },
        now=NOW,
    )
    assert failed["status"] == "scan_failed_cooldown"
    assert failed["action"] == "wait_recheck"
    assert failed["duplicate_suppressed"] is True
    assert failed["cooldown_items"] == [2840]
    assert failed["recheck_at"] == (NOW - 20) + 60


def test_safe_queue_station_and_browse_gates():
    dec = _decision(_refresh_books_task([{"item": 2835, "name": "Rough Stone"}]))
    assert plan_quote_pass(dec, runtime_state={"native_trip_in_flight": True}, now=NOW)["action"] == "wait_for_safe_queue"
    assert plan_quote_pass(dec, runtime_state={"queue_status": "crafting"}, now=NOW)["action"] == "wait_for_safe_queue"
    assert plan_quote_pass(dec, runtime_state={"browse_scan_in_flight": True}, now=NOW)["action"] == "wait_for_browse_scan"
    assert plan_quote_pass(dec, runtime_state={"auction_house_open": False}, now=NOW)["action"] == "open_auction_house"

    unknown_dec = _decision(_refresh_books_task([{"item": 2835, "name": "Rough Stone"}]), station="unknown")
    assert plan_quote_pass(unknown_dec, now=NOW)["action"] == "exception"

    travel_dec = _decision(
        _refresh_books_task(
            [{"item": 2835, "name": "Rough Stone"}],
            navigate_argv=["./wowq", "navigate", "mailbox", "auction_house"],
        ),
        station="mailbox",
    )
    nav_res = plan_quote_pass(travel_dec, now=NOW)
    assert nav_res["action"] == "navigate_first"
    assert nav_res["navigate_argv"] == ["./wowq", "navigate", "mailbox", "auction_house"]


def test_funded_claim_scan_reuses_quote_pass_without_rebuilding_portfolio():
    items = [{"item": 3478, "name": "Coarse Grinding Stone"},
             {"item": 279944, "name": "Sharpening Wheel"}]
    decision = _decision({"kind": "continue_claim"})
    decision["compact_decision"] = {
        "workflow": "craft_claim", "status": "ready", "action": "refresh_books",
        "limits": {"items": items}, "ids": {"ticket_keys": ["craft:3478:3326"]},
        "navigate_argv": ["./wowq", "navigate", "mailbox", "auction_house"],
    }
    scan = plan_quote_pass(decision, now=NOW)
    assert scan["action"] == "run_scan_pass"
    assert scan["next_game_command"] == "/wqscan 3478 279944"
    on_way = plan_quote_pass({**decision, "station": "mailbox"}, now=NOW)
    assert on_way["action"] == "navigate_first"
    assert on_way["navigate_argv"] == ["./wowq", "navigate", "mailbox", "auction_house"]
    after = plan_quote_pass(
        decision, now=NOW,
        books={row["item"]: {"ts": NOW, "complete": True, "house": HOUSE} for row in items},
    )
    assert after["command_argv"] == ["./wowq", "next-decision", "--station", "auction_house"]
    assert decision["task"]["kind"] == "continue_claim"


def test_refresh_report_and_wait_tasks():
    report_dec = _decision({
        "kind": "refresh_report",
        "station": None,
        "reason": "Reprice portfolio opportunities whose market evidence is complete.",
        "ticket_keys": ["craft:279981:1"],
        "command_argv": ["./wowq", "report"],
    })
    assert plan_quote_pass(report_dec, now=NOW)["action"] == "run_report"
    assert plan_quote_pass(report_dec, now=NOW)["command_argv"] == [
        "./wowq", "report", "--receipt", "--station", "auction_house",
    ]
    assert plan_quote_pass(report_dec, runtime_state={"report_in_flight": True}, now=NOW)["action"] == "wait_for_report"
    assert plan_quote_pass(
        report_dec,
        runtime_state={
            "in_flight_scan": {"character": "Steve", "house": HOUSE, "startedAt": NOW - 5, "items": [2835]}
        },
        now=NOW,
    )["action"] == "wait_for_scan"

    wait_dec = _decision({
        "kind": "wait",
        "station": "auction_house",
        "reason": "Monitor live auction prices while waiting for the next opportunity.",
        "recheck_at": NOW + 45,
        "watch_items": [
            {"item": 2835, "name": "Rough Stone", "book_observed_at": NOW - 200, "refresh_at": NOW + 701}
        ],
    })
    waiting = plan_quote_pass(wait_dec, now=NOW)
    assert waiting["action"] == "wait_until_recheck"
    assert waiting["wait_seconds"] == 45
    assert waiting["watch_coverage"][0]["remaining_valid_seconds"] == 700

    # Watched book updates -> immediately recheck_next_task
    updated = plan_quote_pass(
        wait_dec,
        books={2835: {"item": 2835, "ts": NOW - 5, "complete": True, "house": HOUSE}},
        now=NOW,
    )
    assert updated["status"] == "recheck_due"
    assert updated["action"] == "recheck_next_task"
    assert updated["changed_watch_items"] == [2835]


def test_preserves_owner_handoff_preflight_dashboard_and_passes_through_other_tasks():
    for kind in ("owner_control", "reconcile_inventory", "verify_inventory_dashboard", "bank_quest_items"):
        dec = _decision({"kind": kind, "station": "bank", "reason": "Handoff", "task_id": f"wf_{kind}"})
        res = plan_quote_pass(dec, now=NOW)
        assert res["status"] == "handoff_preserved"
        assert res["action"] == "preserve_handoff"
        assert res["handled"] is False

    # Even if decision has refresh_books, an active preflight handoff queue overrides and preserves handoff!
    queue = {"tasks": []}
    executor_handoff.record_pause(
        queue,
        {
            "queue_status": "idle",
            "active_claim": None,
            "native_trip_in_flight": None,
            "pause_receipt": {"goal_controller": "paused", "active_claim": None, "at": NOW - 100},
        },
        NOW - 100,
    )
    executor_handoff.give_back(queue, NOW - 50)
    scan_dec = _decision(_refresh_books_task([{"item": 2835, "name": "Rough Stone"}]))
    blocked = plan_quote_pass(scan_dec, owner_handoff=queue, now=NOW)
    assert blocked["status"] == "handoff_preserved"
    assert blocked["handoff_kind"] == "reconcile_inventory"

    # Non-quote tasks (craft/mail/checkout) pass through untouched.
    for kind in ("continue_claim", "claim_craft", "claim_craft_batch", "post_stock", "collect_mail"):
        dec = _decision({"kind": kind, "station": "auction_house", "reason": "Ordinary"})
        res = plan_quote_pass(dec, now=NOW)
        assert res["handled"] is False
        assert res["action"] == "pass_through"


def test_plan_quote_pass_from_readonly_sqlite():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE personal (source PRIMARY KEY, observed_at, mtime, payload);
        CREATE TABLE personal_history (source, digest, observed_at, mtime, payload);
        CREATE TABLE depth (id PRIMARY KEY, ts, observed_at, house, item, kind, complete, payload);
    """)
    scan = {
        "character": "Steve",
        "house": HOUSE,
        "startedAt": NOW - 15,
        "finishedAt": NOW - 5,
        "status": "finished",
        "items": {"1": 2835},
        "passed": {"1": 2835},
        "failed": {},
    }
    db.execute("INSERT INTO personal VALUES ('capture', ?, ?, ?)", (NOW - 5, NOW - 5, json.dumps({"depthScan": scan})))
    db.execute("INSERT INTO depth VALUES ('d1', ?, ?, ?, ?, 'commodity', 1, ?)",
               (NOW - 5, NOW - 5, HOUSE, 2835, json.dumps({"ts": NOW - 5})))
    cfg = {"character": CHARACTER, "house": HOUSE, "max_depth_age_minutes": 15}
    dec = _decision(_refresh_books_task([{"item": 2835, "name": "Rough Stone"}]), as_of=NOW - 20)
    res = plan_quote_pass_from_db(db, cfg, dec, now=NOW)
    assert res["status"] == "quotes_already_fresh"
    assert res["action"] == "reprice_or_recheck"
    assert res["duplicate_suppressed"] is True


def test_live_quote_pass_returns_a_fresh_scan_and_collection_after_travel():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE personal (source PRIMARY KEY, observed_at, mtime, payload);
        CREATE TABLE depth (id PRIMARY KEY, ts, observed_at, house, item, kind, complete, payload);
    """)
    cfg = {
        "character": CHARACTER, "house": HOUSE, "max_depth_age_minutes": 15,
        "executor_live_quote_enabled": True, "executor_live_bags_enabled": True,
    }
    route = ["./wowq", "navigate", "mailbox", "auction_house"]
    task = _refresh_books_task([{"item": 2835, "name": "Rough Stone"}], navigate_argv=route)
    departure = plan_quote_pass_from_db(db, cfg, _decision(task, station="mailbox"), now=NOW)
    assert departure["action"] == "navigate_first"
    assert departure["navigate_argv"] == route
    assert departure["on_completed_arrival_argv"] == ["./wowq", "next-decision", "--station", "auction_house"]
    assert "after_completed_scan_argv" not in departure

    arrival = NOW + 10
    scan = plan_quote_pass_from_db(
        db, cfg, _decision(task, station="auction_house", bags_status="STALE"), now=arrival,
    )
    assert scan["action"] == "run_scan_pass"
    assert scan["capture_transport"] == departure["capture_transport"] == "passive_character_feed"
    assert scan["next_game_command"] == "/wqscan 2835"
    assert scan["after_completed_scan_argv"] == [
        "./wowq", "collect", "--receipt", "--station", "auction_house",
        "--live-scan-after", str(arrival), "--scan-item", "2835", "--live-bags-after", str(arrival),
    ]
    assert not any("save" in check.lower() for check in scan["checks"])

    cfg["executor_live_quote_enabled"] = False
    legacy = plan_quote_pass_from_db(db, cfg, _decision(task, station="mailbox"), now=NOW)
    assert legacy["navigate_argv"] == route
    assert "on_completed_arrival_argv" not in legacy


def test_adapter_independent_toggles_precedence_and_cli(tmp_path, capsys):
    dec = _decision(_refresh_books_task([{"item": 2835, "name": "Rough Stone"}]))
    # Default: backwards-compatible no-op, zero extra keys
    attached_noop = attach_executor_passes(dec)
    assert attached_noop == dec
    assert "quote_pass" not in attached_noop and "route_recommendation" not in attached_noop

    resolved_noop = resolve_routine_decision(dec)
    assert resolved_noop["schema"] == ADAPTER_SCHEMA
    assert resolved_noop["mode"] == "disabled"
    assert resolved_noop["action"] == "pass_through"

    # Enable ONLY quote pass -> quote pass runs, route pass stays off
    quote_only = resolve_routine_decision(
        dec,
        flags=PassFlags(route_pass_enabled=False, quote_pass_enabled=True),
        route_evidence={"runner_state": {"native_trip_in_flight": True}},
        now=NOW,
    )
    assert quote_only["source"] == "quote_pass"
    assert quote_only["action"] == "run_scan_pass"
    assert "route_recommendation" not in quote_only

    # Enable BOTH passes while route is in-flight -> route safety takes precedence!
    both_inflight = resolve_routine_decision(
        dec,
        flags=PassFlags(route_pass_enabled=True, quote_pass_enabled=True),
        route_evidence={
            "events": [
                {"event": "station_route_started", "from": "mailbox", "to": "auction_house", "started_at_epoch_ms": NOW * 1000 - 4000}
            ],
            "runner_state": {"native_trip_in_flight": True},
        },
        now=NOW,
        now_epoch_ms=NOW * 1000,
    )
    assert both_inflight["source"] == "route_pass"
    assert both_inflight["action"] == "wait_in_flight"

    # Enable BOTH passes after verified arrival -> quote pass handles refresh_books!
    arrived_ms = NOW * 1000 - 2000
    both_arrived = attach_executor_passes(
        dec,
        flags=PassFlags(route_pass_enabled=True, quote_pass_enabled=True),
        route_evidence={
            "handoff_receipts": {
                "prepared": {"handoff_id": "h1", "station": "auction_house", "plan_sha256": "abc"},
                "arrived": {
                    "handoff_id": "h1", "station": "auction_house", "from": "mailbox", "to": "auction_house",
                    "arrived_at_epoch_ms": arrived_ms, "terminal_sequence": (1 << 44) + 5,
                    "confirmed_release_at_epoch_ms": arrived_ms - 100,
                },
                "ready": {
                    "event": "station_route_interaction_ready", "handoff_id": "h1", "station": "auction_house",
                    "arrived_at_epoch_ms": arrived_ms, "closed_panel_at_epoch_ms": arrived_ms + 50,
                    "usable_until_epoch_ms": arrived_ms + 45_000, "terminal_sequence": (1 << 44) + 5,
                    "confirmed_release_at_epoch_ms": arrived_ms - 100,
                },
            }
        },
        now=NOW,
        now_epoch_ms=NOW * 1000,
    )
    assert both_arrived["route_recommendation"]["next_step"] == "proceed_at_destination"
    assert both_arrived["quote_pass"]["action"] == "run_scan_pass"
    assert both_arrived["routine_decision"]["source"] == "quote_pass"
    assert both_arrived["routine_decision"]["action"] == "run_scan_pass"

    # CLI tests for quote_pass and executor_passes
    dec_path = tmp_path / "decision.json"
    dec_path.write_text(json.dumps(dec))
    assert quote_main(["--decision", str(dec_path), "--now", str(NOW)]) == 0
    assert json.loads(capsys.readouterr().out)["enabled"] is False

    assert quote_main(["--enable-quote-pass", "--decision", str(dec_path), "--now", str(NOW)]) == 0
    assert json.loads(capsys.readouterr().out)["action"] == "run_scan_pass"

    assert adapter_main(["--mode", "attach", "--decision", str(dec_path), "--now", str(NOW)]) == 0
    assert json.loads(capsys.readouterr().out) == dec

    assert adapter_main([
        "--enable-quote-pass", "--mode", "routine", "--compact",
        "--decision", str(dec_path), "--now", str(NOW),
    ]) == 0
    compact_line = capsys.readouterr().out.strip()
    assert "\n" not in compact_line
    parsed_compact = json.loads(compact_line)
    assert parsed_compact["handled"] is True
    assert parsed_compact["action"] == "run_scan_pass"


def test_incomplete_book_overrides_passed_scan_and_uncollected_pre_decision_scan_deduplicates():
    items = [{"item": 2835, "name": "Rough Stone"}, {"item": 2840, "name": "Copper Bar"}]
    dec = _decision(_refresh_books_task(items), as_of=NOW - 30)

    # Incomplete book observed post-decision prevents false duplicate suppression!
    incomplete_res = plan_quote_pass(
        dec,
        capture={
            "depthScan": {
                "character": "Steve",
                "house": HOUSE,
                "startedAt": NOW - 25,
                "finishedAt": NOW - 5,
                "status": "finished",
                "items": [2835, 2840],
                "passed": [2835, 2840],
            }
        },
        books={
            2835: {"item": 2835, "ts": NOW - 5, "complete": True, "house": HOUSE},
            2840: {"item": 2840, "ts": NOW - 5, "complete": False, "house": HOUSE},
        },
        now=NOW,
    )
    assert incomplete_res["action"] == "run_scan_pass"
    assert incomplete_res["missing_items"] == [2840]
    assert incomplete_res["next_game_command"] == "/wqscan 2840"

    # Uncollected scan that finished 5s BEFORE decision as_of (still newer than collected_at) suppresses duplicate!
    dec_after = _decision(_refresh_books_task(items), as_of=NOW)
    uncollected = plan_quote_pass(
        dec_after,
        runtime_state={
            "collected_at": NOW - 60,
            "completed_scan": {
                "character": "Steve",
                "house": HOUSE,
                "startedAt": NOW - 20,
                "finishedAt": NOW - 5,
                "status": "finished",
                "items": [2835, 2840],
                "passed": [2835, 2840],
            },
        },
        now=NOW,
    )
    assert uncollected["status"] == "scan_completed_collect_state"
    assert uncollected["action"] == "collect_and_recheck"
    assert uncollected["duplicate_suppressed"] is True

