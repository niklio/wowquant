import copy
import hashlib
import json
import sqlite3

import pytest

from wowquant.craft_batch import claim_craft_batch
from wowquant.craft_execution import (
    execution_contract,
    opening_stock_plan,
    reconcile_craft_posting_receipt,
)
from wowquant.next_task import next_task
from wowquant.store import craft_claim_posting_receipts, jdump


NOW = 1_796_398_000
REPORT_TS = NOW - 10_000
CLAIMED_AT = NOW - 9_800
BAGS_BASE_AT = NOW - 10_400
STONE = 7964
RAW_STONE = 7912
WHEEL = 279944
STONE_KEY = f"craft:{STONE}:9918"
WHEEL_KEY = f"craft:{WHEEL}:1230171"


def _make_db(tmp_path):
    from wowquant.store import connect

    db_path = tmp_path / "test.sqlite3"
    db = connect(db_path)
    cfg = {
        "wow_root": str(tmp_path),
        "account": "123456789#1",
        "house": 111,
        "faction": "Alliance",
        "character": "Steve-?",
        "max_balance_age_hours": 2,
        "max_depth_age_minutes": 15,
        "max_feed_age_hours": 2,
        "faction_cut": 0.05,
        "neutral_cut": 0.15,
        "default_deposit_rate_24h": 0.6,
        "relist_reserve_cycles": 1.0,
        "character_identity_aliases": {
            "Steve-?": [
                {
                    "character": "Steve Hammerface-?",
                    "verified": True,
                    "account": "123456789#1",
                    "realm": "?",
                    "class": "WARRIOR",
                    "source": "unit test migration",
                }
            ]
        },
        "passive_character_state_path": "",
    }
    return db, cfg


def _seed_claim_and_report(db, cfg, *, planned_stone=1017, stone_deposit_per_unit=24, baseline_bag=0, baseline_aids=None):
    char = cfg["character"]
    alias = "Steve Hammerface-?"
    account = {
        "inventory": {
            alias: {
                "class": "WARRIOR",
                "at": {"bags": BAGS_BASE_AT},
                "places": {"bags": {RAW_STONE: planned_stone, **({STONE: baseline_bag} if baseline_bag else {})}},
            }
        },
        "auctionsByChar": {
            alias: {
                "f": {
                    "at": BAGS_BASE_AT,
                    "rows": {},
                }
            }
        },
        "ledger": {"chars": {alias: {"class": "WARRIOR"}}, "goldLog": {}},
        "itemCache": {
            str(STONE): {"1": "Solid Sharpening Stone", "6": 40},
            str(RAW_STONE): {"1": "Solid Stone", "6": 10},
            str(WHEEL): {"1": "Sharpening Wheel", "6": 10},
        },
    }
    capture = {
        "wallets": {
            "Steve": {"at": NOW - 200, "revision": 141, "amount": 204079, "house": 111, "realm": "?"},
        },
        "mailboxes": {
            "Steve": {"at": BAGS_BASE_AT, "complete": True, "house": 111, "realm": "?", "money": 0, "ahMoney": 0,
                      "wallet_cash": 213463, "wallet_revision": 140},
        },
    }
    stone_deposit_cap = (planned_stone + baseline_bag) * stone_deposit_per_unit
    report = {
        "config": {"character": char, "house": 111, "existing_relist_reserve_gold": 0, "staged_initial_posting_earmark_gold": 0},
        "plan": [
            {
                "key": STONE_KEY,
                "item": STONE,
                "name": "Solid Sharpening Stone",
                "strategy": "craft",
                "output": 1,
                "quantity": planned_stone + baseline_bag,
                "batches": planned_stone,
                "inputs": {RAW_STONE: 1},
                "input_prices": {RAW_STONE: 170},
                "input_names": {RAW_STONE: "Solid Stone"},
                "cost": 170,
                "deposit": stone_deposit_per_unit,
                "target": 235,
                "listing_hours": 24,
                "expected_pnl": 10000,
                "robust_pnl": 5000,
                "forecast": {},
            }
        ],
        "execution_contract": {
            "schema": "wowquant.craft_execution.v1",
            "report_ts": REPORT_TS,
            "character": char,
            "house": 111,
            "status": "CHECK_REQUIRED",
            "locked_units": {},
            "tickets": [
                {
                    "ticket_key": STONE_KEY,
                    "status": "CHECK_REQUIRED",
                    "item": STONE,
                    "name": "Solid Sharpening Stone",
                    "target_output_units": planned_stone + baseline_bag,
                    "owned_output_units": baseline_bag,
                    "craft_batches": planned_stone,
                    "craft_output_units": planned_stone,
                    "post_deposit_copper": stone_deposit_cap,
                    "purchases": [],
                    "ingredients": [{"item": RAW_STONE, "craft_requirement": planned_stone}],
                }
            ],
        },
    }
    claim_id = "cde06113bb4e4018835c2c0d80e0553d"
    with db:
        db.execute("INSERT OR REPLACE INTO personal VALUES (?,?,?,?)", ("account", NOW - 200, NOW - 200, jdump(account)))
        db.execute("INSERT OR REPLACE INTO personal VALUES (?,?,?,?)", ("capture", NOW - 200, NOW - 200, jdump(capture)))
        db.execute("INSERT OR REPLACE INTO reports VALUES (?,?,?)", (REPORT_TS, "rep-digest", jdump(report)))
        db.execute(
            "INSERT INTO craft_execution_claims VALUES (?,?,?,?,?,?,NULL)",
            (claim_id, char, 111, REPORT_TS, STONE_KEY, CLAIMED_AT),
        )
        db.execute("INSERT INTO craft_execution_claim_members VALUES (?,?)", (claim_id, STONE_KEY))
        db.execute(
            """INSERT INTO craft_execution_claim_orders VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                claim_id,
                STONE_KEY,
                STONE,
                "Solid Sharpening Stone",
                planned_stone + baseline_bag,
                baseline_bag,
                planned_stone,
                planned_stone,
                BAGS_BASE_AT,
                baseline_bag,
                0,
                jdump(sorted(baseline_aids or [])),
            ),
        )
    return claim_id, account


def _write_receipt(tmp_path, name, payload):
    path = tmp_path / name
    path.write_text(json.dumps(payload, indent=2))
    return path


def _save_account_history(db, account_payload, observed_at, digest):
    with db:
        db.execute(
            "INSERT INTO personal_history VALUES (?,?,?,?,?)",
            ("account", digest, observed_at, observed_at, jdump(account_payload)),
        )


def _set_current_account(db, account_payload, observed_at):
    with db:
        db.execute(
            "INSERT OR REPLACE INTO personal VALUES (?,?,?,?)",
            ("account", observed_at, observed_at, jdump(account_payload)),
        )


def test_exact_single_snapshot_corroboration_and_live_ledger_combination(tmp_path):
    db, cfg = _make_db(tmp_path)
    claim_id, account = _seed_claim_and_report(db, cfg, planned_stone=1017)
    alias = "Steve Hammerface-?"

    # Immutable history snapshot (like observed_at=1796397501) holds full exact lots 46, 140, 131
    # split across multiple sold sub-rows within the same single snapshot.
    # Also reproduce addon's remembered old 2h rate (row7=2c/unit with row8=False from LG:DepositFor).
    hist_acc = copy.deepcopy(account)
    hist_acc["auctionsByChar"][alias]["f"] = {
        "at": NOW - 500,
        "rows": {
            "1": {"1": STONE, "2": 20, "3": 235, "4": "sold", "5": NOW + 600, "6": 348422537, "7": 40, "8": False},
            "2": {"1": STONE, "2": 26, "3": 235, "4": "sold", "5": NOW + 620, "6": 348422537, "7": 52, "8": False},
            "3": {"1": STONE, "2": 140, "3": 223, "4": "sold", "5": NOW + 700, "6": 348515712, "7": 280, "8": False},
            "4": {"1": STONE, "2": 131, "3": 223, "4": "sold", "5": NOW + 800, "6": 348596190, "7": 262, "8": False},
        },
    }
    _save_account_history(db, hist_acc, NOW - 490, "hist-full-317")
    # Independent captured wallet window: 213463 before posts -> 205855 after posts (exact delta 7608).
    with db:
        db.execute(
            "INSERT INTO personal_history VALUES (?,?,?,?,?)",
            ("capture", "cap-pre-317", NOW - 4500, NOW - 4500, jdump({
                "wallets": {"Steve": {"at": NOW - 4500, "revision": 140, "amount": 213463, "house": 111, "realm": "?"}}
            })),
        )
        db.execute(
            "INSERT INTO personal_history VALUES (?,?,?,?,?)",
            ("capture", "cap-post-317", NOW - 490, NOW - 490, jdump({
                "wallets": {"Steve": {"at": NOW - 495, "revision": 140, "amount": 205855, "house": 111, "realm": "?"}}
            })),
        )

    # Current snapshot: 18 of 46 already matured/delivered, plus new post-reboot 74 active lot in ledger.
    cur_acc = copy.deepcopy(account)
    cur_acc["inventory"][alias]["at"]["bags"] = NOW - 100
    cur_acc["inventory"][alias]["places"]["bags"] = {RAW_STONE: 626}
    cur_acc["auctionsByChar"][alias]["f"] = {
        "at": NOW - 120,
        "rows": {
            "1": {"1": STONE, "2": 28, "3": 235, "4": "sold", "5": NOW + 600, "6": 348422537, "7": 672, "8": False},
            "2": {"1": STONE, "2": 140, "3": 223, "4": "sold", "5": NOW + 700, "6": 348515712, "7": 3360, "8": False},
            "3": {"1": STONE, "2": 131, "3": 223, "4": "sold", "5": NOW + 800, "6": 348596190, "7": 3144, "8": False},
            "4": {"1": STONE, "2": 74, "3": 241, "4": "lowest", "5": NOW + 86000, "6": 348907187, "7": 1776, "8": False},
        },
    }
    _set_current_account(db, cur_acc, NOW - 100)
    with db:
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("dep-74", NOW - 120, alias, "deposit", STONE, 74, 1776, 0, "recorded", json.dumps({"ah": "f"})),
        )
        db.execute(
            "INSERT INTO personal_auction_events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("ev-app-74", NOW - 120, NOW - 100, 1, 1, "Steve", "?", 111, "appeared", 348907187, STONE, 74, 241, "{}"),
        )

    # Before reconciliation: fails closed because 373 observed > 74 ledger deposit.
    before = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert before["craft_gate"] == "waiting_for_evidence"
    assert before["orders"][0]["progress"]["status"] == "ambiguous"

    r1 = _write_receipt(tmp_path, "r1.json", {
        "ts": NOW - 4000, "claim_id": claim_id, "item": STONE, "quantity": 46,
        "unit_copper": 235, "listing_hours": 24, "deposit_copper": 1104,
        "wallet_before": 213463, "wallet_after": 212359,
    })
    r2 = _write_receipt(tmp_path, "r2.json", {
        "ts": NOW - 3200, "claim_id": claim_id, "item": STONE, "quantity": 140,
        "unit_copper": 223, "hours": 24, "deposit": 3360,
        "wallet_before": 212359, "wallet_after": 208999,
    })
    r3 = _write_receipt(tmp_path, "r3.json", {
        "ts": NOW - 2400, "claim_id": claim_id, "item": STONE, "quantity": 131,
        "unit_copper": 223, "hours": 24, "deposit": 3144,
        "wallet_before": 208999, "wallet_after": 205855,
    })
    r4_dup_ledger = _write_receipt(tmp_path, "r4_74.json", {
        "ts": NOW - 100, "claim_id": claim_id, "item": STONE, "quantity": 74,
        "unit_copper": 241, "listing_hours": 24, "deposit_copper": 1776,
        "wallet_before": 205855, "wallet_after": 204079,
    })

    # Reconciling the already-recorded 74-unit ledger post MUST be rejected (no double-counting).
    dup_res = reconcile_craft_posting_receipt(db, cfg, claim_id, STONE_KEY, 348907187, r4_dup_ledger, NOW)
    assert dup_res["status"] == "BLOCKED"
    assert "already-recorded addon ledger deposit" in dup_res["blockers"][0]

    for aid, rpath in ((348422537, r1), (348515712, r2), (348596190, r3)):
        res = reconcile_craft_posting_receipt(db, cfg, claim_id, STONE_KEY, aid, rpath, NOW, note="pre-reboot")
        assert res["status"] == "RECONCILED"
        assert res["receipt"]["receipt_sha256"] == hashlib.sha256(rpath.read_bytes()).hexdigest()

    # Now next_task verifies exactly 391 posted (74 ledger + 317 reconciled), 626 remaining & authorized.
    after = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert after["craft_gate"] == "ready"
    order = after["orders"][0]
    assert order["progress"]["status"] == "verified"
    assert order["progress"]["posted_output_units"] == 391
    assert order["progress"]["reconciled_posted_output_units"] == 317
    assert order["progress"]["reconciled_receipt_count"] == 3
    assert order["progress"]["completed_output_units"] == 391
    assert order["progress"]["remaining_craft_units"] == 626
    assert order["progress"]["remaining_craft_batches"] == 626
    assert order["materials"]["status"] == "ready"
    assert order["materials"]["can_craft_now"] is True
    assert order["materials"]["authorized_batches_now"] == 626

    # Even after all 317 + 74 sold rows disappear from current auctionsByChar, progress remains exact 391/626!
    cur_acc["auctionsByChar"][alias]["f"] = {"at": NOW + 50, "rows": {}}
    cur_acc["inventory"][alias]["at"]["bags"] = NOW + 60
    _set_current_account(db, cur_acc, NOW + 60)
    with db:
        for seq, aid in enumerate((348422537, 348515712, 348596190, 348907187), start=10):
            db.execute(
                "INSERT INTO personal_auction_events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (f"ev-dis-{aid}", NOW + 50, NOW + 60, 1, seq, "Steve", "?", 111, "disappeared", aid, STONE, None, None, "{}"),
            )
    after_vanished = next_task(db, cfg, NOW + 70, station="auction_house")["task"]
    assert after_vanished["craft_gate"] == "ready"
    assert after_vanished["orders"][0]["progress"]["posted_output_units"] == 391
    assert after_vanished["orders"][0]["progress"]["remaining_craft_units"] == 626


def test_supports_server_2h_and_8h_durations_and_rejects_unsupported_durations(tmp_path):
    db, cfg = _make_db(tmp_path)
    claim_id, account = _seed_claim_and_report(db, cfg, planned_stone=200)
    alias = "Steve Hammerface-?"

    snap_acc = copy.deepcopy(account)
    snap_acc["auctionsByChar"][alias]["f"] = {
        "at": NOW - 200,
        "rows": {
            "1": {"1": STONE, "2": 20, "3": 235, "4": "sold", "5": NOW + 600, "6": 500001, "7": 120, "8": False},
            "2": {"1": STONE, "2": 30, "3": 235, "4": "sold", "5": NOW + 600, "6": 500002, "7": 240, "8": False},
            "3": {"1": STONE, "2": 10, "3": 235, "4": "sold", "5": NOW + 600, "6": 500003, "7": 240, "8": False},
            "4": {"1": STONE, "2": 10, "3": 235, "4": "sold", "5": NOW + 600, "6": 500004, "7": 240, "8": False},
        },
    }
    snap_acc["inventory"][alias]["at"]["bags"] = NOW - 100
    snap_acc["inventory"][alias]["places"]["bags"] = {RAW_STONE: 150}
    _set_current_account(db, snap_acc, NOW - 100)

    r_2h = _write_receipt(tmp_path, "r_2h.json", {
        "ts": NOW - 500, "claim_id": claim_id, "item": STONE, "quantity": 20,
        "unit_copper": 235, "listing_hours": 2, "deposit_copper": 120,
        "wallet_before": 100000, "wallet_after": 99880,
    })
    r_8h = _write_receipt(tmp_path, "r_8h.json", {
        "ts": NOW - 400, "claim_id": claim_id, "item": STONE, "quantity": 30,
        "unit_copper": 235, "hours": 8, "deposit": 240,
        "wallet_before": 99880, "wallet_after": 99640,
    })
    assert reconcile_craft_posting_receipt(db, cfg, claim_id, STONE_KEY, 500001, r_2h, NOW)["status"] == "RECONCILED"
    assert reconcile_craft_posting_receipt(db, cfg, claim_id, STONE_KEY, 500002, r_8h, NOW)["status"] == "RECONCILED"

    # Unsupported durations (12h, 48h) MUST be rejected.
    for bad_hours, aid in ((12, 500003), (48, 500004)):
        bad_r = _write_receipt(tmp_path, f"r_{bad_hours}h.json", {
            "ts": NOW - 300, "claim_id": claim_id, "item": STONE, "quantity": 10,
            "unit_copper": 235, "listing_hours": bad_hours, "deposit_copper": 240,
            "wallet_before": 99640, "wallet_after": 99400,
        })
        res = reconcile_craft_posting_receipt(db, cfg, claim_id, STONE_KEY, aid, bad_r, NOW)
        assert res["status"] == "BLOCKED"
        assert "listing_hours" in res["blockers"][0]

    # While un-reconciled lots 500003/500004 remain observed (70 observed > 50 reconciled), next_task MUST hold.
    held = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert held["craft_gate"] == "waiting_for_evidence"
    assert held["orders"][0]["progress"]["status"] == "ambiguous"

    # When only the two valid 2h/8h lots are present (50 observed == 50 reconciled), next_task is ready.
    clean_snap = copy.deepcopy(snap_acc)
    clean_snap["auctionsByChar"][alias]["f"]["rows"] = {
        "1": snap_acc["auctionsByChar"][alias]["f"]["rows"]["1"],
        "2": snap_acc["auctionsByChar"][alias]["f"]["rows"]["2"],
    }
    _set_current_account(db, clean_snap, NOW - 100)
    task = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert task["craft_gate"] == "ready"
    assert task["orders"][0]["progress"]["posted_output_units"] == 50
    assert task["orders"][0]["progress"]["remaining_craft_units"] == 150


def test_rejects_reconciled_deposits_exceeding_captured_wallet_window_delta(tmp_path):
    db, cfg = _make_db(tmp_path)
    claim_id, account = _seed_claim_and_report(db, cfg, planned_stone=300)
    alias = "Steve Hammerface-?"

    snap = copy.deepcopy(account)
    snap["auctionsByChar"][alias]["f"] = {
        "at": NOW - 200,
        "rows": {
            "1": {"1": STONE, "2": 50, "3": 235, "4": "sold", "5": NOW + 600, "6": 610001, "7": 100, "8": False},
        },
    }
    _set_current_account(db, snap, NOW - 150)
    # Captured wallet window shows only 1199 copper dropped (1 copper short of claimed 1200 deposit).
    with db:
        db.execute(
            "INSERT INTO personal_history VALUES (?,?,?,?,?)",
            ("capture", "cap-w-pre", NOW - 600, NOW - 600, jdump({
                "wallets": {"Steve": {"at": NOW - 600, "revision": 140, "amount": 100000, "house": 111, "realm": "?"}}
            })),
        )
        db.execute(
            "INSERT INTO personal_history VALUES (?,?,?,?,?)",
            ("capture", "cap-w-post", NOW - 300, NOW - 300, jdump({
                "wallets": {"Steve": {"at": NOW - 300, "revision": 140, "amount": 98801, "house": 111, "realm": "?"}}
            })),
        )

    r_over_wallet = _write_receipt(tmp_path, "r_over_wallet.json", {
        "ts": NOW - 450, "claim_id": claim_id, "item": STONE, "quantity": 50,
        "unit_copper": 235, "listing_hours": 24, "deposit_copper": 1200,
        "wallet_before": 100000, "wallet_after": 98800,
    })
    res = reconcile_craft_posting_receipt(db, cfg, claim_id, STONE_KEY, 610001, r_over_wallet, NOW)
    assert res["status"] == "BLOCKED"
    assert "captured wallet delta" in res["blockers"][0]


def test_rejects_inflated_quantity_backed_only_by_partial_or_repeated_snapshots(tmp_path):
    db, cfg = _make_db(tmp_path)
    claim_id, account = _seed_claim_and_report(db, cfg, planned_stone=500)
    alias = "Steve Hammerface-?"

    # Two separate snapshots each show 28 units of auction 700001 (must NEVER sum to 56,
    # and must NOT corroborate an inflated receipt claiming 46!).
    s1 = copy.deepcopy(account)
    s1["auctionsByChar"][alias]["f"] = {
        "at": NOW - 400,
        "rows": {"1": {"1": STONE, "2": 28, "3": 235, "4": "sold", "5": NOW + 600, "6": 700001, "7": 672, "8": False}},
    }
    _save_account_history(db, s1, NOW - 390, "partial-s1")

    s2 = copy.deepcopy(account)
    s2["auctionsByChar"][alias]["f"] = {
        "at": NOW - 300,
        "rows": {"1": {"1": STONE, "2": 28, "3": 235, "4": "sold", "5": NOW + 600, "6": 700001, "7": 672, "8": False}},
    }
    _save_account_history(db, s2, NOW - 290, "partial-s2")
    _set_current_account(db, s2, NOW - 200)

    inflated_46 = _write_receipt(tmp_path, "inflated_46.json", {
        "ts": NOW - 500, "claim_id": claim_id, "item": STONE, "quantity": 46,
        "unit_copper": 235, "listing_hours": 24, "deposit_copper": 1104,
        "wallet_before": 213463, "wallet_after": 212359,
    })
    res_46 = reconcile_craft_posting_receipt(db, cfg, claim_id, STONE_KEY, 700001, inflated_46, NOW)
    assert res_46["status"] == "BLOCKED"
    assert "exact whole-lot quantity corroboration" in res_46["blockers"][0]

    summed_56 = _write_receipt(tmp_path, "summed_56.json", {
        "ts": NOW - 500, "claim_id": claim_id, "item": STONE, "quantity": 56,
        "unit_copper": 235, "listing_hours": 24, "deposit_copper": 1344,
        "wallet_before": 213463, "wallet_after": 212119,
    })
    res_56 = reconcile_craft_posting_receipt(db, cfg, claim_id, STONE_KEY, 700001, summed_56, NOW)
    assert res_56["status"] == "BLOCKED"
    assert "exact whole-lot quantity corroboration" in res_56["blockers"][0]


def test_enforces_original_order_quantity_and_deposit_caps(tmp_path):
    db, cfg = _make_db(tmp_path)
    # Original order: 100 units, deposit cap = 100 * 24 = 2400c.
    claim_id, account = _seed_claim_and_report(db, cfg, planned_stone=100, stone_deposit_per_unit=24)
    alias = "Steve Hammerface-?"

    snap = copy.deepcopy(account)
    snap["auctionsByChar"][alias]["f"] = {
        "at": NOW - 200,
        "rows": {
            "1": {"1": STONE, "2": 60, "3": 235, "4": "sold", "5": NOW + 600, "6": 800001, "7": 1440, "8": False},
            "2": {"1": STONE, "2": 50, "3": 235, "4": "sold", "5": NOW + 600, "6": 800002, "7": 1200, "8": False},
            "3": {"1": STONE, "2": 40, "3": 235, "4": "sold", "5": NOW + 600, "6": 800003, "7": 1200, "8": True},
        },
    }
    _set_current_account(db, snap, NOW - 150)

    r1 = _write_receipt(tmp_path, "cap_r1.json", {
        "ts": NOW - 500, "claim_id": claim_id, "item": STONE, "quantity": 60,
        "unit_copper": 235, "listing_hours": 24, "deposit_copper": 1440,
        "wallet_before": 100000, "wallet_after": 98560,
    })
    assert reconcile_craft_posting_receipt(db, cfg, claim_id, STONE_KEY, 800001, r1, NOW)["status"] == "RECONCILED"

    # 60 + 50 = 110 > 100 original order quantity cap -> rejected.
    r_over_qty = _write_receipt(tmp_path, "cap_over_qty.json", {
        "ts": NOW - 400, "claim_id": claim_id, "item": STONE, "quantity": 50,
        "unit_copper": 235, "listing_hours": 24, "deposit_copper": 1200,
        "wallet_before": 98560, "wallet_after": 97360,
    })
    res_qty = reconcile_craft_posting_receipt(db, cfg, claim_id, STONE_KEY, 800002, r_over_qty, NOW)
    assert res_qty["status"] == "BLOCKED"
    assert "quantity cap" in res_qty["blockers"][0]

    # 60 + 40 = 100 (within qty cap), but 1440 + 1200 = 2640 > 2400 deposit cap -> rejected.
    r_over_dep = _write_receipt(tmp_path, "cap_over_dep.json", {
        "ts": NOW - 350, "claim_id": claim_id, "item": STONE, "quantity": 40,
        "unit_copper": 235, "listing_hours": 24, "deposit_copper": 1200,
        "wallet_before": 98560, "wallet_after": 97360,
    })
    res_dep = reconcile_craft_posting_receipt(db, cfg, claim_id, STONE_KEY, 800003, r_over_dep, NOW)
    assert res_dep["status"] == "BLOCKED"
    assert "deposit cap" in res_dep["blockers"][0]


def test_negative_guards_baseline_wallet_provenance_lifecycle_and_tamper(tmp_path):
    db, cfg = _make_db(tmp_path)
    claim_id, account = _seed_claim_and_report(db, cfg, planned_stone=300, baseline_aids=[999000])
    alias = "Steve Hammerface-?"

    snap = copy.deepcopy(account)
    snap["inventory"][alias]["at"]["bags"] = NOW - 100
    snap["inventory"][alias]["places"]["bags"] = {RAW_STONE: 250}
    snap["auctionsByChar"][alias]["f"] = {
        "at": NOW - 200,
        "rows": {
            "1": {"1": STONE, "2": 50, "3": 235, "4": "sold", "5": NOW + 600, "6": 900001, "7": 1200, "8": False},
            "2": {"1": STONE, "2": 50, "3": 235, "4": "sold", "5": NOW + 600, "6": 999000, "7": 1200, "8": False},
            "3": {"1": STONE, "2": 50, "3": 235, "4": "sold", "5": NOW + 600, "6": 900002, "7": 1200, "8": False},
        },
    }
    _set_current_account(db, snap, NOW - 100)

    # 1. Baseline auction_id cannot be reconciled.
    r_base = _write_receipt(tmp_path, "r_base.json", {
        "ts": NOW - 500, "claim_id": claim_id, "item": STONE, "quantity": 50,
        "unit_copper": 235, "listing_hours": 24, "deposit_copper": 1200,
        "wallet_before": 100000, "wallet_after": 98800,
    })
    res_base = reconcile_craft_posting_receipt(db, cfg, claim_id, STONE_KEY, 999000, r_base, NOW)
    assert res_base["status"] == "BLOCKED"
    assert "baseline" in res_base["blockers"][0]

    # 2. Wallet debit mismatch rejected.
    r_bad_wallet = _write_receipt(tmp_path, "r_bad_wallet.json", {
        "ts": NOW - 500, "claim_id": claim_id, "item": STONE, "quantity": 50,
        "unit_copper": 235, "listing_hours": 24, "deposit_copper": 1200,
        "wallet_before": 100000, "wallet_after": 98900,
    })
    res_w = reconcile_craft_posting_receipt(db, cfg, claim_id, STONE_KEY, 900001, r_bad_wallet, NOW)
    assert res_w["status"] == "BLOCKED"
    assert "wallet debit" in res_w["blockers"][0]

    # 3. Wrong claim_id rejected.
    r_wrong_claim = _write_receipt(tmp_path, "r_wrong_claim.json", {
        "ts": NOW - 500, "claim_id": "other-claim", "item": STONE, "quantity": 50,
        "unit_copper": 235, "listing_hours": 24, "deposit_copper": 1200,
        "wallet_before": 100000, "wallet_after": 98800,
    })
    res_c = reconcile_craft_posting_receipt(db, cfg, claim_id, STONE_KEY, 900001, r_wrong_claim, NOW)
    assert res_c["status"] == "BLOCKED"
    assert "claim_id" in res_c["blockers"][0]

    # 4. Uncorroborated auction_id rejected.
    res_uncorr = reconcile_craft_posting_receipt(db, cfg, claim_id, STONE_KEY, 999999, r_base, NOW)
    assert res_uncorr["status"] == "BLOCKED"
    assert "no post-claim server auction evidence" in res_uncorr["blockers"][0]

    # 5. Valid reconcile of 900001 succeeds; duplicate auction_id and duplicate receipt digest rejected.
    assert reconcile_craft_posting_receipt(db, cfg, claim_id, STONE_KEY, 900001, r_base, NOW)["status"] == "RECONCILED"
    assert reconcile_craft_posting_receipt(db, cfg, claim_id, STONE_KEY, 900001, r_base, NOW)["status"] == "BLOCKED"
    assert reconcile_craft_posting_receipt(db, cfg, claim_id, STONE_KEY, 900002, r_base, NOW)["status"] == "BLOCKED"

    # 6. Unreconciled vanished auction still fails closed to ambiguous when ledger_posted == 0.
    with db:
        db.execute(
            "INSERT INTO personal_auction_events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("ev-unrec-dis", NOW - 150, NOW - 100, 1, 2, "Steve", "?", 111, "sold_status", 900002, STONE, 50, 235, "{}"),
        )
    unrec_task = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert unrec_task["craft_gate"] == "waiting_for_evidence"
    assert unrec_task["orders"][0]["progress"]["status"] == "ambiguous"
    with db:
        db.execute("DELETE FROM personal_auction_events WHERE id='ev-unrec-dis'")

    # 7. Non-posting ledger event (sale / cancelled) STILL fails closed to ambiguous even with reconciled receipts.
    with db:
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("sale-1", NOW - 110, alias, "sale", STONE, 50, 11162, 0, "recorded", json.dumps({"ah": "f"})),
        )
    sale_task = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert sale_task["craft_gate"] == "waiting_for_evidence"
    assert sale_task["orders"][0]["progress"]["status"] == "ambiguous"
    assert "Non-posting ledger event (sale)" in sale_task["orders"][0]["progress"]["reason"]
    with db:
        db.execute("DELETE FROM ledger WHERE id='sale-1'")

    # 8. If a real ledger deposit later appears overlapping the reconciled receipt, read-time fails closed!
    with db:
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("late-dep", NOW - 495, alias, "deposit", STONE, 50, 1200, 0, "recorded", json.dumps({"ah": "f"})),
        )
    overlap_task = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert overlap_task["craft_gate"] == "waiting_for_evidence"
    assert overlap_task["orders"][0]["progress"]["status"] == "ambiguous"
    assert "overlaps a recorded ledger deposit" in overlap_task["orders"][0]["progress"]["reason"]
    with db:
        db.execute("DELETE FROM ledger WHERE id='late-dep'")

    # 9. Bag snapshot predating reconciled receipt posted_at -> stale_inventory (never double-count).
    snap["inventory"][alias]["at"]["bags"] = NOW - 550
    _set_current_account(db, snap, NOW - 100)
    stale_task = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert stale_task["craft_gate"] == "waiting_for_evidence"
    assert stale_task["orders"][0]["progress"]["status"] == "stale_inventory"
    snap["inventory"][alias]["at"]["bags"] = NOW - 100
    _set_current_account(db, snap, NOW - 100)

    # 10. Tampered DB receipt row (corrupted sha256) fails closed at read-time.
    with db:
        db.execute("UPDATE craft_execution_claim_posting_receipts SET receipt_sha256='not-a-sha'")
    tamper_task = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert tamper_task["craft_gate"] == "waiting_for_evidence"
    assert tamper_task["orders"][0]["progress"]["status"] == "ambiguous"
    assert "provenance" in tamper_task["orders"][0]["progress"]["reason"]


def test_readonly_legacy_db_without_receipts_table_still_works(tmp_path):
    db, cfg = _make_db(tmp_path)
    claim_id, account = _seed_claim_and_report(db, cfg, planned_stone=100)
    alias = "Steve Hammerface-?"
    account["inventory"][alias]["at"]["bags"] = NOW - 50
    account["inventory"][alias]["places"]["bags"] = {RAW_STONE: 100}
    _set_current_account(db, account, NOW - 50)
    with db:
        db.execute("DROP TABLE craft_execution_claim_posting_receipts")
    db.close()

    ro = sqlite3.connect((tmp_path / "test.sqlite3").as_uri() + "?mode=ro", uri=True)
    ro.row_factory = sqlite3.Row
    try:
        res = next_task(ro, cfg, NOW, station="auction_house")
        assert res["task"]["kind"] == "continue_claim"
        assert res["task"]["craft_gate"] == "ready"
        assert res["task"]["orders"][0]["progress"]["remaining_craft_units"] == 100
        assert craft_claim_posting_receipts(ro, claim_id) == []
    finally:
        ro.close()
