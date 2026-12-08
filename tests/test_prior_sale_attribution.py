import copy
import hashlib
import json
import os
import sqlite3
from pathlib import Path

import pytest

from wowquant.craft_execution import (
    CLOCK_SKEW_TOLERANCE_SECONDS,
    MAX_SOLD_CHUNK_DELIVERY_SECONDS,
    MIN_SOLD_CHUNK_DELIVERY_SECONDS,
    _post_settlement_active_conserved,
    _post_settlement_active_to_unmatured_sold_conserved,
    attribute_pre_claim_sales,
    reconcile_craft_posting_receipt,
)
from wowquant.executor_decision import next_decision
from wowquant.next_task import next_task
from wowquant.store import connect, jdump, saved


NOW = 1_796_407_500
REPORT_TS = 1_796_405_014
MB_AT = 1_796_405_344
EARLY_OA_AT = 1_796_404_148
BASE_OA_AT = 1_796_406_283
CUTOFF = 1_796_406_336
BASE_OBS_AT = 1_796_406_347
CLAIMED_AT = 1_796_406_389
SALE_TS_1 = 1_796_406_768
SALE_TS_2 = 1_796_406_855
BAGS_POST_AT = 1_796_407_053

STONE = 7964
RAW_STONE = 7912
KIT = 279968
BANDAGE = 1251
WATER = 159
STONE_KEY = f"craft:{STONE}:9918"
KIT_KEY = f"craft:{KIT}:1230117"
CLAIM_ID = "77f09a5f2a9846fc9cd72aa03c5c1a63"
ALIAS_CHAR = "Steve Hammerface-?"


def _make_cfg(tmp_path):
    return {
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
                    "character": ALIAS_CHAR,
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


def _capture_payload(oa_at, oa_rows, *, mb_at=MB_AT, mb_complete=True, oa_complete=True, wallet_at=CUTOFF, wallet_amount=237736):
    return {
        "ownedAuctions": {
            "Steve-?@111:faction": {
                "at": oa_at,
                "character": "Steve",
                "market": "faction",
                "complete": oa_complete,
                "house": 111,
                "realm": "?",
                "rows": {str(i + 1): row for i, row in enumerate(oa_rows)},
            }
        },
        "mailboxes": {
            "Steve": {
                "at": mb_at,
                "complete": mb_complete,
                "house": 111,
                "realm": "?",
                "total": 0,
                "loaded": 0,
                "money": 0,
                "ahMoney": 0,
                "wallet_cash": wallet_amount,
                "wallet_revision": 173,
            }
        },
        "wallets": {
            "Steve": {
                "at": wallet_at,
                "revision": 173,
                "amount": wallet_amount,
                "house": 111,
                "realm": "?",
            }
        },
    }


def _oa_row(aid, unit_price, qty, ends_at, *, status=1, item=STONE):
    return {
        "auctionID": aid,
        "item": item,
        "quantity": qty,
        "unitPrice": unit_price,
        "total": unit_price * qty,
        "rawBuyout": unit_price * qty,
        "status": status,
        "endsAt": ends_at,
        "timeLeft": max(0, ends_at - BASE_OA_AT),
    }


def _insert_capture_history(db, obs_at, payload, *, file_mtime=None):
    raw = jdump(payload)
    digest = hashlib.sha256(f"{obs_at}:{raw}".encode()).hexdigest()
    with db:
        db.execute(
            "INSERT OR REPLACE INTO personal_history VALUES (?,?,?,?,?)",
            ("capture", digest, obs_at, file_mtime or obs_at, raw),
        )


def _insert_sale(db, sale_id, ts, qty, unit_price, deposit, *, cut=None, item=STONE,
                 item_name="Solid Sharpening Stone", add_invoice=True, invoice_ts=None,
                 invoice_seq=2200, mail_key=None, subject=None, note_override=None,
                 invoice_bid_override=None, invoice_cut_override=None, invoice_obs_at=None,
                 quality="recorded", market="f", character=ALIAS_CHAR):
    gross = qty * unit_price
    consignment = (gross * 5) // 100 if cut is None else cut
    money = gross - consignment + deposit
    if note_override is not None:
        note = note_override
    else:
        g, rem = divmod(consignment, 10000)
        s, c = divmod(rem, 100)
        parts = []
        if g:
            parts.append(f"{g}g")
        if s or g:
            parts.append(f"{s}s")
        parts.append(f"{c}c")
        note = "AH cut " + " ".join(parts)
    ledger_payload = {
        "note": note,
        "t": ts,
        "char": character,
        "type": "sale",
        "itemID": item,
        "amount": money,
        "refund": deposit,
        "qty": qty,
        "ah": market,
        "name": item_name,
    }
    with db:
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            (sale_id, ts, character, "sale", item, float(qty), float(money), float(deposit),
             quality, jdump(ledger_payload)),
        )
        if add_invoice:
            ev_ts = ts - 1 if invoice_ts is None else invoice_ts
            ev_obs = (ev_ts + 20) if invoice_obs_at is None else invoice_obs_at
            ev_bid = gross if invoice_bid_override is None else invoice_bid_override
            ev_cut = consignment if invoice_cut_override is None else invoice_cut_override
            ev_money = ev_bid - ev_cut + deposit
            mk = mail_key or (
                f"Steve|?|111|Auction successful: {item_name} ({qty})|seller|"
                f"{item_name}|{qty}|{qty}|499721|{invoice_seq}"
            )
            subj = subject or f"Auction successful: {item_name} ({qty})"
            ev_payload = {
                "kind": "mail_settlement",
                "character": "Steve",
                "realm": "?",
                "house": 111,
                "faction": "Alliance",
                "market": "unknown",
                "sender": "Alliance Auction House",
                "subject": subj,
                "itemName": item_name,
                "quantity": qty,
                "bid": ev_bid,
                "consignment": ev_cut,
                "deposit": deposit,
                "money": ev_money,
                "mailKey": mk,
                "at": ev_ts,
                "epoch": 1795983863,
                "seq": invoice_seq,
            }
            db.execute(
                "INSERT INTO personal_auction_events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (f"ev-{sale_id}", ev_ts, ev_obs, 1795983863, invoice_seq, "Steve", "?", 111,
                 "mail_settlement", None, None, qty, None, jdump(ev_payload)),
            )


def _seed_workspace_case(tmp_path, *, baseline_extra_rows=(), early_extra_rows=(),
                         include_early_snapshot=True, base_oa_at=BASE_OA_AT, mb_at=MB_AT,
                         bag_stone=0, bag_raw_stone=832, bag_at=BAGS_POST_AT,
                         baseline_aids=None, base_obs_at=BASE_OBS_AT):
    db = connect(tmp_path / "test.sqlite3")
    cfg = _make_cfg(tmp_path)

    # Pre-claim snapshots mirroring actual production lot 349596022 (8 matured + 33 pending = 41 @ 235c)
    # plus 349668004 (38 @ 236c), 349564414 (26 @ 239c), 349631194 (46 @ 238c).
    early_rows = [
        _oa_row(349596022, 235, 8, 1_796_406_272),  # matures 11s before BASE_OA_AT, after MB_AT!
        _oa_row(349596022, 235, 33, 1_796_406_583),
        _oa_row(349668004, 236, 24, 1_796_406_745),
        _oa_row(349668004, 236, 14, 1_796_406_799),
        _oa_row(349564414, 239, 26, 1_796_406_821),
        _oa_row(349631194, 238, 46, 1_796_406_803),
        *early_extra_rows,
    ]
    base_rows = [
        _oa_row(349596022, 235, 33, 1_796_406_583),
        _oa_row(349668004, 236, 24, 1_796_406_745),
        _oa_row(349668004, 236, 14, 1_796_406_799),
        _oa_row(349564414, 239, 26, 1_796_406_821),
        _oa_row(349631194, 238, 46, 1_796_406_803),
        *baseline_extra_rows,
    ]
    aids = sorted({r["auctionID"] for r in base_rows}) if baseline_aids is None else list(baseline_aids)

    account = {
        "inventory": {
            ALIAS_CHAR: {
                "class": "WARRIOR",
                "at": {"bags": bag_at},
                "places": {
                    "bags": {
                        RAW_STONE: bag_raw_stone,
                        BANDAGE: 48,
                        WATER: 16,
                        **({STONE: bag_stone} if bag_stone else {}),
                    }
                },
            }
        },
        "auctionsByChar": {
            ALIAS_CHAR: {
                "f": {
                    "at": base_oa_at,
                    "rows": {
                        str(i + 1): {"1": r["item"], "2": r["quantity"], "3": r["unitPrice"],
                                     "4": "sold" if r["status"] == 1 else "active", "6": r["auctionID"]}
                        for i, r in enumerate(base_rows)
                    },
                }
            }
        },
        "ledger": {"chars": {ALIAS_CHAR: {"class": "WARRIOR"}}, "goldLog": {}},
        "itemCache": {
            str(STONE): {"1": "Solid Sharpening Stone", "6": 40},
            str(RAW_STONE): {"1": "Solid Stone", "6": 10},
            str(KIT): {"1": "First Aid Kit", "6": 10},
            str(BANDAGE): {"1": "Linen Bandage", "6": 2},
            str(WATER): {"1": "Refreshing Spring Water", "6": 1},
        },
    }
    report = {
        "as_of": REPORT_TS,
        "house": 111,
        "character": "Steve-?",
        "account": {"cash": 350254},
        "plan": [
            {
                "key": STONE_KEY,
                "strategy": "craft",
                "item": STONE,
                "name": "Solid Sharpening Stone",
                "recipe": "9918",
                "output": 1,
                "batches": 832,
                "quantity": 832,
                "target": 237,
                "deposit": 24,
                "listing_hours": 24,
                "inputs": {RAW_STONE: 1},
                "input_names": {RAW_STONE: "Solid Stone"},
                "forecast": {},
            },
            {
                "key": KIT_KEY,
                "strategy": "craft",
                "item": KIT,
                "name": "First Aid Kit",
                "recipe": "1230117",
                "output": 1,
                "batches": 16,
                "quantity": 16,
                "target": 101,
                "deposit": 1,
                "listing_hours": 24,
                "inputs": {BANDAGE: 3, WATER: 1},
                "input_names": {BANDAGE: "Linen Bandage", WATER: "Refreshing Spring Water"},
                "forecast": {},
            },
        ],
        "craft_execution": {
            "tickets": [
                {
                    "ticket_key": STONE_KEY,
                    "status": "READY",
                    "item": STONE,
                    "name": "Solid Sharpening Stone",
                    "target_output_units": 832,
                    "owned_output_units": 0,
                    "craft_batches": 832,
                    "craft_output_units": 832,
                    "post_deposit_copper": 19968,
                    "owned_inputs": {},
                    "purchase_inputs": {str(RAW_STONE): 832},
                },
                {
                    "ticket_key": KIT_KEY,
                    "status": "READY",
                    "item": KIT,
                    "name": "First Aid Kit",
                    "target_output_units": 16,
                    "owned_output_units": 0,
                    "craft_batches": 16,
                    "craft_output_units": 16,
                    "post_deposit_copper": 16,
                    "owned_inputs": {},
                    "purchase_inputs": {str(BANDAGE): 48, str(WATER): 16},
                },
            ]
        },
    }

    latest_cap = _capture_payload(base_oa_at, base_rows, mb_at=mb_at, wallet_at=NOW - 100)
    with db:
        db.execute("INSERT INTO items(item,name) VALUES (?,?)", (STONE, "Solid Sharpening Stone"))
        db.execute("INSERT INTO items(item,name) VALUES (?,?)", (KIT, "First Aid Kit"))
        db.execute("INSERT INTO personal VALUES (?,?,?,?)", ("account", NOW - 50, NOW - 50, jdump(account)))
        db.execute("INSERT INTO personal VALUES (?,?,?,?)", ("capture", NOW - 50, NOW - 50, jdump(latest_cap)))
        db.execute("INSERT INTO reports VALUES (?,?,?)", (REPORT_TS, 111, jdump(report)))
        db.execute(
            "INSERT INTO craft_execution_claims VALUES (?,?,?,?,?,?,?)",
            (CLAIM_ID, "Steve-?", 111, REPORT_TS, STONE_KEY, CLAIMED_AT, None),
        )
        db.execute("INSERT INTO craft_execution_claim_members VALUES (?,?)", (CLAIM_ID, STONE_KEY))
        db.execute("INSERT INTO craft_execution_claim_members VALUES (?,?)", (CLAIM_ID, KIT_KEY))
        db.execute(
            "INSERT INTO craft_execution_claim_orders VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (CLAIM_ID, STONE_KEY, STONE, "Solid Sharpening Stone", 832, 0, 832, 832,
             CUTOFF, 0, 0, jdump(aids)),
        )
        db.execute(
            "INSERT INTO craft_execution_claim_orders VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (CLAIM_ID, KIT_KEY, KIT, "First Aid Kit", 16, 0, 16, 16,
             CUTOFF, 0, 0, jdump([])),
        )
    if include_early_snapshot:
        _insert_capture_history(
            db, 1_796_405_425,
            _capture_payload(EARLY_OA_AT, early_rows, mb_at=mb_at, wallet_at=1_796_405_344),
            file_mtime=1_796_405_361,
        )
    _insert_capture_history(
        db, base_obs_at,
        _capture_payload(base_oa_at, base_rows, mb_at=mb_at, wallet_at=CUTOFF),
        file_mtime=CUTOFF,
    )
    return db, cfg


def _stone_order(result):
    return next(o for o in result["task"]["orders"] if o["ticket_key"] == STONE_KEY)


def _kit_order(result):
    return next(o for o in result["task"]["orders"] if o["ticket_key"] == KIT_KEY)


def test_pre_claim_sold_sales_attributed_including_mailbox_matured_chunk(tmp_path):
    db, cfg = _seed_workspace_case(tmp_path)
    _insert_sale(db, "s1", SALE_TS_1, 41, 235, 984, invoice_seq=2219)
    _insert_sale(db, "s2", SALE_TS_1, 24, 236, 48, invoice_seq=2220)
    _insert_sale(db, "s3", SALE_TS_2, 12, 239, 288, invoice_seq=2226)
    _insert_sale(db, "s4", SALE_TS_2, 11, 238, 264, invoice_seq=2227)
    _insert_sale(db, "s5", SALE_TS_2, 14, 236, 28, invoice_seq=2228)

    res = next_task(db, cfg, NOW, station="auction_house")
    assert res["task"]["craft_gate"] == "ready"
    stone = _stone_order(res)
    kit = _kit_order(res)
    assert stone["progress"]["status"] == "verified"
    assert stone["progress"]["posted_output_units"] == 0
    assert stone["progress"]["completed_output_units"] == 0
    assert stone["progress"]["remaining_craft_units"] == 832
    assert stone["progress"]["attributed_prior_sale_units"] == 102
    assert stone["progress"]["attributed_prior_sale_count"] == 5
    assert stone["materials"]["authorized_batches_now"] == 832
    assert kit["progress"]["status"] == "verified"
    assert kit["materials"]["authorized_batches_now"] == 16


def test_attributed_prior_sales_remain_valid_after_subsequent_post_claim_deposit(tmp_path):
    db, cfg = _seed_workspace_case(tmp_path, bag_raw_stone=782, bag_at=SALE_TS_2 + 200)
    _insert_sale(db, "s1", SALE_TS_1, 41, 235, 984, invoice_seq=2219)
    dep_ts = SALE_TS_2 + 100
    with db:
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("d1", dep_ts, ALIAS_CHAR, "deposit", STONE, 50.0, 1200.0, 0.0, "recorded",
             jdump({"type": "deposit", "itemID": STONE, "qty": 50, "amount": 1200, "t": dep_ts, "ah": "f"})),
        )
    res = next_task(db, cfg, NOW, station="auction_house")
    assert res["task"]["craft_gate"] == "ready"
    stone = _stone_order(res)
    assert stone["progress"]["status"] == "verified"
    assert stone["progress"]["posted_output_units"] == 50
    assert stone["progress"]["completed_output_units"] == 50
    assert stone["progress"]["remaining_craft_units"] == 782
    assert stone["progress"]["attributed_prior_sale_units"] == 41


def test_repeated_pre_claim_snapshots_never_double_count_capacity(tmp_path):
    db, cfg = _seed_workspace_case(tmp_path)
    # Repeat earlier snapshot at same oa_at (same rows, valid mb_at <= obs) and at an intermediate oa_at
    # with identical surviving chunks.
    early_rows = [
        _oa_row(349596022, 235, 8, 1_796_406_272),
        _oa_row(349596022, 235, 33, 1_796_406_583),
        _oa_row(349668004, 236, 24, 1_796_406_745),
        _oa_row(349668004, 236, 14, 1_796_406_799),
        _oa_row(349564414, 239, 26, 1_796_406_821),
        _oa_row(349631194, 238, 46, 1_796_406_803),
    ]
    _insert_capture_history(db, 1_796_404_762, _capture_payload(EARLY_OA_AT, early_rows, mb_at=1_796_404_682))
    _insert_capture_history(db, 1_796_405_800, _capture_payload(EARLY_OA_AT + 1200, early_rows, mb_at=MB_AT))

    # 42 > true pre-claim sold capacity of 41 -> must fail closed!
    _insert_sale(db, "s_excess", SALE_TS_1, 42, 235, 1008, invoice_seq=2219)
    res = next_task(db, cfg, NOW, station="auction_house")
    assert res["task"]["craft_gate"] == "waiting_for_evidence"
    assert _stone_order(res)["progress"]["status"] == "ambiguous"
    assert "exceeds matured pre-claim sold capacity" in _stone_order(res)["progress"]["reason"]


def test_rejects_disappeared_then_reappeared_pre_claim_sold_chunk(tmp_path):
    """Fail closed when a sold chunk disappears in an intermediate capture then reappears in baseline."""
    reappearing_chunk = _oa_row(349596022, 235, 8, 1_796_406_272)
    db, cfg = _seed_workspace_case(
        tmp_path,
        baseline_extra_rows=(reappearing_chunk,),
    )
    # Intermediate complete capture drops the 8-unit chunk, while both earlier (EARLY_OA_AT)
    # and latest baseline (BASE_OA_AT) contain all 41 units (33 + 8).
    intermediate_rows = [
        _oa_row(349596022, 235, 33, 1_796_406_583),
        _oa_row(349668004, 236, 24, 1_796_406_745),
        _oa_row(349668004, 236, 14, 1_796_406_799),
        _oa_row(349564414, 239, 26, 1_796_406_821),
        _oa_row(349631194, 238, 46, 1_796_406_803),
    ]
    _insert_capture_history(
        db, 1_796_406_276,
        _capture_payload(1_796_406_275, intermediate_rows, mb_at=MB_AT, wallet_at=1_796_406_275),
        file_mtime=1_796_406_275,
    )
    _insert_sale(db, "s_reappear_42", SALE_TS_1, 42, 235, 1008, invoice_seq=2219)
    res = next_task(db, cfg, NOW, station="auction_house")
    assert res["task"]["craft_gate"] == "waiting_for_evidence"
    stone = _stone_order(res)
    assert stone["progress"]["status"] == "ambiguous"
    assert "reappeared" in stone["progress"]["reason"]


def test_rejects_unmatured_pre_claim_sold_chunk(tmp_path):
    db, cfg = _seed_workspace_case(tmp_path)
    # 349668004 chunks mature at 1796406745 and 1796406799; sale at 1796406500 is too early.
    _insert_sale(db, "s_early", 1_796_406_500, 10, 236, 20, invoice_seq=2219)
    res = next_task(db, cfg, NOW, station="auction_house")
    assert res["task"]["craft_gate"] == "waiting_for_evidence"
    assert _stone_order(res)["progress"]["status"] == "ambiguous"
    assert "exceeds matured pre-claim sold capacity" in _stone_order(res)["progress"]["reason"]


def test_rejects_unknown_price_or_new_sale(tmp_path):
    db, cfg = _seed_workspace_case(tmp_path)
    _insert_sale(db, "s_unknown", SALE_TS_1, 10, 237, 240, invoice_seq=2219)
    res = next_task(db, cfg, NOW, station="auction_house")
    assert res["task"]["craft_gate"] == "waiting_for_evidence"
    assert _stone_order(res)["progress"]["status"] == "ambiguous"


def test_rejects_sale_overlapping_active_baseline_listing_price(tmp_path):
    db, cfg = _seed_workspace_case(
        tmp_path,
        baseline_extra_rows=(_oa_row(349999999, 235, 10, BASE_OA_AT + 86400, status=0),),
    )
    _insert_sale(db, "s1", SALE_TS_1, 10, 235, 240, invoice_seq=2219)
    res = next_task(db, cfg, NOW, station="auction_house")
    assert res["task"]["craft_gate"] == "waiting_for_evidence"
    assert "active claim-baseline listing" in _stone_order(res)["progress"]["reason"]


def test_accepts_same_price_active_overlap_when_post_settlement_capture_conserves_active_lots(tmp_path):
    active_a = _oa_row(349999991, 235, 20, BASE_OA_AT + 86400, status=0)
    active_b = _oa_row(349999992, 235, 1, BASE_OA_AT + 86500, status=0)
    db, cfg = _seed_workspace_case(
        tmp_path,
        baseline_extra_rows=(active_a, active_b),
    )
    _insert_sale(db, "s1", SALE_TS_1, 10, 235, 240, invoice_seq=2219)

    # Intermediate pre-settlement capture still shows both active lots intact (+1s endsAt jitter)
    _insert_capture_history(
        db, SALE_TS_1 - 10,
        _capture_payload(
            SALE_TS_1 - 20,
            [
                _oa_row(349999991, 235, 20, BASE_OA_AT + 86401, status=0),
                _oa_row(349999992, 235, 1, BASE_OA_AT + 86500, status=0),
                _oa_row(349596022, 235, 33, 1_796_406_583, status=1),
            ],
            mb_at=MB_AT,
            wallet_at=SALE_TS_1 - 20,
        ),
    )
    # Exact passing boundary: post_oa_at == SALE_TS_1 + CLOCK_SKEW_TOLERANCE_SECONDS + 1
    post_oa_at = SALE_TS_1 + CLOCK_SKEW_TOLERANCE_SECONDS + 1
    _insert_capture_history(
        db, post_oa_at + 10,
        _capture_payload(
            post_oa_at,
            [
                _oa_row(349999991, 235, 20, BASE_OA_AT + 86400, status=0),
                _oa_row(349999992, 235, 1, BASE_OA_AT + 86505, status=0),
            ],
            mb_at=SALE_TS_1 + 10,
            wallet_at=post_oa_at,
        ),
    )

    res = next_task(db, cfg, NOW, station="auction_house")
    assert res["task"]["craft_gate"] == "ready"
    stone = _stone_order(res)
    assert stone["progress"]["status"] == "verified"
    assert stone["progress"]["posted_output_units"] == 0
    assert stone["progress"]["completed_output_units"] == 0
    assert stone["progress"]["remaining_craft_units"] == 832
    assert stone["progress"]["attributed_prior_sale_units"] == 10
    assert stone["progress"]["attributed_prior_sale_count"] == 1
    assert stone["materials"]["authorized_batches_now"] == 832

    # Subsequent post-claim deposit and later same-price capture after clean witness
    # keep prior-sale attribution intact.
    dep_ts = post_oa_at + 30
    later_oa_at = dep_ts + 10
    with db:
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("d_after", dep_ts, ALIAS_CHAR, "deposit", STONE, 50.0, 1200.0, 0.0, "recorded",
             jdump({"type": "deposit", "itemID": STONE, "qty": 50, "amount": 1200, "t": dep_ts, "ah": "f"})),
        )
        acc = json.loads(db.execute("SELECT payload FROM personal WHERE source='account'").fetchone()[0])
        acc["inventory"][ALIAS_CHAR]["at"]["bags"] = dep_ts + 20
        acc["inventory"][ALIAS_CHAR]["places"]["bags"][RAW_STONE] = 782
        acc["auctionsByChar"][ALIAS_CHAR]["f"]["at"] = later_oa_at
        acc["auctionsByChar"][ALIAS_CHAR]["f"]["rows"]["99"] = {
            "1": STONE, "2": 50, "3": 235, "4": "active", "6": 350000777,
        }
        db.execute("UPDATE personal SET payload=? WHERE source='account'", (jdump(acc),))
    _insert_capture_history(
        db, later_oa_at + 5,
        _capture_payload(
            later_oa_at,
            [
                _oa_row(349999991, 235, 20, BASE_OA_AT + 86400, status=0),
                _oa_row(349999992, 235, 1, BASE_OA_AT + 86500, status=0),
                _oa_row(350000777, 235, 50, later_oa_at + 86400, status=0),
            ],
            mb_at=SALE_TS_1 + 10,
            wallet_at=later_oa_at,
        ),
    )
    res_after = next_task(db, cfg, NOW, station="auction_house")
    assert res_after["task"]["craft_gate"] == "ready"
    stone_after = _stone_order(res_after)
    assert stone_after["progress"]["posted_output_units"] == 50
    assert stone_after["progress"]["remaining_craft_units"] == 782
    assert stone_after["progress"]["attributed_prior_sale_units"] == 10


@pytest.mark.parametrize("extra_status", [0, 1])
def test_rejects_unexpected_nonbaseline_same_price_auction_in_post_settlement_witness(tmp_path, extra_status):
    # An unknown/manual same-price listing first observed only in the post-settlement
    # witness (no earlier deposit/created_signal) is not caught by earliest_post_listing
    # (which sees post_at > SALE_TS_1) and must fail closed in witness verification.
    active_a = _oa_row(349999991, 235, 20, BASE_OA_AT + 86400, status=0)
    active_b = _oa_row(349999992, 235, 1, BASE_OA_AT + 86500, status=0)
    db, cfg = _seed_workspace_case(
        tmp_path,
        baseline_extra_rows=(active_a, active_b),
        bag_at=SALE_TS_1 + CLOCK_SKEW_TOLERANCE_SECONDS + 80,
    )
    _insert_sale(db, "s1", SALE_TS_1, 10, 235, 240, invoice_seq=2219)

    post_at = SALE_TS_1 + CLOCK_SKEW_TOLERANCE_SECONDS + 30
    unknown_row = _oa_row(350000999, 235, 7, post_at + 3600, status=extra_status)
    _insert_capture_history(
        db, post_at + 10,
        _capture_payload(
            post_at,
            [active_a, active_b, unknown_row],
            mb_at=SALE_TS_1 + 5,
            wallet_at=post_at,
        ),
    )
    # Mirror into account auctionsByChar with bags_at >= auction_at so next_task would
    # otherwise fall into the new_auction_units branch if attribution had not failed closed.
    acc = json.loads(db.execute("SELECT payload FROM personal WHERE source='account'").fetchone()[0])
    acc["auctionsByChar"][ALIAS_CHAR]["f"]["at"] = post_at
    acc["auctionsByChar"][ALIAS_CHAR]["f"]["rows"]["99"] = {
        "1": STONE, "2": 7, "3": 235, "4": "active" if extra_status == 0 else "sold", "6": 350000999,
    }
    with db:
        db.execute("UPDATE personal SET payload=? WHERE source='account'", (jdump(acc),))

    # Direct helper probe must reject witness containing unexpected non-baseline same-price ID
    baseline_active = [
        (349999991, 235, 20, BASE_OA_AT + 86400),
        (349999992, 235, 1, BASE_OA_AT + 86500),
    ]
    witness_rows = (
        (349999991, 235, 20, 0, BASE_OA_AT + 86400),
        (349999992, 235, 1, 0, BASE_OA_AT + 86500),
        (350000999, 235, 7, extra_status, post_at + 3600),
    )
    ok_direct, _ = _post_settlement_active_conserved(
        baseline_active,
        {349596022, 349668004, 349564414, 349631194, 349999991, 349999992},
        {post_at: {"rows": witness_rows, "obs_at": post_at + 10}},
        settle_ts=SALE_TS_1,
        event_obs=SALE_TS_1 + 19,
        now=NOW,
    )
    assert ok_direct is False

    cfg["executor_decision_canaries"] = {
        "enabled": True, "craft_claim": True, "checkout": True, "posting": True, "mailbox": True,
    }
    res = next_task(db, cfg, NOW, station="auction_house", include_compact=True)
    assert res["task"]["craft_gate"] == "waiting_for_evidence"
    assert _stone_order(res)["progress"]["status"] == "ambiguous"
    assert "active claim-baseline listing" in _stone_order(res)["progress"]["reason"]
    assert res["compact_decision"]["reason_code"] == "prior_sale_unattributed"


def test_rejects_active_overlap_on_timing_boundaries_and_incomplete_capture(tmp_path):
    active_a = _oa_row(349999991, 235, 20, BASE_OA_AT + 86400, status=0)

    # 1. Exact failing clock-skew boundary: post_oa_at == SALE_TS_1 + CLOCK_SKEW_TOLERANCE_SECONDS
    db1, cfg1 = _seed_workspace_case(tmp_path / "boundary", baseline_extra_rows=(active_a,))
    _insert_sale(db1, "s1", SALE_TS_1, 10, 235, 240, invoice_seq=2219)
    boundary_at = SALE_TS_1 + CLOCK_SKEW_TOLERANCE_SECONDS
    _insert_capture_history(
        db1, boundary_at + 10,
        _capture_payload(boundary_at, [active_a], mb_at=SALE_TS_1 + 5, wallet_at=boundary_at),
    )
    res1 = next_task(db1, cfg1, NOW, station="auction_house")
    assert res1["task"]["craft_gate"] == "waiting_for_evidence"
    assert "active claim-baseline listing" in _stone_order(res1)["progress"]["reason"]

    # 2. Pre-settlement capture only (oa_at < SALE_TS_1)
    db2, cfg2 = _seed_workspace_case(tmp_path / "presettlement", baseline_extra_rows=(active_a,))
    _insert_sale(db2, "s1", SALE_TS_1, 10, 235, 240, invoice_seq=2219)
    _insert_capture_history(
        db2, SALE_TS_1 - 5,
        _capture_payload(SALE_TS_1 - 15, [active_a], mb_at=MB_AT, wallet_at=SALE_TS_1 - 15),
    )
    res2 = next_task(db2, cfg2, NOW, station="auction_house")
    assert res2["task"]["craft_gate"] == "waiting_for_evidence"
    assert "active claim-baseline listing" in _stone_order(res2)["progress"]["reason"]

    # 3. Incomplete post-settlement capture (complete=False)
    db3, cfg3 = _seed_workspace_case(tmp_path / "incomplete", baseline_extra_rows=(active_a,))
    _insert_sale(db3, "s1", SALE_TS_1, 10, 235, 240, invoice_seq=2219)
    post_at = SALE_TS_1 + CLOCK_SKEW_TOLERANCE_SECONDS + 30
    _insert_capture_history(
        db3, post_at + 10,
        _capture_payload(post_at, [active_a], oa_complete=False, mb_at=SALE_TS_1 + 5, wallet_at=post_at),
    )
    res3 = next_task(db3, cfg3, NOW, station="auction_house")
    assert res3["task"]["craft_gate"] == "waiting_for_evidence"
    assert "active claim-baseline listing" in _stone_order(res3)["progress"]["reason"]

    # 4. Capture observed BEFORE mail_settlement was observed (post_obs_at < ev_obs)
    db4, cfg4 = _seed_workspace_case(tmp_path / "early_obs", baseline_extra_rows=(active_a,))
    _insert_sale(db4, "s1", SALE_TS_1, 10, 235, 240, invoice_seq=2219, invoice_obs_at=post_at + 50)
    _insert_capture_history(
        db4, post_at + 10,
        _capture_payload(post_at, [active_a], mb_at=SALE_TS_1 + 5, wallet_at=post_at),
    )
    res4 = next_task(db4, cfg4, NOW, station="auction_house")
    assert res4["task"]["craft_gate"] == "waiting_for_evidence"
    assert "active claim-baseline listing" in _stone_order(res4)["progress"]["reason"]


@pytest.mark.parametrize("mutation", [
    "shrunk_qty",
    "sold_status",
    "different_aid",
    "shifted_ends_at",
    "missing_lot",
])
def test_rejects_active_overlap_when_any_baseline_active_lot_changes(tmp_path, mutation):
    active_a = _oa_row(349999991, 235, 20, BASE_OA_AT + 86400, status=0)
    active_b = _oa_row(349999992, 235, 1, BASE_OA_AT + 86500, status=0)
    db, cfg = _seed_workspace_case(tmp_path, baseline_extra_rows=(active_a, active_b))
    _insert_sale(db, "s1", SALE_TS_1, 10, 235, 240, invoice_seq=2219)

    post_at = SALE_TS_1 + CLOCK_SKEW_TOLERANCE_SECONDS + 30
    if mutation == "shrunk_qty":
        post_rows = [_oa_row(349999991, 235, 19, BASE_OA_AT + 86400, status=0), active_b]
    elif mutation == "sold_status":
        post_rows = [_oa_row(349999991, 235, 20, BASE_OA_AT + 86400, status=1), active_b]
    elif mutation == "different_aid":
        post_rows = [_oa_row(349999999, 235, 20, BASE_OA_AT + 86400, status=0), active_b]
    elif mutation == "shifted_ends_at":
        post_rows = [_oa_row(349999991, 235, 20, BASE_OA_AT + 86406, status=0), active_b]
    else:
        post_rows = [active_a]

    _insert_capture_history(
        db, post_at + 10,
        _capture_payload(post_at, post_rows, mb_at=SALE_TS_1 + 5, wallet_at=post_at),
    )
    res = next_task(db, cfg, NOW, station="auction_house")
    assert res["task"]["craft_gate"] == "waiting_for_evidence"
    assert _stone_order(res)["progress"]["status"] == "ambiguous"


def test_rejects_active_overlap_flicker_conflicts_and_uncovered_second_sale(tmp_path):
    active_a = _oa_row(349999991, 235, 20, BASE_OA_AT + 86400, status=0)

    # 1. Flickering intermediate complete capture drops/shrinks active lot before post_at restores it
    db1, cfg1 = _seed_workspace_case(tmp_path / "flicker", baseline_extra_rows=(active_a,))
    _insert_sale(db1, "s1", SALE_TS_1, 10, 235, 240, invoice_seq=2219)
    mid_at = SALE_TS_1 - 20
    post_at = SALE_TS_1 + CLOCK_SKEW_TOLERANCE_SECONDS + 30
    _insert_capture_history(
        db1, mid_at + 5,
        _capture_payload(mid_at, [_oa_row(349999991, 235, 19, BASE_OA_AT + 86400, status=0)], mb_at=MB_AT, wallet_at=mid_at),
    )
    _insert_capture_history(
        db1, post_at + 10,
        _capture_payload(post_at, [active_a], mb_at=SALE_TS_1 + 5, wallet_at=post_at),
    )
    res1 = next_task(db1, cfg1, NOW, station="auction_house")
    assert res1["task"]["craft_gate"] == "waiting_for_evidence"
    assert "active claim-baseline listing" in _stone_order(res1)["progress"]["reason"]

    # 2. Conflicting post-settlement snapshots for the same oa_at
    db2, cfg2 = _seed_workspace_case(tmp_path / "conflict", baseline_extra_rows=(active_a,))
    _insert_sale(db2, "s1", SALE_TS_1, 10, 235, 240, invoice_seq=2219)
    _insert_capture_history(
        db2, post_at + 10,
        _capture_payload(post_at, [active_a], mb_at=SALE_TS_1 + 5, wallet_at=post_at),
    )
    _insert_capture_history(
        db2, post_at + 15,
        _capture_payload(post_at, [_oa_row(349999991, 235, 19, BASE_OA_AT + 86400, status=0)], mb_at=SALE_TS_1 + 5, wallet_at=post_at),
    )
    res2 = next_task(db2, cfg2, NOW, station="auction_house")
    assert res2["task"]["craft_gate"] == "waiting_for_evidence"
    assert "Conflicting post-claim ownedAuctions" in _stone_order(res2)["progress"]["reason"]

    # 3. Second overlapping sale after post_at lacks its own post-settlement proof
    db3, cfg3 = _seed_workspace_case(tmp_path / "second_sale", baseline_extra_rows=(active_a,))
    _insert_sale(db3, "s1", SALE_TS_1, 10, 235, 240, invoice_seq=2219)
    _insert_sale(db3, "s2", SALE_TS_2, 5, 235, 120, invoice_seq=2220)
    # post_at_between covers SALE_TS_1 (+65s) but predates SALE_TS_2 + 60s
    post_at_between = SALE_TS_1 + CLOCK_SKEW_TOLERANCE_SECONDS + 5
    assert post_at_between <= SALE_TS_2 + CLOCK_SKEW_TOLERANCE_SECONDS
    _insert_capture_history(
        db3, post_at_between + 5,
        _capture_payload(post_at_between, [active_a], mb_at=SALE_TS_1 + 5, wallet_at=post_at_between),
    )
    res3 = next_task(db3, cfg3, NOW, station="auction_house")
    assert res3["task"]["craft_gate"] == "waiting_for_evidence"
    assert "active claim-baseline listing" in _stone_order(res3)["progress"]["reason"]

    # 4. Conserved active lots still enforce matured pre-claim sold capacity and baseline_ids
    db4, cfg4 = _seed_workspace_case(tmp_path / "cap_excess", baseline_extra_rows=(active_a,))
    _insert_sale(db4, "s_excess", SALE_TS_1, 42, 235, 1008, invoice_seq=2219)
    _insert_capture_history(
        db4, post_at + 10,
        _capture_payload(post_at, [active_a], mb_at=SALE_TS_1 + 5, wallet_at=post_at),
    )
    res4 = next_task(db4, cfg4, NOW, station="auction_house")
    assert res4["task"]["craft_gate"] == "waiting_for_evidence"
    assert "exceeds matured pre-claim sold capacity" in _stone_order(res4)["progress"]["reason"]

    db5, cfg5 = _seed_workspace_case(
        tmp_path / "unbaselined_active",
        baseline_extra_rows=(active_a,),
        baseline_aids=[349596022, 349668004, 349564414, 349631194],
    )
    _insert_sale(db5, "s1", SALE_TS_1, 10, 235, 240, invoice_seq=2219)
    _insert_capture_history(
        db5, post_at + 10,
        _capture_payload(post_at, [active_a], mb_at=SALE_TS_1 + 5, wallet_at=post_at),
    )
    res5 = next_task(db5, cfg5, NOW, station="auction_house")
    assert res5["task"]["craft_gate"] == "waiting_for_evidence"
    assert "active listing identity could not be verified" in _stone_order(res5)["progress"]["reason"]


def _seed_active_split_unmatured_sold_case(tmp_path, *, defect=None):
    """Build a camp776-shaped scenario where a baseline active lot splits entirely into unmatured sold rows."""
    active_aid = 349999991
    unmatured_pre_aid = 349999980
    active_lot = _oa_row(active_aid, 235, 15, BASE_OA_AT + 86400, status=0)
    unmatured_pre_sold = _oa_row(unmatured_pre_aid, 235, 7, BASE_OA_AT + 1200, status=1)

    extra_rows = (active_lot, unmatured_pre_sold)
    baseline_aids = None
    if defect == "unbaselined_active_id":
        baseline_aids = [349596022, 349668004, 349564414, 349631194, unmatured_pre_aid]
    db, cfg = _seed_workspace_case(
        tmp_path,
        baseline_extra_rows=extra_rows,
        baseline_aids=baseline_aids,
    )

    anchor = {"seq": 90, "epoch": 1000, "at": BASE_OA_AT, "kind": "owned_snapshot"}
    baseline_cap = saved(db, "capture")
    if defect != "missing_baseline_journal":
        baseline_cap.update(auctionSeq=90, telemetryEpoch=1000, auctionEvents={"1": anchor})
    _insert_capture_history(db, CUTOFF - 1, baseline_cap)

    mid_1_oa_at = BASE_OA_AT + 100
    mid_1_obs_at = mid_1_oa_at + 10
    mid_2_oa_at = 1_796_406_610
    mid_2_obs_at = mid_2_oa_at + 10
    witness_oa_at = (
        SALE_TS_2 + CLOCK_SKEW_TOLERANCE_SECONDS
        if defect == "witness_at_clock_skew_boundary"
        else SALE_TS_2 + CLOCK_SKEW_TOLERANCE_SECONDS + 30
    )
    witness_obs_at = witness_oa_at + 15

    split_1_ends = mid_1_oa_at + 3585
    split_2_ends = mid_1_oa_at + 3595
    if defect == "split_matured_before_settlement":
        split_2_ends = SALE_TS_1 + 20
    elif defect == "split_ends_above_delivery_window":
        split_2_ends = mid_1_oa_at + MAX_SOLD_CHUNK_DELIVERY_SECONDS + 1
    elif defect == "split_ends_below_delivery_window":
        split_2_ends = BASE_OA_AT + MIN_SOLD_CHUNK_DELIVERY_SECONDS - 1

    split_2_qty = 2 if defect == "missing_split_unit" else (4 if defect == "extra_split_unit" else 3)

    # Snapshot 1 (pre-settlement): baseline active 15u splits into 12u + 3u unmatured sold on exact same aid/price.
    mid_1_rows = [
        _oa_row(349596022, 235, 33, 1_796_406_583, status=1),
        _oa_row(349668004, 236, 24, 1_796_406_745, status=1),
        _oa_row(349668004, 236, 14, 1_796_406_799, status=1),
        _oa_row(349564414, 239, 26, 1_796_406_821, status=1),
        _oa_row(349631194, 238, 46, 1_796_406_803, status=1),
        unmatured_pre_sold,
        _oa_row(active_aid, 235, 12, split_1_ends, status=1),
        _oa_row(active_aid, 235, split_2_qty, split_2_ends, status=1),
    ]
    _insert_capture_history(
        db, mid_1_obs_at,
        _capture_payload(mid_1_oa_at, mid_1_rows, mb_at=MB_AT, wallet_at=mid_1_oa_at),
    )

    # Snapshot 2 (pre-settlement, after 349596022 matured cleanly at 1796406583).
    mid_2_split_2_ends = split_2_ends + 4 if defect == "cumulative_spawned_ends_drift" else split_2_ends
    mid_2_rows = [
        _oa_row(349668004, 236, 24, 1_796_406_745, status=1),
        _oa_row(349668004, 236, 14, 1_796_406_799, status=1),
        _oa_row(349564414, 239, 26, 1_796_406_821, status=1),
        _oa_row(349631194, 238, 46, 1_796_406_803, status=1),
        _oa_row(active_aid, 235, 12, split_1_ends, status=1),
        _oa_row(active_aid, 235, split_2_qty, mid_2_split_2_ends, status=1),
    ]
    if defect != "unmatured_pre_sold_disappeared_early":
        mid_2_rows.append(_oa_row(unmatured_pre_aid, 235, 7, BASE_OA_AT + 1200, status=1))
    _insert_capture_history(
        db, mid_2_obs_at,
        _capture_payload(mid_2_oa_at, mid_2_rows, mb_at=MB_AT, wallet_at=mid_2_oa_at),
    )

    # Sales: 30u @ 235c + 24u @ 236c at SALE_TS_1, then 11u @ 235c at SALE_TS_2 (exact 41u matured @ 235c).
    s3_qty = 12 if defect == "exceeds_matured_pool_capacity" else 11
    s3_obs = witness_obs_at + 10 if defect == "witness_obs_before_invoice_obs" else None
    _insert_sale(db, "s1", SALE_TS_1, 30, 235, 0, invoice_seq=2219)
    _insert_sale(db, "s2", SALE_TS_1, 24, 236, 48, invoice_seq=2220)
    _insert_sale(db, "s3", SALE_TS_2, s3_qty, 235, 0, invoice_seq=2221, invoice_obs_at=s3_obs)

    if defect == "duplicate_invoice":
        with db:
            db.execute("""INSERT INTO personal_auction_events SELECT 'dup-s1-inv', event_ts,
                       observed_at, epoch, seq + 50, character, realm, house, kind, auction_id, item,
                       quantity, unit_price, payload FROM personal_auction_events
                       WHERE kind='mail_settlement' AND seq=2219""")

    if defect == "post_before_witness":
        with db:
            db.execute(
                "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
                ("d_pre_witness", SALE_TS_2 + 20, ALIAS_CHAR, "deposit", STONE, 10.0, 240.0, 0.0, "recorded",
                 jdump({"type": "deposit", "itemID": STONE, "qty": 10, "amount": 240, "t": SALE_TS_2 + 20, "ah": "f"})),
            )

    # Snapshot 3 (clean post-settlement witness W): split rows + anchored contiguous native journal.
    w_split_2_ends = split_2_ends + 8 if defect == "cumulative_spawned_ends_drift" else split_2_ends - 1
    witness_rows = [
        _oa_row(unmatured_pre_aid, 235, 7, BASE_OA_AT + 1199, status=1),
        _oa_row(active_aid, 235, 12, split_1_ends, status=1),
    ]
    if defect != "split_disappeared_before_witness":
        witness_rows.append(_oa_row(active_aid, 235, split_2_qty, w_split_2_ends, status=1))
    if defect == "reappeared_matured_pre_sold":
        witness_rows.append(_oa_row(349596022, 235, 33, 1_796_406_583, status=1))
    if defect == "foreign_same_price_in_witness":
        witness_rows.append(_oa_row(350000999, 235, 5, witness_oa_at + 86400, status=0))
    witness_payload = _capture_payload(
        witness_oa_at, witness_rows, mb_at=SALE_TS_2 + 5, wallet_at=witness_oa_at,
    )
    witness_payload["depthScan"] = {
        "character": "Steve", "house": 111, "finishedAt": NOW - 1, "items": [STONE, KIT],
    }

    ev_epoch = 1001 if defect == "journal_epoch_drift" else 1000
    native = {"epoch": ev_epoch, "character": "Steve", "realm": "?", "house": 111, "market": "faction"}
    witness_anchor = (
        {**anchor, "at": BASE_OA_AT - 1}
        if defect == "journal_anchor_drift"
        else {**anchor, "epoch": ev_epoch}
    )
    raw_journal = [
        witness_anchor,
        {**native, "at": mid_1_oa_at - 2, "kind": "disappeared", "auctionID": active_aid,
         "item": STONE, "quantity": 15, "unitPrice": 235, "status": 0},
        {**native, "at": mid_1_oa_at - 2, "kind": "appeared", "auctionID": active_aid,
         "item": STONE, "quantity": 12, "unitPrice": 235, "status": 1},
        {**native, "at": mid_1_oa_at - 2, "kind": "sold_status", "auctionID": active_aid,
         "item": STONE, "quantity": 12, "unitPrice": 235, "status": 1},
    ]
    if defect == "unknown_unpaired_untyped_created_signal":
        raw_journal.append(
            {**native, "at": mid_1_oa_at + 5, "kind": "created_signal", "auctionID": 350000999}
        )
    elif defect == "new_same_item_creation_in_journal":
        raw_journal.append(
            {**native, "at": mid_1_oa_at + 5, "kind": "created_signal", "auctionID": 350000998}
        )
        raw_journal.append(
            {**native, "at": mid_1_oa_at + 5, "kind": "appeared", "auctionID": 350000998,
             "item": STONE, "quantity": 5, "unitPrice": 250, "status": 0}
        )
    elif defect == "raw_journal_cancel_on_active_aid":
        raw_journal.append(
            {**native, "at": mid_1_oa_at + 5, "kind": "cancelled_signal", "auctionID": active_aid}
        )
    elif defect == "raw_journal_price_change_on_active_aid":
        raw_journal.append(
            {**native, "at": mid_1_oa_at + 5, "kind": "price_change", "auctionID": active_aid}
        )
    raw_journal.extend([
        {**native, "at": witness_oa_at - 1, "kind": "disappeared", "auctionID": active_aid,
         "item": STONE, "quantity": 12, "unitPrice": 235, "status": 1},
        {**native, "at": witness_oa_at - 1, "kind": "appeared", "auctionID": active_aid,
         "item": STONE, "quantity": 12, "unitPrice": 235, "status": 1},
        {**native, "at": witness_oa_at - 1, "kind": "sold_status", "auctionID": active_aid,
         "item": STONE, "quantity": 12, "unitPrice": 235, "status": 1},
    ])
    for idx, entry in enumerate(raw_journal):
        entry["seq"] = 90 + idx
    high_seq = raw_journal[-1]["seq"]
    if defect == "journal_seq_gap":
        raw_journal.pop(2)
    if defect != "missing_witness_auction_seq":
        witness_payload.update(
            auctionSeq=high_seq,
            telemetryEpoch=ev_epoch,
            auctionEvents={str(i): entry for i, entry in enumerate(raw_journal, start=1)},
        )

    _insert_capture_history(db, witness_obs_at, witness_payload)
    if defect == "conflicting_witness_snapshot":
        conflict_rows = [
            _oa_row(unmatured_pre_aid, 235, 7, BASE_OA_AT + 1199, status=1),
            _oa_row(active_aid, 235, 11, split_1_ends, status=1),
            _oa_row(active_aid, 235, split_2_qty, w_split_2_ends, status=1),
        ]
        conflict_payload = _capture_payload(
            witness_oa_at, conflict_rows, mb_at=SALE_TS_2 + 5, wallet_at=witness_oa_at,
        )
        _insert_capture_history(db, witness_obs_at + 5, conflict_payload)

    # Mirror the latest post-sale witness capture into `personal` so compact_decision evaluates
    # attribution directly rather than short-circuiting on owned_auctions_predate_claim_sale.
    with db:
        db.execute(
            "INSERT OR REPLACE INTO personal VALUES (?,?,?,?)",
            ("capture", witness_obs_at, witness_obs_at, jdump(witness_payload)),
        )

    # Native auction events matching real Capture.lua split + reload blip on active_aid.
    with db:
        native_rows = [
            ("ev-dis-1", mid_1_oa_at - 2, mid_1_obs_at, 1795983863, 2201, "Steve", "?", 111,
             "disappeared", active_aid, STONE, 15, 235, jdump({"kind": "disappeared", "status": 0})),
            ("ev-app-1", mid_1_oa_at - 2, mid_1_obs_at, 1795983863, 2202, "Steve", "?", 111,
             "appeared", active_aid, STONE, 12, 235, jdump({"kind": "appeared", "status": 1})),
            ("ev-sold-1", mid_1_oa_at - 2, mid_1_obs_at, 1795983863, 2203, "Steve", "?", 111,
             "sold_status", active_aid, STONE, 12, 235, jdump({"kind": "sold_status", "status": 1})),
            ("ev-dis-2", witness_oa_at - 1, witness_obs_at, 1795983863, 2240, "Steve", "?", 111,
             "disappeared", active_aid, STONE, 12, 235, jdump({"kind": "disappeared", "status": 1})),
            ("ev-app-2", witness_oa_at - 1, witness_obs_at, 1795983863, 2241, "Steve", "?", 111,
             "appeared", active_aid, STONE, 12, 235, jdump({"kind": "appeared", "status": 1})),
            ("ev-sold-2", witness_oa_at - 1, witness_obs_at, 1795983863, 2242, "Steve", "?", 111,
             "sold_status", active_aid, STONE, 12, 235, jdump({"kind": "sold_status", "status": 1})),
        ]
        if defect == "disappeared_after_cancel_on_active_aid":
            native_rows.append(
                ("ev-dac", mid_1_oa_at + 5, mid_2_obs_at, 1795983863, 2205, "Steve", "?", 111,
                 "disappeared_after_cancel", active_aid, STONE, 12, 235,
                 jdump({"kind": "disappeared_after_cancel", "status": 1})),
            )
        if defect == "price_change_on_active_aid":
            native_rows.append(
                ("ev-pc", mid_1_oa_at + 5, mid_2_obs_at, 1795983863, 2206, "Steve", "?", 111,
                 "price_change", active_aid, STONE, 15, 235, jdump({"kind": "price_change"})),
            )
        for ev_row in native_rows:
            db.execute("INSERT INTO personal_auction_events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", ev_row)

    return db, cfg, witness_oa_at, witness_obs_at


def test_accepts_active_split_into_unmatured_sold_conserved_through_settlement_and_later_posts(tmp_path):
    db, cfg, witness_oa_at, _ = _seed_active_split_unmatured_sold_case(tmp_path / "base")
    try:
        res = next_task(db, cfg, NOW, station="auction_house")
        assert res["task"]["craft_gate"] == "ready"
        stone = _stone_order(res)
        assert stone["progress"]["status"] == "verified"
        assert stone["progress"]["posted_output_units"] == 0
        assert stone["progress"]["completed_output_units"] == 0
        assert stone["progress"]["remaining_craft_units"] == 832
        assert stone["progress"]["attributed_prior_sale_units"] == 65
        assert stone["progress"]["attributed_prior_sale_count"] == 3
        assert stone["materials"]["authorized_batches_now"] == 832

        # Subsequent post-claim same-price deposit + later captures (including after the old split
        # chunks eventually mature and disappear) keep prior-sale attribution intact and reconcile new work.
        dep_ts = witness_oa_at + 40
        later_oa_1 = dep_ts + 10
        later_oa_2 = dep_ts + 25
        with db:
            db.execute(
                "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
                ("d_later", dep_ts, ALIAS_CHAR, "deposit", STONE, 50.0, 1200.0, 0.0, "recorded",
                 jdump({"type": "deposit", "itemID": STONE, "qty": 50, "amount": 1200, "t": dep_ts, "ah": "f"})),
            )
            acc = json.loads(db.execute("SELECT payload FROM personal WHERE source='account'").fetchone()[0])
            acc["inventory"][ALIAS_CHAR]["at"]["bags"] = later_oa_2 + 5
            acc["inventory"][ALIAS_CHAR]["places"]["bags"][RAW_STONE] = 782
            acc["auctionsByChar"][ALIAS_CHAR]["f"]["at"] = later_oa_2
            acc["auctionsByChar"][ALIAS_CHAR]["f"]["rows"]["99"] = {
                "1": STONE, "2": 50, "3": 235, "4": "active", "6": 350000777,
            }
            db.execute("UPDATE personal SET payload=? WHERE source='account'", (jdump(acc),))
        _insert_capture_history(
            db, later_oa_1 + 5,
            _capture_payload(
                later_oa_1,
                [
                    _oa_row(349999991, 235, 12, BASE_OA_AT + 3685, status=1),
                    _oa_row(349999991, 235, 3, BASE_OA_AT + 3695, status=1),
                    _oa_row(350000777, 235, 50, later_oa_1 + 86400, status=0),
                ],
                mb_at=SALE_TS_2 + 5,
                wallet_at=later_oa_1,
            ),
        )
        _insert_capture_history(
            db, later_oa_2 + 5,
            _capture_payload(
                later_oa_2,
                [_oa_row(350000777, 235, 50, later_oa_1 + 86400, status=0)],
                mb_at=later_oa_2,
                wallet_at=later_oa_2,
            ),
        )
        res_after = next_task(db, cfg, NOW, station="auction_house")
        assert res_after["task"]["craft_gate"] == "ready"
        stone_after = _stone_order(res_after)
        assert stone_after["progress"]["status"] == "verified"
        assert stone_after["progress"]["posted_output_units"] == 50
        assert stone_after["progress"]["completed_output_units"] == 50
        assert stone_after["progress"]["remaining_craft_units"] == 782
        assert stone_after["progress"]["attributed_prior_sale_units"] == 65
    finally:
        db.close()

    # Subsequent external posting receipt reconciliation after clean witness also succeeds.
    db2, cfg2, witness_oa_2, _ = _seed_active_split_unmatured_sold_case(tmp_path / "receipt")
    try:
        new_aid = 350000888
        post_ts = witness_oa_2 + 40
        receipt_path = tmp_path / "post_after_split_witness.json"
        receipt_path.write_text(json.dumps({
            "claim_id": CLAIM_ID,
            "item": STONE,
            "auction_id": new_aid,
            "posted_at": post_ts,
            "quantity": 40,
            "unit_price_copper": 235,
            "listing_hours": 24,
            "deposit_copper": 960,
            "wallet_before_copper": 237736,
            "wallet_after_copper": 236776,
        }))
        acc2 = json.loads(db2.execute("SELECT payload FROM personal WHERE source='account'").fetchone()[0])
        acc2["inventory"][ALIAS_CHAR]["at"]["bags"] = post_ts + 20
        acc2["inventory"][ALIAS_CHAR]["places"]["bags"][RAW_STONE] = 792
        acc2["auctionsByChar"][ALIAS_CHAR]["f"]["at"] = post_ts + 5
        acc2["auctionsByChar"][ALIAS_CHAR]["f"]["rows"]["99"] = {
            "1": STONE, "2": 40, "3": 235, "4": "active", "6": new_aid,
        }
        cap2 = json.loads(db2.execute("SELECT payload FROM personal WHERE source='capture'").fetchone()[0])
        cap2["wallets"]["Steve"]["at"] = post_ts + 25
        cap2["wallets"]["Steve"]["amount"] = 236776
        cap2["mailboxes"]["Steve"]["wallet_cash"] = 236776
        with db2:
            db2.execute("UPDATE personal SET payload=? WHERE source='account'", (jdump(acc2),))
            db2.execute(
                "UPDATE personal SET observed_at=?, file_mtime=?, payload=? WHERE source='capture'",
                (post_ts + 30, post_ts + 30, jdump(cap2)),
            )
        rec = reconcile_craft_posting_receipt(
            db2, cfg2, CLAIM_ID, STONE_KEY, new_aid, str(receipt_path), NOW,
        )
        assert rec["status"] == "RECONCILED"
        res2 = next_task(db2, cfg2, NOW, station="auction_house")
        assert res2["task"]["craft_gate"] == "ready"
        stone2 = _stone_order(res2)
        assert stone2["progress"]["status"] == "verified"
        assert stone2["progress"]["posted_output_units"] == 40
        assert stone2["progress"]["reconciled_posted_output_units"] == 40
        assert stone2["progress"]["remaining_craft_units"] == 792
        assert stone2["progress"]["attributed_prior_sale_units"] == 65
    finally:
        db2.close()


def test_accepts_partial_multi_hop_active_to_unmatured_sold_conservation(tmp_path):
    active_aid = 349999991
    active_lot = _oa_row(active_aid, 235, 20, BASE_OA_AT + 86400, status=0)
    db, cfg = _seed_workspace_case(tmp_path, baseline_extra_rows=(active_lot,))
    anchor = {"seq": 90, "epoch": 1000, "at": BASE_OA_AT, "kind": "owned_snapshot"}
    baseline_cap = saved(db, "capture")
    baseline_cap.update(auctionSeq=90, telemetryEpoch=1000, auctionEvents={"1": anchor})
    _insert_capture_history(db, CUTOFF - 1, baseline_cap)
    _insert_sale(db, "s1", SALE_TS_1, 33, 235, 0, invoice_seq=2219)

    mid_oa = BASE_OA_AT + 100
    witness_oa = SALE_TS_1 + CLOCK_SKEW_TOLERANCE_SECONDS + 30
    sold_1_ends = mid_oa + 3590
    sold_2_ends = witness_oa + 3590

    # Hop 1: 20u active -> 15u active + 5u unmatured sold.
    _insert_capture_history(
        db, mid_oa + 10,
        _capture_payload(
            mid_oa,
            [
                _oa_row(349596022, 235, 33, 1_796_406_583, status=1),
                _oa_row(active_aid, 235, 15, BASE_OA_AT + 86400, status=0),
                _oa_row(active_aid, 235, 5, sold_1_ends, status=1),
            ],
            mb_at=MB_AT,
            wallet_at=mid_oa,
        ),
    )
    # Hop 2 (witness): 15u active -> 10u active + additional 5u unmatured sold; 10 + 5 + 5 == 20.
    native = {"epoch": 1000, "character": "Steve", "realm": "?", "house": 111, "market": "faction"}
    witness_payload = _capture_payload(
        witness_oa,
        [
            _oa_row(active_aid, 235, 10, BASE_OA_AT + 86401, status=0),
            _oa_row(active_aid, 235, 5, sold_1_ends - 1, status=1),
            _oa_row(active_aid, 235, 5, sold_2_ends, status=1),
        ],
        mb_at=SALE_TS_1 + 5,
        wallet_at=witness_oa,
    )
    witness_payload.update(
        auctionSeq=92,
        telemetryEpoch=1000,
        auctionEvents={
            "1": anchor,
            "2": {**native, "seq": 91, "at": mid_oa - 1, "kind": "sold_status",
                  "auctionID": active_aid, "item": STONE, "quantity": 5, "unitPrice": 235, "status": 1},
            "3": {**native, "seq": 92, "at": witness_oa - 1, "kind": "sold_status",
                  "auctionID": active_aid, "item": STONE, "quantity": 5, "unitPrice": 235, "status": 1},
        },
    )
    _insert_capture_history(db, witness_oa + 10, witness_payload)
    try:
        res = next_task(db, cfg, NOW, station="auction_house")
        assert res["task"]["craft_gate"] == "ready"
        stone = _stone_order(res)
        assert stone["progress"]["status"] == "verified"
        assert stone["progress"]["attributed_prior_sale_units"] == 33
        assert stone["progress"]["remaining_craft_units"] == 832
    finally:
        db.close()


@pytest.mark.parametrize("defect", [
    "missing_split_unit",
    "extra_split_unit",
    "split_matured_before_settlement",
    "split_disappeared_before_witness",
    "split_ends_above_delivery_window",
    "split_ends_below_delivery_window",
    "cumulative_spawned_ends_drift",
    "unmatured_pre_sold_disappeared_early",
    "reappeared_matured_pre_sold",
    "foreign_same_price_in_witness",
    "witness_at_clock_skew_boundary",
    "witness_obs_before_invoice_obs",
    "duplicate_invoice",
    "disappeared_after_cancel_on_active_aid",
    "price_change_on_active_aid",
    "post_before_witness",
    "exceeds_matured_pool_capacity",
    "unbaselined_active_id",
    "missing_witness_auction_seq",
    "missing_baseline_journal",
    "journal_seq_gap",
    "journal_epoch_drift",
    "journal_anchor_drift",
    "unknown_unpaired_untyped_created_signal",
    "new_same_item_creation_in_journal",
    "raw_journal_cancel_on_active_aid",
    "raw_journal_price_change_on_active_aid",
    "conflicting_witness_snapshot",
])
def test_rejects_active_split_into_sold_on_every_boundary_defect(tmp_path, defect):
    db, cfg, _, _ = _seed_active_split_unmatured_sold_case(tmp_path, defect=defect)
    try:
        cfg["executor_decision_canaries"] = {
            "enabled": True, "craft_claim": True, "checkout": True, "posting": True, "mailbox": True,
        }
        res = next_task(db, cfg, NOW, station="auction_house", include_compact=True)
        assert res["task"]["craft_gate"] == "waiting_for_evidence"
        prog = _stone_order(res)["progress"]
        assert prog["status"] == "ambiguous"
        if defect == "exceeds_matured_pool_capacity":
            assert "exceeds matured pre-claim sold capacity" in prog["reason"]
        elif defect == "unbaselined_active_id":
            assert "post-claim listing activity" in prog["reason"]
        elif defect == "conflicting_witness_snapshot":
            assert "Conflicting post-claim ownedAuctions" in prog["reason"]
        else:
            assert "active claim-baseline listing" in prog["reason"]
        assert res["compact_decision"]["reason_code"] == "prior_sale_unattributed"
    finally:
        db.close()


def test_direct_active_split_helper_rejects_manual_execution_and_foreign_intermediate(tmp_path):
    from wowquant.character_identity import resolve_character_identities
    from wowquant.store import craft_claim_orders

    db, cfg, witness_oa_at, witness_obs_at = _seed_active_split_unmatured_sold_case(tmp_path)
    try:
        claim = dict(db.execute("SELECT * FROM craft_execution_claims WHERE id=?", (CLAIM_ID,)).fetchone())
        persisted = craft_claim_orders(db, CLAIM_ID)[STONE_KEY]
        account = saved(db)
        resolution = resolve_character_identities(cfg, account)

        # Direct helper check: foreign same-price row in intermediate snapshot fails closed even when earliest_post is None.
        base_active = [(349999991, 235, 15, BASE_OA_AT + 86400)]
        base_rows = (
            (349596022, 235, 33, 1, 1_796_406_583),
            (349999991, 235, 15, 0, BASE_OA_AT + 86400),
        )
        mid_oa = BASE_OA_AT + 100
        snaps = {
            mid_oa: {
                "obs_at": mid_oa + 10,
                "rows": (
                    (349596022, 235, 33, 1, 1_796_406_583),
                    (349999991, 235, 12, 1, mid_oa + 3585),
                    (349999991, 235, 3, 1, mid_oa + 3595),
                    (350000999, 235, 5, 0, mid_oa + 86400),
                ),
            },
            witness_oa_at: {
                "obs_at": witness_obs_at,
                "rows": (
                    (349999991, 235, 12, 1, mid_oa + 3585),
                    (349999991, 235, 3, 1, mid_oa + 3595),
                ),
            },
        }
        assert _post_settlement_active_to_unmatured_sold_conserved(
            235, base_active, base_rows, set(persisted["baseline_auction_ids"]), BASE_OA_AT, snaps,
            db=db, cfg=cfg, resolution=resolution, item_id=STONE, cutoff=CUTOFF,
            earliest_post_listing=None, settle_ts=SALE_TS_2, event_obs=SALE_TS_2 + 19, now=NOW,
        ) is False

        # Direct helper check: unbaselined active auction_id is rejected even without pre-settlement captures.
        assert _post_settlement_active_to_unmatured_sold_conserved(
            235, base_active, base_rows, {349596022}, BASE_OA_AT, snaps,
            db=db, cfg=cfg, resolution=resolution, item_id=STONE, cutoff=CUTOFF,
            earliest_post_listing=None, settle_ts=SALE_TS_2, event_obs=SALE_TS_2 + 19, now=NOW,
        ) is False

        # Direct attribute_pre_claim_sales fails closed when a manual execution exists before witness.
        with db:
            db.execute(
                "INSERT INTO executions(id,ts,report_ts,strategy,item,side,qty,unit_price,fee,deposit,note) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                ("ex-direct", SALE_TS_1 + 10, REPORT_TS, "craft", STONE, "sell", 5, 235, 0, 0, "manual"),
            )
        rows = [dict(r) for r in db.execute(
            "SELECT id,ts,character,kind,item,qty,amount,refund,quality,payload,'f' AS market FROM ledger WHERE item=?",
            (STONE,),
        ).fetchall()]
        direct = attribute_pre_claim_sales(db, cfg, claim, persisted, account, rows, NOW)
        assert direct["valid"] is False
        assert "active claim-baseline listing" in direct["error"]
    finally:
        db.close()


def test_rejects_sale_at_or_after_post_claim_deposit_or_created_signal(tmp_path):
    # Case 1: deposit occurred before sale_ts
    db, cfg = _seed_workspace_case(tmp_path)
    with db:
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("d_early", SALE_TS_1 - 50, ALIAS_CHAR, "deposit", STONE, 10.0, 240.0, 0.0, "recorded",
             jdump({"type": "deposit", "itemID": STONE, "qty": 10, "amount": 240, "t": SALE_TS_1 - 50, "ah": "f"})),
        )
    _insert_sale(db, "s1", SALE_TS_1, 10, 235, 240, invoice_seq=2219)
    res = next_task(db, cfg, NOW, station="auction_house")
    assert res["task"]["craft_gate"] == "waiting_for_evidence"
    assert "post-claim listing activity" in _stone_order(res)["progress"]["reason"]
    capture_step = next_decision(db, cfg, NOW, station="mailbox", canaries={"craft_claim": True})
    assert capture_step["action"] == "refresh_owned_auctions"
    assert capture_step["limits"]["capture_only"] is True
    assert capture_step["limits"]["trading_authorized"] is False
    assert capture_step["navigate_argv"] == ["./wowq", "navigate", "mailbox", "auction_house"]

    capture = saved(db, "capture")
    capture["ownedAuctions"]["Steve-?@111:faction"]["at"] = SALE_TS_1 + 1
    with db:
        db.execute("UPDATE personal SET payload=? WHERE source='capture'", (jdump(capture),))
    after_capture = next_decision(db, cfg, NOW, station="auction_house", canaries={"craft_claim": True})
    assert after_capture["action"] == "refresh_books"
    assert after_capture["game_command"] == f"/wqscan {KIT}"
    assert after_capture["limits"]["trading_authorized"] is False
    assert after_capture["limits"]["extra_purchase_authorized"] is False

    capture["depthScan"] = {"character": "Steve", "house": 111, "finishedAt": NOW - 1, "items": [KIT]}
    with db:
        db.execute("UPDATE personal SET payload=? WHERE source='capture'", (jdump(capture),))
    after_attempt = next_decision(db, cfg, NOW, station="auction_house", canaries={"craft_claim": True})
    assert after_attempt["action"] == "reconcile_claim_ambiguity"
    assert after_attempt["reason_code"] == "prior_sale_unattributed"
    assert after_attempt["command_argv"] == [
        "./wowq", "next-decision", "--station", "auction_house", "--wait-seconds", "60",
    ]
    assert after_attempt["recheck_at"] == NOW + 60

    # Case 2: created_signal occurred before sale_ts (even without deposit)
    db2, cfg2 = _seed_workspace_case(tmp_path / "case2")
    with db2:
        db2.execute(
            "INSERT INTO personal_auction_events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("cs1", SALE_TS_1 - 20, SALE_TS_1 - 10, 1795983863, 2210, "Steve", "?", 111,
             "created_signal", None, STONE, 10, 235, jdump({"kind": "created_signal", "item": STONE})),
        )
    _insert_sale(db2, "s1", SALE_TS_1, 10, 235, 240, invoice_seq=2219)
    res2 = next_task(db2, cfg2, NOW, station="auction_house")
    assert res2["task"]["craft_gate"] == "waiting_for_evidence"
    assert "post-claim listing activity" in _stone_order(res2)["progress"]["reason"]


@pytest.mark.parametrize("defect", [
    None, "gap", "anchor_drift", "same_price", "unknown_creation", "short_old_capacity", "duplicate_invoice",
])
def test_late_sale_proof_requires_contiguous_creations_and_mature_owned_lots(tmp_path, defect):
    old_active = _oa_row(349999991, 235, 20, BASE_OA_AT + 86400, status=0)
    db, cfg = _seed_workspace_case(tmp_path, baseline_extra_rows=(old_active,), include_early_snapshot=False)
    baseline = saved(db, "capture")
    anchor = {"seq": 90, "epoch": 1000, "at": BASE_OA_AT, "kind": "owned_snapshot"}
    baseline.update(auctionSeq=90, telemetryEpoch=1000, auctionEvents={"1": anchor})
    _insert_capture_history(db, CUTOFF - 1, baseline)
    key = "Steve-?@111:faction"
    rows = list(baseline["ownedAuctions"][key]["rows"].values())
    old_sold = 4 if defect == "short_old_capacity" else 5
    early = [row for row in rows if row["auctionID"] != old_active["auctionID"]]
    early += [
        {**old_active, "quantity": 20 - old_sold},
        _oa_row(old_active["auctionID"], 235, old_sold, SALE_TS_1 - 20),
    ]
    _insert_capture_history(db, SALE_TS_1 - 45,
                            _capture_payload(SALE_TS_1 - 50, early, wallet_at=SALE_TS_1 - 50))

    posted_at = SALE_TS_1 - 10
    new_id = 350000001
    price = 235 if defect == "same_price" else 250
    with db:
        db.execute("INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)", (
            "posted-after-claim", posted_at, ALIAS_CHAR, "deposit", STONE, 10, 240, 0, "recorded",
            jdump({"ah": "f", "itemID": STONE, "t": posted_at, "qty": 10, "amount": 240}),
        ))
    _insert_sale(db, "late-sale", SALE_TS_1, 38, 235, 240, invoice_seq=2221)
    if defect == "duplicate_invoice":
        with db:
            db.execute("""INSERT INTO personal_auction_events SELECT 'duplicate-late-invoice', event_ts,
                       observed_at, epoch, seq + 1, character, realm, house, kind, auction_id, item,
                       quantity, unit_price, payload FROM personal_auction_events
                       WHERE kind='mail_settlement' AND seq=2221""")

    post_at = SALE_TS_1 + CLOCK_SKEW_TOLERANCE_SECONDS + 5
    latest = _capture_payload(post_at, [
        _oa_row(new_id, price, 7, posted_at + 86400, status=0),
        _oa_row(new_id, price, 3, post_at + 3600),
    ], wallet_at=post_at)
    native = {"epoch": 1000, "character": "Steve", "realm": "?", "house": 111, "market": "faction"}
    events = [
        {**anchor, "at": BASE_OA_AT - 1} if defect == "anchor_drift" else anchor,
        {**native, "seq": 91, "at": posted_at - 1, "kind": "created_signal", "auctionID": new_id},
        {**native, "seq": 92, "at": posted_at, "kind": "appeared", "auctionID": new_id,
         "item": STONE, "quantity": 10, "unitPrice": price},
    ]
    if defect == "gap":
        events.pop(1)
    if defect == "unknown_creation":
        events.append({**native, "seq": 93, "at": posted_at + 2, "kind": "created_signal", "auctionID": new_id + 1})
    latest.update(auctionSeq=events[-1]["seq"], telemetryEpoch=1000,
                  auctionEvents={str(i): entry for i, entry in enumerate(events, start=1)})
    _insert_capture_history(db, post_at + 1, latest)
    result = next_task(db, cfg, NOW, station="auction_house")
    progress = _stone_order(result)["progress"]
    if defect is None:
        assert progress["status"] == "verified"
        assert progress["attributed_prior_sale_units"] == 38
        assert progress["posted_output_units"] == 10
    else:
        assert progress["status"] == "ambiguous"
        assert "post-claim listing activity" in progress["reason"]
    db.close()


def _seed_multi_sale_multi_post_case(tmp_path, *, defect=None, sale_235_qty=46):
    """Build a kit704-shaped multi-sale/multi-post scenario with contiguous native event stream."""
    sale_ts = SALE_TS_2  # 1_796_406_855: all 235c/236c/239c pre-claim chunks have matured (<= 6821)
    old_active = _oa_row(349999991, 235, 20, BASE_OA_AT + 86400, status=0)
    db, cfg = _seed_workspace_case(
        tmp_path,
        baseline_extra_rows=(old_active,),
        bag_raw_stone=802,  # 832 - 30 posted across 3 lots
        bag_at=BAGS_POST_AT,
    )
    baseline = saved(db, "capture")
    anchor_at = CUTOFF + 1 if defect == "anchor_after_cutoff" else BASE_OA_AT
    anchor = {"seq": 90, "epoch": 1000, "at": anchor_at, "kind": "owned_snapshot"}
    baseline.update(auctionSeq=90, telemetryEpoch=1000, auctionEvents={"1": anchor})
    _insert_capture_history(db, CUTOFF - 1, baseline)

    key = "Steve-?@111:faction"
    rows = list(baseline["ownedAuctions"][key]["rows"].values())
    # Pre-posting snapshot at 1_796_406_620 (236c/239c still unmatured; old_active transitions 5u active -> sold).
    pre_post_at = 1_796_406_620
    if defect == "cumulative_active_expiry_drift":
        mid_1 = [row for row in rows if row["auctionID"] != old_active["auctionID"]] + [
            {**old_active, "quantity": 15, "endsAt": BASE_OA_AT + 86400 + 5},
            _oa_row(old_active["auctionID"], 235, 5, sale_ts - 20),
        ]
        _insert_capture_history(
            db, pre_post_at - 15,
            _capture_payload(pre_post_at - 20, mid_1, wallet_at=pre_post_at - 20),
        )
        early = [row for row in rows if row["auctionID"] != old_active["auctionID"]] + [
            {**old_active, "quantity": 15, "endsAt": BASE_OA_AT + 86400 + 10},
            _oa_row(old_active["auctionID"], 235, 5, sale_ts - 20),
        ]
    elif defect == "unmatched_active_drop_before_settlement":
        early = [row for row in rows if row["auctionID"] != old_active["auctionID"]] + [
            {**old_active, "quantity": 14},  # delta=6 vs 5u new sold
            _oa_row(old_active["auctionID"], 235, 5, sale_ts - 20),
        ]
    elif defect == "pool_chunk_disappeared_before_maturity":
        # Drop an unmatured 236c pre-claim sold chunk (ends=1_796_406_745 > pre_post_at + 5)
        early = [
            row for row in rows
            if not (row["auctionID"] == 349668004 and row["quantity"] == 24)
            and row["auctionID"] != old_active["auctionID"]
        ] + [
            {**old_active, "quantity": 15},
            _oa_row(old_active["auctionID"], 235, 5, sale_ts - 20),
        ]
    else:
        early = [row for row in rows if row["auctionID"] != old_active["auctionID"]] + [
            {**old_active, "quantity": 15},
            _oa_row(old_active["auctionID"], 235, 5, sale_ts - 20),
        ]
    _insert_capture_history(
        db, pre_post_at + 5,
        _capture_payload(pre_post_at, early, wallet_at=pre_post_at),
    )

    # 3 post-claim lots @ 250c: lot1=10u (0s tick), lot2=12u (+1s appeared tick), lot3=8u (+1s deposit/appeared + reload blip)
    p1_at = sale_ts - 160
    p2_at = sale_ts - 120
    p3_at = sale_ts - 80
    lots = [
        (350000101, 10, 250, p1_at, p1_at, p1_at),
        (350000102, 12, 236 if defect == "same_price_on_second_post" else 250, p2_at, p2_at, p2_at + 1),
        (350000103, 8, 250, p3_at, p3_at + 1, p3_at + 1),
    ]
    with db:
        for idx, (aid, qty, _, _cr_at, dep_ts, app_at) in enumerate(lots, start=1):
            d_qty = qty - 1 if (defect == "deposit_qty_mismatch" and idx == 2) else qty
            d_ts = app_at + 1 if (defect == "deposit_ts_outside_window" and idx == 2) else dep_ts
            db.execute("INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)", (
                f"post-{idx}", d_ts, ALIAS_CHAR, "deposit", STONE, d_qty, 1, 0, "recorded",
                jdump({"ah": "f", "itemID": STONE, "t": d_ts, "qty": d_qty, "amount": 1}),
            ))
        if defect == "extra_unmatched_deposit":
            db.execute("INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)", (
                "post-extra", p3_at + 5, ALIAS_CHAR, "deposit", STONE, 5, 1, 0, "recorded",
                jdump({"ah": "f", "itemID": STONE, "t": p3_at + 5, "qty": 5, "amount": 1}),
            ))

    # 3 distinct-price late sales (or reused capacity across two 236c sales)
    _insert_sale(db, "late-235", sale_ts, sale_235_qty, 235, 0, invoice_seq=2231)
    if defect == "reused_sold_capacity":
        _insert_sale(db, "late-236a", sale_ts, 24, 236, 0, invoice_seq=2232)
        _insert_sale(db, "late-236b", sale_ts, 15, 236, 0, invoice_seq=2233)  # 24+15=39 > 38u pool
    else:
        _insert_sale(db, "late-236", sale_ts, 38, 236, 0, invoice_seq=2232)
        _insert_sale(db, "late-239", sale_ts, 26, 239, 0, invoice_seq=2233)
    if defect == "duplicate_invoice_on_second_sale":
        with db:
            db.execute("""INSERT INTO personal_auction_events SELECT 'dup-236-inv', event_ts,
                       observed_at, epoch, seq + 10, character, realm, house, kind, auction_id, item,
                       quantity, unit_price, payload FROM personal_auction_events
                       WHERE kind='mail_settlement' AND seq=2232""")

    post_at = (
        sale_ts + CLOCK_SKEW_TOLERANCE_SECONDS
        if defect == "missing_post_settlement_witness"
        else sale_ts + CLOCK_SKEW_TOLERANCE_SECONDS + 10
    )
    lot2_price = lots[1][2]
    lot3_ends = post_at + 3600
    witness_rows = [
        _oa_row(350000101, 250, 10, post_at + 3500, status=1),
        _oa_row(
            350000102, lot2_price,
            11 if defect == "witness_missing_new_lot_units" else 12,
            (sale_ts + 20) if defect == "matured_post_claim_sale" else (post_at + 3550),
            status=1,
        ),
        _oa_row(350000103, 250, 3, lot3_ends, status=1),
        _oa_row(350000103, 250, 5, lot3_ends, status=1),
    ]
    latest = _capture_payload(post_at, witness_rows, wallet_at=post_at)
    native = {"epoch": 1000, "character": "Steve", "realm": "?", "house": 111, "market": "faction"}
    events = [anchor]
    seq = 91
    for aid, qty, up, cr_at, _dep_ts, app_at in lots:
        events.append({**native, "seq": seq, "at": cr_at, "kind": "created_signal", "auctionID": aid})
        seq += 1
        events.append({**native, "seq": seq, "at": app_at, "kind": "appeared", "auctionID": aid,
                       "item": STONE, "quantity": qty, "unitPrice": up, "status": 0})
        seq += 1
    if defect == "extra_unmatched_creation":
        events.append({**native, "seq": seq, "at": p3_at + 5, "kind": "created_signal", "auctionID": 350000104})
        seq += 1
        events.append({**native, "seq": seq, "at": p3_at + 5, "kind": "appeared", "auctionID": 350000104,
                       "item": STONE, "quantity": 5, "unitPrice": 250, "status": 0})
        seq += 1
    if defect == "malformed_created_signal":
        events.append({"epoch": 1000, "seq": seq, "at": p3_at + 5, "kind": "created_signal",
                       "character": None, "house": 111, "auctionID": 350000199})
        seq += 1
    if defect == "price_change_event":
        events.append({**native, "seq": seq, "at": p3_at + 6, "kind": "price_change", "auctionID": 350000103})
        seq += 1

    # Reload-blip disappeared_after_cancel on lot 3 (status=1, qty=5) + matching same-second reappearance
    blip_at = p3_at + 10
    blip_status = 0 if defect == "active_cancel_status0" else 1
    events.append({
        **native, "seq": seq, "at": blip_at, "kind": "disappeared_after_cancel",
        "auctionID": 350000103, "item": STONE, "quantity": 5, "unitPrice": 250,
        "status": blip_status, "endsAt": lot3_ends,
    })
    seq += 1
    if defect != "sold_blip_unrecovered":
        reappear_at = blip_at + 2 if defect == "sold_blip_late_reappear" else blip_at
        reappear_qty = 4 if defect == "sold_blip_qty_mismatch" else 5
        reappear_ends = lot3_ends + 6 if defect == "sold_blip_ends_mismatch" else lot3_ends
        events.append({
            **native, "seq": seq, "at": reappear_at, "kind": "appeared",
            "auctionID": 350000103, "item": STONE, "quantity": reappear_qty, "unitPrice": 250,
            "status": 1, "endsAt": reappear_ends,
        })
        seq += 1

    latest.update(
        auctionSeq=events[-1]["seq"],
        telemetryEpoch=1000,
        auctionEvents={str(i): entry for i, entry in enumerate(events, start=1)},
    )
    _insert_capture_history(db, post_at + 1, latest)
    return db, cfg


def test_late_multi_sale_multi_post_distinct_price_with_sold_reload_blip(tmp_path):
    db, cfg = _seed_multi_sale_multi_post_case(tmp_path / "ok", sale_235_qty=46)
    try:
        res = next_task(db, cfg, NOW, station="auction_house")
        assert res["task"]["craft_gate"] == "ready"
        stone = _stone_order(res)
        prog = stone["progress"]
        assert prog["status"] == "verified"
        assert prog["attributed_prior_sale_units"] == 110  # 46 + 38 + 26
        assert prog["attributed_prior_sale_count"] == 3
        assert prog["posted_output_units"] == 30
        assert prog["completed_output_units"] == 30  # zero old sales credited as new
        assert prog["remaining_craft_units"] == 802
        assert stone["materials"]["authorized_batches_now"] == 802
    finally:
        db.close()

    # +1u over exact combined pre-claim mailbox pool + active->sold capacity (47 > 46) fails closed
    db_over, cfg_over = _seed_multi_sale_multi_post_case(tmp_path / "over", sale_235_qty=47)
    try:
        res_over = next_task(db_over, cfg_over, NOW, station="auction_house")
        assert res_over["task"]["craft_gate"] == "waiting_for_evidence"
        assert _stone_order(res_over)["progress"]["status"] == "ambiguous"
        assert "post-claim listing activity" in _stone_order(res_over)["progress"]["reason"]
    finally:
        db_over.close()


@pytest.mark.parametrize("defect", [
    "active_cancel_status0",
    "sold_blip_unrecovered",
    "sold_blip_late_reappear",
    "sold_blip_qty_mismatch",
    "sold_blip_ends_mismatch",
    "price_change_event",
    "same_price_on_second_post",
    "deposit_qty_mismatch",
    "deposit_ts_outside_window",
    "extra_unmatched_deposit",
    "extra_unmatched_creation",
    "witness_missing_new_lot_units",
    "matured_post_claim_sale",
    "missing_post_settlement_witness",
    "anchor_after_cutoff",
    "malformed_created_signal",
    "reused_sold_capacity",
    "duplicate_invoice_on_second_sale",
    "cumulative_active_expiry_drift",
    "unmatched_active_drop_before_settlement",
    "pool_chunk_disappeared_before_maturity",
])
def test_late_multi_sale_multi_post_rejects_every_uncorroborated_boundary(tmp_path, defect):
    db, cfg = _seed_multi_sale_multi_post_case(tmp_path, defect=defect)
    try:
        res = next_task(db, cfg, NOW, station="auction_house")
        assert res["task"]["craft_gate"] == "waiting_for_evidence"
        prog = _stone_order(res)["progress"]
        assert prog["status"] == "ambiguous"
        assert "post-claim listing activity" in prog["reason"]
    finally:
        db.close()


@pytest.mark.parametrize("defect", [
    None,
    "no_inter_event_signal",
    "signal_after_appeared",
    "signal_other_aid",
    "active_exceeds_appeared",
    "instant_fill_ends_outside_window",
    "instant_sold_qty_short",
    "deposit_mismatch_on_instant_fill",
    "same_price_with_instant_fill",
])
def test_late_sale_instant_partial_fill_creation_split_boundaries(tmp_path, defect):
    """Verify instant same-second partial fill before appeared (e.g. Capture.lua auctionID overwrite)."""
    sale_ts = SALE_TS_2
    db, cfg = _seed_workspace_case(
        tmp_path,
        bag_raw_stone=821,  # 832 - 11 posted
        bag_at=BAGS_POST_AT,
    )
    baseline = saved(db, "capture")
    anchor = {"seq": 90, "epoch": 1000, "at": BASE_OA_AT, "kind": "owned_snapshot"}
    baseline.update(auctionSeq=90, telemetryEpoch=1000, auctionEvents={"1": anchor})
    _insert_capture_history(db, CUTOFF - 1, baseline)

    posted_at = sale_ts - 80
    new_aid = 350000201
    post_price = 235 if defect == "same_price_with_instant_fill" else 250
    deposit_qty = 12 if defect in ("instant_sold_qty_short", "deposit_mismatch_on_instant_fill") else 11
    with db:
        db.execute("INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)", (
            "post-instant", posted_at, ALIAS_CHAR, "deposit", STONE, deposit_qty, 1, 0, "recorded",
            jdump({"ah": "f", "itemID": STONE, "t": posted_at, "qty": deposit_qty, "amount": 1}),
        ))
    _insert_sale(db, "late-235", sale_ts, 41, 235, 0, invoice_seq=2241)

    post_at = sale_ts + CLOCK_SKEW_TOLERANCE_SECONDS + 10
    instant_ends = posted_at + 3600 - 1
    if defect == "active_exceeds_appeared":
        witness_rows = [
            _oa_row(new_aid, post_price, 11, posted_at + 86400, status=0),
        ]
    elif defect == "instant_fill_ends_outside_window":
        witness_rows = [
            _oa_row(new_aid, post_price, 1, posted_at + 3600 + 6, status=1),
            _oa_row(new_aid, post_price, 10, posted_at + 3600 + 30, status=1),
        ]
    elif defect == "instant_sold_qty_short":
        witness_rows = [
            _oa_row(new_aid, post_price, 1, instant_ends, status=1),
            _oa_row(new_aid, post_price, 1, posted_at + 3600 + 100, status=1),
            _oa_row(new_aid, post_price, 10, posted_at + 86400, status=0),
        ]
    else:
        witness_rows = [
            _oa_row(new_aid, post_price, 1, instant_ends, status=1),
            _oa_row(new_aid, post_price, 10, posted_at + 3600 + 2, status=1),
        ]
    latest = _capture_payload(post_at, witness_rows, wallet_at=post_at)
    native = {"epoch": 1000, "character": "Steve", "realm": "?", "house": 111, "market": "faction"}
    events = [
        anchor,
        {**native, "seq": 91, "at": posted_at, "kind": "created_signal", "auctionID": new_aid},
    ]
    seq = 92
    if defect == "signal_other_aid":
        events.append({**native, "seq": seq, "at": posted_at, "kind": "cancelled_signal", "auctionID": new_aid + 99})
        seq += 1
    elif defect not in ("no_inter_event_signal", "signal_after_appeared"):
        events.append({**native, "seq": seq, "at": posted_at, "kind": "cancelled_signal", "auctionID": new_aid})
        seq += 1
    events.append({
        **native, "seq": seq, "at": posted_at, "kind": "appeared", "auctionID": new_aid,
        "item": STONE, "quantity": 10, "unitPrice": post_price, "status": 0,
    })
    seq += 1
    if defect == "signal_after_appeared":
        events.append({**native, "seq": seq, "at": posted_at + 1, "kind": "cancelled_signal", "auctionID": new_aid})
        seq += 1
    latest.update(
        auctionSeq=events[-1]["seq"],
        telemetryEpoch=1000,
        auctionEvents={str(i): entry for i, entry in enumerate(events, start=1)},
    )
    _insert_capture_history(db, post_at + 1, latest)

    try:
        res = next_task(db, cfg, NOW, station="auction_house")
        prog = _stone_order(res)["progress"]
        if defect is None:
            assert res["task"]["craft_gate"] == "ready"
            assert prog["status"] == "verified"
            assert prog["attributed_prior_sale_units"] == 41
            assert prog["attributed_prior_sale_count"] == 1
            assert prog["posted_output_units"] == 11
            assert prog["completed_output_units"] == 11
            assert prog["remaining_craft_units"] == 821
        else:
            assert res["task"]["craft_gate"] == "waiting_for_evidence"
            assert prog["status"] == "ambiguous"
            assert "post-claim listing activity" in prog["reason"]
    finally:
        db.close()


def test_rejects_duplicate_invoice_reuse_and_missing_invoice(tmp_path):
    db, cfg = _seed_workspace_case(tmp_path)
    # Two sale ledger rows but only ONE mail_settlement event
    _insert_sale(db, "s1", SALE_TS_1, 10, 235, 240, invoice_seq=2219, add_invoice=True)
    _insert_sale(db, "s2", SALE_TS_1 + 1, 10, 235, 240, add_invoice=False)
    res = next_task(db, cfg, NOW, station="auction_house")
    assert res["task"]["craft_gate"] == "waiting_for_evidence"
    assert "unique matching seller invoice" in _stone_order(res)["progress"]["reason"]


def test_rejects_ambiguous_price_cut_mismatch_and_non_seller_mail(tmp_path):
    # Non-integer unit price (bid % qty != 0)
    db, cfg = _seed_workspace_case(tmp_path / "frac")
    _insert_sale(db, "s_frac", SALE_TS_1, 10, 235, 240, invoice_bid_override=2351, invoice_seq=2219)
    res = next_task(db, cfg, NOW, station="auction_house")
    assert res["task"]["craft_gate"] == "waiting_for_evidence"
    assert _stone_order(res)["progress"]["status"] == "ambiguous"

    # Mismatched AH cut note
    db2, cfg2 = _seed_workspace_case(tmp_path / "cut")
    _insert_sale(db2, "s_cut", SALE_TS_1, 10, 235, 240, note_override="AH cut 9s 99c", invoice_seq=2219)
    res2 = next_task(db2, cfg2, NOW, station="auction_house")
    assert res2["task"]["craft_gate"] == "waiting_for_evidence"
    assert _stone_order(res2)["progress"]["status"] == "ambiguous"

    # Non-seller / cancelled mail subject
    db3, cfg3 = _seed_workspace_case(tmp_path / "nonseller")
    _insert_sale(
        db3, "s_ns", SALE_TS_1, 10, 235, 240, invoice_seq=2219,
        mail_key="Steve|?|111|Auction cancelled: Solid Sharpening Stone (10)|cancelled|Solid Sharpening Stone|10|10|499721|1",
        subject="Auction cancelled: Solid Sharpening Stone (10)",
    )
    res3 = next_task(db3, cfg3, NOW, station="auction_house")
    assert res3["task"]["craft_gate"] == "waiting_for_evidence"
    assert _stone_order(res3)["progress"]["status"] == "ambiguous"


@pytest.mark.parametrize("bad_kind", ["cancelled", "expired", "buy"])
def test_rejects_non_sale_non_deposit_ledger_events(tmp_path, bad_kind):
    db, cfg = _seed_workspace_case(tmp_path)
    _insert_sale(db, "s1", SALE_TS_1, 10, 235, 240, invoice_seq=2219)
    with db:
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("bad1", SALE_TS_2, ALIAS_CHAR, bad_kind, STONE, 5.0, 100.0, 0.0, "recorded",
             jdump({"type": bad_kind, "itemID": STONE, "qty": 5, "amount": 100, "t": SALE_TS_2, "ah": "f"})),
        )
    res = next_task(db, cfg, NOW, station="auction_house")
    assert res["task"]["craft_gate"] == "waiting_for_evidence"
    assert f"Non-posting ledger event ({bad_kind})" in _stone_order(res)["progress"]["reason"]


def test_rejects_manual_execution_and_cancelled_signal(tmp_path):
    db, cfg = _seed_workspace_case(tmp_path / "exec")
    _insert_sale(db, "s1", SALE_TS_1, 10, 235, 240, invoice_seq=2219)
    with db:
        db.execute(
            "INSERT INTO executions(id,ts,report_ts,strategy,item,side,qty,unit_price,fee,deposit,note) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("ex1", SALE_TS_2, REPORT_TS, "craft", STONE, "sell", 5, 235, 0, 0, "manual"),
        )
    res = next_task(db, cfg, NOW, station="auction_house")
    assert res["task"]["craft_gate"] == "waiting_for_evidence"
    assert "Manual execution records" in _stone_order(res)["progress"]["reason"]

    db2, cfg2 = _seed_workspace_case(tmp_path / "cancel_ev")
    _insert_sale(db2, "s1", SALE_TS_1, 10, 235, 240, invoice_seq=2219)
    with db2:
        db2.execute(
            "INSERT INTO personal_auction_events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("cev1", SALE_TS_2, SALE_TS_2 + 5, 1795983863, 2230, "Steve", "?", 111,
             "cancelled_signal", 349596022, STONE, 10, 235, jdump({"kind": "cancelled_signal"})),
        )
    res2 = next_task(db2, cfg2, NOW, station="auction_house")
    assert res2["task"]["craft_gate"] == "waiting_for_evidence"
    assert "cancelled_signal" in _stone_order(res2)["progress"]["reason"]


def test_rejects_stale_clocks_and_pre_claim_sale_after_snapshot_or_mailbox(tmp_path):
    # 1. Stale pre-claim ownedAuctions clock (> max_balance_age_hours before cutoff)
    db, cfg = _seed_workspace_case(
        tmp_path / "stale_oa",
        include_early_snapshot=False,
        base_oa_at=CUTOFF - 8000,
    )
    _insert_sale(db, "s1", SALE_TS_1, 10, 235, 240, invoice_seq=2219)
    res = next_task(db, cfg, NOW, station="auction_house")
    assert res["task"]["craft_gate"] == "waiting_for_evidence"
    assert "stale relative to claim baseline" in _stone_order(res)["progress"]["reason"]

    # 2. Pre-claim sale recorded AFTER latest pre-claim ownedAuctions snapshot
    db2, cfg2 = _seed_workspace_case(tmp_path / "pre_sale_after_oa")
    _insert_sale(db2, "s_pre", BASE_OA_AT + 10, 5, 235, 120, add_invoice=False)
    _insert_sale(db2, "s1", SALE_TS_1, 10, 235, 240, invoice_seq=2219)
    res2 = next_task(db2, cfg2, NOW, station="auction_house")
    assert res2["task"]["craft_gate"] == "waiting_for_evidence"
    assert "predates a pre-claim sale ledger event" in _stone_order(res2)["progress"]["reason"]

    # 3. Pre-claim sale recorded AFTER mb_at blocks recovering the 8 matured units -> 41u exceeds 33u
    db3, cfg3 = _seed_workspace_case(tmp_path / "pre_sale_after_mb")
    _insert_sale(db3, "s_pre_mb", MB_AT + 100, 8, 235, 192, add_invoice=False)
    _insert_sale(db3, "s1", SALE_TS_1, 41, 235, 984, invoice_seq=2219)
    res3 = next_task(db3, cfg3, NOW, station="auction_house")
    assert res3["task"]["craft_gate"] == "waiting_for_evidence"
    assert "exceeds matured pre-claim sold capacity (33u)" in _stone_order(res3)["progress"]["reason"]


def test_rejects_invalid_character_identity_alias(tmp_path):
    db, cfg = _seed_workspace_case(tmp_path)
    _insert_sale(db, "s1", SALE_TS_1, 10, 235, 240, invoice_seq=2219)
    bad_cfg = copy.deepcopy(cfg)
    bad_cfg["character_identity_aliases"]["Steve-?"][0]["verified"] = "yes"
    res = next_task(db, bad_cfg, NOW, station="auction_house")
    assert res["task"]["craft_gate"] == "waiting_for_evidence"
    # Direct verifier check also fails closed on invalid alias configuration
    from wowquant.store import craft_claim_orders, saved
    claim = dict(db.execute("SELECT * FROM craft_execution_claims WHERE id=?", (CLAIM_ID,)).fetchone())
    persisted = craft_claim_orders(db, CLAIM_ID)[STONE_KEY]
    rows = [dict(r) for r in db.execute(
        "SELECT id,ts,character,kind,item,qty,amount,refund,quality,payload,'f' AS market FROM ledger WHERE item=?",
        (STONE,),
    ).fetchall()]
    direct = attribute_pre_claim_sales(db, bad_cfg, claim, persisted, saved(db), rows, NOW)
    assert direct["valid"] is False
    assert "Character identity alias validation failed" in direct["error"]


def test_reconcile_posting_receipt_consistency_with_attributed_prior_sales(tmp_path):
    db, cfg = _seed_workspace_case(tmp_path, bag_raw_stone=782, bag_at=SALE_TS_2 + 300)
    _insert_sale(db, "s1", SALE_TS_1, 41, 235, 984, invoice_seq=2219)

    new_aid = 350000101
    post_ts = SALE_TS_2 + 100
    receipt_path = tmp_path / "post_after_sale.json"
    receipt_path.write_text(json.dumps({
        "claim_id": CLAIM_ID,
        "item": STONE,
        "auction_id": new_aid,
        "posted_at": post_ts,
        "quantity": 50,
        "unit_price_copper": 237,
        "listing_hours": 24,
        "deposit_copper": 1200,
        "wallet_before_copper": 237736,
        "wallet_after_copper": 236536,
    }))
    # Corroborate new_aid in a post-claim account snapshot
    acc = json.loads(db.execute("SELECT payload FROM personal WHERE source='account'").fetchone()[0])
    acc["auctionsByChar"][ALIAS_CHAR]["f"]["at"] = post_ts + 5
    acc["auctionsByChar"][ALIAS_CHAR]["f"]["rows"]["99"] = {
        "1": STONE, "2": 50, "3": 237, "4": "active", "6": new_aid,
    }
    with db:
        db.execute("UPDATE personal SET payload=? WHERE source='account'", (jdump(acc),))

    # Case 1: posting AFTER the pre-claim sale succeeds
    rec_ok = reconcile_craft_posting_receipt(
        db, cfg, CLAIM_ID, STONE_KEY, new_aid, str(receipt_path), NOW,
    )
    assert rec_ok["status"] == "RECONCILED"

    # Case 2: posting BEFORE the pre-claim sale is blocked fail-closed
    db2, cfg2 = _seed_workspace_case(tmp_path / "before_sale")
    _insert_sale(db2, "s1", SALE_TS_1, 41, 235, 984, invoice_seq=2219)
    early_post_ts = SALE_TS_1 - 20
    receipt_path_2 = tmp_path / "post_before_sale.json"
    receipt_path_2.write_text(json.dumps({
        "claim_id": CLAIM_ID,
        "item": STONE,
        "auction_id": new_aid,
        "posted_at": early_post_ts,
        "quantity": 50,
        "unit_price_copper": 237,
        "listing_hours": 24,
        "deposit_copper": 1200,
        "wallet_before_copper": 237736,
        "wallet_after_copper": 236536,
    }))
    acc2 = json.loads(db2.execute("SELECT payload FROM personal WHERE source='account'").fetchone()[0])
    acc2["auctionsByChar"][ALIAS_CHAR]["f"]["at"] = early_post_ts + 5
    acc2["auctionsByChar"][ALIAS_CHAR]["f"]["rows"]["99"] = {
        "1": STONE, "2": 50, "3": 237, "4": "active", "6": new_aid,
    }
    with db2:
        db2.execute("UPDATE personal SET payload=? WHERE source='account'", (jdump(acc2),))
    rec_blocked = reconcile_craft_posting_receipt(
        db2, cfg2, CLAIM_ID, STONE_KEY, new_aid, str(receipt_path_2), NOW,
    )
    assert rec_blocked["status"] == "BLOCKED"
    assert "post-claim listing activity" in rec_blocked["blockers"][0]


@pytest.mark.skipif(
    os.environ.get("WOWQUANT_LIVE_PREVIEW") != "1",
    reason="opt-in read-only live production preview (set WOWQUANT_LIVE_PREVIEW=1)",
)
def test_read_only_actual_production_claim_preview(monkeypatch):
    repo_root = Path(__file__).resolve().parents[1]
    prod_db = repo_root / "data/research.sqlite3"
    prod_cfg = repo_root / "config.json"
    prod_ops = repo_root / "data/recipe_operations.json"
    if not (prod_db.exists() and prod_cfg.exists() and prod_ops.exists()):
        pytest.skip("production read-only files not present")

    import wowquant.next_task as nt
    orig_loader = nt.load_operation_profiles
    monkeypatch.setattr(nt, "load_operation_profiles", lambda _path: orig_loader(prod_ops))

    cfg = json.loads(prod_cfg.read_text())
    con = sqlite3.connect(f"file:{prod_db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        claim = con.execute(
            "SELECT * FROM craft_execution_claims WHERE id=?", (CLAIM_ID,)
        ).fetchone()
        if claim is None or claim["released_at"] is not None:
            pytest.skip("target production claim is no longer active")
        # Use a fixed timestamp matching observed post-collection state if live passive file is newer or absent
        passive_path = Path.home() / ".config/wowquant-dashboard/character-state.json"
        if passive_path.exists():
            now_ts = int(passive_path.stat().st_mtime) + 5
        else:
            now_ts = 1_796_407_522
        res = next_task(con, cfg, now_ts, station="auction_house")
        assert res["task"]["kind"] == "continue_claim"
        assert res["task"]["claim"]["id"] == CLAIM_ID
        assert res["task"]["craft_gate"] == "ready"
        stone = _stone_order(res)
        kit = _kit_order(res)
        assert stone["progress"]["status"] == "verified"
        assert stone["progress"]["remaining_craft_units"] == 832
        assert stone["progress"]["attributed_prior_sale_units"] >= 102
        assert stone["progress"]["attributed_prior_sale_count"] >= 5
        assert stone["materials"]["authorized_batches_now"] == 832
        assert kit["progress"]["status"] == "verified"
        assert kit["progress"]["remaining_craft_units"] == 16
        assert kit["materials"]["authorized_batches_now"] == 16
    finally:
        con.close()


def _seed_post_claim_matured_sale_case(tmp_path, *, defect=None, bag_stone=57, extra_pre_sold=0):
    """Build a multi-lot post-claim maturation lifecycle modeled after claim 10b880062e8f4195a0997421fae5bec4."""
    base_oa = 1_796_646_067
    cutoff = 1_796_646_536
    claimed_at = 1_796_646_567
    sale_ts = 1_796_652_574
    now = 1_796_653_067

    base_rows = [_oa_row(398000001, 69, extra_pre_sold, base_oa + 1200, status=1)] if extra_pre_sold else []
    db = connect(tmp_path / "post_sale.sqlite3")
    cfg = _make_cfg(tmp_path)

    account = {
        "inventory": {
            ALIAS_CHAR: {
                "class": "WARRIOR",
                "at": {"bags": 1_796_652_960},
                "places": {"bags": {RAW_STONE: 832 - 217 - bag_stone, BANDAGE: 48, WATER: 16, STONE: bag_stone}},
            }
        },
        "auctionsByChar": {ALIAS_CHAR: {"f": {"at": 1_796_652_905, "rows": {}}}},
        "ledger": {"chars": {ALIAS_CHAR: {"class": "WARRIOR"}}, "goldLog": {}},
        "itemCache": {
            str(STONE): {"1": "Solid Sharpening Stone", "6": 40},
            str(RAW_STONE): {"1": "Solid Stone", "6": 10},
            str(KIT): {"1": "First Aid Kit", "6": 10},
            str(BANDAGE): {"1": "Linen Bandage", "6": 2},
            str(WATER): {"1": "Refreshing Spring Water", "6": 1},
        },
    }
    report = {
        "as_of": 1_796_646_481,
        "house": 111,
        "character": "Steve-?",
        "account": {"cash": 238449},
        "plan": [
            {
                "key": STONE_KEY, "strategy": "craft", "item": STONE, "name": "Solid Sharpening Stone",
                "recipe": "9918", "output": 1, "batches": 832, "quantity": 832, "target": 69,
                "deposit": 1, "listing_hours": 24, "inputs": {RAW_STONE: 1},
                "input_names": {RAW_STONE: "Solid Stone"}, "forecast": {},
            },
        ],
        "craft_execution": {
            "tickets": [
                {
                    "ticket_key": STONE_KEY, "status": "READY", "item": STONE,
                    "name": "Solid Sharpening Stone", "target_output_units": 832,
                    "owned_output_units": 0, "craft_batches": 832, "craft_output_units": 832,
                    "post_deposit_copper": 832, "owned_inputs": {},
                    "purchase_inputs": {str(RAW_STONE): 832},
                },
            ]
        },
    }
    anchor = {"seq": 9831, "epoch": 1795983863, "at": base_oa, "kind": "owned_snapshot"}
    pre_cap = _capture_payload(base_oa, base_rows, mb_at=1_796_644_294, wallet_at=cutoff)
    pre_cap.update(auctionSeq=9831, telemetryEpoch=1795983863, auctionEvents={"1": anchor})

    with db:
        db.execute("INSERT INTO items(item,name) VALUES (?,?)", (STONE, "Solid Sharpening Stone"))
        db.execute("INSERT INTO personal VALUES (?,?,?,?)", ("account", 1_796_652_969, 1_796_652_969, jdump(account)))
        db.execute("INSERT INTO personal VALUES (?,?,?,?)", ("capture", 1_796_652_969, 1_796_652_969, jdump(pre_cap)))
        db.execute("INSERT INTO reports VALUES (?,?,?)", (1_796_646_481, 111, jdump(report)))
        db.execute(
            "INSERT INTO craft_execution_claims VALUES (?,?,?,?,?,?,?)",
            (CLAIM_ID, "Steve-?", 111, 1_796_646_481, STONE_KEY, claimed_at, None),
        )
        db.execute("INSERT INTO craft_execution_claim_members VALUES (?,?)", (CLAIM_ID, STONE_KEY))
        db.execute(
            "INSERT INTO craft_execution_claim_orders VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (CLAIM_ID, STONE_KEY, STONE, "Solid Sharpening Stone", 832, 0, 832, 832,
             cutoff, 0, 0, jdump(sorted(r["auctionID"] for r in base_rows))),
        )
    _insert_capture_history(db, 1_796_646_142, pre_cap, file_mtime=1_796_646_142)

    lots = [
        (398107040, 23, 69, 1_796_647_129, 1_796_647_130, 1_796_647_130),
        (398170256, 27, 69, 1_796_647_815, 1_796_647_815, 1_796_647_815),
        (398221587, 56, 69, 1_796_648_334, 1_796_648_334, 1_796_648_335),
        (398351575, 50, 69, 1_796_649_635, 1_796_649_636, 1_796_649_636),
        (398586926, 61, 69, 1_796_651_858, 1_796_651_858, 1_796_651_859),
    ]
    with db:
        for idx, (aid, qty, _up, _cr, dep_ts, _app) in enumerate(lots, start=1):
            if defect == "unrecorded_post_deposit_missing" and idx == 5:
                continue
            db.execute("INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)", (
                f"post-lot-{idx}", dep_ts, ALIAS_CHAR, "deposit", STONE, float(qty), 1.0, 0.0, "recorded",
                jdump({"ah": "f", "itemID": STONE, "t": dep_ts, "qty": qty, "amount": 1}),
            ))

    s1_at, s2_at, s3_at, s4_at, s5_at, s6_at, w_at = (
        1_796_647_336, 1_796_648_041, 1_796_648_601, 1_796_649_871,
        1_796_651_720, 1_796_651_991, 1_796_652_905,
    )
    row = lambda aid, q, ends, st=1, up=69: _oa_row(aid, up, q, ends, status=st)

    # Pre-claim lot 398000001 matures at 1796647267 (between base_oa and s1_at)
    snap_1 = [row(398107040, 23, 1_796_733_528, st=0)]
    snap_2 = [
        row(398107040, 20, 1_796_651_158), row(398107040, 3, 1_796_651_327),
        row(398170256, 3, 1_796_651_473), row(398170256, 24, 1_796_734_214, st=0),
    ]
    snap_3 = [
        row(398107040, 20, 1_796_651_158), row(398107040, 3, 1_796_651_327),
        row(398170256, 3, 1_796_651_473), row(398170256, 19, 1_796_651_717),
        row(398170256, 1, 1_796_651_752), row(398170256, 4, 1_796_734_214, st=0),
        row(398221587, 10, 1_796_652_045), row(398221587, 1, 1_796_652_050),
        row(398221587, 40, 1_796_652_200), row(398221587, 5, 1_796_734_733, st=0),
    ]
    snap_4 = [
        row(398107040, 20, 1_796_651_158), row(398107040, 3, 1_796_651_327),
        row(398170256, 3, 1_796_651_473), row(398170256, 19, 1_796_651_716),
        row(398170256, 1, 1_796_651_752), row(398170256, 4, 1_796_652_750),
        row(398221587, 10, 1_796_652_045), row(398221587, 1, 1_796_652_050),
        row(398221587, 40, 1_796_652_200), row(398221587, 5, 1_796_652_668),
        row(398351575, 2, 1_796_653_274), row(398351575, 48, 1_796_736_035, st=0),
    ]
    snap_5 = [
        row(398170256, 1, 1_796_651_752), row(398170256, 4, 1_796_652_751),
        row(398221587, 10, 1_796_652_046), row(398221587, 1, 1_796_652_051),
        row(398221587, 40, 1_796_652_200), row(398221587, 5, 1_796_652_669),
        row(398351575, 2, 1_796_653_275), row(398351575, 20, 1_796_654_048),
        row(398351575, 1, 1_796_654_103), row(398351575, 20, 1_796_654_123),
        row(398351575, 7, 1_796_654_138),
    ]
    snap_6 = [
        row(398170256, 4, 1_796_652_751),
        row(398221587, 10, 1_796_652_046), row(398221587, 1, 1_796_652_051),
        row(398221587, 40, 1_796_652_200), row(398221587, 5, 1_796_652_669),
        row(398351575, 2, 1_796_653_275), row(398351575, 20, 1_796_654_048),
        row(398351575, 1, 1_796_654_103), row(398351575, 20, 1_796_654_123),
        row(398351575, 7, 1_796_654_138),
        row(398586926, 10, 1_796_655_482), row(398586926, 1, 1_796_655_590),
        row(398586926, 50, 1_796_738_258, st=0),
    ]
    snap_w = [
        row(398351575, 2, 1_796_653_275), row(398351575, 20, 1_796_654_048),
        row(398351575, 1, 1_796_654_103), row(398351575, 20, 1_796_654_123),
        row(398351575, 7, 1_796_654_138),
        row(398586926, 10, 1_796_655_482), row(398586926, 1, 1_796_655_590),
        row(398586926, 50, 1_796_738_258, st=0),
    ]

    if defect == "post_lot_unmatured_sold_disappeared_early":
        # 398221587 40u (endsAt=1796652200) disappears early at s6_at=1796651991
        snap_6 = [r for r in snap_6 if not (r["auctionID"] == 398221587 and r["quantity"] == 40)]
    elif defect == "post_lot_reappeared_sold_chunk":
        # 398107040 20u matured cleanly at s5_at, then spuriously reappears in witness snap_w
        snap_w.append(row(398107040, 20, 1_796_651_158))
    elif defect == "post_lot_active_drop_without_sold":
        # 398586926 loses 5 active units in witness without matching sold chunk
        snap_w = [
            {**r, "quantity": 45} if (r["auctionID"] == 398586926 and r["status"] == 0) else r
            for r in snap_w
        ]
    elif defect == "post_lot_never_observed_in_snapshots":
        snap_6 = [r for r in snap_6 if r["auctionID"] != 398586926]
        snap_w = [r for r in snap_w if r["auctionID"] != 398586926]
    elif defect == "post_lot_cumulative_active_ends_drift":
        # 3-hop drift on 398586926 active: s6 (+0) -> s6b (+4) -> w (+8, >5s from immutable s6 orig_ends)
        snap_6b = [{**r, "endsAt": r["endsAt"] + 4} if (r["auctionID"] == 398586926 and r["status"] == 0) else r for r in snap_6]
        _insert_capture_history(
            db, 1_796_652_100 + 10,
            _capture_payload(1_796_652_100, snap_6b, mb_at=1_796_644_294, wallet_at=1_796_652_100),
        )
        snap_w = [{**r, "endsAt": r["endsAt"] + 8} if (r["auctionID"] == 398586926 and r["status"] == 0) else r for r in snap_w]
    elif defect == "post_lot_cumulative_sold_ends_drift":
        # 3-hop drift on 398351575 sold (2u, first seen at s4): s4 (+0) -> s5 (+4) -> s6 (+8, >5s from s4)
        snap_5 = [{**r, "endsAt": r["endsAt"] + 4} if (r["auctionID"] == 398351575 and r["quantity"] == 2) else r for r in snap_5]
        snap_6 = [{**r, "endsAt": r["endsAt"] + 8} if (r["auctionID"] == 398351575 and r["quantity"] == 2) else r for r in snap_6]
        snap_w = [{**r, "endsAt": r["endsAt"] + 8} if (r["auctionID"] == 398351575 and r["quantity"] == 2) else r for r in snap_w]
    elif defect == "post_lot_price_mismatch_in_snapshot":
        snap_w = [{**r, "unitPrice": 70} if (r["auctionID"] == 398586926 and r["status"] == 0) else r for r in snap_w]
    elif defect == "post_lot_spurious_sold_after_active_zero":
        # 398351575 active is already None after s5; spurious extra sold row appears in snap_w
        snap_w.append(row(398351575, 5, 1_796_656_000))

    for snap_at, snap_rows in (
        (s1_at, snap_1), (s2_at, snap_2), (s3_at, snap_3),
        (s4_at, snap_4), (s5_at, snap_5), (s6_at, snap_6),
    ):
        _insert_capture_history(
            db, snap_at + 10,
            _capture_payload(snap_at, snap_rows, mb_at=1_796_644_294, wallet_at=snap_at),
        )

    if defect == "sale_exceeds_matured_post_capacity":
        _insert_sale(db, "s_over", sale_ts, 98, 69, 0, invoice_seq=9992, invoice_obs_at=1_796_652_632)
    elif defect == "reused_post_capacity":
        _insert_sale(db, "s_r1", sale_ts, 50, 69, 0, invoice_seq=9992, invoice_obs_at=1_796_652_632)
        _insert_sale(db, "s_r2", sale_ts + 2, 48, 69, 0, invoice_seq=9993, invoice_obs_at=1_796_652_632)
    else:
        _insert_sale(db, "s_post", sale_ts, 97 + extra_pre_sold, 69, 0, invoice_seq=9992, invoice_obs_at=1_796_652_632)

    native = {"epoch": 1795983863, "character": "Steve", "realm": "?", "house": 111, "market": "faction"}
    events = [anchor]
    seq = 9832
    for aid, qty, up, cr_at, _dep_ts, app_at in lots:
        events.append({**native, "seq": seq, "at": cr_at, "kind": "created_signal", "auctionID": aid})
        seq += 1
        events.append({**native, "seq": seq, "at": app_at, "kind": "appeared", "auctionID": aid,
                       "item": STONE, "quantity": qty, "unitPrice": up, "status": 0})
        seq += 1
    high_seq = events[-1]["seq"]
    if defect == "post_lot_journal_gap":
        events.pop(1)

    witness_payload = _capture_payload(w_at, snap_w, mb_at=sale_ts, wallet_at=w_at)
    witness_payload["depthScan"] = {
        "character": "Steve", "house": 111, "finishedAt": now - 1, "items": [STONE],
    }
    witness_payload.update(
        auctionSeq=high_seq,
        telemetryEpoch=1795983863,
        auctionEvents={str(i): ev for i, ev in enumerate(events, start=1)},
    )
    _insert_capture_history(db, 1_796_652_969, witness_payload)
    with db:
        db.execute("INSERT OR REPLACE INTO personal VALUES (?,?,?,?)", ("capture", 1_796_652_969, 1_796_652_969, jdump(witness_payload)))
    return db, cfg, now, account


def test_post_claim_matured_sales_attributed_across_multi_lot_lifecycle(tmp_path):
    from wowquant.claim_progress import released_claim_progress

    db, cfg, now, account = _seed_post_claim_matured_sale_case(tmp_path / "pure_post")
    try:
        res = next_task(db, cfg, now, station="auction_house")
        assert res["task"]["craft_gate"] == "ready"
        stone = _stone_order(res)
        prog = stone["progress"]
        assert prog["status"] == "verified"
        assert prog["posted_output_units"] == 217
        assert prog["completed_output_units"] == 274
        assert prog["remaining_craft_units"] == 832 - 274
        assert prog["attributed_post_sale_units"] == 97
        assert prog["attributed_post_sale_count"] == 1
        assert "attributed_prior_sale_units" not in prog
        assert stone["materials"]["authorized_batches_now"] == 832 - 274

        # Released claim progress also verifies cleanly using the same matured post-claim proof.
        released_at = now + 31
        with db:
            db.execute("UPDATE craft_execution_claims SET released_at=? WHERE id=?", (released_at, CLAIM_ID))
            db.execute(
                "INSERT INTO personal_history VALUES (?,?,?,?,?)",
                ("account", "rel-acc", released_at - 10, released_at - 10, jdump(account)),
            )
        rel_prog = released_claim_progress(db, cfg, CLAIM_ID, released_at + 32)
        assert rel_prog["status"] == "verified"
        assert rel_prog["orders"][0]["progress"]["completed_output_units"] == 274
        assert rel_prog["orders"][0]["progress"]["attributed_post_sale_units"] == 97
    finally:
        db.close()

    # Mixed pre-claim (33u) + post-claim (97u) coalesced into one 130u sale at 69c
    db_mix, cfg_mix, now_mix, _ = _seed_post_claim_matured_sale_case(tmp_path / "mixed", extra_pre_sold=33)
    try:
        res_mix = next_task(db_mix, cfg_mix, now_mix, station="auction_house")
        assert res_mix["task"]["craft_gate"] == "ready"
        prog_mix = _stone_order(res_mix)["progress"]
        assert prog_mix["status"] == "verified"
        assert prog_mix["posted_output_units"] == 217
        assert prog_mix["completed_output_units"] == 274
        assert prog_mix["attributed_prior_sale_units"] == 33
        assert prog_mix["attributed_prior_sale_count"] == 1
        assert prog_mix["attributed_post_sale_units"] == 97
        assert prog_mix["attributed_post_sale_count"] == 1
    finally:
        db_mix.close()


@pytest.mark.parametrize("defect", [
    "sale_exceeds_matured_post_capacity",
    "reused_post_capacity",
    "unrecorded_post_deposit_missing",
    "post_lot_unmatured_sold_disappeared_early",
    "post_lot_reappeared_sold_chunk",
    "post_lot_active_drop_without_sold",
    "post_lot_never_observed_in_snapshots",
    "post_lot_cumulative_active_ends_drift",
    "post_lot_cumulative_sold_ends_drift",
    "post_lot_journal_gap",
    "post_lot_price_mismatch_in_snapshot",
    "post_lot_spurious_sold_after_active_zero",
])
def test_post_claim_matured_sales_reject_every_defect_boundary(tmp_path, defect):
    db, cfg, now, _ = _seed_post_claim_matured_sale_case(tmp_path, defect=defect)
    try:
        cfg["executor_decision_canaries"] = {
            "enabled": True, "craft_claim": True, "checkout": True, "posting": True, "mailbox": True,
        }
        res = next_task(db, cfg, now, station="auction_house", include_compact=True)
        assert res["task"]["craft_gate"] == "waiting_for_evidence"
        prog = _stone_order(res)["progress"]
        assert prog["status"] == "ambiguous"
        assert "post-claim listing activity" in prog["reason"]
        assert res["compact_decision"]["reason_code"] == "prior_sale_unattributed"
    finally:
        db.close()
