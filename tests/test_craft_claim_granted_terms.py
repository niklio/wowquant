import json

import pytest

from wowquant.craft_batch import claim_craft_batch
from wowquant.craft_execution import (
    SCHEMA as CRAFT_SCHEMA,
    claim_craft,
    execution_contract,
    opening_stock_plan,
)
from wowquant.executor_decision import next_decision
from wowquant.store import (
    CRAFT_CLAIM_GRANT_META_PREFIX,
    CRAFT_CLAIM_GRANT_SCHEMA,
    config,
    connect,
    craft_claim_grant,
    saved,
)


REPORT_TS = 1_796_515_611
BAGS_PRE_CLAIM = 1_796_516_074
SCAN_START = 1_796_516_110
BOOK_TS = 1_796_516_111
SCAN_END = 1_796_516_112
CAPTURE_OBS = 1_796_516_115
CLAIMED_AT = 1_796_516_371
BAGS_POST_CLAIM = 1_796_516_460
NOW = 1_796_516_474

KITS = 279981
WOOD = 4470
STONES = 2863
RAW = 2835
CRAFT_KEY = f"craft:{KITS}:1229737"
STONE_KEY = f"craft:{STONES}:2665"


def _isolated_cfg():
    base = config()
    return {
        **base,
        "max_depth_age_minutes": 15,
        "max_feed_age_hours": 2,
        "faction_cut": 0.05,
        "min_robust_roi": 0.05,
        "existing_relist_reserve_gold": 0,
        "staged_initial_posting_earmark_gold": 0,
        "unlisted_book_posting_reserve_gold": 0,
        "relist_reserve_cycles": 1,
        "restedxp_fallback_items": [],
        "passive_character_state_path": None,
    }


def _campfire_trade(*, target=59, batches=403, vendor_wood=True):
    trade = {
        "key": CRAFT_KEY,
        "strategy": "craft",
        "item": KITS,
        "name": "Basic Campfire Kit",
        "recipe": "1229737",
        "batches": batches,
        "output": 1,
        "quantity": batches,
        "inputs": {WOOD: 1} if vendor_wood else {RAW: 1},
        "input_names": {WOOD: "Simple Wood"} if vendor_wood else {RAW: "Rough Stone"},
        "input_prices": {WOOD: 38} if vendor_wood else {RAW: 20},
        "cost": 38.0 if vendor_wood else 20.0,
        "deposit": 1,
        "target": target,
        "listing_hours": 24,
        "fill_probability": 0.852481,
        "robust_pnl": 17.7422,
        "expected_pnl": 17.7422 * batches,
        "expected_daily_pnl": 35.4844 * batches,
        "leave_one_ticket_out_robust_pnl": 17.7422 * batches,
        "operational_reserve": 0,
        "forecast": {
            "execution_mode": "continuous",
            "pricing_rule": "one_copper_undercut",
            "modeled_target": target,
            "modeled_competing_ask": target + 1,
            "capital_turns_per_day": 2.0,
            "daily_robust_pnl": 35.4844,
            "craft_purchase_to_post_lag_hours": 1.3369,
            "allocation_checks": [],
        },
    }
    if vendor_wood:
        trade["forecast"]["vendor_input_sources"] = {
            str(WOOD): {
                "merchant": "Thurman Mullby",
                "vendor_unit_cost_copper": 35,
                "vendor_pack_units": 1,
                "modeled_unit_cost_copper": 38,
                "manual_verification_required": True,
            },
        }
    return trade


def _stone_trade(*, target=70, batches=30):
    return {
        "key": STONE_KEY,
        "strategy": "craft",
        "item": STONES,
        "name": "Coarse Sharpening Stone",
        "recipe": "2665",
        "batches": batches,
        "output": 1,
        "quantity": batches,
        "inputs": {RAW: 1},
        "input_names": {RAW: "Rough Stone"},
        "input_prices": {RAW: 20},
        "cost": 20.0,
        "deposit": 1,
        "target": target,
        "listing_hours": 24,
        "fill_probability": 0.8,
        "robust_pnl": 22.0,
        "expected_pnl": 22.0 * batches,
        "expected_daily_pnl": 22.0 * batches,
        "leave_one_ticket_out_robust_pnl": 22.0 * batches,
        "operational_reserve": 0,
        "forecast": {
            "execution_mode": "continuous",
            "pricing_rule": "one_copper_undercut",
            "modeled_target": target,
            "modeled_competing_ask": target + 1,
            "capital_turns_per_day": 1.0,
            "daily_robust_pnl": 22.0,
            "craft_purchase_to_post_lag_hours": 1.0,
            "allocation_checks": [],
        },
    }


def _record_personal(db, source, observed_at, payload, *, record_history=True):
    raw = json.dumps(payload, separators=(",", ":"))
    with db:
        db.execute(
            "INSERT OR REPLACE INTO personal VALUES (?,?,?,?)",
            (source, observed_at, observed_at, raw),
        )
        if record_history:
            db.execute(
                "INSERT OR IGNORE INTO personal_history VALUES (?,?,?,?,?)",
                (source, f"{source}-{observed_at}-{len(raw)}", observed_at, observed_at, raw),
            )


def _record_book(db, cfg, item, price, ts, *, observed_at=None, complete=1, qty=200):
    obs = ts if observed_at is None else observed_at
    book = {"ts": ts, "tiers": {"1": {"price": price, "qty": qty, "own": 0}}}
    with db:
        db.execute(
            "INSERT OR REPLACE INTO depth VALUES (?,?,?,?,?,?,?,?)",
            (f"book-{item}-{ts}-{price}", ts, obs, cfg["house"], item, "commodity", complete, json.dumps(book)),
        )


def _seed_campfire_after_scan_env(db, cfg, *, pre_claim_ask=55, scan_passed=True,
                                  scan_finished=SCAN_END, record_pre_claim_history=True):
    character = cfg["character"]
    short, _, realm = character.partition("-")
    cfg["npc_vendor_verifications"] = {
        str(WOOD): {
            "verified": True,
            "as_of": REPORT_TS - 30,
            "merchant": "Thurman Mullby",
            "merchant_item_index": 25,
            "unit_cost_copper": 35,
            "pack_units": 1,
            "in_stock": True,
            "unlimited_stock": True,
            "extended_cost": False,
            "purchasable": True,
        },
    }
    with db:
        db.execute(
            "INSERT OR REPLACE INTO items VALUES (?,?,?,?,?,?,?,?)",
            (KITS, "Basic Campfire Kit", 1, 10, 7, 0, 20, 0),
        )
        db.execute(
            "INSERT OR REPLACE INTO items VALUES (?,?,?,?,?,?,?,?)",
            (WOOD, "Simple Wood", 1, 5, 7, 0, 20, 0),
        )

    report_bags_at = REPORT_TS - 30
    account_at_report = {
        "inventory": {character: {
            "at": {"bags": report_bags_at, "mail": report_bags_at - 10},
            "places": {"bags": {}, "mail": {}},
        }},
        "auctionsByChar": {character: {"f": {"at": report_bags_at, "rows": {}}}},
        "crafts": {str(KITS): {"1229737": {"prof": "Cooking"}}},
    }
    _record_personal(db, "account", report_bags_at, account_at_report, record_history=record_pre_claim_history)
    _record_book(db, cfg, KITS, 60, REPORT_TS - 20)

    trade = _campfire_trade(target=59, batches=403, vendor_wood=True)
    opening = opening_stock_plan(db, cfg, [trade], REPORT_TS, set(), [])
    contract = execution_contract(db, cfg, [trade], opening, REPORT_TS, 350_207)
    assert contract["status"] == "CHECK_REQUIRED"
    assert contract["tickets"][0]["target_copper"] == 59
    assert contract["tickets"][0]["post_deposit_copper"] == 403
    report = {
        "ts": REPORT_TS,
        "feed_ts": REPORT_TS - 100,
        "model": "test",
        "config": dict(cfg),
        "balance_sheet": {"cash": 350_207, "receivables": 0, "blocking_reasons": []},
        "plan": [trade],
        "execution_contract": contract,
        "owned_inventory_reviews": {"finished_stock": [], "raw_materials": []},
        "inventory": [],
    }
    with db:
        db.execute("INSERT OR REPLACE INTO reports VALUES (?,?,?)", (REPORT_TS, "test", json.dumps(report)))

    # Post-report, pre-claim bag capture + depthScan repricing Campfire Kit from 59c -> 54c (ask 55c).
    account_pre_claim = {
        "inventory": {character: {
            "at": {"bags": BAGS_PRE_CLAIM, "mail": BAGS_PRE_CLAIM - 10},
            "places": {"bags": {}, "mail": {}},
        }},
        "auctionsByChar": {character: {"f": {"at": BAGS_PRE_CLAIM, "rows": {}}}},
        "crafts": {str(KITS): {"1229737": {"prof": "Cooking"}}},
    }
    scan = {
        "house": cfg["house"],
        "character": short,
        "startedAt": SCAN_START,
        "finishedAt": scan_finished,
        "requested": 1,
        "complete": 1 if scan_passed else 0,
        "status": "finished",
        "items": {"1": KITS},
        "passed": {"1": KITS} if scan_passed else {},
        "failed": {} if scan_passed else {"1": KITS},
    }
    capture_pre_claim = {
        "wallets": {short: {
            "at": CAPTURE_OBS, "house": cfg["house"], "realm": realm,
            "amount": 350_207, "revision": 10,
        }},
        "mailboxes": {short: {
            "at": CAPTURE_OBS, "house": cfg["house"], "realm": realm,
            "total": 0, "loaded": 0, "complete": True, "money": 0, "ahMoney": 0,
            "wallet_cash": 350_207, "wallet_revision": 10,
        }},
        "depthScan": scan,
    }
    _record_personal(db, "account", CAPTURE_OBS, account_pre_claim, record_history=record_pre_claim_history)
    _record_personal(db, "capture", CAPTURE_OBS, capture_pre_claim, record_history=record_pre_claim_history)
    _record_book(db, cfg, KITS, pre_claim_ask, BOOK_TS)


def _update_post_claim_state(db, cfg, *, bags, bags_at=BAGS_POST_CLAIM, wallet_cash=336_424,
                             wallet_at=BAGS_POST_CLAIM, wallet_rev=11, auctions_at=BAGS_PRE_CLAIM,
                             depth_scan=None):
    character = cfg["character"]
    short, _, realm = character.partition("-")
    account = {
        "inventory": {character: {
            "at": {"bags": bags_at, "mail": bags_at - 10},
            "places": {"bags": {str(k): v for k, v in bags.items()}, "mail": {}},
        }},
        "auctionsByChar": {character: {"f": {"at": auctions_at, "rows": {}}}},
        "crafts": {
            str(KITS): {"1229737": {"prof": "Cooking"}},
            str(STONES): {"2665": {"prof": "Blacksmithing"}},
        },
    }
    capture = {
        "wallets": {short: {
            "at": wallet_at, "house": cfg["house"], "realm": realm,
            "amount": wallet_cash, "revision": wallet_rev,
        }},
        "mailboxes": {short: {
            "at": wallet_at, "house": cfg["house"], "realm": realm,
            "total": 0, "loaded": 0, "complete": True, "money": 0, "ahMoney": 0,
            "wallet_cash": wallet_cash, "wallet_revision": wallet_rev,
        }},
    }
    if depth_scan is not None:
        capture["depthScan"] = depth_scan
    _record_personal(db, "account", bags_at, account, record_history=True)
    _record_personal(db, "capture", bags_at, capture, record_history=True)


def test_after_scan_grant_persists_54_vs_59_and_enforces_craft_post_and_breach(tmp_path):
    db = connect(tmp_path / "research.sqlite3")
    cfg = _isolated_cfg()
    _seed_campfire_after_scan_env(db, cfg, pre_claim_ask=55)

    claimed = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, CLAIMED_AT, after_scan=SCAN_START)
    assert claimed["status"] == "CLAIMED"
    assert claimed["target_copper"] == 54
    assert claimed["post_deposit_copper"] == 403
    assert claimed["after_scan"] == SCAN_START
    claim_id = claimed["claim_id"]
    quote = claimed["merchant_quote_check"]
    assert quote["item"] == WOOD
    assert quote["required_result"] == "WQ OK"
    assert quote["requires_merchant_window"] == "Thurman Mullby"
    assert f'time()<{claimed["purchase_cap_valid_until"]}' in quote["game_command"]
    assert "q.price<=35" in quote["game_command"]
    assert len(quote["game_command"].encode()) <= 255
    assert claimed["vendor_purchase_observe_argv"] == [
        "./wowq", "vendor-observe", "--claim-id", claim_id, "--ticket", CRAFT_KEY,
        "--after", str(CLAIMED_AT), "--wallet-before", "350207",
        "--merchant", "Thurman Mullby",
        "--line", str(WOOD), "0", "403", "35",
    ]

    found, grant = craft_claim_grant(db, claim_id)
    assert found is True
    assert grant["schema"] == CRAFT_CLAIM_GRANT_SCHEMA
    assert grant["after_scan"] == SCAN_START
    assert grant["orders"][CRAFT_KEY]["target_copper"] == 54
    assert grant["orders"][CRAFT_KEY]["listing_hours"] == 24
    assert grant["orders"][CRAFT_KEY]["post_deposit_copper"] == 403

    # 1. All 403 Simple Wood bought -> authorizes 403 casts at granted floor 54c (not original 59c).
    _update_post_claim_state(db, cfg, bags={WOOD: 403})
    d_craft = next_decision(db, cfg, NOW, station="auction_house", canaries={"craft_claim": True})
    assert d_craft["status"] == "ready"
    assert d_craft["action"] == "craft_claim_order"
    assert d_craft["limits"]["authorized_batches_now"] == 403
    assert d_craft["limits"]["approved_target_copper"] == 54
    assert d_craft["limits"]["live_target_copper"] == 54
    assert d_craft["limits"]["listing_hours"] == 24
    assert d_craft["limits"]["extra_purchase_authorized"] is False

    # 2. List-while-crafting parallel posting also honors granted 54c with exact caps.
    _update_post_claim_state(db, cfg, bags={WOOD: 353, KITS: 50}, bags_at=BAGS_POST_CLAIM + 5)
    d_parallel = next_decision(db, cfg, NOW + 6, station="auction_house", canaries={"craft_claim": True})
    assert d_parallel["status"] == "ready"
    assert d_parallel["action"] == "craft_claim_order"
    assert d_parallel["limits"]["authorized_batches_now"] == 353
    pp = d_parallel["limits"]["parallel_posting_authorized"]
    assert pp["quantity"] == 50
    assert pp["unit_price_copper"] == 54
    assert pp["minimum_target_copper"] == 54
    assert pp["listing_hours"] == 24
    assert pp["maximum_deposit_copper"] == 50
    assert pp["remaining_deposit_cap_copper"] == 403
    assert pp["remaining_post_cap_units"] == 403
    assert pp["pending_proceeds_spendable"] is False

    # 3. Complete posting honors granted 54c with exact quantity, deposit, and cash caps.
    _update_post_claim_state(db, cfg, bags={KITS: 403}, bags_at=BAGS_POST_CLAIM + 10)
    d_post = next_decision(db, cfg, NOW + 12, station="auction_house", canaries={"craft_claim": True})
    assert d_post["status"] == "ready"
    assert d_post["action"] == "post_claim_output"
    assert d_post["limits"]["quantity"] == 403
    assert d_post["limits"]["unit_price_copper"] == 54
    assert d_post["limits"]["minimum_target_copper"] == 54
    assert d_post["limits"]["listing_hours"] == 24
    assert d_post["limits"]["maximum_deposit_copper"] == 403
    assert d_post["limits"]["remaining_deposit_cap_copper"] == 403
    assert d_post["limits"]["remaining_post_cap_units"] == 403
    assert d_post["limits"]["pending_proceeds_spendable"] is False

    # 4. Further drop below granted 54c (ask 54 -> live_target 53 < 54) halts BOTH posting and crafting.
    _record_book(db, cfg, KITS, 54, NOW + 13)
    d_post_breach = next_decision(db, cfg, NOW + 15, station="auction_house", canaries={"craft_claim": True})
    assert d_post_breach["status"] == "ready"
    assert d_post_breach["action"] == "release_claim"
    assert d_post_breach["reason_code"] == "claim_adverse_price_ready_to_release"
    assert d_post_breach["limits"]["extra_purchase_authorized"] is False
    assert d_post_breach["limits"]["live_target_copper"] == 53
    assert d_post_breach["limits"]["approved_target_copper"] == 54

    _update_post_claim_state(db, cfg, bags={WOOD: 403}, bags_at=BAGS_POST_CLAIM + 16)
    d_craft_breach = next_decision(db, cfg, NOW + 18, station="auction_house", canaries={"craft_claim": True})
    assert d_craft_breach["status"] == "exception"
    assert d_craft_breach["action"] == "halt_craft_price_breach"
    assert d_craft_breach["reason_code"] == "output_price_below_approved_target"
    assert d_craft_breach["limits"]["live_target_copper"] == 53
    assert d_craft_breach["limits"]["approved_target_copper"] == 54
    db.close()


def test_prefix_active_after_scan_claim_recovers_54_read_only_and_halts_on_breach(tmp_path):
    db = connect(tmp_path / "research.sqlite3")
    cfg = _isolated_cfg()
    _seed_campfire_after_scan_env(db, cfg, pre_claim_ask=55)

    claimed = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, CLAIMED_AT, after_scan=SCAN_START)
    assert claimed["status"] == "CLAIMED"
    claim_id = claimed["claim_id"]

    # Simulate an already-active claim created before grant persistence existed.
    with db:
        db.execute("DELETE FROM meta WHERE key=?", (f"{CRAFT_CLAIM_GRANT_META_PREFIX}{claim_id}",))
    assert craft_claim_grant(db, claim_id) == (False, None)

    # Overwrite live personal capture after purchase (no depthScan in current personal row),
    # forcing causal recovery strictly from immutable pre-claim personal_history + depth.
    _update_post_claim_state(db, cfg, bags={WOOD: 403}, depth_scan=None)
    changes_before = db.total_changes

    d_craft = next_decision(db, cfg, NOW, station="auction_house", canaries={"craft_claim": True})
    assert db.total_changes == changes_before
    assert d_craft["status"] == "ready"
    assert d_craft["action"] == "craft_claim_order"
    assert d_craft["limits"]["authorized_batches_now"] == 403
    assert d_craft["limits"]["approved_target_copper"] == 54
    assert d_craft["limits"]["live_target_copper"] == 54

    # Posting after crafting also recovers exact 54c / 24h / 403 deposit cap read-only.
    _update_post_claim_state(db, cfg, bags={KITS: 403}, bags_at=BAGS_POST_CLAIM + 10, depth_scan=None)
    changes_before_post = db.total_changes
    d_post = next_decision(db, cfg, NOW + 12, station="auction_house", canaries={"craft_claim": True})
    assert db.total_changes == changes_before_post
    assert d_post["status"] == "ready"
    assert d_post["action"] == "post_claim_output"
    assert d_post["limits"]["unit_price_copper"] == 54
    assert d_post["limits"]["minimum_target_copper"] == 54
    assert d_post["limits"]["listing_hours"] == 24
    assert d_post["limits"]["maximum_deposit_copper"] == 403

    # Completed output can exit via release while the original grant stays at 54c.
    _record_book(db, cfg, KITS, 54, NOW + 13)
    d_breach = next_decision(db, cfg, NOW + 15, station="auction_house", canaries={"craft_claim": True})
    assert d_breach["status"] == "ready"
    assert d_breach["action"] == "release_claim"
    assert d_breach["reason_code"] == "claim_adverse_price_ready_to_release"
    assert d_breach["limits"]["extra_purchase_authorized"] is False
    assert d_breach["limits"]["live_target_copper"] == 53
    assert d_breach["limits"]["approved_target_copper"] == 54
    db.close()


def test_direct_non_after_scan_claim_preserves_59_floor_on_post_claim_drop(tmp_path):
    db = connect(tmp_path / "research.sqlite3")
    cfg = _isolated_cfg()
    character = cfg["character"]
    short, _, realm = character.partition("-")
    cfg["npc_vendor_verifications"] = {
        str(WOOD): {
            "verified": True, "as_of": REPORT_TS - 30, "merchant": "Thurman Mullby",
            "unit_cost_copper": 35, "pack_units": 1, "in_stock": True,
            "unlimited_stock": True, "extended_cost": False, "purchasable": True,
        },
    }
    with db:
        db.execute("INSERT OR REPLACE INTO items VALUES (?,?,?,?,?,?,?,?)", (KITS, "Basic Campfire Kit", 1, 10, 7, 0, 20, 0))
        db.execute("INSERT OR REPLACE INTO items VALUES (?,?,?,?,?,?,?,?)", (WOOD, "Simple Wood", 1, 5, 7, 0, 20, 0))

    bags_at = REPORT_TS - 20
    _record_personal(db, "account", bags_at, {
        "inventory": {character: {"at": {"bags": bags_at, "mail": bags_at - 10}, "places": {"bags": {}, "mail": {}}}},
        "auctionsByChar": {character: {"f": {"at": bags_at, "rows": {}}}},
        "crafts": {str(KITS): {"1229737": {"prof": "Cooking"}}},
    })
    _record_personal(db, "capture", bags_at, {
        "wallets": {short: {"at": bags_at, "house": cfg["house"], "realm": realm, "amount": 350_207, "revision": 10}},
        "mailboxes": {short: {"at": bags_at, "house": cfg["house"], "realm": realm, "total": 0, "loaded": 0,
                              "complete": True, "money": 0, "ahMoney": 0, "wallet_cash": 350_207, "wallet_revision": 10}},
    })
    _record_book(db, cfg, KITS, 60, REPORT_TS - 10)
    trade = _campfire_trade(target=59, batches=403, vendor_wood=True)
    opening = opening_stock_plan(db, cfg, [trade], REPORT_TS, set(), [])
    contract = execution_contract(db, cfg, [trade], opening, REPORT_TS, 350_207)
    with db:
        db.execute("INSERT INTO reports VALUES (?,?,?)", (REPORT_TS, "test", json.dumps({
            "ts": REPORT_TS, "feed_ts": REPORT_TS - 100, "model": "test", "config": dict(cfg),
            "balance_sheet": {"cash": 350_207, "receivables": 0, "blocking_reasons": []},
            "plan": [trade], "execution_contract": contract,
            "owned_inventory_reviews": {"finished_stock": [], "raw_materials": []}, "inventory": [],
        })))

    # Direct claim WITHOUT after_scan at 59c floor.
    direct_claimed_at = REPORT_TS + 5
    claimed = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, direct_claimed_at)
    assert claimed["status"] == "CLAIMED"
    assert claimed["target_copper"] == 59
    claim_id = claimed["claim_id"]

    # Post-claim market drops to ask 55c (live_target 54c) AND a post-claim depthScan runs.
    post_scan = {
        "house": cfg["house"], "character": short,
        "startedAt": direct_claimed_at + 20, "finishedAt": direct_claimed_at + 22,
        "items": {"1": KITS}, "passed": {"1": KITS}, "failed": {},
    }
    _record_book(db, cfg, KITS, 55, direct_claimed_at + 21)
    _update_post_claim_state(
        db, cfg, bags={WOOD: 403}, bags_at=direct_claimed_at + 30,
        wallet_at=direct_claimed_at + 30, auctions_at=bags_at, depth_scan=post_scan,
    )

    # Must NEVER infer 54c from the post-claim book/scan (both with persisted grant and pre-fix absent grant).
    for delete_grant in (False, True):
        if delete_grant:
            with db:
                db.execute("DELETE FROM meta WHERE key=?", (f"{CRAFT_CLAIM_GRANT_META_PREFIX}{claim_id}",))
        d_craft = next_decision(db, cfg, direct_claimed_at + 40, station="auction_house", canaries={"craft_claim": True})
        assert d_craft["status"] == "exception"
        assert d_craft["action"] == "halt_craft_price_breach"
        assert d_craft["reason_code"] == "output_price_below_approved_target"
        assert d_craft["limits"]["live_target_copper"] == 54
        assert d_craft["limits"]["approved_target_copper"] == 59

        _update_post_claim_state(
            db, cfg, bags={KITS: 403}, bags_at=direct_claimed_at + 35,
            wallet_at=direct_claimed_at + 35, auctions_at=bags_at, depth_scan=post_scan,
        )
        d_post = next_decision(db, cfg, direct_claimed_at + 40, station="auction_house", canaries={"craft_claim": True})
        assert d_post["status"] == "ready"
        assert d_post["action"] == "release_claim"
        assert d_post["reason_code"] == "claim_adverse_price_ready_to_release"
        assert d_post["limits"]["extra_purchase_authorized"] is False
        assert d_post["limits"]["live_target_copper"] == 54
        assert d_post["limits"]["approved_target_copper"] == 59
        _update_post_claim_state(
            db, cfg, bags={WOOD: 403}, bags_at=direct_claimed_at + 30,
            wallet_at=direct_claimed_at + 30, auctions_at=bags_at, depth_scan=post_scan,
        )
    db.close()


@pytest.mark.parametrize("tamper_case", [
    "missing_pre_claim_capture",
    "stale_pre_claim_scan",
    "failed_scan_item",
    "missing_pre_claim_book",
    "hurdle_breach_at_claim_book",
])
def test_prefix_after_scan_reconstruction_fails_closed_on_missing_or_invalid_causal_evidence(tmp_path, tamper_case):
    db = connect(tmp_path / f"reconstruct_{tamper_case}.sqlite3")
    cfg = _isolated_cfg()
    _seed_campfire_after_scan_env(db, cfg, pre_claim_ask=55)

    claimed = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, CLAIMED_AT, after_scan=SCAN_START)
    assert claimed["status"] == "CLAIMED"
    claim_id = claimed["claim_id"]

    # Remove persisted grant to force pre-fix causal reconstruction, then corrupt the causal evidence.
    with db:
        db.execute("DELETE FROM meta WHERE key=?", (f"{CRAFT_CLAIM_GRANT_META_PREFIX}{claim_id}",))

    character = cfg["character"]
    short = character.split("-", 1)[0]
    post_scan = {
        "house": cfg["house"], "character": short,
        "startedAt": SCAN_START, "finishedAt": SCAN_END,
        "items": {"1": KITS}, "passed": {"1": KITS}, "failed": {},
    }
    _update_post_claim_state(db, cfg, bags={WOOD: 403}, depth_scan=post_scan)

    if tamper_case == "missing_pre_claim_capture":
        # Even though post-claim personal/personal_history contains depthScan, pre-claim capture is absent.
        with db:
            db.execute("DELETE FROM personal_history WHERE source='capture' AND observed_at<=?", (CLAIMED_AT,))
    elif tamper_case == "stale_pre_claim_scan":
        stale_cap = json.loads(
            db.execute(
                "SELECT payload FROM personal_history WHERE source='capture' AND observed_at<=? ORDER BY observed_at DESC LIMIT 1",
                (CLAIMED_AT,),
            ).fetchone()[0]
        )
        stale_cap["depthScan"]["startedAt"] = CLAIMED_AT - 1000
        stale_cap["depthScan"]["finishedAt"] = CLAIMED_AT - 900
        with db:
            db.execute(
                "UPDATE personal_history SET payload=? WHERE source='capture' AND observed_at<=?",
                (json.dumps(stale_cap), CLAIMED_AT),
            )
    elif tamper_case == "failed_scan_item":
        bad_cap = json.loads(
            db.execute(
                "SELECT payload FROM personal_history WHERE source='capture' AND observed_at<=? ORDER BY observed_at DESC LIMIT 1",
                (CLAIMED_AT,),
            ).fetchone()[0]
        )
        bad_cap["depthScan"]["passed"] = {}
        bad_cap["depthScan"]["failed"] = {"1": KITS}
        with db:
            db.execute(
                "UPDATE personal_history SET payload=? WHERE source='capture' AND observed_at<=?",
                (json.dumps(bad_cap), CLAIMED_AT),
            )
    elif tamper_case == "missing_pre_claim_book":
        # Remove the pre-claim scan book; leave only a post-claim book at 55c.
        with db:
            db.execute("DELETE FROM depth WHERE item=? AND ts>=? AND ts<=?", (KITS, SCAN_START, CLAIMED_AT))
        _record_book(db, cfg, KITS, 55, CLAIMED_AT + 10)
    elif tamper_case == "hurdle_breach_at_claim_book":
        # Replace pre-claim book with 41c ask (live_target 40c -> live_net 38 <= cost 38).
        with db:
            db.execute("DELETE FROM depth WHERE item=? AND ts=?", (KITS, BOOK_TS))
        _record_book(db, cfg, KITS, 41, BOOK_TS)
        _record_book(db, cfg, KITS, 55, NOW - 5)

    d_craft = next_decision(db, cfg, NOW, station="auction_house", canaries={"craft_claim": True})
    assert d_craft["status"] == "exception"
    assert d_craft["reason_code"] == "unverified_after_scan_claim_grant"

    # Posting must also fail closed on the same missing/invalid causal evidence.
    _update_post_claim_state(db, cfg, bags={KITS: 403}, bags_at=BAGS_POST_CLAIM + 5, depth_scan=post_scan)
    d_post = next_decision(db, cfg, NOW + 6, station="auction_house", canaries={"craft_claim": True})
    assert d_post["status"] == "exception"
    assert d_post["reason_code"] == "unverified_after_scan_claim_grant"
    db.close()


@pytest.mark.parametrize("mutation", [
    "corrupt_json",
    "lowered_target_copper",
    "tampered_deposit_cap",
    "tampered_listing_hours",
    "tampered_claim_id",
])
def test_tampered_persisted_grant_fails_closed_for_craft_and_posting(tmp_path, mutation):
    db = connect(tmp_path / f"tamper_{mutation}.sqlite3")
    cfg = _isolated_cfg()
    _seed_campfire_after_scan_env(db, cfg, pre_claim_ask=55)

    claimed = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, CLAIMED_AT, after_scan=SCAN_START)
    assert claimed["status"] == "CLAIMED"
    claim_id = claimed["claim_id"]
    meta_key = f"{CRAFT_CLAIM_GRANT_META_PREFIX}{claim_id}"

    _, grant = craft_claim_grant(db, claim_id)
    if mutation == "corrupt_json":
        with db:
            db.execute("UPDATE meta SET value=? WHERE key=?", ("{corrupt", meta_key))
    else:
        if mutation == "lowered_target_copper":
            grant["orders"][CRAFT_KEY]["target_copper"] = 50
        elif mutation == "tampered_deposit_cap":
            grant["orders"][CRAFT_KEY]["post_deposit_copper"] = 500
            grant["post_deposit_copper"] = 500
        elif mutation == "tampered_listing_hours":
            grant["orders"][CRAFT_KEY]["listing_hours"] = 8
        elif mutation == "tampered_claim_id":
            grant["claim_id"] = "deadbeef"
        with db:
            db.execute("UPDATE meta SET value=? WHERE key=?", (json.dumps(grant), meta_key))

    _update_post_claim_state(db, cfg, bags={WOOD: 403})
    d_craft = next_decision(db, cfg, NOW, station="auction_house", canaries={"craft_claim": True})
    assert d_craft["status"] == "exception"
    assert d_craft["reason_code"] == "invalid_claim_grant"

    _update_post_claim_state(db, cfg, bags={KITS: 403}, bags_at=BAGS_POST_CLAIM + 5)
    d_post = next_decision(db, cfg, NOW + 6, station="auction_house", canaries={"craft_claim": True})
    assert d_post["status"] == "exception"
    assert d_post["reason_code"] == "invalid_claim_grant"
    db.close()


def _seed_batch_after_scan_env(db, cfg):
    character = cfg["character"]
    short, _, realm = character.partition("-")
    with db:
        db.execute("INSERT OR REPLACE INTO items VALUES (?,?,?,?,?,?,?,?)", (KITS, "Basic Campfire Kit", 1, 10, 7, 0, 20, 0))
        db.execute("INSERT OR REPLACE INTO items VALUES (?,?,?,?,?,?,?,?)", (STONES, "Coarse Sharpening Stone", 1, 10, 7, 0, 20, 0))
        db.execute("INSERT OR REPLACE INTO items VALUES (?,?,?,?,?,?,?,?)", (RAW, "Rough Stone", 1, 5, 7, 0, 20, 0))

    report_bags_at = REPORT_TS - 30
    _record_personal(db, "account", report_bags_at, {
        "inventory": {character: {"at": {"bags": report_bags_at, "mail": report_bags_at - 10}, "places": {"bags": {}, "mail": {}}}},
        "auctionsByChar": {character: {"f": {"at": report_bags_at, "rows": {}}}},
        "crafts": {str(KITS): {"1229737": {"prof": "Cooking"}}, str(STONES): {"2665": {"prof": "Blacksmithing"}}},
    })
    _record_book(db, cfg, RAW, 15, REPORT_TS - 20, qty=500)
    _record_book(db, cfg, KITS, 60, REPORT_TS - 20)
    _record_book(db, cfg, STONES, 71, REPORT_TS - 20)

    t1 = _campfire_trade(target=59, batches=40, vendor_wood=False)
    t2 = _stone_trade(target=70, batches=30)
    opening = opening_stock_plan(db, cfg, [t1, t2], REPORT_TS, set(), [])
    contract = execution_contract(db, cfg, [t1, t2], opening, REPORT_TS, 350_207)
    assert contract["status"] == "CHECK_REQUIRED"
    with db:
        db.execute("INSERT OR REPLACE INTO reports VALUES (?,?,?)", (REPORT_TS, "test", json.dumps({
            "ts": REPORT_TS, "feed_ts": REPORT_TS - 100, "model": "test", "config": dict(cfg),
            "balance_sheet": {"cash": 350_207, "receivables": 0, "blocking_reasons": []},
            "plan": [t1, t2], "execution_contract": contract,
            "owned_inventory_reviews": {"finished_stock": [], "raw_materials": []}, "inventory": [],
        })))

    scan = {
        "house": cfg["house"], "character": short,
        "startedAt": SCAN_START, "finishedAt": SCAN_END,
        "requested": 3, "complete": 3, "status": "finished",
        "items": {"1": KITS, "2": STONES, "3": RAW},
        "passed": {"1": KITS, "2": STONES, "3": RAW},
        "failed": {},
    }
    _record_personal(db, "account", CAPTURE_OBS, {
        "inventory": {character: {"at": {"bags": BAGS_PRE_CLAIM, "mail": BAGS_PRE_CLAIM - 10}, "places": {"bags": {}, "mail": {}}}},
        "auctionsByChar": {character: {"f": {"at": BAGS_PRE_CLAIM, "rows": {}}}},
        "crafts": {str(KITS): {"1229737": {"prof": "Cooking"}}, str(STONES): {"2665": {"prof": "Blacksmithing"}}},
    })
    _record_personal(db, "capture", CAPTURE_OBS, {
        "wallets": {short: {"at": CAPTURE_OBS, "house": cfg["house"], "realm": realm, "amount": 350_207, "revision": 10}},
        "mailboxes": {short: {"at": CAPTURE_OBS, "house": cfg["house"], "realm": realm, "total": 0, "loaded": 0,
                              "complete": True, "money": 0, "ahMoney": 0, "wallet_cash": 350_207, "wallet_revision": 10}},
        "depthScan": scan,
    })
    _record_book(db, cfg, RAW, 15, BOOK_TS, qty=500)
    _record_book(db, cfg, KITS, 55, BOOK_TS)
    _record_book(db, cfg, STONES, 65, BOOK_TS)


def test_batch_after_scan_persists_per_order_terms_enforces_limits_and_rolls_back_atomically(tmp_path):
    # 1. Atomic rollback when grant persistence fails on batch claim.
    db_rb = connect(tmp_path / "batch_rollback.sqlite3")
    cfg = _isolated_cfg()
    _seed_batch_after_scan_env(db_rb, cfg)
    with db_rb:
        db_rb.execute(
            """CREATE TRIGGER reject_grant_meta BEFORE INSERT ON meta
               WHEN NEW.key LIKE 'craft_claim_grant:%'
               BEGIN SELECT RAISE(ABORT, 'grant persistence failure'); END"""
        )
    blocked = claim_craft_batch(db_rb, cfg, REPORT_TS, CLAIMED_AT, [CRAFT_KEY, STONE_KEY], after_scan=SCAN_START)
    assert blocked["status"] == "BLOCKED"
    assert db_rb.execute("SELECT count(*) FROM craft_execution_claims").fetchone()[0] == 0
    assert db_rb.execute("SELECT count(*) FROM craft_execution_claim_members").fetchone()[0] == 0
    assert db_rb.execute("SELECT count(*) FROM craft_execution_claim_orders").fetchone()[0] == 0
    assert db_rb.execute(
        "SELECT count(*) FROM meta WHERE key LIKE ?", (f"{CRAFT_CLAIM_GRANT_META_PREFIX}%",)
    ).fetchone()[0] == 0
    db_rb.close()

    # 2. Successful multi-order after-scan batch claim honors per-order granted floors (54c and 64c).
    db = connect(tmp_path / "batch_ok.sqlite3")
    _seed_batch_after_scan_env(db, cfg)
    claimed = claim_craft_batch(db, cfg, REPORT_TS, CLAIMED_AT, [CRAFT_KEY, STONE_KEY], after_scan=SCAN_START)
    assert claimed["status"] == "CLAIMED"
    claim_id = claimed["claim_id"]

    found, grant = craft_claim_grant(db, claim_id)
    assert found is True
    assert grant["after_scan"] == SCAN_START
    assert grant["post_deposit_copper"] == 70
    assert grant["orders"][CRAFT_KEY]["target_copper"] == 54
    assert grant["orders"][STONE_KEY]["target_copper"] == 64

    # The scheduler can prioritize either funded order. Its own grant must apply.
    _update_post_claim_state(db, cfg, bags={RAW: 70})
    d_first = next_decision(db, cfg, NOW, station="auction_house", canaries={"craft_claim": True})
    assert d_first["status"] == "ready"
    assert d_first["action"] == "craft_claim_order"
    selected = d_first["ids"]["ticket_key"]
    assert selected in {CRAFT_KEY, STONE_KEY}
    assert d_first["limits"]["approved_target_copper"] == grant["orders"][selected]["target_copper"]

    # First order finished, second order ready to craft at granted 64c.
    _update_post_claim_state(db, cfg, bags={KITS: 40, RAW: 30}, bags_at=BAGS_POST_CLAIM + 5)
    d_second = next_decision(db, cfg, NOW + 6, station="auction_house", canaries={"craft_claim": True})
    assert d_second["status"] == "ready"
    assert d_second["action"] == "craft_claim_order"
    assert d_second["ids"]["ticket_key"] == STONE_KEY
    assert d_second["limits"]["approved_target_copper"] == 64

    # Second order drops below its grant. The verified first lot can still post.
    _record_book(db, cfg, STONES, 64, NOW + 7)
    d_second_breach = next_decision(db, cfg, NOW + 8, station="auction_house", canaries={"craft_claim": True})
    assert d_second_breach["status"] == "ready"
    assert d_second_breach["action"] == "post_claim_output"
    assert d_second_breach["ids"]["ticket_key"] == CRAFT_KEY
    assert d_second_breach["limits"]["quantity"] == 40
    assert d_second_breach["limits"]["minimum_target_copper"] == 54
    assert d_second_breach["limits"]["extra_purchase_authorized"] is False
    assert d_second_breach["held_craft"] == {
        "ticket_key": STONE_KEY, "item": STONES, "reason_code": "output_price_below_approved_target",
        "live_target_copper": 63, "approved_target_copper": 64,
    }

    # Preserve the price stop when the finished sibling's book also breaches its floor.
    _record_book(db, cfg, KITS, 54, NOW + 9)
    d_both_breach = next_decision(db, cfg, NOW + 10, station="auction_house", canaries={"craft_claim": True})
    assert d_both_breach["status"] == "exception"
    assert d_both_breach["action"] == "halt_craft_price_breach"
    assert d_both_breach["ids"]["ticket_key"] == STONE_KEY
    assert d_both_breach["limits"]["approved_target_copper"] == 64
    _record_book(db, cfg, KITS, 55, NOW + 11)

    # Both crafted. STONES is still breached, so post only the safe KITS order.
    _update_post_claim_state(db, cfg, bags={KITS: 40, STONES: 30}, bags_at=BAGS_POST_CLAIM + 10)
    d_post_breach = next_decision(db, cfg, NOW + 12, station="auction_house", canaries={"craft_claim": True})
    assert d_post_breach["status"] == "ready"
    assert d_post_breach["action"] == "post_claim_output"
    assert d_post_breach["ids"]["ticket_key"] == CRAFT_KEY
    assert d_post_breach["limits"]["quantity"] == 40
    assert d_post_breach["limits"]["minimum_target_copper"] == 54

    # Restore STONES to 65c ask (64c target) -> posting authorizes KITS at exact granted 54c / 40u / 40c cap.
    _record_book(db, cfg, STONES, 65, NOW + 13)
    d_post = next_decision(db, cfg, NOW + 14, station="auction_house", canaries={"craft_claim": True})
    assert d_post["status"] == "ready"
    assert d_post["action"] == "post_claim_output"
    assert d_post["ids"]["ticket_key"] == CRAFT_KEY
    assert d_post["limits"]["quantity"] == 40
    assert d_post["limits"]["unit_price_copper"] == 54
    assert d_post["limits"]["minimum_target_copper"] == 54
    assert d_post["limits"]["maximum_deposit_copper"] == 40
    assert d_post["limits"]["remaining_deposit_cap_copper"] == 40
    db.close()


def test_adverse_ready_order_keeps_a_verified_paid_sibling_pickup_available(tmp_path):
    db = connect(tmp_path / "batch-paid-mail.sqlite3")
    cfg = _isolated_cfg()
    _seed_batch_after_scan_env(db, cfg)
    claimed = claim_craft_batch(db, cfg, REPORT_TS, CLAIMED_AT, [CRAFT_KEY, STONE_KEY], after_scan=SCAN_START)
    assert claimed["status"] == "CLAIMED"
    _update_post_claim_state(db, cfg, bags={RAW: 40})
    _record_book(db, cfg, KITS, 54, NOW + 1)
    account = saved(db)
    mail = account["inventory"][cfg["character"]]
    mail["at"]["mail"] = BAGS_POST_CLAIM
    mail["places"]["mail"] = {str(RAW): 40}
    _record_personal(db, "account", BAGS_POST_CLAIM, account)

    blocked = next_decision(db, cfg, NOW + 2, station="auction_house", canaries={"craft_claim": True})
    assert blocked["action"] == "halt_craft_price_breach"
    with db:
        db.execute("INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)", (
            "paid-raw", CLAIMED_AT + 1, cfg["character"], "buy", RAW, 30, 450, 0, "recorded", '{"market":"f"}',
        ))

    pickup = next_decision(db, cfg, NOW + 2, station="auction_house", canaries={"craft_claim": True})
    assert pickup["action"] == "collect_claim_materials_mail"
    assert pickup["ids"]["ticket_key"] == STONE_KEY
    assert pickup["held_craft"]["ticket_key"] == CRAFT_KEY
    assert pickup["limits"]["items_in_mail"] == {RAW: 30}
    assert pickup["limits"]["extra_purchase_authorized"] is False
    assert pickup["navigate_argv"] == ["./wowq", "navigate", "auction_house", "mailbox"]

    _record_book(db, cfg, STONES, 64, NOW + 3)
    blocked = next_decision(db, cfg, NOW + 4, station="auction_house", canaries={"craft_claim": True})
    assert blocked["action"] == "halt_craft_price_breach"
    assert blocked["limits"]["extra_purchase_authorized"] is False
    db.close()


@pytest.mark.parametrize("bags, reason", [
    ({RAW: 70}, "claim_output_book_stale_before_craft"),
    ({KITS: 40, STONES: 30}, "refresh_output_book_before_claim_post"),
])
def test_funded_batch_groups_stale_output_quotes(tmp_path, bags, reason):
    db = connect(tmp_path / "batch_quote_pass.sqlite3")
    cfg = _isolated_cfg()
    _seed_batch_after_scan_env(db, cfg)
    grant = claim_craft_batch(db, cfg, REPORT_TS, CLAIMED_AT, [CRAFT_KEY, STONE_KEY], after_scan=SCAN_START)
    assert grant["status"] == "CLAIMED"
    now = NOW + int(cfg["max_depth_age_minutes"] * 60) + 60
    _update_post_claim_state(db, cfg, bags=bags, bags_at=now - 1, wallet_at=now - 1, auctions_at=now - 1)

    decision = next_decision(db, cfg, now, station="auction_house", canaries={"craft_claim": True})

    assert decision["action"] == "refresh_books"
    assert decision["reason_code"] == reason
    assert {item["item"] for item in decision["limits"]["items"]} == {KITS, STONES}
    assert set(decision["game_command"].split()[1:]) == {str(KITS), str(STONES)}
    assert decision["limits"]["extra_purchase_authorized"] is False
    db.close()
