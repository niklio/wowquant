"""Focused unit & regression tests for conservative bounded estimated active deposits."""

import pytest
from wowquant.balance import addon_balance
from wowquant.craft_batch import _reprice_scanned_openings
from wowquant.owned_inventory import _auction_rows
from wowquant.store import config, connect, jdump



def _setup(db, account, capture=None):
    db.execute("INSERT OR REPLACE INTO personal VALUES (?,?,?,?)", ("account", 1000, 1000, jdump(account)))
    if capture is not None:
        db.execute("INSERT OR REPLACE INTO personal VALUES (?,?,?,?)", ("capture", 1000, 1000, jdump(capture)))


def _base_account(extra_row, *, item_cache=None, deposit_rates=None):
    rows = {
        "1": {"1": 7965, "2": 10, "3": 250, "4": "lowest", "5": 5000, "6": 1001, "7": 240, "8": False},
        "2": extra_row,
    }
    acct = {
        "ledger": {"goldLog": {"Steve-?": {"1": {"1": 900, "2": 300000}}}},
        "auctionsByChar": {"Steve-?": {"f": {"at": 900, "rows": rows}}},
        "itemCache": item_cache if item_cache is not None else {
            "255728": {"1": "Manual: Potent Anti-Venom", "6": 1600},
        },
    }
    if deposit_rates is not None:
        acct["depositRates"] = deposit_rates
    return acct


def test_bounded_estimated_active_row_credits_zero_nav_and_reserves_24h_upper_bound(tmp_path):
    db = connect(tmp_path / "d.sqlite")
    # Row 2 has row[7]=240 (low 2h estimate), row[8]=True, vendor=1600 -> 24h upper bound is 960!
    acct = _base_account({"1": 255728, "2": 1, "3": 1800, "4": "lowest", "5": 5000, "6": 357110106, "7": 240, "8": True})
    _setup(db, acct)
    holdings = [{"value": 10000, "mark": 1000, "places": {"ah": 10}}]

    bal = addon_balance(db, config(), holdings, 1000)

    assert bal["cash"] == 300000
    assert bal["estimated_deposit_rows"] == 1
    assert bal["unbounded_estimated_deposit_rows"] == 0
    assert bal["refundable_deposits"] == 240  # exact-only; 0c credited for estimated row
    assert bal["estimated_active_deposit_reserve_upper_bound"] == 960  # max(240, ceil(1600 * 0.6))
    assert bal["active_relist_deposit_basis"] == 240 + 960
    assert bal["risk_equity"] == 300000 + 240 + 10000  # 0c NAV credit for uncertain deposit
    assert bal["blocking_reasons"] == []

    # owned_inventory still sees deposit_exact=False so cancel_relist remains forbidden
    rows = {info["auction_id"]: info for _, _, info in _auction_rows(acct, "Steve-?", 1000, cfg=config())}
    assert rows[1001]["deposit_exact"] is True
    assert rows[357110106]["deposit_exact"] is False


def test_bounded_estimated_active_row_respects_higher_recorded_estimate(tmp_path):
    db = connect(tmp_path / "d.sqlite")
    acct = _base_account({"1": 255728, "2": 1, "3": 1800, "4": "lowest", "5": 5000, "6": 357110106, "7": 1200, "8": True})
    _setup(db, acct)

    bal = addon_balance(db, config(), [], 1000)

    assert bal["estimated_deposit_rows"] == 1
    assert bal["unbounded_estimated_deposit_rows"] == 0
    assert bal["refundable_deposits"] == 240
    assert bal["estimated_active_deposit_reserve_upper_bound"] == 1200
    assert bal["active_relist_deposit_basis"] == 1440


def test_bounded_estimated_active_row_uses_db_items_vendor_fallback(tmp_path):
    db = connect(tmp_path / "d.sqlite")
    db.execute(
        "INSERT INTO items (item, name, quality, vendor, class, subclass, stack, bind_type) VALUES (?,?,?,?,?,?,?,?)",
        (255728, "Manual: Potent Anti-Venom", 2, 1600, 9, 7, 1, 1),
    )
    acct = _base_account(
        {"1": 255728, "2": 1, "3": 1800, "4": "lowest", "5": 5000, "6": 357110106, "7": None, "8": True},
        item_cache={},
    )
    _setup(db, acct)

    bal = addon_balance(db, config(), [], 1000)

    assert bal["estimated_deposit_rows"] == 1
    assert bal["unbounded_estimated_deposit_rows"] == 0
    assert bal["refundable_deposits"] == 240
    assert bal["estimated_active_deposit_reserve_upper_bound"] == 960
    assert bal["active_relist_deposit_basis"] == 1200


def test_neutral_ah_estimated_active_row_uses_5x_upper_bound(tmp_path):
    db = connect(tmp_path / "d.sqlite")
    acct = {
        "ledger": {"goldLog": {"Steve-?": {"1": {"1": 900, "2": 300000}}}},
        "auctionsByChar": {"Steve-?": {"bw": {"at": 900, "rows": {
            "1": {"1": 255728, "2": 1, "3": 1800, "4": "lowest", "5": 5000, "6": 357110106, "7": 960, "8": True},
        }}}},
        "itemCache": {"255728": {"1": "Manual: Potent Anti-Venom", "6": 1600}},
    }
    _setup(db, acct)

    bal = addon_balance(db, config(), [], 1000)

    assert bal["estimated_deposit_rows"] == 1
    assert bal["unbounded_estimated_deposit_rows"] == 0
    assert bal["refundable_deposits"] == 0
    # 5 * 0.6 * 1600 = 4800c neutral 24h upper bound
    assert bal["estimated_active_deposit_reserve_upper_bound"] == 4800


def test_unknown_vendor_estimated_active_row_remains_unbounded_and_blocks(tmp_path):
    db = connect(tmp_path / "d.sqlite")
    acct = _base_account(
        {"1": 999999, "2": 1, "3": 1800, "4": "lowest", "5": 5000, "6": 357110106, "7": 960, "8": True},
        item_cache={},
    )
    _setup(db, acct)

    bal = addon_balance(db, config(), [], 1000)

    assert bal["estimated_deposit_rows"] == 1
    assert bal["unbounded_estimated_deposit_rows"] == 1
    assert bal["refundable_deposits"] == 240


def test_sold_estimated_row_remains_unbounded_and_blocks(tmp_path):
    db = connect(tmp_path / "d.sqlite")
    acct = _base_account(
        {"1": 255728, "2": 1, "3": 1800, "4": "sold", "5": 1500, "6": 357110106, "7": 960, "8": True},
    )
    _setup(db, acct)

    bal = addon_balance(db, config(), [], 1000)

    assert bal["estimated_deposit_rows"] == 1
    assert bal["unbounded_estimated_deposit_rows"] == 1


def test_negative_raw_deposit_remains_unbounded_and_blocks(tmp_path):
    db = connect(tmp_path / "d.sqlite")
    acct = _base_account(
        {"1": 255728, "2": 1, "3": 1800, "4": "lowest", "5": 5000, "6": 357110106, "7": -10, "8": True},
    )
    _setup(db, acct)

    bal = addon_balance(db, config(), [], 1000)

    assert bal["estimated_deposit_rows"] == 1
    assert bal["unbounded_estimated_deposit_rows"] == 1


def test_reprice_scanned_openings_respects_unbounded_and_legacy_estimated_wallet(tmp_path):
    db = connect(tmp_path / "d.sqlite")
    cfg = config()
    report = {"feed_ts": 950, "plan": [], "config": cfg}
    scan = {"items": [100], "passed": [100]}

    # Legacy mock wallet with estimated_deposit_rows=1 and no unbounded field still blocks fail-closed
    legacy_wallet = {"blocking_reasons": [], "estimated_deposit_rows": 1, "refundable_deposits": 0, "auction_at": 900, "cash": 100000}
    assert _reprice_scanned_openings(db, cfg, report, 950, scan, 1000, legacy_wallet) is None

    # Unbounded wallet blocks fail-closed
    unbounded_wallet = {**legacy_wallet, "unbounded_estimated_deposit_rows": 1}
    assert _reprice_scanned_openings(db, cfg, report, 950, scan, 1000, unbounded_wallet) is None


def test_reprice_scanned_openings_accepts_bounded_estimated_deposit_and_reserves_upper_bound(tmp_path, monkeypatch):
    from wowquant import craft_batch as cb, live

    db = connect(tmp_path / "d.sqlite")
    cfg = config()
    cfg["relist_reserve_cycles"] = 1.0
    cfg["max_feed_age_hours"] = 2.0
    trade = {
        "key": "craft:255:1",
        "strategy": "craft",
        "item": 255,
        "name": "Test Kit",
        "inputs": {"100": 1},
        "input_prices": {"100": 10},
        "robust_pnl": 500,
        "expected_pnl": 500,
        "batches": 1,
        "output": 1,
        "deposit": 10,
        "forecast": {},
    }
    report = {"feed_ts": 950, "plan": [trade], "config": cfg}
    scan = {"items": [255, 100], "passed": [255, 100]}
    bounded_wallet = {
        "blocking_reasons": [],
        "estimated_deposit_rows": 1,
        "unbounded_estimated_deposit_rows": 0,
        "refundable_deposits": 240,
        "estimated_active_deposit_reserve_upper_bound": 960,
        "active_relist_deposit_basis": 1200,
        "auction_at": 900,
        "cash": 300000,
    }
    captured = {}

    monkeypatch.setattr(cb, "unresolved_postings", lambda *a, **k: {})
    monkeypatch.setattr(cb, "unresolved_posting_deposits", lambda *a, **k: 0)
    monkeypatch.setattr(cb, "scheduled_positions", lambda *a, **k: [])
    monkeypatch.setattr(cb, "market", lambda *a, **k: (950, {}))
    monkeypatch.setattr(cb, "item_map", lambda *a, **k: {})
    monkeypatch.setattr(cb, "inventory", lambda *a, **k: ([], []))
    monkeypatch.setattr(live, "unlisted_posting_reserve", lambda *a, **k: 0)
    monkeypatch.setattr(cb, "opening_stock_plan", lambda *a, **k: {"status": "READY", "tickets": [], "locked_units": {}})
    monkeypatch.setattr(live, "ticket_checks", lambda *a, **k: None)
    monkeypatch.setattr(
        cb,
        "execution_contract",
        lambda db, live_cfg, plan, opening, now, cash: captured.update(live_cfg=live_cfg, cash=cash) or {"status": "CHECK_REQUIRED"},
    )
    from wowquant import opening_size
    monkeypatch.setattr(opening_size, "resize_craft_openings", lambda *a, **k: False)

    out = _reprice_scanned_openings(db, cfg, report, 950, scan, 1000, bounded_wallet)
    assert out is not None
    # Full 240 + 960 = 1200c = 0.12g reserved in existing_relist_reserve_gold!
    assert captured["live_cfg"]["existing_relist_reserve_gold"] == pytest.approx(1200 / 10000)
    assert captured["cash"] == 300000

