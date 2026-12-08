import pytest

from wowquant.ingredient_stock import reconcile_ingredient_stock
from wowquant.opening_size import resize_craft_openings


NOW = 10_000
ROUGH = 2835
COPPER = 2840
WHEEL = 279944


def recipe(batches=105, output=1):
    return {
        "key": "craft:279944:1230171", "strategy": "craft", "item": WHEEL,
        "batches": batches, "output": output, "quantity": batches * output,
        "inputs": {ROUGH: 1, COPPER: 1}, "input_prices": {ROUGH: 13, COPPER: 113},
        "robust_pnl": 10, "expected_pnl": batches * 10, "expected_daily_pnl": batches * 12,
        "cash_required": batches * 127, "target": 189, "forecast": {},
    }


def bags(quantities):
    return {"status": "VERIFIED", "quantities": quantities}


def book_at(price, qty, *, own=0, bid_only=False):
    return {"tiers": {"top": {"price": price, "qty": qty, "own": own, "bidOnly": bid_only}}}


def test_shrink_to_largest_batches_within_both_reagent_ceilings(monkeypatch):
    trade = recipe()
    stock = bags({ROUGH: 40})
    opening = reconcile_ingredient_stock([trade], stock)
    books = {
        WHEEL: book_at(199, 5),
        ROUGH: {"tiers": {
            "legal": {"price": 12, "qty": 45},
            "expensive": {"price": 14, "qty": 200},
        }},
        COPPER: {"tiers": {
            "legal": {"price": 113, "qty": 71, "own": 5},
            "other": {"price": 1, "qty": 5, "bidOnly": True},
        }},
    }
    monkeypatch.setattr("wowquant.opening_size.depth_book", lambda _db, _cfg, item, _now: books.get(item))

    assert resize_craft_openings(None, {"min_profit_gold": 0}, [trade], opening, NOW)
    assert trade["batches"] == trade["quantity"] == 66
    assert trade["robust_pnl"] == 10
    assert trade["expected_pnl"] == pytest.approx(660)
    assert trade["expected_daily_pnl"] == pytest.approx(792)
    assert trade["cash_required"] == pytest.approx(8382)
    assert trade["target"] == 189
    assert trade["forecast"]["live_opening_sizing"]["modeled_quantity"] == 105
    assert trade["forecast"]["live_opening_sizing"]["maximum_batches_by_input"] == {ROUGH: 85, COPPER: 66}
    rerun = reconcile_ingredient_stock([trade], stock)["tickets"][0]
    assert rerun["purchase_inputs"] == {ROUGH: 26, COPPER: 66}


def test_held_output_remainder_does_not_lose_a_whole_craft(monkeypatch):
    trade = recipe(batches=6, output=2)
    stock = bags({WHEEL: 3, ROUGH: 1, COPPER: 1})
    opening = reconcile_ingredient_stock([trade], stock)
    books = {WHEEL: book_at(199, 5), ROUGH: book_at(12, 2), COPPER: book_at(113, 1)}
    monkeypatch.setattr("wowquant.opening_size.depth_book", lambda _db, _cfg, item, _now: books.get(item))

    assert resize_craft_openings(None, {"min_profit_gold": 0}, [trade], opening, NOW)
    rerun = reconcile_ingredient_stock([trade], stock)["tickets"][0]
    assert trade["quantity"] == 8
    assert rerun["owned_output_units"] == 3
    assert rerun["craft_batches"] == 2
    assert rerun["craft_output_units"] == 4
    assert rerun["unfilled_target_output_units"] == 1


def test_resize_opening_to_verified_ordinary_slots(monkeypatch):
    trade = recipe()
    opening = reconcile_ingredient_stock([trade], bags({}))
    opening["ordinary_bag_capacity"] = {"ordinary_free_slots": 5}
    books = {WHEEL: book_at(199, 5), ROUGH: book_at(12, 200), COPPER: book_at(113, 200)}
    monkeypatch.setattr("wowquant.opening_size.depth_book", lambda _db, _cfg, item, _now: books.get(item))
    monkeypatch.setattr("wowquant.craft_execution._item_stacks", lambda _db, ids: dict.fromkeys(ids, 20))

    assert resize_craft_openings(None, {"min_profit_gold": 0}, [trade], opening, NOW)
    assert trade["batches"] == 40
    assert trade["forecast"]["live_opening_sizing"]["reason"] == "verified_ordinary_bag_capacity"


@pytest.mark.parametrize("obstacle", ["dust", "zero", "missing_book", "vendor", "rolling"])
def test_do_not_resize_without_eligible_economic_live_depth(monkeypatch, obstacle):
    trade = recipe()
    books = {WHEEL: book_at(199, 5), ROUGH: book_at(12, 1), COPPER: book_at(113, 5)}
    cfg = {"min_profit_gold": 0}
    if obstacle == "dust":
        cfg["min_profit_gold"] = .002
    elif obstacle == "zero":
        books[ROUGH] = book_at(14, 1)
    elif obstacle == "missing_book":
        del books[ROUGH]
    elif obstacle == "vendor":
        trade["forecast"]["vendor_input_sources"] = {str(ROUGH): {"merchant": "supplier"}}
    else:
        trade["forecast"]["rolling_first_ask"] = True
    opening = reconcile_ingredient_stock([trade], bags({}))
    monkeypatch.setattr("wowquant.opening_size.depth_book", lambda _db, _cfg, item, _now: books.get(item))

    assert not resize_craft_openings(None, cfg, [trade], opening, NOW)
    assert trade["batches"] == trade["quantity"] == 105
    assert "live_opening_sizing" not in trade["forecast"]


def test_resize_craft_openings_shrinks_to_affordable_partial_lot_for_cash(monkeypatch):
    trade = recipe(batches=100)
    trade["deposit"] = 1
    # 100 batches * (13 + 115 + 1 deposit) = 12,900c; with 5,000c cash we can fund a partial lot.
    opening = reconcile_ingredient_stock([trade], bags({}))
    books = {WHEEL: book_at(199, 100), ROUGH: book_at(12, 200), COPPER: book_at(113, 200)}
    monkeypatch.setattr("wowquant.opening_size.depth_book", lambda _db, _cfg, item, _now: books.get(item))
    monkeypatch.setattr("wowquant.craft_execution._price_purchases", lambda _db, _cfg, _t, row, _n, _now: (
        [{"quoted_total_cost_copper": row["purchase_inputs"][ROUGH] * 12 + row["purchase_inputs"][COPPER] * 113}],
        [],
    ))

    assert resize_craft_openings(None, {"min_profit_gold": 0}, [trade], opening, NOW, cash=5000)
    # 5000 / (12 + 113 + 1) = 39 whole batches
    assert trade["batches"] == 39
    assert trade["quantity"] == 39
    assert trade["forecast"]["live_opening_sizing"]["reason"] == "verified_available_cash"
    assert trade["forecast"]["live_opening_sizing"]["opening_craft_batches"] == 39
