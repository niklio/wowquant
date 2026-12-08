import json

import pytest

from wowquant.craft_batch import claim_craft_batch, preview_craft_batch
from wowquant.craft_execution import claim_craft, execution_contract, opening_stock_plan, release_craft
from wowquant.store import claimed_craft_ticket_keys, config, connect, craft_claim_ticket_keys


NOW = 10000
RAW = 100
FIRST = 201
SECOND = 202
KEYS = ("craft:201:1", "craft:202:2")


def _stamp_bags(db, cfg, ts):
    capture = {"inventory": {cfg["character"]: {
        "at": {"bags": ts}, "places": {"bags": {RAW: 2, FIRST: 2}},
    }}}
    with db:
        db.execute("INSERT OR REPLACE INTO personal VALUES (?, ?, ?, ?)",
                   ("account", ts, ts, json.dumps(capture)))


def _stamp_book(db, cfg, item, tiers, ts=NOW - 5):
    book = {"ts": ts, "tiers": {
        str(index): {"price": price, "qty": quantity} for index, (price, quantity) in enumerate(tiers)
    }}
    with db:
        db.execute("INSERT OR REPLACE INTO depth VALUES (?,?,?,?,?,?,?,?)",
                   (str(item), ts, ts, cfg["house"], item, "full", 1, json.dumps(book)))


def _trade(key, item, quantity, ceiling):
    return {
        "key": key, "strategy": "craft", "item": item, "name": f"Item {item}", "batches": quantity,
        "quantity": quantity, "output": 1, "inputs": {RAW: 1}, "input_prices": {RAW: ceiling},
        "input_names": {RAW: "Shared reagent"}, "deposit": 1, "target": 49, "listing_hours": 24,
        "cost": ceiling, "expected_pnl": 20, "operational_reserve": 5,
        "forecast": {"pricing_rule": "confirmed_trade_anchor", "confirmed_trade_anchor_target": 49},
    }


@pytest.fixture
def setup_batch(tmp_path, monkeypatch):
    cfg = config()
    cfg.update(existing_relist_reserve_gold=.001, staged_initial_posting_earmark_gold=.002)
    db = connect(tmp_path / "batch.sqlite3")
    wallet = {"cash": 1000, "cash_at": NOW, "blocking_reasons": []}
    monkeypatch.setattr("wowquant.craft_batch.addon_balance", lambda *_: wallet)
    monkeypatch.setattr("wowquant.craft_execution.addon_balance", lambda *_: wallet)
    _stamp_bags(db, cfg, NOW - 10)
    # The looser ticket is first in the portfolio. The tighter ticket
    # must still receive the cheapest units on a shared ask ladder.
    plan = [_trade(KEYS[0], FIRST, 6, 20), _trade(KEYS[1], SECOND, 4, 10)]
    _stamp_book(db, cfg, RAW, [(9, 4), (14, 2)])
    for output in (FIRST, SECOND):
        _stamp_book(db, cfg, output, [(52, 100)])
    opening = opening_stock_plan(db, cfg, plan, NOW, [], [])
    contract = execution_contract(db, cfg, plan, opening, NOW, 1000)
    assert all(ticket["status"] == "CHECK_REQUIRED" for ticket in contract["tickets"])
    report = {"config": cfg, "plan": plan, "execution_contract": contract}
    with db:
        db.execute("INSERT INTO reports VALUES (?, ?, ?)", (NOW, "test", json.dumps(report)))
    return db, cfg, wallet


def test_batch_swaps_in_cheapest_shared_depth_and_reserves_owned_stock_once(setup_batch):
    db, cfg, _ = setup_batch
    preview = preview_craft_batch(db, cfg, NOW, NOW + 1)

    assert preview["status"] == "CHECK_REQUIRED"
    assert preview["ticket_keys"] == list(KEYS)
    assert preview["checkout_seconds"] == 55
    assert [order["craft_batches"] for order in preview["orders"]] == [4, 4]
    assert [order["owned_inputs"] for order in preview["orders"]] == [{RAW: 2}, {}]
    assert preview["orders"][0]["owned_output_units"] == 2
    purchase, = preview["purchases"]
    assert (purchase["item"], purchase["quantity"], purchase["quoted_total_cost_copper"]) == (RAW, 6, 64)
    assert purchase["maximum_total_cost_copper"] == 80
    assert [(row["ticket_key"], row["through_quantity"], row["maximum_unit_price_copper"])
            for row in purchase["segments"]] == [(KEYS[1], 4, 10), (KEYS[0], 6, 20)]
    assert not claimed_craft_ticket_keys(db, cfg["character"], cfg["house"], NOW)


def test_checkout_capacity_is_bound_to_same_character_and_bag_contents(setup_batch):
    db, cfg, _ = setup_batch
    short, realm = cfg["character"].split("-", 1)
    point = {
        "at": NOW - 10, "character": short, "realm": realm, "house": cfg["house"],
        "ordinaryFreeSlots": 3, "ordinaryTotalSlots": 60, "complete": True,
        "counts": {RAW: 2, FIRST: 2},
    }

    def stamp_capacity():
        with db:
            db.execute("INSERT OR REPLACE INTO personal VALUES (?,?,?,?)",
                       ("capture", NOW, NOW, json.dumps({"bagCapacity": {cfg["character"]: point}})))

    with db:
        db.execute("INSERT INTO items (item,name,stack) VALUES (?,?,?)", (RAW, "Reagent", 2))
    stamp_capacity()
    blocked = preview_craft_batch(db, cfg, NOW, NOW + 1, list(KEYS))
    assert blocked["status"] == "BLOCKED"
    assert "5 ordinary bag slots" in blocked["blockers"][0]
    assert db.execute("SELECT count(*) FROM craft_execution_claims").fetchone()[0] == 0

    point["ordinaryFreeSlots"] = 5
    stamp_capacity()
    permitted = preview_craft_batch(db, cfg, NOW, NOW + 1, list(KEYS))
    assert permitted["bag_capacity"]["required_ordinary_slots"] == 5

    point["ordinaryFreeSlots"] = 3
    point["counts"][RAW] = 9
    stamp_capacity()
    legacy = preview_craft_batch(db, cfg, NOW, NOW + 1, list(KEYS))
    assert legacy["status"] == "CHECK_REQUIRED"
    assert "bag_capacity" not in legacy


def test_batch_uses_single_lease_and_neither_child_can_be_reclaimed(setup_batch):
    db, cfg, wallet = setup_batch
    result = claim_craft_batch(db, cfg, NOW, NOW + 1, list(KEYS))
    assert result["status"] == "CLAIMED"
    assert craft_claim_ticket_keys(db, result["claim_id"]) == list(KEYS)
    assert db.execute("SELECT count(*) FROM craft_execution_claims").fetchone()[0] == 1
    assert claim_craft_batch(db, cfg, NOW, NOW + 2)["status"] == "BLOCKED"
    _stamp_bags(db, cfg, NOW + 3)
    wallet["cash_at"] = NOW + 3
    assert release_craft(db, cfg, result["claim_id"], NOW + 4)["status"] == "RELEASED"

    assert claimed_craft_ticket_keys(db, cfg["character"], cfg["house"], NOW) == set(KEYS)
    # Restore report-era bag timing to test replay without a stale-bag distraction.
    _stamp_bags(db, cfg, NOW - 10)
    for key in KEYS:
        assert claim_craft(db, cfg, NOW, key, NOW + 5)["status"] == "BLOCKED"
    assert claim_craft_batch(db, cfg, NOW, NOW + 5, list(KEYS))["status"] == "BLOCKED"


@pytest.mark.parametrize("batch", [True, False])
def test_granted_auction_checkout_supplies_live_capture(setup_batch, batch):
    db, cfg, _ = setup_batch
    cfg.update(executor_live_bags_enabled=True, executor_live_ledger_enabled=True)
    granted = (claim_craft_batch(db, cfg, NOW, NOW + 1, list(KEYS)) if batch
               else claim_craft(db, cfg, NOW, KEYS[0], NOW + 1))
    assert granted["status"] == "CLAIMED"
    assert any(purchase["source"] == "auction_house" for purchase in granted["purchases"])
    assert granted["after_auction_checkout"] == {
        "game_command": "/wqcheckpoint ledger",
        "command_argv": ["./wowq", "checkout-capture", "--claim-id", granted["claim_id"],
                         "--claimed-at", str(NOW + 1)],
    }


def test_batch_needs_cumulative_depth_and_approved_prices(setup_batch):
    db, cfg, _ = setup_batch
    _stamp_book(db, cfg, RAW, [(9, 4), (21, 2)])
    result = claim_craft_batch(db, cfg, NOW, NOW + 1, list(KEYS))

    assert result["status"] == "BLOCKED"
    assert "Combined ask depth" in result["blockers"][0]
    assert "purchases" not in result
    assert not claimed_craft_ticket_keys(db, cfg["character"], cfg["house"], NOW)


def test_auto_batch_keeps_the_safe_subset_and_explicit_set_is_atomic(setup_batch):
    db, cfg, _ = setup_batch
    report = json.loads(db.execute("SELECT payload FROM reports WHERE ts=?", (NOW,)).fetchone()[0])
    third_key = "craft:203:3"
    third = _trade(third_key, 203, 1, 10)
    third.update(inputs={101: 1}, input_prices={101: 10}, input_names={101: "Other reagent"})
    _stamp_book(db, cfg, 101, [(8, 10)])
    _stamp_book(db, cfg, 203, [(52, 100)])
    report["plan"].append(third)
    opening = opening_stock_plan(db, cfg, report["plan"], NOW, [], [])
    report["execution_contract"] = execution_contract(db, cfg, report["plan"], opening, NOW, 1000)
    with db:
        db.execute("UPDATE reports SET payload=? WHERE ts=?", (json.dumps(report), NOW))
    _stamp_book(db, cfg, RAW, [(9, 4)])

    explicit = claim_craft_batch(db, cfg, NOW, NOW + 1, [*KEYS, third_key])
    automatic = preview_craft_batch(db, cfg, NOW, NOW + 1)

    assert explicit["status"] == "BLOCKED"
    assert automatic["status"] == "CHECK_REQUIRED"
    assert automatic["ticket_keys"] == [KEYS[0], third_key]
    assert not claimed_craft_ticket_keys(db, cfg["character"], cfg["house"], NOW)


def test_merchant_inputs_stay_out_of_auction_checkout(setup_batch):
    db, cfg, _ = setup_batch
    report = json.loads(db.execute("SELECT payload FROM reports WHERE ts=?", (NOW,)).fetchone()[0])
    report["execution_contract"]["tickets"][1]["purchases"][0]["source"] = "npc_vendor"
    with db:
        db.execute("UPDATE reports SET payload=? WHERE ts=?", (json.dumps(report), NOW))

    assert preview_craft_batch(db, cfg, NOW, NOW + 1)["status"] == "BLOCKED"
    assert claim_craft_batch(db, cfg, NOW, NOW + 1, list(KEYS))["status"] == "BLOCKED"
    assert not claimed_craft_ticket_keys(db, cfg["character"], cfg["house"], NOW)


@pytest.mark.parametrize(("cash", "status", "maximum"), [(114, "CLAIMED", 64), (113, "BLOCKED", None)])
def test_batch_funds_full_cash_requirement_and_reserves(setup_batch, cash, status, maximum):
    db, cfg, wallet = setup_batch
    wallet["cash"] = cash
    result = claim_craft_batch(db, cfg, NOW, NOW + 1, list(KEYS))

    assert result["status"] == status
    assert result.get("new_input_cash_copper") == maximum


def test_batch_has_to_fit_remaining_checkout_window(setup_batch):
    db, cfg, _ = setup_batch
    result = preview_craft_batch(db, cfg, NOW, NOW + 1, list(KEYS), minimum_seconds=865)

    assert result["status"] == "BLOCKED"
    assert "enough time" in result["blockers"][0]


def test_batch_rolls_back_every_member_on_reservation_failure(setup_batch):
    db, cfg, _ = setup_batch
    with db:
        db.execute(f"""CREATE TRIGGER reject_member BEFORE INSERT ON craft_execution_claim_members
                    WHEN NEW.ticket_key = '{KEYS[1]}'
                    BEGIN SELECT RAISE(ABORT,'test failure'); END""")
    result = claim_craft_batch(db, cfg, NOW, NOW + 1, list(KEYS))

    assert result["status"] == "BLOCKED"
    assert not claimed_craft_ticket_keys(db, cfg["character"], cfg["house"], NOW)
    assert db.execute("SELECT count(*) FROM craft_execution_claim_members").fetchone()[0] == 0
