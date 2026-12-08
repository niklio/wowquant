import json

import pytest

from wowquant.craft_execution import claim_craft, execution_contract, opening_stock_plan, release_craft
from wowquant.live import ticket_checks
from wowquant.store import config, connect


NOW = 10000
WOOD = 4470
KITS = 279981
KEY = "craft:279981:spell"


def capture(db,cfg,stamp,wood=400,kits=81):
    account = {"inventory": {cfg["character"]: {
        "at": {"bags": stamp}, "places": {"bags": {WOOD: wood, KITS: kits}},
    }}}
    with db:
        db.execute("INSERT OR REPLACE INTO personal VALUES (?,?,?,?)",
                   ("account",stamp,stamp,json.dumps(account)))


def campfire():
    return {
        "key": KEY, "strategy":"craft", "item":KITS, "name":"Basic Campfire Kit",
        "batches":331,"quantity":331,"output":1,"inputs":{WOOD:1}, "input_prices":{WOOD:38},
        "deposit":1, "target":49, "listing_hours":24, "cost":38, "robust_pnl":5,
        "fill_probability":.8,
        "forecast":{"execution_mode":"continuous","pricing_rule":"one_copper_undercut",
                    "input_daily_batches_priced":824,"capital_turns_per_day":1,
                    "daily_robust_pnl":5,"vendor_input_sources":{WOOD:{
                        "merchant":"merchant","vendor_unit_cost_copper":38,"vendor_pack_units":1,
                    }}},
    }


def publish(db,ts,cfg,plan,contract):
    with db:
        db.execute("INSERT INTO reports VALUES (?,?,?)",(ts,"test",json.dumps({
            "config":cfg,"plan":plan,"execution_contract":contract,
        })))


def book(_db,_cfg,item,_now):
    return {"tiers":{"1":{"price":50,"qty":200}}} if item==KITS else None


def wallet(cash_at):
    return lambda *_args: {"blocking_reasons":[],"cash_at":cash_at,"cash":40000}


def test_campfire_incident_contract_uses_bags_without_merchant_purchase(tmp_path,monkeypatch):
    db=connect(tmp_path/"research.sqlite3")
    cfg=config()
    capture(db,cfg,NOW-40)
    monkeypatch.setattr("wowquant.live.depth_book",book)
    monkeypatch.setattr("wowquant.craft_execution.depth_book",book)
    monkeypatch.setattr("wowquant.craft_execution.addon_balance",wallet(NOW-5))
    trade=campfire()
    opening=opening_stock_plan(db,cfg,[trade],NOW,[],[])
    ticket_checks(db,cfg,[trade],NOW,NOW,[],[],opening)
    contract=execution_contract(db,cfg,[trade],opening,NOW,40000)
    t=contract["tickets"][0]

    assert trade["execution_status"]=="USE_EXECUTION_CONTRACT"
    assert trade["forecast"]["live_input_cost"]==38
    assert t["status"]=="CHECK_REQUIRED"
    assert [t[k] for k in ("target_output_units","owned_output_units","craft_batches")]==[331,81,250]
    assert t["ingredients"][0]["reserve_from_bags"]==250
    assert t["ingredients"][0]["gross_requirement"]==331
    assert t["ingredients"][0]["craft_requirement"]==250
    assert t["ingredients"][0]["net_buy_quantity"]==0
    assert t["purchases"]==[] and t["new_input_cash_copper"]==0
    assert opening["remaining_available_units"][WOOD]==150

    publish(db,NOW,cfg,[trade],contract)
    claimed=claim_craft(db,cfg,NOW,KEY,NOW+2)
    assert claimed["status"]=="CLAIMED" and claimed["purchases"]==[]
    assert claimed["owned_inputs"]=={WOOD:250}

    second=connect(tmp_path/"research.sqlite3")
    duplicate=claim_craft(second,cfg,NOW,KEY,NOW+3)
    assert duplicate["status"]=="BLOCKED"
    assert duplicate["active_claim"]["id"]==claimed["claim_id"]
    assert "purchases" not in duplicate
    assert release_craft(second,cfg,claimed["claim_id"],NOW+3)["status"]=="BLOCKED"
    capture(db,cfg,NOW+4,wood=150,kits=331)
    monkeypatch.setattr("wowquant.craft_execution.addon_balance",wallet(NOW+4))
    assert release_craft(second,cfg,claimed["claim_id"],NOW+5)["status"]=="RELEASED"
    assert claim_craft(second,cfg,NOW,KEY,NOW+6)["status"]=="BLOCKED"


def test_live_claim_rejects_legacy_latest_and_fresh_report_with_stale_bags(tmp_path):
    db=connect(tmp_path/"legacy.sqlite3")
    cfg=config()
    publish(db,NOW,cfg,[campfire()],None)
    rejected=claim_craft(db,cfg,NOW,KEY,NOW+1)
    assert rejected["status"]=="BLOCKED"
    assert "no matching inventory-netted" in rejected["blockers"][0]

    capture(db,cfg,NOW-900)
    trade=campfire()
    opening=opening_stock_plan(db,cfg,[trade],NOW+1,[],[])
    result=execution_contract(db,cfg,[trade],opening,NOW+1,1000)["tickets"][0]
    assert result["status"]=="BLOCKED"
    assert result["purchases"] is None
    assert result["owned_output_units"] is None


def test_opening_vendor_cap_uses_exact_deficit_and_invalidates_after_bag_change(tmp_path,monkeypatch):
    db=connect(tmp_path/"deficit.sqlite3")
    cfg=config()
    cfg["npc_vendor_verifications"]={str(WOOD):{
        "verified":True,"as_of":NOW-5,"unit_cost_copper":35,"pack_units":1,
        "available_units":10,"in_stock":True,
    }}
    capture(db,cfg,NOW-10,wood=240)
    monkeypatch.setattr("wowquant.live.depth_book",book)
    monkeypatch.setattr("wowquant.craft_execution.depth_book",book)
    monkeypatch.setattr("wowquant.craft_execution.addon_balance",wallet(NOW-5))
    trade=campfire()
    opening=opening_stock_plan(db,cfg,[trade],NOW,[],[])
    ticket_checks(db,cfg,[trade],NOW,NOW,[],[],opening)
    contract=execution_contract(db,cfg,[trade],opening,NOW,40000)
    t=contract["tickets"][0]
    assert t["status"]=="CHECK_REQUIRED"
    assert trade["forecast"]["vendor_input_verification"][WOOD]["required_daily_units"]==10
    assert t["purchases"][0]["quantity"]==10
    assert t["purchases"][0]["maximum_total_cost_copper"]==350

    publish(db,NOW,cfg,[trade],contract)
    capture(db,cfg,NOW+1,wood=250)
    blocked=claim_craft(db,cfg,NOW,KEY,NOW+2)
    assert blocked["status"]=="BLOCKED"
    assert "bag state changed" in blocked["blockers"][0]


@pytest.mark.parametrize("claim_cash,authorized_total", [(40_000, 13_230), (12_670, 12_455)])
def test_wheel_checkout_can_move_within_modeled_purchase_budget(tmp_path, monkeypatch, claim_cash, authorized_total):
    db = connect(tmp_path / "wheel.sqlite3")
    cfg = config()
    cfg["staged_initial_posting_earmark_gold"] = .005
    capture(db, cfg, NOW - 10)
    wheel, rough, copper = 279944, 2835, 2840
    key = f"craft:{wheel}:1230171"
    trade = {
        "key": key, "strategy": "craft", "item": wheel, "name": "Sharpening Wheel",
        "batches": 105, "quantity": 105, "output": 1, "inputs": {rough: 1, copper: 1},
        "input_prices": {rough: 13, copper: 113}, "cost": 126, "deposit": 1,
        "target": 189, "listing_hours": 24, "operational_reserve": 60,
        "forecast": {"pricing_rule": "confirmed_trade_anchor", "confirmed_trade_anchor_target": 189},
    }

    def wheel_book(_db, _cfg, item, now):
        if item == wheel:
            levels = [(199, 200)]
        elif item == rough:
            levels = [(8, 105)] if now == NOW else [(5, 72), (6, 33)]
        else:
            levels = [(107 if now == NOW else 113, 105)]
        tiers = {str(i): {"price": price, "qty": qty} for i, (price, qty) in enumerate(levels)}
        return {"ts": now - 4, "tiers": tiers}

    monkeypatch.setattr("wowquant.craft_execution.depth_book", wheel_book)
    monkeypatch.setattr("wowquant.craft_execution.addon_balance",
                        lambda *_: {"blocking_reasons": [], "cash": claim_cash, "cash_at": NOW})
    opening = opening_stock_plan(db, cfg, [trade], NOW, [], [])
    contract = execution_contract(db, cfg, [trade], opening, NOW, 40_000)
    proposal, = contract["tickets"]
    assert proposal["status"] == "CHECK_REQUIRED"
    assert [p["quoted_total_cost_copper"] for p in proposal["purchases"]] == [840, 11_235]
    assert proposal["new_input_cash_copper"] == 13_230
    publish(db, NOW, cfg, [trade], contract)

    claim = claim_craft(db, cfg, NOW, key, NOW + 2)

    assert claim["status"] == "CLAIMED"
    assert [p["quantity"] for p in claim["purchases"]] == [105, 105]
    assert [p["item"] for p in claim["purchases"]] == [copper, rough]
    assert [p["quoted_total_cost_copper"] for p in claim["purchases"]] == [11_865, 558]
    assert claim["quoted_new_input_cash_copper"] == 12_423
    assert claim["new_input_cash_copper"] == authorized_total
    assert sum(p["maximum_total_cost_copper"] for p in claim["purchases"]) == authorized_total
    for p in claim["purchases"]:
        assert p["quoted_total_cost_copper"] <= p["maximum_total_cost_copper"]
        assert p["maximum_total_cost_copper"] <= p["quantity"] * p["maximum_unit_price_copper"]


def test_claim_craft_rolls_back_lease_when_order_persistence_fails(tmp_path, monkeypatch):
    db = connect(tmp_path / "rollback.sqlite3")
    cfg = config()
    capture(db, cfg, NOW - 40)
    monkeypatch.setattr("wowquant.live.depth_book", book)
    monkeypatch.setattr("wowquant.craft_execution.depth_book", book)
    monkeypatch.setattr("wowquant.craft_execution.addon_balance", wallet(NOW - 5))
    trade = campfire()
    opening = opening_stock_plan(db, cfg, [trade], NOW, [], [])
    ticket_checks(db, cfg, [trade], NOW, NOW, [], [], opening)
    contract = execution_contract(db, cfg, [trade], opening, NOW, 40000)
    publish(db, NOW, cfg, [trade], contract)
    with db:
        db.execute("""CREATE TRIGGER reject_claim_order BEFORE INSERT ON craft_execution_claim_orders
                      BEGIN SELECT RAISE(ABORT, 'order persistence failure'); END""")

    result = claim_craft(db, cfg, NOW, KEY, NOW + 2)

    assert result["status"] == "BLOCKED"
    assert db.execute("SELECT count(*) FROM craft_execution_claims").fetchone()[0] == 0
    assert db.execute("SELECT count(*) FROM craft_execution_claim_orders").fetchone()[0] == 0


def test_vendor_verification_uses_verified_merchant_name_and_checks_purchasable_and_extended_cost(tmp_path, monkeypatch):
    db = connect(tmp_path / "merchant.sqlite3")
    cfg = config()
    cfg["npc_vendor_verifications"] = {
        str(WOOD): {
            "verified": True, "as_of": NOW - 5, "merchant": "Thurman Mullby",
            "unit_cost_copper": 35, "pack_units": 1, "in_stock": True,
            "unlimited_stock": True, "extended_cost": False, "purchasable": True,
        }
    }
    capture(db, cfg, NOW - 10, wood=240)
    monkeypatch.setattr("wowquant.live.depth_book", book)
    monkeypatch.setattr("wowquant.craft_execution.depth_book", book)
    trade = campfire()
    trade["forecast"]["vendor_input_sources"][WOOD]["merchant"] = "general supplies merchant"
    opening = opening_stock_plan(db, cfg, [trade], NOW, [], [])
    ticket_checks(db, cfg, [trade], NOW, NOW, [], [], opening)
    contract = execution_contract(db, cfg, [trade], opening, NOW, 40000)
    ticket = contract["tickets"][0]
    assert ticket["status"] == "CHECK_REQUIRED"
    assert ticket["purchases"][0]["merchant"] == "Thurman Mullby"

    cfg["npc_vendor_verifications"][str(WOOD)]["extended_cost"] = True
    trade2 = campfire()
    ticket_checks(db, cfg, [trade2], NOW, NOW, [], [], opening)
    assert trade2["execution_status"] == "BLOCKED"
    assert any("extended cost" in reason for reason in trade2["blockers"])
