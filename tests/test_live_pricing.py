import pytest

from wowquant.live import (
    continuous_live_target,
    exploration_cash_priority_blockers,
    ticket_checks,
)
from wowquant.store import config, connect
from wowquant.working_inventory import WORKING_INVENTORY


def trade(pricing_rule="relative_discount", ratio=.8):
    return {
        "key":"craft:2:test",
        "strategy":"craft",
        "item":2,
        "name":"output",
        "inputs":{1:1},
        "input_prices":{1:20},
        "cost":20,
        "deposit":1,
        "output":1,
        "target":80 if pricing_rule=="relative_discount" else 99,
        "batches":1,
        "quantity":1,
        "fill_probability":1,
        "robust_pnl":10,
        "forecast":{
            "execution_mode":"continuous",
            "ask":100,
            "modeled_competing_ask":100,
            "pricing_rule":pricing_rule,
            "price_ratio_to_competing_ask":ratio,
            "capital_turns_per_day":2,
            "daily_robust_pnl":20,
        },
    }


def test_ready_vendor_sweep_serializes_exploration_wallet_use():
    ready={"live_execution_checklist":{"execution_status":"READY"}}
    blocked={"live_execution_checklist":{"execution_status":"BLOCKED"}}

    reasons=exploration_cash_priority_blockers(ready)

    assert len(reasons)==1
    assert "refresh the wallet" in reasons[0]
    assert exploration_cash_priority_blockers(blocked)==[]
    assert exploration_cash_priority_blockers(None)==[]


def test_live_target_preserves_deeper_relative_discount_but_not_for_fixed_tick():
    discounted=trade()
    assert continuous_live_target(discounted,200)==160
    assert continuous_live_target(discounted,101)==80

    one_tick=trade("one_copper_undercut",.99)
    assert continuous_live_target(one_tick,200)==199


def test_live_target_falls_back_to_one_tick_for_legacy_or_bad_price_modes():
    legacy=trade()
    legacy["forecast"].pop("pricing_rule")
    assert continuous_live_target(legacy,200)==199

    broken=trade()
    broken["forecast"]["price_ratio_to_competing_ask"]=float("nan")
    assert continuous_live_target(broken,200)==199


def test_live_target_never_scales_a_confirmed_absolute_anchor_upward():
    anchored=trade()
    anchored["forecast"].update(
        pricing_rule="confirmed_trade_anchor",
        confirmed_trade_anchor_target=120,
    )
    anchored["target"]=120

    assert continuous_live_target(anchored,2000)==120
    assert continuous_live_target(anchored,100)==99


def test_ticket_check_keeps_selected_discount_when_live_book_moves(tmp_path,monkeypatch):
    cfg=config()
    now=10_000
    order=trade()
    books={
        1:{"tiers":{"1":{"qty":100,"price":20}}},
        2:{"tiers":{"1":{"qty":100,"price":200}}},
    }
    monkeypatch.setattr(
        "wowquant.live.depth_book",lambda _db,_cfg,item,_now:books[item]
    )
    db=connect(tmp_path/"live-pricing")

    ticket_checks(db,cfg,[order],now,now,[],[])

    assert order["target"]==160
    assert order["forecast"]["modeled_target"]==80


def test_vendor_input_skips_auction_book_but_requires_manual_npc_check(
        tmp_path,monkeypatch):
    cfg=config()
    now=10_000
    order=trade()
    order["forecast"]["vendor_input_sources"]={
        1:{
            "merchant":"Test Quartermaster",
            "source":"https://example.invalid/vendor",
            "vendor_unit_cost_copper":20,
            "vendor_pack_units":1,
            "modeled_unit_cost_copper":20,
            "manual_verification_required":True,
        }
    }
    order["forecast"]["input_daily_batches_priced"]=3
    books={2:{"tiers":{"1":{"qty":100,"price":200}}}}
    monkeypatch.setattr(
        "wowquant.live.depth_book",lambda _db,_cfg,item,_now:books.get(item)
    )
    db=connect(tmp_path/"live-vendor-input")

    ticket_checks(db,cfg,[order],now,now,[],[])

    assert order["live_depth"] is False
    assert order["forecast"]["live_input_cost"]==20
    assert order["execution_status"]=="BLOCKED"
    assert any("record a fresh in-game NPC vendor" in reason
               for reason in order["blockers"])
    verification=order["forecast"]["vendor_input_verification"][1]
    assert verification["required_daily_units"]==3
    assert verification["verified"] is False
    assert not any("within the buy ceiling" in reason for reason in order["blockers"])
    assert order["forecast"]["live_competing_ask"]==200
    assert order["forecast"]["live_price_ratio_to_competing_ask"]==pytest.approx(.8)
    assert order["status"]=="CONDITIONAL_RESEARCH_ONLY"

    # Rechecking after another live move must map from the original model
    # state, not compound the prior live target mutation.
    books[2]["tiers"]["1"]["price"]=300
    ticket_checks(db,cfg,[order],now,now,[],[])
    assert order["target"]==240
    assert order["forecast"]["modeled_target"]==80


def test_fresh_npc_verification_covers_full_daily_units_and_can_clear_gate(
        tmp_path,monkeypatch):
    cfg=config()
    now=10_000
    cfg["npc_vendor_verifications"]={
        "1":{
            "verified":True,"unit_cost_copper":20,"pack_units":1,
            "in_stock":True,"unlimited_stock":False,
            "available_units":3,"as_of":now-60,
        }
    }
    order=trade()
    order["forecast"].update(
        input_daily_batches_priced=3,
        vendor_input_sources={
            1:{
                "merchant":"Test Quartermaster",
                "source":"https://example.invalid/vendor",
                "vendor_unit_cost_copper":20,
                "vendor_pack_units":1,
                "modeled_unit_cost_copper":20,
                "manual_verification_required":True,
            }
        },
    )
    books={2:{"tiers":{"1":{"qty":100,"price":200}}}}
    monkeypatch.setattr(
        "wowquant.live.depth_book",lambda _db,_cfg,item,_now:books.get(item)
    )
    db=connect(tmp_path/"live-vendor-input-verified")

    ticket_checks(db,cfg,[order],now,now,[],[])

    assert order["live_depth"] is True
    assert order["execution_status"]=="READY"
    assert order["forecast"]["vendor_input_verification"][1]["verified"] is True

    # Opening quantity is only one, but the modeled day needs three.  A stock
    # observation covering only two must fail closed.
    cfg["npc_vendor_verifications"]["1"]["available_units"]=2
    ticket_checks(db,cfg,[order],now,now,[],[])
    assert order["execution_status"]=="BLOCKED"
    assert any("does not cover 3 modeled daily units" in reason
               for reason in order["blockers"])


@pytest.mark.parametrize("as_of",[-100_000,10_001])
def test_stale_or_future_npc_verification_fails_closed(
        tmp_path,monkeypatch,as_of):
    cfg=config()
    now=10_000
    cfg["npc_vendor_verification_max_age_hours"]=1
    cfg["npc_vendor_verifications"]={
        "1":{
            "verified":True,"unit_cost_copper":20,"pack_units":1,
            "in_stock":True,"unlimited_stock":True,
            "available_units":None,"as_of":as_of,
        }
    }
    order=trade()
    order["forecast"]["vendor_input_sources"]={
        1:{
            "merchant":"Test Quartermaster",
            "vendor_unit_cost_copper":20,"vendor_pack_units":1,
            "modeled_unit_cost_copper":20,
        }
    }
    books={2:{"tiers":{"1":{"qty":100,"price":200}}}}
    monkeypatch.setattr(
        "wowquant.live.depth_book",lambda _db,_cfg,item,_now:books.get(item)
    )
    db=connect(tmp_path/f"live-vendor-input-{as_of}")

    ticket_checks(db,cfg,[order],now,now,[],[])

    assert order["execution_status"]=="BLOCKED"
    assert any("stale or future-dated" in reason for reason in order["blockers"])


def test_ticket_check_blocks_relative_target_below_modeled_price_floor(tmp_path,monkeypatch):
    cfg=config()
    now=10_000
    order=trade()
    order["forecast"]["minimum_fee_net_output_price"]=50
    books={
        1:{"tiers":{"1":{"qty":100,"price":20}}},
        2:{"tiers":{"1":{"qty":100,"price":60}}},
    }
    monkeypatch.setattr(
        "wowquant.live.depth_book",lambda _db,_cfg,item,_now:books[item]
    )
    db=connect(tmp_path/"live-price-floor")

    ticket_checks(db,cfg,[order],now,now,[],[])

    assert order["target"]==48
    assert order["execution_status"]=="BLOCKED"
    assert "live optimized ask is below the fee-adjusted risk hurdle" in order["blockers"]


@pytest.mark.parametrize("ask,adjustment,status", [(90,-8,"BLOCKED"), (120,0,"READY")])
def test_delayed_craft_entry_charges_deterioration_without_crediting_an_ask_spike(
        tmp_path,monkeypatch,ask,adjustment,status):
    cfg=config()
    now=10_000
    order=trade()
    order.update(fill_probability=.25,robust_pnl=4.)
    order["forecast"].update(
        craft_purchase_to_post_lag_hours=1,
        daily_robust_pnl=8.,
    )
    books={
        1:{"tiers":{"1":{"qty":100,"price":20}}},
        2:{"tiers":{"1":{"qty":100,"price":ask}}},
    }
    monkeypatch.setattr(
        "wowquant.live.depth_book",lambda _db,_cfg,item,_now:books[item]
    )
    db=connect(tmp_path/"delayed-craft-entry")

    ticket_checks(db,cfg,[order],now,now,[],[])

    assert order["forecast"]["live_craft_entry_proceeds_adjustment_copper"]==adjustment
    assert order["expected_daily_pnl"]==8+2*adjustment
    assert order["execution_status"]==status


def test_live_check_maps_legacy_rolling_target_but_keeps_policy_blocked(tmp_path,monkeypatch):
    cfg=config()
    now=10_000
    order=trade("rolling_hourly_first_ask",.99)
    order["forecast"].update(
        execution_mode="continuous_hourly_rolling_first_ask",
        rolling_first_ask=True,
    )
    books={
        1:{"tiers":{"1":{"qty":100,"price":20}}},
        2:{"tiers":{"1":{"qty":100,"price":200}}},
    }
    monkeypatch.setattr(
        "wowquant.live.depth_book",lambda _db,_cfg,item,_now:books[item]
    )
    db=connect(tmp_path/"live-rolling")

    ticket_checks(db,cfg,[order],now,now,[],[])

    assert order["target"]==199
    assert order["forecast"]["rolling_live_opening_target_verified"] is True
    assert order["forecast"]["rolling_live_sequential_economics_exact"] is False
    assert order["execution_status"]=="BLOCKED"
    assert "rolling first-ask policy lacks an exact supported serial replay" \
        in order["blockers"]


def test_live_check_accepts_supported_exact_one_cycle_rolling_anchor(tmp_path,monkeypatch):
    cfg=config()
    now=10_000
    order=trade("rolling_hourly_first_ask",.99)
    order["forecast"].update(
        execution_mode="continuous_hourly_rolling_first_ask",
        rolling_first_ask=True,
        rolling_one_cycle_exact=True,
        rolling_production_eligible=True,
        rolling_repeat_cycles_modeled=False,
        rolling_absolute_target_cap=True,
        confirmed_trade_anchor_target=99,
        current_target_has_confirmed_trade_support=True,
        absolute_confirmed_price_support_days=7,
        absolute_confirmed_price_support_required_days=5,
        capital_turns_per_day=1,
        daily_robust_pnl=10,
    )
    books={
        1:{"tiers":{"1":{"qty":100,"price":20}}},
        2:{"tiers":{"1":{"qty":100,"price":200}}},
    }
    monkeypatch.setattr(
        "wowquant.live.depth_book",lambda _db,_cfg,item,_now:books[item]
    )
    db=connect(tmp_path/"live-rolling-exact")

    ticket_checks(db,cfg,[order],now,now,[],[])

    assert order["target"]==99
    assert order["forecast"]["rolling_live_one_cycle_economics_exact"] is True
    assert order["execution_status"]=="READY"


def test_live_check_never_promotes_research_working_inventory(tmp_path,monkeypatch):
    cfg=config()
    now=10_000
    order=trade()
    order["strategy"]=WORKING_INVENTORY
    order["forecast"].update(minimum_fee_net_output_price=20)
    books={
        1:{"tiers":{"1":{"qty":100,"price":20}}},
        2:{"tiers":{"1":{"qty":100,"price":200}}},
    }
    monkeypatch.setattr(
        "wowquant.live.depth_book",lambda _db,_cfg,item,_now:books[item]
    )
    db=connect(tmp_path/"live-working-inventory")

    ticket_checks(db,cfg,[order],now,now,[],[])

    assert order["execution_status"]=="BLOCKED"
    assert "working-inventory buffer is research-only and not authorized for funding" \
        in order["blockers"]


def test_working_inventory_does_not_inflate_ordinary_live_demand(tmp_path,monkeypatch):
    cfg=config()
    now=10_000
    order=trade()
    order["batches"]=2
    order["forecast"].update(
        shared_input_pooling="exact ordered aggregate ladder",
        shared_input_total_cost_ceilings={1:40},
    )
    buffer=trade()
    buffer["key"]="working_inventory:2:test"
    buffer["strategy"]=WORKING_INVENTORY
    buffer["batches"]=3
    buffer["forecast"].update(
        minimum_fee_net_output_price=20,
        shared_input_total_cost_ceilings={1:40},
    )
    books={
        1:{"tiers":{
            "1":{"qty":2,"price":20},
            "2":{"qty":3,"price":100},
        }},
        2:{"tiers":{"1":{"qty":100,"price":200}}},
    }
    monkeypatch.setattr(
        "wowquant.live.depth_book",lambda _db,_cfg,item,_now:books[item]
    )
    db=connect(tmp_path/"live-buffer-isolation")

    ticket_checks(db,cfg,[order,buffer],now,now,[],[])

    assert order["execution_status"]=="READY"
    assert not any("verify 5 ×" in reason for reason in order["blockers"])
    assert buffer["execution_status"]=="BLOCKED"
    assert any("verify 5 ×" in reason for reason in buffer["blockers"])


def test_working_inventory_validates_full_daily_prefix_before_buffer(tmp_path,monkeypatch):
    cfg=config()
    now=10_000
    order=trade()
    order["batches"]=2
    order["forecast"].update(
        shared_input_pooling="exact ordered aggregate ladder",
        shared_input_total_cost_ceilings={1:40},
    )
    buffer=trade()
    buffer["key"]="working_inventory:2:test"
    buffer["strategy"]=WORKING_INVENTORY
    buffer["batches"]=3
    buffer["forecast"].update(
        minimum_fee_net_output_price=20,
        ordinary_input_prefix_units={1:5},
        shared_input_total_cost_ceilings={1:80},
    )
    books={
        1:{"tiers":{
            "1":{"qty":5,"price":10},
            "2":{"qty":3,"price":11},
        }},
        2:{"tiers":{"1":{"qty":100,"price":200}}},
    }
    monkeypatch.setattr(
        "wowquant.live.depth_book",lambda _db,_cfg,item,_now:books[item]
    )
    db=connect(tmp_path/"live-buffer-full-prefix")

    ticket_checks(db,cfg,[order,buffer],now,now,[],[])

    assert order["execution_status"]=="READY"
    assert buffer["execution_status"]=="BLOCKED"
    assert any("verify 8 ×" in reason for reason in buffer["blockers"])


def test_serial_opening_uses_own_reagent_depth_and_ceiling(tmp_path, monkeypatch):
    cfg = config()
    now = 10_000
    first, second = trade(), trade()
    second.update(key="craft:3:test", item=3, input_prices={1:12})
    for order in (first, second):
        order.update(batches=2, quantity=2)
    opening = {"tickets": [
        {"ticket_key": lead["key"], "purchase_inputs": {1:2}} for lead in (first, second)
    ]}
    books = {
        1: {"tiers": {"1": {"qty":2, "price":20}}},
        2: {"tiers": {"1": {"qty":100, "price":200}}},
        3: {"tiers": {"1": {"qty":100, "price":200}}},
    }
    monkeypatch.setattr("wowquant.live.depth_book", lambda _db, _cfg, item, _now: books[item])
    db = connect(tmp_path / "serialized")

    ticket_checks(db, cfg, [first, second], now, now, [], [], opening)

    assert first["execution_status"] == "READY"
    assert second["execution_status"] == "BLOCKED"
    assert any("verify 2 ×" in blocker for blocker in second["blockers"])
