import pytest

from wowquant.report import _pricing_fields, _pricing_label, tickets


def test_relative_price_rule_is_labeled_from_live_mapping():
    forecast={
        "pricing_rule":"relative_discount",
        "modeled_competing_ask":100,
        "price_ratio_to_competing_ask":.80,
        "live_competing_ask":200,
        "live_target":160,
        "live_price_ratio_to_competing_ask":.80,
    }

    assert _pricing_label(forecast,80)=="20.0% below competing ask"
    fields=_pricing_fields(forecast,80)
    assert fields["competing_ask"]==200
    assert fields["price_ratio"]==pytest.approx(.8)
    assert fields["price_discount"]==pytest.approx(.2)


def test_rolling_first_ask_rule_has_distinct_label():
    assert _pricing_label({
        "pricing_rule":"rolling_hourly_first_ask",
        "modeled_competing_ask":100,
        "price_ratio_to_competing_ask":.99,
    },99)=="hourly rolling first ask"


def test_confirmed_absolute_anchor_has_distinct_label():
    assert _pricing_label({
        "pricing_rule":"confirmed_trade_anchor",
        "modeled_competing_ask":1000,
        "confirmed_trade_anchor_target":120,
    },120)=="confirmed absolute-price anchor"


def test_relative_discount_ticket_explains_velocity_not_initial_priority():
    trade={
        "strategy":"craft",
        "name":"Fast Stone",
        "batches":2,
        "quantity":2,
        "listing_hours":8,
        "target":80,
        "cash_required":100,
        "relist_reserve":2,
        "additional_reprice_deposit_cash":7,
        "operational_reserve":9,
        "expected_pnl":20,
        "expected_daily_pnl":60,
        "capital_turns_per_day":3,
        "inputs":{1:1},
        "input_prices":{1:40},
        "forecast":{
            "execution_mode":"continuous",
            "pricing_rule":"relative_discount",
            "modeled_competing_ask":100,
            "price_ratio_to_competing_ask":.8,
            "microstructure":{
                "status":"complete",
                "regime":"competitive_replenishment",
                "capacity_retention":.5,
            },
            "queue_multiple":1,
            "opening_queue_units":0,
        },
        "status":"READY",
        "blockers":[],
    }

    body="\n".join(tickets([trade],lambda _:"later"))

    assert "80c each (20.0% below competing ask)" in body
    assert "starts ahead of the current book" in body
    assert "not for a better initial queue rank" in body
    assert "another 7c as intraday posting-deposit cash" in body
    assert "lost deposits are already charged in forecast P&L" in body
