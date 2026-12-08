import json

import pytest

from wowquant.capacity import BY_ITEM, Supply
from wowquant.forecasts import (
    NPC_INPUT_METHOD,
    Recipe,
    Session,
    craft_input_curve,
    global_capacity_index,
)
from wowquant.store import config
from wowquant.tape import HOUR, Quote, Tape


INPUT = 990001
OUTPUT = 990002
CURRENT_HOUR = 7 * 24


def _settings():
    cfg = config()
    cfg.update(
        forecast_lookback_days=7,
        forecast_min_days=5,
        max_input_market_share=.01,
        thin_lot_min_sell_rate=.40,
        # These tests isolate the legacy single-price integer impact curve.
        # Price-frontier behavior has separate coverage.
        price_frontier_enabled=False,
        craft_purchase_to_post_lag_hours=0,
    )
    return cfg


def _daily_sure(hour, total):
    base, remainder = divmod(total, 24)
    interval = (hour - 1) % 24
    return base + (interval < remainder)


def _tape(confirmed=40, rate=.40, sales_state="fresh", input_ask=40,
          current_input=True, clears=True, compatible=None,
          compatible_by_day=None):
    """Synthetic seven-day tape with optional price-compatible flow.

    When `compatible` is supplied, exactly that many daily units trade at or
    above our 99-copper counterfactual ask.  The remaining confirmed flow
    trades below us and therefore cannot support our lot.
    """
    output = {}
    ingredient = {}
    for hour in range(CURRENT_HOUR + 1):
        stamp = hour * HOUR + 60
        if compatible is None and compatible_by_day is None:
            sure = _daily_sure(hour, confirmed)
            low_trade = 100 if clears else 50
        elif hour == 0:
            sure = 0
            low_trade = 100
        else:
            interval = (hour - 1) % 24
            day=(hour-1)//24
            daily_compatible=(compatible_by_day[day]
                              if compatible_by_day is not None else compatible)
            if interval == 0:
                sure = daily_compatible
                low_trade = 100
            else:
                base, remainder = divmod(confirmed-daily_compatible, 23)
                sure = base + ((interval-1) < remainder)
                low_trade = 50
        output[hour] = Quote(stamp, 100, 101, 1000, 50, sure, low_trade)
        ingredient[hour] = Quote(stamp, input_ask, input_ask + 1, 1000, 50, 20, input_ask)
    if not current_input:
        ingredient.pop(CURRENT_HOUR)
    current_ts = output[CURRENT_HOUR].ts
    if sales_state == "fresh":
        sales = {(OUTPUT, CURRENT_HOUR): (current_ts, current_ts, (rate, 1000))}
    elif sales_state == "stale":
        old = current_ts - 3 * HOUR
        sales = {(OUTPUT, CURRENT_HOUR): (old, old, (rate, 1000))}
    else:
        sales = {}
    return Tape({INPUT: ingredient, OUTPUT: output}, sales=sales), current_ts


def _predict(output=2, input_levels=None, execution_mode=None, **tape_options):
    cfg = _settings()
    if execution_mode is not None:
        cfg["execution_mode"] = execution_mode
    tape, decision_time = _tape(**tape_options)
    if input_levels is not None:
        quote=tape.get(INPUT,CURRENT_HOUR)
        tape.levels[(INPUT,quote.ts)]=[(decision_time,input_levels)]
    infos = {
        INPUT: {"name": "Input", "vendor": 1},
        OUTPUT: {"name": "Output", "vendor": 1},
    }
    spec = Recipe(OUTPUT, "spell", {INPUT: 1}, output, "test")
    session = Session(tape, cfg, infos, [spec], CURRENT_HOUR, decision_time)
    return session, session.predict(spec)


def test_causal_frontier_can_support_a_lot_above_two_percent():
    _, forecasts = _predict(confirmed=40, rate=.40)

    assert len(forecasts) == 3
    for result in forecasts:
        forecast = result.candidate.forecast
        # Even the smallest supported recipe lot is 5% of confirmed daily
        # flow. The old fixed 2% rule would have suppressed the entire causal
        # frontier despite full price-compatible fills on matured days.
        assert result.candidate.max_batches >= 1
        assert forecast["evaluated_lot_units"] / forecast["median_confirmed_units_per_day"] > .02
        assert forecast["output_price_compatible_units_per_day"] == 40
        assert forecast["output_capacity_method"].startswith("causal marginal")
        assert forecast["thin_lot_capacity_exception"] is False


def test_price_compatible_flow_can_size_a_lot_below_two_percent():
    _, forecasts = _predict(confirmed=1000, compatible=2, rate=.99)

    assert len(forecasts) == 3
    for result in forecasts:
        forecast = result.candidate.forecast
        assert result.candidate.max_batches == 1
        assert forecast["output_price_compatible_units_per_day"] == 2
        assert forecast["evaluated_lot_units"] == 2
        assert forecast["evaluated_lot_units"] / forecast["median_confirmed_units_per_day"] == .002


def test_frontier_stops_before_a_nonpositive_marginal_lot():
    _, forecasts = _predict(confirmed=40, rate=.99)

    result=next(row for row in forecasts if row.candidate.listing_hours==2)
    forecast = result.candidate.forecast
    frontier = forecast["lot_size_frontier"]
    assert result.candidate.max_batches == 2
    assert forecast["marginal_capacity_cutoff_batches"] == 3
    assert frontier[1]["marginal_robust_daily_total"] > 0
    assert frontier[2]["marginal_robust_daily_total"] <= 0


def test_frontier_searches_past_local_dip_for_global_robust_total():
    # Integer release-time/turn ceilings can create a local dip followed by a
    # higher robust-total point.  The selector must search the full frontier,
    # not stop at the first nonpositive one-step marginal.
    frontier=[
        {"batches":1,"robust_daily_total":10.},
        {"batches":2,"robust_daily_total":9.},
        {"batches":3,"robust_daily_total":20.},
    ]

    assert global_capacity_index(frontier)==2


def test_static_continuous_cycle_does_not_reuse_an_early_daily_clear_burst():
    _, forecasts = _predict(
        output=1, confirmed=40, compatible_by_day=[1,4,4,4,4,4,4],
        rate=.99, input_ask=10, execution_mode="continuous",
    )

    two_hour=next(row for row in forecasts if row.candidate.listing_hours==2)
    forecast=two_hour.candidate.forecast
    sold=forecast["daily_sold_units_by_path"]
    clears=forecast["daily_compatible_clear_units_by_path"]
    uncapped=forecast["uncapped_repeated_sold_units_by_path"]
    assert forecast["capital_turns_per_day"]==1
    assert forecast["input_daily_batches_priced"]==forecast["state_batches"]
    assert all(sold[day]<=clears[day] for day in sold)
    assert sold==uncapped


def test_short_expiry_does_not_release_unsold_input_capital():
    # Three of seven days have no compatible buyer. At the configured p75
    # release quantile, those unsold crafted units remain tied up for the full
    # optimizer horizon; a two-hour expiry is not a twelve-times capital turn.
    _, forecasts = _predict(
        output=1, confirmed=40,
        compatible_by_day=[0,4,0,4,0,4,4],
        rate=.99, input_ask=10,
    )

    assert forecasts
    assert all(row.candidate.forecast["capital_turns_per_day"] == 1
               for row in forecasts)


def test_complete_input_ladder_replaces_global_market_share_cap():
    # The legacy 1% rule allowed only 10 of the 1,000 listed units.  A complete
    # 100-unit curve with positive marginal economics supports all 100.
    _, forecasts = _predict(
        output=1, confirmed=1000, compatible=1000, rate=.99, input_ask=10,
        input_levels=[[10,50,10],[11,50,10]], execution_mode="daily",
    )

    assert forecasts
    for result in forecasts:
        forecast=result.candidate.forecast
        assert result.candidate.max_batches==100
        assert forecast["input_visible_batch_capacity"]==100
        assert forecast["input_curve_methods"][INPUT]=="complete visible ask ladder"
        assert forecast["lot_size_frontier"][-1]["input_cost_per_batch"]==11


def test_input_ladder_slippage_stops_at_negative_marginal_batch():
    _, forecasts = _predict(
        output=1, confirmed=1000, compatible=1000, rate=.99, input_ask=10,
        input_levels=[[10,2,2],[500,98,10]], execution_mode="daily",
    )

    assert forecasts
    for result in forecasts:
        frontier=result.candidate.forecast["lot_size_frontier"]
        assert result.candidate.max_batches==2
        # A candidate-specific impact cutoff must not become the shared input
        # budget for every other recipe using this ingredient.  The allocator
        # receives the complete common curve capacity separately.
        assert result.candidate.input_caps[INPUT]==100
        assert result.candidate.forecast["daily_input_caps"][INPUT]==100
        assert result.candidate.forecast["input_daily_batches_priced"]==2
        assert result.candidate.forecast["marginal_capacity_cutoff_batches"]==3
        assert frontier[1]["input_cost_per_batch"]==10
        assert frontier[2]["input_cost_per_batch"]==174
        assert frontier[2]["marginal_robust_daily_total"]<0


def test_depth5_fallback_is_not_capped_by_listed_market_share():
    # Without a complete ladder, depth5 is still a conservative aggregated
    # price band.  It supports 50 units rather than the old 1%-of-listings 10.
    _, forecasts = _predict(
        output=1, confirmed=1000, compatible=1000, rate=.99, input_ask=10,
        execution_mode="daily",
    )

    assert forecasts
    assert all(row.candidate.max_batches==50 for row in forecasts)
    assert all(row.candidate.forecast["input_curve_methods"][INPUT]
               =="depth5 conservative bound" for row in forecasts)


def test_craft_input_uses_replenishable_npc_source_without_auction_depth(monkeypatch):
    monkeypatch.setitem(
        BY_ITEM,INPUT,Supply(INPUT,7,1,"Test Quartermaster","test-input")
    )

    _,forecasts=_predict(
        output=1,confirmed=40,rate=.99,input_ask=500,current_input=False,
        execution_mode="daily",
    )

    assert forecasts
    for row in forecasts:
        detail=row.candidate.forecast
        assert row.candidate.input_prices[INPUT]==7
        assert detail["input_curve_methods"][INPUT]==NPC_INPUT_METHOD
        assert detail["vendor_input_sources"][INPUT]=={
            "merchant":"Test Quartermaster",
            "source":"https://www.foreverdb.app/en/forever/items/990001/test-input",
            "vendor_unit_cost_copper":7,
            "vendor_pack_units":1,
            "modeled_unit_cost_copper":7,
            "manual_verification_required":True,
        }


def test_multi_unit_npc_pack_fails_closed_to_auction_curve(monkeypatch):
    monkeypatch.setitem(
        BY_ITEM,INPUT,Supply(INPUT,7,5,"Test Quartermaster","test-input")
    )
    cfg=_settings()
    tape,decision_time=_tape(input_ask=10)
    quote=tape.get(INPUT,CURRENT_HOUR)

    craft=craft_input_curve(
        tape,INPUT,quote,decision_time,cfg,"craft"
    )
    flip=craft_input_curve(
        tape,INPUT,quote,decision_time,cfg,"flip"
    )

    # Consuming one unit still requires buying the full five-unit merchant
    # pack. Until leftover pack inventory is represented by the allocator,
    # both crafts and flips must use the exact AH funding curve instead of
    # pretending that seven copper funds the purchase.
    assert craft["method"]=="depth5 conservative bound"
    assert craft.get("source_kind") is None
    assert craft["levels"][0][0]==10
    assert flip["method"]=="depth5 conservative bound"
    assert flip["levels"][0][0]==10


def test_one_lot_exception_requires_empirical_clears_and_fresh_demand():
    _, supported = _predict(confirmed=3, rate=.40)
    assert supported
    assert all(row.candidate.forecast["thin_lot_capacity_exception"] for row in supported)

    for options in (
        {"confirmed": 3, "rate": .399999},
        {"confirmed": 3, "rate": .99, "sales_state": "missing"},
        {"confirmed": 3, "rate": .99, "sales_state": "stale"},
        {"confirmed": 3, "rate": .99, "clears": False},
        {"confirmed": 3, "rate": .99, "current_input": False},
    ):
        session, forecasts = _predict(**options)
        assert forecasts == []
        assert sum(session.exclusions.values()) == 1


@pytest.mark.parametrize(
    "value",
    [0, 1.01, float("nan"), True],
)
def test_thin_lot_sell_rate_rejects_unsafe_thresholds(tmp_path, value):
    settings = config()
    settings["thin_lot_min_sell_rate"] = value
    path = tmp_path / "config.json"
    path.write_text(json.dumps(settings))

    with pytest.raises(ValueError):
        config(path)
