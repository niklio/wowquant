from dataclasses import replace

from collections import defaultdict

from wowquant.forecasts import (
    Forecast, Recipe, Session, confirmed_trade_anchor_target,
    confirmed_trade_support_days, microstructure_profile,
    recent_confirmed_trade_ceiling,
)
from wowquant.store import config
from wowquant.strategy import assess_duration
from wowquant.tape import HOUR, Quote, Tape


def _quote(hour, sure, *, added=0, cancelled=0, listed=1000, listings=100):
    return Quote(
        hour*HOUR+60,100,101,listed,50,sure,100,
        listings=listings,sold=sure,trade_value=sure*100,high_trade=100,
        added=added,cancelled=cancelled,expired=0,
    )


def _flow_tape(kind, days=7):
    rows={}
    for day in range(days+1):
        first=day*24
        for offset in range(25):
            hour=first+offset
            if kind=="block":
                sure=240 if offset==12 else 0
                added=0
                cancelled=0
            elif kind=="competitive":
                sure=10
                added=18
                cancelled=12
            else:
                sure=10
                added=2
                cancelled=0
            rows[hour]=_quote(hour,sure,added=added,cancelled=cancelled)
    return Tape({1:rows})


def test_microstructure_distinguishes_repeatable_demand_blocks_and_replenishment():
    days=[day*24 for day in range(7)]
    diffuse=microstructure_profile(_flow_tape("diffuse"),1,days)
    block=microstructure_profile(_flow_tape("block"),1,days)
    competitive=microstructure_profile(_flow_tape("competitive"),1,days)

    assert diffuse["status"]==block["status"]==competitive["status"]=="complete"
    assert diffuse["regime"]=="diffuse_demand"
    assert block["regime"]=="block_concentrated"
    assert competitive["regime"]=="competitive_replenishment"
    assert block["median_largest_hour_share"]>diffuse["median_largest_hour_share"]
    assert block["median_flow_hhi"]>diffuse["median_flow_hhi"]
    assert block["median_active_hour_fraction"]<diffuse["median_active_hour_fraction"]
    assert block["capacity_retention"]<diffuse["capacity_retention"]
    assert competitive["median_replenishment_ratio"]>diffuse["median_replenishment_ratio"]
    assert competitive["median_cancellation_ratio"]>diffuse["median_cancellation_ratio"]
    assert competitive["queue_multiple_floor"]>diffuse["queue_multiple_floor"]

    # A later observation cannot revise a frozen decision profile.
    poisoned=_flow_tape("diffuse")
    poisoned.items[1][999]=_quote(999,10_000,added=10_000,cancelled=10_000)
    assert microstructure_profile(poisoned,1,days)==diffuse


def test_missing_extended_flow_never_receives_a_favorable_regime():
    rows={h:Quote(h*HOUR+60,100,101,1000,50,10,100) for h in range(8*24+1)}
    profile=microstructure_profile(Tape({1:rows}),1,[day*24 for day in range(7)])

    assert profile["status"]=="insufficient"
    assert profile["regime"]=="mixed_or_unknown"
    assert 0<profile["capacity_retention"]<=1
    assert profile["queue_multiple_floor"]>=0


def test_hourly_auction_counts_haircut_blocky_books_without_a_full_ladder():
    days=[day*24 for day in range(7)]
    diffuse=_flow_tape("diffuse")
    blocky=_flow_tape("diffuse")
    diffuse.items[1]={h:replace(q,listings=q.listed) for h,q in diffuse.items[1].items()}
    blocky.items[1]={h:replace(q,listings=10) for h,q in blocky.items[1].items()}

    small=microstructure_profile(diffuse,1,days)
    blocks=microstructure_profile(blocky,1,days)

    assert small["full_book_observations"]==blocks["full_book_observations"]==0
    assert blocks["median_units_per_auction"]>small["median_units_per_auction"]
    assert blocks["listing_block_score"]>small["listing_block_score"]
    assert blocks["capacity_retention"]<small["capacity_retention"]


def _forecast_tape(kind):
    output=_flow_tape(kind).items[1]
    ingredient={h:replace(q,ask=40,second=41,sure=20,low_trade=40,
                          sold=20,trade_value=800,added=3,cancelled=0)
                for h,q in output.items()}
    return Tape({1:ingredient,2:output})


def test_forecast_uses_microstructure_to_haircut_capacity_and_competing_queue():
    cfg=config()
    cfg.update(forecast_lookback_days=7,forecast_min_days=5,
               max_input_market_share=.20)
    infos={1:{"name":"Input","vendor":1},2:{"name":"Output","vendor":1}}
    spec=Recipe(2,"craft",{1:1},1,"test")
    hour=7*24

    diffuse=Session(_forecast_tape("diffuse"),cfg,infos,[spec],hour).predict(spec)
    block=Session(_forecast_tape("block"),cfg,infos,[spec],hour).predict(spec)
    competitive=Session(_forecast_tape("competitive"),cfg,infos,[spec],hour).predict(spec)

    assert diffuse and block and competitive
    diffuse_f=next(
        row.candidate.forecast for row in diffuse
        if row.candidate.forecast["pricing_rule"]=="one_copper_undercut"
    )
    block_f=next(
        row.candidate.forecast for row in block
        if row.candidate.forecast["pricing_rule"]=="one_copper_undercut"
    )
    competitive_f=next(
        row.candidate.forecast for row in competitive
        if row.candidate.forecast["pricing_rule"]=="one_copper_undercut"
    )
    assert diffuse_f["microstructure"]["regime"]=="diffuse_demand"
    assert block_f["microstructure"]["regime"]=="block_concentrated"
    assert competitive_f["microstructure"]["regime"]=="competitive_replenishment"
    assert (block_f["output_daily_batch_capacity"]
            <diffuse_f["output_daily_batch_capacity"])
    assert competitive_f["queue_multiple"]>diffuse_f["queue_multiple"]
    competitive_row=next(
        row for row in competitive
        if row.candidate.forecast["pricing_rule"]=="one_copper_undercut"
    )
    diffuse_row=next(
        row for row in diffuse
        if row.candidate.forecast["pricing_rule"]=="one_copper_undercut"
    )
    assert competitive_row.candidate.fill_probability<=diffuse_row.candidate.fill_probability


def test_absolute_confirmed_support_rejects_ask_spike_and_adds_fixed_anchor():
    cfg=config()
    cfg.update(
        forecast_lookback_days=7,
        forecast_min_days=5,
        price_frontier_enabled=True,
        price_frontier_adaptive_breakpoints=False,
        price_frontier_adaptive_research_enabled=False,
        rolling_first_ask_enabled=False,
    )
    tape=_forecast_tape("diffuse")
    current=7*24
    tape.items[2][current]=replace(
        tape.items[2][current],ask=1000,second=1100,sure=0,
        low_trade=None,sold=0,trade_value=0,high_trade=None,
    )
    infos={1:{"name":"Input","vendor":1},2:{"name":"Output","vendor":1}}
    spec=Recipe(2,"craft",{1:1},1,"test")
    session=Session(tape,cfg,infos,[spec],current)
    windows=session.past_windows(2)

    assert recent_confirmed_trade_ceiling(tape,2,current)==100
    assert confirmed_trade_support_days(tape,2,windows,999)==(0,7)
    assert confirmed_trade_anchor_target(tape,2,windows,1000,5)==100

    forecasts=session.predict(spec)
    anchored=[
        row for row in forecasts
        if row.candidate.forecast["pricing_rule"]=="confirmed_trade_anchor"
    ]
    unsupported=[
        row for row in forecasts
        if row.candidate.forecast["pricing_rule"]!="confirmed_trade_anchor"
        and not row.candidate.forecast[
            "current_target_has_confirmed_trade_support"
        ]
    ]
    assert anchored and unsupported
    assert all(row.candidate.target==100 for row in anchored)
    assert all(
        row.candidate.forecast["absolute_confirmed_price_support_days"]==7
        for row in anchored
    )
    assert all(
        row.candidate.forecast["ordinary_trial_id"].endswith(":confirmed")
        for row in anchored
    )

    assessed,_,_=assess_duration(
        unsupported[0],cfg,{},(
            defaultdict(float),defaultdict(float),defaultdict(int)
        ),100_000,100_000,enforce_statistical=False,
    )
    assert (
        "posting price lacks confirmed absolute-price support on enough prior days"
        in assessed.candidate.forecast["allocation_checks"]
    )
