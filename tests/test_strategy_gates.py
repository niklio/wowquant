from wowquant.forecasts import Forecast
from wowquant.model import Candidate
from wowquant.store import config
from wowquant.strategy import decide


class _Session:
    def __init__(self, forecasts, cfg):
        self.forecasts=forecasts
        self.cfg=cfg
        self.days=[]
        self.hour=0
        self.tape=object()


def _forecast(*, fdr=False, q=None, actionable=True, market_rate_pnl=1):
    candidate=Candidate(
        "craft:1:test","craft",1,"Test craft","test","spell",1,
        {2:1},{2:100},{2:10},100,1,200,.75,.1,12,2,.01,False,[],
        40,30,10,-100,8,
        {"ask":200,"cash_profit_if_sold":89,"market_rate_pnl":market_rate_pnl,
         "ordinary_fdr_pass":fdr,"ordinary_fdr_q":q,
         "ordinary_fdr_actionable":actionable,"capital_turns_per_day":1},
    )
    return Forecast(candidate,{day:30 for day in range(12)},-100)


def _config():
    cfg=config()
    cfg.update(cash_reserve_fraction=0,max_item_equity_fraction=1,
               max_cluster_equity_fraction=1,minimum_daily_equity_turnover=0,
               minimum_deployed_equity_fraction=0,portfolio_objective="net_pnl")
    return cfg


def test_gross_shadow_benchmark_does_not_inherit_model_fdr_gate():
    cfg=_config()
    forecast=_forecast(fdr=False)
    session=_Session([forecast],cfg)

    model,model_risk,_=decide(session,[],10_000,10_000)
    spread,_,_=decide(session,[],10_000,10_000,policy="gross")

    assert model==[]
    assert spread and spread[0]["item"]==1
    assert model_risk["reason"]=="Positive forecasts fail statistical evidence controls."
    assert model_risk["positive_rejection_counts"]=={
        "statistical_evidence":1,
        "market_economics":0,
        "funding_inventory_or_sizing":0,
    }


def test_fdr_q_value_softly_haircuts_but_does_not_veto_positive_edge():
    cfg=_config()
    weak=_forecast(fdr=False,q=.75)
    stronger=_forecast(fdr=False,q=.25)

    weak_plan,_,weak_rows=decide(_Session([weak],cfg),[],10_000,10_000)
    strong_plan,_,strong_rows=decide(_Session([stronger],cfg),[],10_000,10_000)

    assert weak_plan and strong_plan
    assert weak_rows[0].forecast["ordinary_evidence_weight"]==.25
    assert strong_rows[0].forecast["ordinary_evidence_weight"]==.75
    assert weak_rows[0].robust_pnl<strong_rows[0].robust_pnl


def test_nonactionable_q_one_family_still_cannot_trade():
    cfg=_config()
    forecast=_forecast(fdr=False,q=1.,actionable=False)

    plan,risk,rows=decide(_Session([forecast],cfg),[],10_000,10_000)

    assert plan==[]
    assert rows[0].forecast["ordinary_evidence_weight"]==0
    assert "ordinary signal fails false-discovery control" in rows[0].forecast["allocation_checks"]


def test_gross_shadow_accepts_a_supported_non_eight_hour_only_variant():
    cfg=_config()
    forecast=_forecast(fdr=False)
    forecast.candidate.listing_hours=2

    spread,_,_=decide(_Session([forecast],cfg),[],10_000,10_000,policy="gross")

    assert spread and spread[0]["listing_hours"]==2


def test_gross_shadow_treats_joint_lot_state_as_one_indivisible_physical_ticket():
    cfg=_config()
    forecast=_forecast(fdr=False)
    forecast.candidate.max_batches=1
    forecast.candidate.forecast.update(
        indivisible_lot=True,
        state_batches=4,
        mode_id="craft:1:test:p200:d8:n4",
    )

    spread,_,_=decide(_Session([forecast],cfg),[],10_000,10_000,policy="gross")

    assert len(spread)==1
    assert spread[0]["allocation_decisions"]==1
    assert spread[0]["batches"]==4
    assert spread[0]["quantity"]==4
    assert spread[0]["cash_required"]==404
    assert spread[0]["cash_required_with_relist_reserve"]==408

    forecast.candidate.input_caps[2]=3
    rejected,_,_=decide(
        _Session([forecast],cfg),[],10_000,10_000,policy="gross"
    )
    assert rejected==[]


def test_legacy_rolling_first_ask_mode_remains_allocator_ineligible():
    cfg=_config()
    forecast=_forecast(fdr=True,q=.1)
    forecast.candidate.forecast.update(
        pricing_rule="rolling_hourly_first_ask",
        execution_mode="continuous_hourly_rolling_first_ask",
        rolling_first_ask=True,
    )

    plan,_,rows=decide(_Session([forecast],cfg),[],10_000,10_000)

    assert plan==[]
    assert "rolling first-ask policy lacks an exact supported serial replay" \
        in rows[0].forecast["allocation_checks"]
    assert rows[0].forecast["rolling_sequential_recycling_exact"] is False


def test_supported_exact_one_cycle_rolling_mode_is_allocator_eligible():
    cfg=_config()
    forecast=_forecast(fdr=True,q=.1)
    forecast.candidate.forecast.update(
        pricing_rule="rolling_hourly_first_ask",
        execution_mode="continuous_hourly_rolling_first_ask",
        rolling_first_ask=True,
        rolling_one_cycle_exact=True,
        rolling_production_eligible=True,
        rolling_repeat_cycles_modeled=False,
        current_target_has_confirmed_trade_support=True,
        absolute_confirmed_price_support_days=7,
        absolute_confirmed_price_support_required_days=5,
        capital_turns_per_day=1,
    )

    plan,_,rows=decide(_Session([forecast],cfg),[],10_000,10_000)

    assert plan and plan[0]["item"]==1
    assert not any("rolling first-ask" in reason
                   for reason in rows[0].forecast["allocation_checks"])
    assert plan[0]["forecast"]["capital_turns_per_day"]==1


def test_gross_shadow_reserves_state_reprice_deposit_cash():
    cfg=_config()
    forecast=_forecast(fdr=False)
    forecast.candidate.max_batches=1
    forecast.candidate.forecast.update(
        indivisible_lot=True,
        state_batches=4,
        mode_id="craft:1:test:p200:d8:n4",
        state_additional_reprice_deposit_cash=20,
    )

    rejected,_,_=decide(
        _Session([forecast],cfg),[],427,10_000,policy="gross"
    )
    spread,_,_=decide(
        _Session([forecast],cfg),[],428,10_000,policy="gross"
    )

    assert rejected==[]
    assert len(spread)==1
    assert spread[0]["cash_required"]==404
    assert spread[0]["relist_reserve"]==4
    assert spread[0]["additional_reprice_deposit_cash"]==20
    assert spread[0]["operational_reserve"]==24
    assert spread[0]["cash_required_with_relist_reserve"]==428


def test_gross_shadow_still_obeys_real_market_and_funding_checks():
    cfg=_config()

    unfunded=_Session([_forecast(fdr=False)],cfg)
    assert decide(unfunded,[],50,10_000,policy="gross")[0]==[]
    assert decide(unfunded,[],10_000,10_000,pending={1},policy="gross")[0]==[]

    bad_market=_Session([_forecast(fdr=False,market_rate_pnl=-1)],cfg)
    assert decide(bad_market,[],10_000,10_000,policy="gross")[0]==[]


def test_joint_price_lot_mode_is_scaled_and_matched_by_mode_id():
    cfg=_config()
    first=_forecast(fdr=False,q=.1)
    second=_forecast(fdr=False,q=.1)
    for target,robust,row in ((180,20,first),(160,35,second)):
        row.candidate.target=target
        row.candidate.max_batches=1
        row.candidate.robust_pnl=robust
        row.candidate.mean_pnl=robust+5
        row.candidate.forecast.update(
            indivisible_lot=True,
            state_batches=4,
            mode_id=f"craft:1:test:p{target}:d8:n4",
            ordinary_trial_id=f"p{target}:d8",
        )
    session=_Session([first,second],cfg)

    plan,_,rows=decide(session,[],10_000,10_000)

    assert len(plan)==1
    assert plan[0]["target"]==160
    assert plan[0]["batches"]==4
    assert plan[0]["cash_required"]==404
    assert len(rows)==1
    assert rows[0].forecast["mode_id"]==plan[0]["forecast"]["mode_id"]

