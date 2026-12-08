from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from wowquant.forecasts import Forecast
from wowquant.model import Candidate
from wowquant.report import tickets
from wowquant.tape import HOUR, Quote, Tape
from wowquant.working_inventory import WORKING_INVENTORY, attach_working_inventory


def fixture(p25=20):
    hour=7*24
    stamp=hour*HOUR+60
    ingredient=Quote(stamp,10,12,100,5,10,10)
    output=Quote(stamp,100,101,1000,50,100,100)
    tape=Tape({1:{hour:ingredient},2:{hour:output}},
              levels={(1,stamp):[(stamp,[(10,5,5),(12,95,10)])]})
    forecast_data={
        "model":"test-1",
        "ordinary_fdr_pass":True,
        "cash_profit_if_sold":84,
        "output_price_compatible_units_quantiles":{"p25":p25,"p50":40,"p75":80},
        "output_capacity_ceiling_units_per_day":40,
    }
    candidate=Candidate(
        "craft:2:r","craft",2,"Output","test","r",1,{1:1},{1:10},{1:100},
        10,1,99,.8,.1,10,20,.05,False,[],30,20,8,-20,8,forecast_data,
    )
    ordinary=Forecast(candidate,{day:30 for day in range(5)},-20)
    session=SimpleNamespace(
        forecasts=[ordinary],tape=tape,hour=hour,decision_time=stamp,
        cfg={"faction_cut":.05,"cold_start_daily_volatility":.2},
        price_forecast=lambda item:{"sigma":.1},
    )
    plan=[{"key":candidate.key,"strategy":"craft","item":2,"listing_hours":8,
           "batches":2,"inputs":{1:1},"cost":10,"mean_pnl":30,
           "robust_pnl":20,"stress_pnl":-20,
           "forecast":{**forecast_data,"ordinary_evidence_weight":.5,
                       "unweighted_robust_pnl":40}}]
    risk={
        "discretionary_idle_cash_gold":.10,
        "cash_required_gold":.0024,
        "new_deployed_capital_gold":.0022,
        "new_operating_funding_gold":.0024,
        "deployed_capital_gold":.0022,
        "capital_utilization_fraction":.0022,
        "capital_utilization_capacity":.0022,
        "capital_utilization_target":1.,
        "capital_utilization_target_met":False,
        "capital_utilization_target_feasible":False,
        "capital_utilization_shortfall_gold":.9978,
        "mandate_target_attainment":.0022,
        "cash_on_hand_after_deployment_gold":.10,
        "idle_cash_gold":.10,
        "planned_relist_reserve_gold":.0002,
        "total_relist_reserve_gold":.0002,
        "total_book_sd_gold":.001,
        "total_book_cvar95_gold":.002,
        "robust_expected_new_pnl_gold":.003,
        "daily_notional_turnover_gold":.005,
        "daily_capital_turnover_fraction":.005,
        "daily_model_sharpe":3.,
        "qualified_strategies":1,
    }
    return session,plan,risk


def diversified_fixture():
    session,plan,risk=fixture()
    stamp=session.decision_time
    hour=session.hour
    prices={
        1:{hour:Quote(stamp,10,12,100,5,10,10)},
        2:{hour:Quote(stamp,100,101,1000,50,100,100)},
        3:{hour:Quote(stamp,14,15,100,5,14,14)},
        4:{hour:Quote(stamp,120,121,1000,50,120,120)},
    }
    levels={
        (1,stamp):[(stamp,[(10,5,5),(12,95,10)])],
        (3,stamp):[(stamp,[(14,5,5),(15,95,10)])],
    }
    session.tape=Tape(prices,levels=levels)
    forecast_data={
        "model":"test-1",
        "ordinary_fdr_pass":False,
        "ordinary_fdr_q":.5,
        "ordinary_evidence_weight":.5,
        "cash_profit_if_sold":99,
        "output_price_compatible_units_quantiles":{"p25":20,"p50":40,"p75":80},
        "output_capacity_ceiling_units_per_day":40,
        "unweighted_robust_pnl":44,
    }
    candidate=Candidate(
        "craft:4:r2","craft",4,"Output Two","test","r2",1,{3:1},{3:14},{3:100},
        14,1,119,.8,.1,10,20,.05,False,[],32,22,8,-20,8,forecast_data,
    )
    session.forecasts.append(Forecast(candidate,{day:32 for day in range(5)},-20))
    plan.append({"key":candidate.key,"strategy":"craft","item":4,"listing_hours":8,
                 "batches":2,"inputs":{3:1},"cost":14,"mean_pnl":32,
                 "robust_pnl":22,"stress_pnl":-20,"forecast":forecast_data})
    risk.update(discretionary_idle_cash_gold=.30,
                cash_on_hand_after_deployment_gold=.30,idle_cash_gold=.30)
    return session,plan,risk


def test_working_inventory_uses_residual_ladder_and_idle_cash():
    session,plan,risk=fixture()
    augmented,updated=attach_working_inventory(session,plan,risk,1000,10000)

    assert len(augmented)==2
    buffer=augmented[-1]
    assert buffer["strategy"]==WORKING_INVENTORY
    assert buffer["batches"]>0
    assert buffer["cash_required"]<=1000
    assert buffer["relist_reserve"]==0
    assert buffer["forecast"]["ordinary_post_batches"]==2
    assert buffer["forecast"]["liquidation_days_p25"]>=buffer["forecast"]["liquidation_days_p50"]
    assert buffer["forecast"]["ordinary_evidence_weight"]==.5
    assert buffer["forecast"]["source_evidence_weighted_robust_pnl"]==20
    assert buffer["forecast"]["crash_horizon"]=="lower-quartile output-flow liquidation"
    expected_crash=1-(1-.04)**buffer["forecast"]["liquidation_days_p25"]
    assert buffer["forecast"]["cumulative_crash_probability"]==pytest.approx(expected_crash)
    # The combined cost ceiling includes the two immediate units before the
    # residual buffer, preventing both rows from reusing the cheap prefix.
    assert buffer["forecast"]["shared_input_total_cost_ceilings"][1] \
           > buffer["forecast"]["input_total_costs"][1]
    assert buffer["forecast"]["ordinary_input_prefix_units"][1]==2
    assert updated["working_inventory_research_funding_gold"] \
           ==pytest.approx(buffer["cash_required"]/10000)
    official=(
        "cash_required_gold","new_deployed_capital_gold",
        "new_operating_funding_gold","deployed_capital_gold",
        "capital_utilization_fraction","capital_utilization_capacity",
        "capital_utilization_target_met","capital_utilization_target_feasible",
        "capital_utilization_shortfall_gold","mandate_target_attainment",
        "cash_on_hand_after_deployment_gold","idle_cash_gold",
        "discretionary_idle_cash_gold","robust_expected_new_pnl_gold",
        "daily_notional_turnover_gold","daily_capital_turnover_fraction",
        "total_book_sd_gold","total_book_cvar95_gold","daily_model_sharpe",
        "qualified_strategies",
    )
    assert {key:updated[key] for key in official}=={key:risk[key] for key in official}
    assert updated["working_inventory_research_amortized_robust_pnl_gold"] \
           ==pytest.approx(buffer["expected_daily_pnl"]/10000)
    assert updated["working_inventory_in_official_daily_alpha"] is False
    assert updated["working_inventory_in_official_daily_turnover"] is False
    assert updated["working_inventory_in_official_deployment"] is False
    assert "working_inventory_funding_gold" not in updated


def test_working_inventory_starts_after_full_daily_ordinary_input_prefix():
    session,plan,risk=fixture()
    # The opening ticket is two batches, but its intraday replenishment policy
    # already reserves/prices five daily input batches. The buffer must begin
    # after all five cheap units rather than reuse the remaining three.
    plan[0]["forecast"]["input_daily_batches_priced"]=5

    augmented,_=attach_working_inventory(session,plan,risk,1000,10000)

    buffer=augmented[-1]
    assert buffer["strategy"]==WORKING_INVENTORY
    assert buffer["input_prices"][1]==12


def test_zero_lower_quartile_flow_cannot_support_a_persistent_buffer():
    session,plan,risk=fixture(p25=0)
    assert attach_working_inventory(session,plan,risk,1000,10000)==(plan,risk)


def test_buffer_can_use_future_duration_different_from_ordinary_ticket():
    session,plan,risk=fixture()
    original=session.forecasts[0].candidate
    plan[0]["listing_hours"]=2
    two_hour=replace(
        original,listing_hours=2,mean_pnl=4,robust_pnl=2,
        forecast={**original.forecast,
                  "ordinary_evidence_weight":.5,
                  "unweighted_robust_pnl":4,
                  "output_price_compatible_units_quantiles":{
                      "p25":0,"p50":40,"p75":80,
                  }},
    )
    twenty_four=replace(
        original,listing_hours=24,mean_pnl=40,robust_pnl=30,
        forecast={**original.forecast,
                  "ordinary_evidence_weight":.5,
                  "unweighted_robust_pnl":60,
                  "output_price_compatible_units_quantiles":{
                      "p25":20,"p50":40,"p75":80,
                  }},
    )
    session.forecasts=[
        Forecast(two_hour,{day:4 for day in range(5)},-20),
        Forecast(twenty_four,{day:40 for day in range(5)},-20),
    ]
    sources=[]
    for candidate in (two_hour,twenty_four):
        source=asdict(candidate)
        source.update(ordinary_post_batches=2,ordinary_post_units=2,
                      ordinary_post_listing_hours=2,batches=2)
        sources.append(source)
    risk["_working_inventory_sources"]=sources

    augmented,updated=attach_working_inventory(session,plan,risk,1000,10000)
    buffer=next(row for row in augmented if row["strategy"]==WORKING_INVENTORY)

    assert buffer["listing_hours"]==24
    assert buffer["forecast"]["source_listing_hours"]==24
    assert buffer["forecast"]["ordinary_post_listing_hours"]==2
    assert buffer["forecast"]["ordinary_post_batches"]==2
    assert "_working_inventory_sources" not in updated
    buffer.update(input_names={1:"Input"},blockers=[],status="READY_FOR_MANUAL_REVIEW",
                  execution_status="READY")
    ticket="\n".join(tickets([buffer],lambda _:"now"))
    assert "2h live ticket" in ticket
    assert "liquidation forecast uses 24h listings" in ticket


def test_ticket_explicitly_holds_raw_buffer_instead_of_posting_it():
    session,plan,risk=fixture()
    buffer=attach_working_inventory(session,plan,risk,1000,10000)[0][-1]
    buffer.update(input_names={1:"Input"},blockers=[],status="READY_FOR_MANUAL_REVIEW",
                  execution_status="READY")
    text="\n".join(tickets([buffer],lambda _:"now"))

    assert "Research only: do not buy these materials" in text
    assert "excluded from executable deployment" in text
    assert "inventory warehousing" in text
    assert "lower-quartile-flow liquidation" in text


def test_independent_buffers_stack_and_each_source_is_selected_once():
    session,plan,risk=diversified_fixture()
    augmented,updated=attach_working_inventory(session,plan,risk,3000,5000)
    buffers=[row for row in augmented if row["strategy"]==WORKING_INVENTORY]

    assert len(buffers)==2
    assert len({row["forecast"]["source_forecast_key"] for row in buffers})==2
    assert updated["working_inventory_research_buffer_count"]==2
    assert updated["working_inventory_research_funding_gold"]==pytest.approx(
        sum(row["cash_required"] for row in buffers)/10000
    )
    assert updated["working_inventory_research_robust_eventual_pnl_gold"]==pytest.approx(
        sum(row["forecast"]["robust_eventual_pnl_total"] for row in buffers)/10000
    )
    assert updated["working_inventory_research_concentration"]["selected_buffers"]==2
    assert not updated["working_inventory_research_concentration"]["unavoidable_single_opportunity"]
