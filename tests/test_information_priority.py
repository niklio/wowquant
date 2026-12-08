import copy

import pytest

from wowquant.information_priority import (
    acquisition_information_metrics,
    build_information_priority_queue,
    known_probe_information_metrics,
)


def _known(item, *, days=10, sure=0., funding=10_000, rate=.5, gain=10_000):
    return {
        "item":item,"name":f"Known {item}","recipe":f"r-{item}",
        "complete_confirmed_days":days,"confirmed_sure_units":sure,
        "funding_required_copper":funding,"profiteer_sell_rate":rate,
        "full_sale_net_gain_copper":gain,"guaranteed_downside_copper":funding,
        "listing_hours":24,"ingredients":[{"item":90,"quantity":1}],
    }


def _acquisition(item, *, q=.10675190698970217, turnover=8.5339,
                 robust=.4466915927500352):
    return {
        "item":item,"name":f"Unknown {item}","spell":f"s-{item}",
        "inputs":{"91":3},"acquisition_fdr_q":q,
        "acquisition_fdr_level":.1,"acquisition_fdr_pass":False,
        "market_daily_turnover_gold":turnover,
        "market_robust_daily_pnl_gold":robust,
        "operational_daily_turnover_gold":None,
        "operational_robust_daily_pnl_gold":None,
        "blockers":["unknown_recipe","learning_cost_missing"],
    }


def test_known_probe_score_is_one_lot_not_inferred_faction_capacity():
    metrics=known_probe_information_metrics(_known(1))

    assert metrics["turnover_information_opportunity_gold_per_day"]==1.
    assert metrics["evidence_resolution_weight_proxy"]==.5
    assert metrics["marginal_turnover_information_gain_proxy_gold_per_day"]==.5
    assert metrics["edge_quality_proxy"]==.5
    assert metrics["marginal_information_priority_score"]==.75
    assert metrics["score_is_expected_turnover_forecast"] is False
    assert known_probe_information_metrics(_known(2,days=8)) is None
    assert known_probe_information_metrics(_known(3,days=15)) is None
    assert known_probe_information_metrics(_known(4,sure=1)) is None


def test_savory_like_near_fdr_row_gets_disclosed_threshold_proxy():
    row=_acquisition(250068)

    metrics=acquisition_information_metrics(row)

    proximity=.1/row["acquisition_fdr_q"]
    assert metrics["turnover_information_opportunity_gold_per_day"]==8.5339
    assert metrics["evidence_resolution_weight_proxy"]==pytest.approx(proximity)
    assert metrics["marginal_turnover_information_gain_proxy_gold_per_day"] == pytest.approx(
        8.5339*proximity
    )
    assert metrics["turnover_information_opportunity_source"] == (
        "market turnover upper bound"
    )
    assert metrics["score_is_production_capacity"] is False
    assert acquisition_information_metrics(_acquisition(2,q=.1)) is None
    assert acquisition_information_metrics(_acquisition(3,q=.126)) is None


def test_cross_sleeve_queue_is_bounded_deterministic_and_nonmutating():
    known=[_known(item,funding=10_000+item,rate=.3+.01*item)
           for item in range(1,7)]
    acquisition=[_acquisition(100+item,q=.101+item*.001,
                              turnover=10-item)
                 for item in range(6)]
    live=[{
        **row,"execution_status":(
            "READY_FOR_MANUAL_EXPERIMENT" if row["item"]==6 else "BLOCKED"
        ),
        "blockers":([] if row["item"]==6 else ["refresh complete book"]),
    } for row in known]
    original=copy.deepcopy((known,acquisition,live))
    risk={
        "daily_capital_turnover_fraction":1.25,
        "daily_capital_turnover_target":3.,
        "daily_notional_turnover_gold":40.,
    }

    result=build_information_priority_queue(
        known,acquisition,known_live=live,production_risk=risk,
        production_report_ts=123,queue_limit=5,known_limit=2,
        acquisition_limit=4,
    )

    assert len(result["queue"])==5
    assert sum(row["sleeve"]=="known_zero_confirmed_flow"
               for row in result["queue"])<=2
    assert sum(row["sleeve"]=="near_fdr_recipe_acquisition"
               for row in result["queue"])<=4
    assert [row["priority_rank"] for row in result["queue"]]==list(range(1,6))
    assert result["production_turnover_gap_gold_per_day"]==56.
    assert result["production_eligibility_modified"] is False
    assert result["production_fdr_universe_modified"] is False
    assert all(not row["capital_execution_authorized"]
               for row in result["queue"]
               if row["sleeve"]=="near_fdr_recipe_acquisition")
    assert (known,acquisition,live)==original


def test_ready_known_probe_remains_manual_experiment_not_production_trade():
    row=_known(7)
    live={**row,"execution_status":"READY_FOR_MANUAL_EXPERIMENT",
          "blockers":[]}

    result=build_information_priority_queue(
        [row],[],known_live=[live],queue_limit=1,known_limit=1,
    )

    selected=result["queue"][0]
    assert selected["capital_probe_ready"] is True
    assert selected["manual_experiment_ready"] is True
    assert selected["production_execution_authorized"] is False
    assert selected["capital_execution_authorized"] is False
    assert selected["next_action"].startswith("post and track one minimal")
    assert result["research_only"] is True
