import numpy as np
import pytest

from wowquant.model import Candidate, allocate
from wowquant.store import config


INGREDIENT = 9000


def pooled_candidate(item, robust):
    forecast = {
        "mode_id": f"craft:{item}:two",
        "indivisible_lot": True,
        "state_batches": 2,
        "capital_turns_per_day": 1,
        "input_daily_batches_priced": 2,
        "input_curves": {
            INGREDIENT: {
                "method": "complete visible ask ladder",
                "capacity": 4,
                "levels": [[10, 2], [100, 2]],
            }
        },
        "cash_profit_if_sold": 150,
        "daily_mean_pnl": robust,
        "daily_robust_pnl": robust,
        "unweighted_mean_pnl": robust,
        "unweighted_robust_pnl": robust,
    }
    return Candidate(
        str(item), "craft", item, str(item), "test", "recipe", 1,
        {INGREDIENT: 1}, {INGREDIENT: 10}, {INGREDIENT: 4},
        10, 0, 200, 1, .1, 20, 1, 0, False, [],
        robust, robust, 10, -10, forecast=forecast,
    )


def allocation_config():
    cfg = config()
    cfg.update(
        equity_gold=1,
        liquid_gold=1,
        cash_reserve_fraction=0,
        max_item_equity_fraction=1,
        max_cluster_equity_fraction=1,
        max_trades=None,
        min_profit_gold=0,
        minimum_deployed_equity_fraction=0,
        minimum_daily_equity_turnover=0,
        joint_target_attainment=False,
        portfolio_objective="net_pnl",
        daily_volatility_target=None,
        execution_mode="continuous",
    )
    return cfg


def test_shared_two_tier_ladder_is_charged_once_at_exact_aggregate_spend():
    candidates = [pooled_candidate(1, 100), pooled_candidate(2, 100)]
    scenarios = np.tile([100., 100.], (100, 1))

    plan, risk = allocate(
        candidates, scenarios, np.zeros(100), [], allocation_config()
    )

    # Each standalone forecast replayed the 2 @ 10 cheap prefix.  Together
    # they require 4 units, whose exact current-curve spend is
    # 2*10 + 2*100 = 220, not 40.
    assert {row["item"] for row in plan} == {1, 2}
    assert sum(row["cash_required"] for row in plan) == pytest.approx(220)
    assert risk["cash_required_gold"] == pytest.approx(.022)
    assert risk["pooled_daily_input_cost_gold"] == pytest.approx(.022)
    assert risk["standalone_daily_input_cost_charged_gold"] == pytest.approx(.004)
    assert risk["shared_daily_input_cost_adjustment_gold"] == pytest.approx(.018)
    assert risk["robust_expected_new_pnl_gold"] == pytest.approx(.022)
    assert sum(row["expected_daily_pnl"] for row in plan) == pytest.approx(220)
    assert all(row["input_prices"][INGREDIENT] == 100 for row in plan)
    assert all(
        row["forecast"]["shared_input_total_cost_ceilings"][INGREDIENT] == 220
        for row in plan
    )


def test_exact_pooling_changes_false_alpha_pair_to_one_recipe():
    candidates = [pooled_candidate(1, 60), pooled_candidate(2, 60)]
    scenarios = np.tile([60., 60.], (100, 1))

    plan, risk = allocate(
        candidates, scenarios, np.zeros(100), [], allocation_config()
    )

    # Standalone economics claim 120 per recipe and would select both.  The
    # pair earns only 240 - 180 shared slippage = 60, so either single recipe
    # (120) dominates.  This guards against fixed-point repricing/cycling.
    assert len(plan) == 1
    assert plan[0]["expected_daily_pnl"] == pytest.approx(120)
    assert risk["robust_expected_new_pnl_gold"] == pytest.approx(.012)
    assert risk["shared_daily_input_cost_adjustment_gold"] == 0


def test_missing_shared_ladder_fails_closed_to_one_output_family():
    candidates = [pooled_candidate(1, 100), pooled_candidate(2, 100)]
    for row in candidates:
        row.forecast.pop("input_curves")
    scenarios = np.tile([100., 100.], (100, 1))

    plan, risk = allocate(
        candidates, scenarios, np.zeros(100), [], allocation_config()
    )

    assert len(plan) == 1
    assert risk["shared_input_exclusivity_fallback"] == [{
        "item": INGREDIENT,
        "reason": "missing shared ladder export",
        "outputs": [1, 2],
    }]


def test_turnover_capacity_excludes_jointly_negative_pooled_portfolio():
    candidates = [pooled_candidate(1, 40), pooled_candidate(2, 40)]
    scenarios = np.tile([40., 40.], (100, 1))

    plan, risk = allocate(
        candidates, scenarios, np.zeros(100), [], allocation_config()
    )

    # Each two-batch state is positive alone (80c). Together the exact 180c
    # shared-tier surcharge makes robust alpha -20c. Capacity must therefore
    # witness one state, not call the loss-making 220c pair supportable flow.
    assert len(plan) == 1
    assert risk["daily_capital_turnover_capacity"] == pytest.approx(.002)
    assert risk["daily_turnover_capacity_robust_pnl_gold"] == pytest.approx(.008)


def test_joint_attainment_cannot_buy_positive_total_but_negative_marginal_churn():
    candidates = [pooled_candidate(1, 60), pooled_candidate(2, 60)]
    scenarios = np.tile([60., 60.], (100, 1))
    cfg = allocation_config()
    cfg.update(
        portfolio_objective="net_sharpe",
        minimum_deployed_equity_fraction=1,
        minimum_daily_equity_turnover=3,
        joint_target_attainment=True,
    )

    plan, risk = allocate(candidates, scenarios, np.zeros(100), [], cfg)

    # The pair still has +60c exact pooled alpha, but removing either whole
    # two-batch ticket raises alpha from 60c to 120c. The former capacity and
    # joint-attainment MILPs could therefore force the second, loss-making
    # sleeve solely to report more deployment/turnover.
    assert len(plan) == 1
    assert risk["robust_expected_new_pnl_gold"] == pytest.approx(.012)
    assert risk["daily_capital_turnover_capacity"] == pytest.approx(.002)
    assert risk["daily_turnover_capacity_deployment_fraction"] == pytest.approx(.002)
    assert risk["daily_turnover_capacity_robust_pnl_gold"] == pytest.approx(.012)
    assert risk["joint_target_attainment"] == pytest.approx(.002 / 3)
    assert risk["joint_attainment_seed_deployment_fraction"] == pytest.approx(.002)
    assert risk["joint_attainment_seed_turnover_fraction"] == pytest.approx(.002)
    assert risk["daily_capital_turnover_effective_floor"] == pytest.approx(0.)
    assert risk["sharpe_indifference_fallback_active"] is True
    assert risk["sharpe_indifference_exact"] is True
    assert risk["minimum_selected_leave_one_ticket_out_robust_pnl_gold"] == pytest.approx(.012)
    assert risk["minimum_turnover_capacity_leave_one_ticket_out_robust_pnl_gold"] == pytest.approx(.012)
    assert risk["alpha_efficient_capacity_exact"] is True

