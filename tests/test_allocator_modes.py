from copy import deepcopy

import numpy as np
import pytest

from wowquant.model import Candidate, allocate
from wowquant.store import config


def candidate(item, cost=100, ingredient=90, robust=25, turns=1):
    row=Candidate(
        str(item), "craft", item, str(item), "test", "recipe", 1,
        {ingredient:2}, {ingredient:50}, {ingredient:1000},
        cost, 10, 200, .8, .2, 14, 1, .05, False, [],
        robust+5, robust, 10, -20,
    )
    row.forecast={
        "capital_turns_per_day":turns,
        "daily_input_caps":{ingredient:1000},
    }
    return row


def sizing_config(**updates):
    cfg=config()
    cfg.update(
        equity_gold=1,
        liquid_gold=1,
        cash_reserve_fraction=0,
        relist_reserve_cycles=0,
        max_item_equity_fraction=1,
        max_cluster_equity_fraction=1,
        min_profit_gold=0,
        minimum_deployed_equity_fraction=0,
        minimum_daily_equity_turnover=0,
        portfolio_target_role="mandate",
        portfolio_objective="net_pnl",
        daily_volatility_target=None,
        max_trades=None,
        session_minutes=None,
    )
    cfg.update(updates)
    return cfg


def test_indivisible_frontier_state_scales_every_optimizer_quantity():
    row=candidate(1,turns=2)
    row.forecast.update(indivisible_lot=True,state_batches=4,mode_id="p180-h8-n4")
    scenarios=np.array([[20.],[25.],[30.],[35.]])

    plan,risk=allocate([row],scenarios,np.zeros(4),[],sizing_config())

    assert len(plan)==1
    assert plan[0]["allocation_decisions"]==1
    assert plan[0]["batches"]==4
    assert plan[0]["quantity"]==4
    assert plan[0]["cash_required"]==440
    assert plan[0]["expected_daily_pnl"]==200
    assert risk["daily_capital_turnover_fraction"]==pytest.approx(.088)
    assert risk["daily_input_demand"]==[
        {"item":90,"units":16.,"capacity":1000.,"utilization":.016}
    ]


def test_indivisible_states_share_daily_ingredient_capacity_exactly():
    first=candidate(1,ingredient=90,turns=2)
    second=candidate(2,ingredient=90,turns=2)
    for row in (first,second):
        row.input_caps={90:10}
        row.forecast.update(
            indivisible_lot=True,
            state_batches=2,
            daily_input_caps={90:10},
        )
    scenarios=np.array([[30.,25.],[25.,20.],[35.,30.],[20.,15.]])

    plan,risk=allocate([first,second],scenarios,np.zeros(4),[],sizing_config())

    assert len(plan)==1
    assert plan[0]["batches"]==2
    assert risk["daily_input_demand"]==[
        {"item":90,"units":8.,"capacity":10.,"utilization":.8}
    ]


def test_indivisible_state_uses_integer_daily_throughput_already_priced():
    row=candidate(1,ingredient=90,turns=3.66)
    row.forecast.update(
        indivisible_lot=True,
        state_batches=46,
        input_daily_batches_priced=173,
        mode_id="p180-h8-n46",
    )
    scenarios=np.array([[20.],[25.],[30.],[35.]])

    row.input_caps={90:340}
    row.forecast["daily_input_caps"]={90:340}
    blocked,_=allocate([row],scenarios,np.zeros(4),[],sizing_config())
    assert blocked==[]

    row.input_caps={90:400}
    row.forecast["daily_input_caps"]={90:400}
    plan,risk=allocate([row],scenarios,np.zeros(4),[],sizing_config())

    assert plan and plan[0]["batches"]==46
    assert risk["daily_input_demand"]==[
        {"item":90,"units":346.,"capacity":400.,"utilization":.865}
    ]


def test_balanced_attainment_chooses_joint_deployment_turnover_frontier():
    # These are mutually exclusive modes of one output. Deployment-first picks
    # slow (80% deployed, 0.8x turnover); turnover-first picks fast (30%, 1.5x).
    # The middle mode provides the largest common fraction of the actual
    # mandates: min(0.60/1.00, 1.20/3.00) = 0.40.
    slow=candidate(1,cost=7990,ingredient=90,turns=1,robust=200)
    middle=candidate(1,cost=5990,ingredient=90,turns=2,robust=180)
    fast=candidate(1,cost=2990,ingredient=90,turns=5,robust=100)
    for hours,row in zip((24,8,2),(slow,middle,fast),strict=True):
        row.listing_hours=hours
        row.input_caps={90:1000}
        row.forecast["daily_input_caps"]={90:1000}
    # Slow is the exact maximum-Sharpe point. Middle has a positive lower
    # confidence bound of its own and has better joint mandate attainment;
    # fast fails its own positive-LCB eligibility test.
    scenarios=np.array([
        [0.,0.,0.],
        [200.,400.,1000.],
        [0.,0.,0.],
        [200.,400.,1000.],
    ])
    cfg=sizing_config(
        portfolio_objective="net_sharpe",
        minimum_deployed_equity_fraction=1,
        minimum_daily_equity_turnover=3,
        joint_target_attainment=True,
    )

    plan,risk=allocate([slow,middle,fast],scenarios,np.zeros(4),[],cfg)

    assert len(plan)==1
    assert plan[0]["listing_hours"]==8
    assert risk["capital_utilization_capacity"]==pytest.approx(.8)
    assert risk["daily_capital_turnover_capacity"]==pytest.approx(1.5)
    assert risk["capital_utilization_effective_goal"]==pytest.approx(1.)
    assert risk["daily_capital_turnover_effective_goal"]==pytest.approx(3.)
    assert risk["joint_target_attainment"]==pytest.approx(.4)
    assert risk["mandate_target_attainment"]==pytest.approx(.4)
    assert risk["joint_attainment_seed_deployment_fraction"]==pytest.approx(.6)
    assert risk["joint_attainment_seed_turnover_fraction"]==pytest.approx(1.2)
    assert risk["capital_utilization_effective_floor"]==pytest.approx(0.)
    assert risk["daily_capital_turnover_effective_floor"]==pytest.approx(0.)
    assert risk["joint_target_feasible"] is False
    assert risk["sharpe_indifference_fallback_active"] is True
    assert risk["sharpe_indifference_exact"] is True
    assert risk["maximum_sharpe_capital_utilization_fraction"]==pytest.approx(.8)
    assert risk["maximum_sharpe_daily_capital_turnover_fraction"]==pytest.approx(.8)
    assert risk["maximum_modeled_sharpe_effective_days"]==14
    assert risk["maximum_modeled_sharpe_standard_error"]==pytest.approx(
        np.sqrt((1+.5*risk["maximum_modeled_sharpe"]**2)/13)
    )
    assert risk["maximum_modeled_sharpe_one_se_lower_bound"]==pytest.approx(
        risk["maximum_modeled_sharpe"]
        -risk["maximum_modeled_sharpe_standard_error"]
    )
    assert risk["daily_model_sharpe"]<risk["maximum_modeled_sharpe"]
    assert risk["selected_modeled_sharpe_effective_days"]==14
    assert risk["selected_modeled_sharpe_standard_error"]==pytest.approx(
        np.sqrt((1+.5*risk["daily_model_sharpe"]**2)/13)
    )
    assert risk["selected_modeled_sharpe_one_se_lower_bound"]==pytest.approx(
        risk["daily_model_sharpe"]
        -risk["selected_modeled_sharpe_standard_error"]
    )
    assert risk["selected_modeled_sharpe_one_se_lower_bound_positive"] is True
    assert risk["sharpe_indifference_selected_joint_attainment"]==pytest.approx(.4)


def test_diagnostic_targets_select_maximum_modeled_sharpe_without_floors():
    slow=candidate(1,cost=7990,ingredient=90,turns=1,robust=200)
    middle=candidate(1,cost=5990,ingredient=90,turns=2,robust=180)
    fast=candidate(1,cost=2990,ingredient=90,turns=5,robust=100)
    for hours,row in zip((24,8,2),(slow,middle,fast),strict=True):
        row.listing_hours=hours
        row.input_caps={90:1000}
        row.forecast["daily_input_caps"]={90:1000}
    scenarios=np.array([
        [0.,0.,0.],
        [200.,400.,1000.],
        [0.,0.,0.],
        [200.,400.,1000.],
    ])
    cfg=sizing_config(
        portfolio_objective="net_sharpe",
        portfolio_target_role="diagnostic",
        minimum_deployed_equity_fraction=1,
        minimum_daily_equity_turnover=3,
        joint_target_attainment=True,
    )

    plan,risk=allocate([slow,middle,fast],scenarios,np.zeros(4),[],cfg)

    assert plan[0]["listing_hours"]==24
    assert risk["daily_model_sharpe"]==pytest.approx(
        risk["maximum_modeled_sharpe"]
    )
    assert risk["capital_utilization_target"]==pytest.approx(1.)
    assert risk["daily_capital_turnover_target"]==pytest.approx(3.)
    assert risk["capital_utilization_effective_goal"]==pytest.approx(0.)
    assert risk["daily_capital_turnover_effective_goal"]==pytest.approx(0.)
    assert risk["capital_utilization_effective_floor"]==pytest.approx(0.)
    assert risk["daily_capital_turnover_effective_floor"]==pytest.approx(0.)
    assert risk["portfolio_target_role"]=="diagnostic"
    assert risk["portfolio_targets_are_diagnostic"] is True
    assert risk["mandate_selectors_skipped"] is True
    assert risk["deployment_floor_is_selection_gate"] is False
    assert risk["turnover_floor_is_selection_gate"] is False
    assert risk["sharpe_indifference_fallback_active"] is False


def test_default_and_explicit_mandate_plan_and_risk_are_identical():
    rows=[candidate(1,cost=7990,ingredient=90,turns=1,robust=200),
          candidate(1,cost=5990,ingredient=90,turns=2,robust=180),
          candidate(1,cost=2990,ingredient=90,turns=5,robust=100)]
    for hours,row in zip((24,8,2),rows,strict=True):
        row.listing_hours=hours
        row.input_caps={90:1000}
        row.forecast["daily_input_caps"]={90:1000}
    scenarios=np.array([
        [0.,0.,0.],
        [200.,400.,1000.],
        [0.,0.,0.],
        [200.,400.,1000.],
    ])
    implicit=sizing_config(
        portfolio_objective="net_sharpe",
        minimum_deployed_equity_fraction=1,
        minimum_daily_equity_turnover=3,
        joint_target_attainment=True,
    )
    implicit.pop("portfolio_target_role",None)
    explicit={**implicit,"portfolio_target_role":"mandate"}

    implicit_result=allocate(
        deepcopy(rows),scenarios.copy(),np.zeros(4),[],implicit
    )
    explicit_result=allocate(
        deepcopy(rows),scenarios.copy(),np.zeros(4),[],explicit
    )

    assert implicit_result==explicit_result
    assert "portfolio_target_role" not in implicit_result[1]


def test_allocator_rejects_invalid_portfolio_target_role():
    row=candidate(1)
    with pytest.raises(ValueError,match="portfolio_target_role"):
        allocate(
            [row],np.array([[20.],[25.],[30.],[35.]]),np.zeros(4),[],
            sizing_config(portfolio_target_role="turnover_gate"),
        )


def test_sharpe_fallback_uses_selected_books_own_positive_lcb():
    slow=candidate(1,cost=7990,ingredient=90,turns=1,robust=200)
    middle=candidate(1,cost=5990,ingredient=90,turns=2,robust=180)
    fast=candidate(1,cost=2990,ingredient=90,turns=5,robust=100)
    for hours,row in zip((24,8,2),(slow,middle,fast),strict=True):
        row.listing_hours=hours
        row.input_caps={90:1000}
        row.forecast["daily_input_caps"]={90:1000}
    scenarios=np.array([
        [200.,180.,100.],
        [210.,170.,110.],
        [190.,190.,90.],
        [205.,175.,105.],
    ])
    cfg=sizing_config(
        portfolio_objective="net_sharpe",
        minimum_deployed_equity_fraction=1,
        minimum_daily_equity_turnover=3,
        joint_target_attainment=True,
    )

    plan,risk=allocate([slow,middle,fast],scenarios,np.zeros(4),[],cfg)

    # Middle is the exact 40% max-min mandate-capacity witness. It is far below
    # the tiny maximum-Sharpe point's one-SE lower bound, but its own lower
    # bound is positive. Benchmark-relative eligibility would incorrectly
    # choose fast and strand supported deployment/turnover.
    assert plan[0]["listing_hours"]==8
    assert risk["joint_target_attainment"]==pytest.approx(.4)
    assert risk["mandate_target_attainment"]==pytest.approx(.4)
    assert risk["sharpe_indifference_selected_joint_attainment"]==pytest.approx(.4)
    assert risk["daily_model_sharpe"]<risk["maximum_modeled_sharpe"]
    assert risk["selected_sharpe_within_one_standard_error"] is False
    assert risk["selected_modeled_sharpe_one_se_lower_bound"]>0
    assert risk["selected_modeled_sharpe_one_se_lower_bound_positive"] is True
    assert risk["capital_utilization_effective_floor"]==pytest.approx(0.)
    assert risk["daily_capital_turnover_effective_floor"]==pytest.approx(0.)


def test_sharpe_fallback_rejects_max_attainment_with_nonpositive_own_lcb():
    slow=candidate(1,cost=7990,ingredient=90,turns=1,robust=200)
    middle=candidate(1,cost=5990,ingredient=90,turns=2,robust=180)
    fast=candidate(1,cost=2990,ingredient=90,turns=5,robust=100)
    for hours,row in zip((24,8,2),(slow,middle,fast),strict=True):
        row.listing_hours=hours
        row.input_caps={90:1000}
        row.forecast["daily_input_caps"]={90:1000}
    scenarios=np.array([
        [190.,-10000.,90.],
        [210.,10000.,110.],
        [195.,-10000.,95.],
        [205.,10000.,105.],
    ])
    cfg=sizing_config(
        portfolio_objective="net_sharpe",
        minimum_deployed_equity_fraction=1,
        minimum_daily_equity_turnover=3,
        joint_target_attainment=True,
    )

    plan,risk=allocate([slow,middle,fast],scenarios,np.zeros(4),[],cfg)

    assert plan[0]["listing_hours"]==2
    assert risk["joint_attainment_seed_score"]==pytest.approx(.4)
    assert risk["joint_target_attainment"]==pytest.approx(.3)
    assert risk["mandate_target_attainment"]==pytest.approx(.3)
    assert risk["sharpe_indifference_selected_joint_attainment"]==pytest.approx(.3)
    assert risk["selected_modeled_sharpe_one_se_lower_bound"]>0


def test_oversized_universe_selects_positive_lcb_joint_milp_seed():
    slow=candidate(1,cost=7990,ingredient=90,turns=1,robust=200)
    middle=candidate(1,cost=5990,ingredient=90,turns=2,robust=180)
    fast=candidate(1,cost=2990,ingredient=90,turns=5,robust=100)
    for hours,row in zip((24,8,2),(slow,middle,fast),strict=True):
        row.listing_hours=hours
        row.input_caps={90:1000}
        row.forecast["daily_input_caps"]={90:1000}
    scenarios=np.array([
        [0.,0.,0.],
        [200.,400.,1000.],
        [0.,0.,0.],
        [200.,400.,1000.],
    ])
    cfg=sizing_config(
        portfolio_objective="net_sharpe",
        minimum_deployed_equity_fraction=1,
        minimum_daily_equity_turnover=3,
        joint_target_attainment=True,
        exact_grouped_state_limit=3,
    )

    plan,risk=allocate([slow,middle,fast],scenarios,np.zeros(4),[],cfg)

    assert risk["alpha_efficient_grouped_state_count"]==4
    assert risk["alpha_efficient_capacity_exact"] is False
    assert risk["sharpe_indifference_exact"] is False
    assert risk["sharpe_indifference_selection_source"]=="joint_attainment_milp_seed"
    # A valid seed is no longer returned before the documented lexicographic
    # tie-break is attempted. Same-attainment alternatives are proposed by
    # deterministic MILPs and exactly revalidated; this fixture correctly
    # retains the seed after one such floor evaluation.
    assert risk["sharpe_indifference_attainment_floor_evaluations"]==1
    assert risk["sharpe_indifference_attainment_floor_search_points"]==[
        pytest.approx(risk["joint_attainment_seed_score"])
    ]
    assert plan[0]["listing_hours"]==8
    assert risk["sharpe_indifference_selected_joint_attainment"]==pytest.approx(.4)
    assert risk["selected_modeled_sharpe_one_se_lower_bound"]>0
    assert "feasible lower bound" in risk["sharpe_indifference_method"]
    assert "maximum-Sharpe is diagnostic only" in risk["sharpe_indifference_method"]


def test_oversized_universe_descends_when_joint_seed_lcb_is_negative():
    slow=candidate(1,cost=7990,ingredient=90,turns=1,robust=200)
    middle=candidate(1,cost=5990,ingredient=90,turns=2,robust=180)
    fast=candidate(1,cost=2990,ingredient=90,turns=5,robust=100)
    for hours,row in zip((24,8,2),(slow,middle,fast),strict=True):
        row.listing_hours=hours
        row.input_caps={90:1000}
        row.forecast["daily_input_caps"]={90:1000}
    scenarios=np.array([
        [190.,-10000.,90.],
        [210.,10000.,110.],
        [195.,-10000.,95.],
        [205.,10000.,105.],
    ])
    cfg=sizing_config(
        portfolio_objective="net_sharpe",
        minimum_deployed_equity_fraction=1,
        minimum_daily_equity_turnover=3,
        joint_target_attainment=True,
        exact_grouped_state_limit=3,
    )

    plan,risk=allocate([slow,middle,fast],scenarios,np.zeros(4),[],cfg)

    assert risk["alpha_efficient_grouped_state_count"]==4
    assert risk["alpha_efficient_capacity_exact"] is False
    assert risk["joint_attainment_seed_score"]==pytest.approx(.4)
    assert risk["joint_target_attainment"]==pytest.approx(.3)
    assert risk["sharpe_indifference_exact"] is False
    assert risk["sharpe_indifference_selection_source"]==(
        "descending_attainment_floor_milp"
    )
    assert plan[0]["listing_hours"]==2
    assert risk["sharpe_indifference_selected_joint_attainment"]==pytest.approx(.3)
    assert risk["selected_modeled_sharpe_one_se_lower_bound"]>0
    assert risk["capital_utilization_effective_floor"]==pytest.approx(0.)
    assert risk["daily_capital_turnover_effective_floor"]==pytest.approx(0.)
    assert "feasible lower-bound heuristic" in risk["sharpe_indifference_method"]


def test_sharpe_allocator_keeps_hard_mandate_floors_when_jointly_feasible():
    slow=candidate(1,cost=7990,ingredient=90,turns=1,robust=200)
    middle=candidate(1,cost=5990,ingredient=90,turns=2,robust=180)
    fast=candidate(1,cost=2990,ingredient=90,turns=5,robust=100)
    for hours,row in zip((24,8,2),(slow,middle,fast),strict=True):
        row.listing_hours=hours
        row.input_caps={90:1000}
        row.forecast["daily_input_caps"]={90:1000}
    scenarios=np.array([
        [0.,0.,0.],
        [200.,400.,1000.],
        [0.,0.,0.],
        [200.,400.,1000.],
    ])
    cfg=sizing_config(
        portfolio_objective="net_sharpe",
        minimum_deployed_equity_fraction=.6,
        minimum_daily_equity_turnover=1.2,
        joint_target_attainment=True,
    )

    plan,risk=allocate([slow,middle,fast],scenarios,np.zeros(4),[],cfg)

    assert plan[0]["listing_hours"]==8
    assert risk["joint_target_feasible"] is True
    assert risk["sharpe_indifference_fallback_active"] is False
    assert risk["capital_utilization_effective_floor"]==pytest.approx(.6)
    assert risk["daily_capital_turnover_effective_floor"]==pytest.approx(1.2)


def test_indivisible_sharpe_search_matches_exact_multi_ticket_subset():
    rows=[candidate(item,ingredient=90+item) for item in (1,2,3)]
    for row in rows:
        row.forecast.update(
            indivisible_lot=True,
            state_batches=1,
            mode_id=f"item-{row.item}-state",
        )
    # Items one and two diversify each other. Item three is a much larger,
    # positively correlated version of item one. Maximum return buys all
    # three and the best single ticket misses the diversified {1,2} optimum.
    scenarios=np.array([
        [0.,0.,-90.],
        [20.,0.,110.],
        [0.,20.,-90.],
        [20.,20.,110.],
    ])
    cfg=sizing_config(portfolio_objective="net_sharpe")

    plan,risk=allocate(rows,scenarios,np.zeros(4),[],cfg)

    brute=[]
    for mask in range(1,1<<len(rows)):
        indices=[index for index in range(len(rows)) if mask&(1<<index)]
        pnl=scenarios[:,indices].sum(axis=1)
        brute.append((sum(rows[index].robust_pnl for index in indices)
                      /np.std(pnl,ddof=1),{rows[index].item for index in indices}))
    exact_score,exact_items=max(brute,key=lambda pair:pair[0])
    assert exact_items=={1,2}
    assert {row["item"] for row in plan}==exact_items
    assert risk["daily_model_sharpe"]==pytest.approx(exact_score)


def test_legacy_multi_quantity_mode_is_one_leave_one_out_sleeve():
    row=candidate(1,robust=25)
    row.max_batches=5
    scenarios=np.array([[20.],[25.],[30.],[35.]])

    plan,risk=allocate([row],scenarios,np.zeros(4),[],sizing_config())

    assert len(plan)==1
    assert plan[0]["batches"]==5
    assert plan[0]["leave_one_ticket_out_robust_pnl"]==pytest.approx(125)
    assert risk["minimum_selected_leave_one_ticket_out_robust_pnl_gold"]==pytest.approx(.0125)
    assert risk["alpha_efficient_grouped_state_count"]==6
    assert risk["alpha_efficient_capacity_exact"] is True


def test_large_legacy_quantity_universe_discloses_safe_capacity_lower_bound():
    row=candidate(1,robust=25)
    row.max_batches=200_000
    scenarios=np.array([[20.],[25.],[30.],[35.]])

    plan,risk=allocate(
        [row],scenarios,np.zeros(4),[],
        sizing_config(exact_grouped_state_limit=200_000),
    )

    assert len(plan)==1
    assert plan[0]["batches"]==90
    assert risk["alpha_efficient_grouped_state_count"]==200_001
    assert risk["alpha_efficient_capacity_exact"] is False
    assert risk["capital_utilization_capacity_is_lower_bound"] is True
    assert risk["daily_capital_turnover_capacity_is_lower_bound"] is True
    assert (risk["capital_utilization_capacity"]+1e-12
            >=risk["capital_utilization_fraction"])
    assert (risk["daily_capital_turnover_capacity"]+1e-12
            >=risk["daily_capital_turnover_fraction"])
    assert risk["capacity_normalized_deployment_fraction"]<=1+1e-12
    assert risk["capacity_normalized_turnover_fraction"]<=1+1e-12
    assert risk["modeled_ratio_band_selection_adjusted"] is False
    assert risk["prospective_validated"] is False
    assert "feasible lower bound" in risk["alpha_efficient_capacity_method"]

