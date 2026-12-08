"""Tests for causal 4-hour regret forecasting, price anchoring, and portfolio constraints."""

import numpy as np

from wowquant.forecasts import pareto_lot_indices
from wowquant.model import Candidate, allocate
from wowquant.regret import (
    HOUR,
    evaluate_4h_regret_metrics,
    portfolio_regret_summary,
    recent_confirmed_trade_median,
    simulate_horizon_liquidation_outcome,
)
from wowquant.tape import Quote, Tape


def _make_tape(item, quotes_by_hour):
    return Tape({item: quotes_by_hour})


def test_recent_confirmed_trade_median_is_causal_and_volume_weighted():
    base_h = 500000
    quotes = {
        base_h - 2: Quote(ts=(base_h - 2) * HOUR, ask=250, second=255, listed=100, depth=20,
                          sure=100, low_trade=240, sure_trades=((240, 80), (260, 20))),
        base_h - 1: Quote(ts=(base_h - 1) * HOUR, ask=350, second=355, listed=100, depth=20,
                          sure=20, low_trade=245, sure_trades=((245, 20),)),
        # Future hour after decision_hour must be ignored!
        base_h + 1: Quote(ts=(base_h + 1) * HOUR, ask=500, second=510, listed=100, depth=20,
                          sure=500, low_trade=500, sure_trades=((500, 500),)),
    }
    tape = _make_tape(7964, quotes)
    # Total volume in <= base_h: 80@240, 20@245, 20@260 -> 120 total, median at 60th unit = 240.
    assert recent_confirmed_trade_median(tape, 7964, base_h, lookback_hours=24) == 240


def test_staged_posting_and_rolling_reprice_reduce_4h_regret():
    base_h = 500000
    t0 = base_h * HOUR
    # Market ask drops from 250 -> 240 at h+2, trades happen at 240 every hour.
    quotes = {
        base_h: Quote(ts=t0, ask=250, second=255, listed=500, depth=100, sure=50, low_trade=250, sure_trades=((250, 50),)),
        base_h + 1: Quote(ts=t0 + HOUR, ask=250, second=255, listed=500, depth=100, sure=100, low_trade=250, sure_trades=((250, 100),)),
        base_h + 2: Quote(ts=t0 + 2 * HOUR, ask=240, second=245, listed=500, depth=100, sure=100, low_trade=240, sure_trades=((240, 100),)),
        base_h + 3: Quote(ts=t0 + 3 * HOUR, ask=240, second=245, listed=500, depth=100, sure=100, low_trade=240, sure_trades=((240, 100),)),
        base_h + 4: Quote(ts=t0 + 4 * HOUR, ask=240, second=245, listed=500, depth=100, sure=100, low_trade=240, sure_trades=((240, 100),)),
    }
    tape = _make_tape(7964, quotes)

    # Single-batch static listing at 249 with 90-min cast + 45-min lag -> posts at 2.25h, misses h+1 and gets undercut at h+2..h+4!
    sold_static, rev_static, dep_static, _ = simulate_horizon_liquidation_outcome(
        tape, 7964, base_h, t0, qty=200, target=249, break_even=195,
        cast_seconds=5400, first_post_lag_hours=0.75, staged=False, rolling_reprice=False,
        unit_deposit_copper=2,
    )
    # Staged + rolling reprice posts chunks starting at 0.75h and reprices to 239 when ask drops to 240!
    sold_opt, rev_opt, dep_opt, _ = simulate_horizon_liquidation_outcome(
        tape, 7964, base_h, t0, qty=200, target=249, break_even=195,
        cast_seconds=5400, first_post_lag_hours=0.75, staged=True, rolling_reprice=True,
        unit_deposit_copper=2,
    )
    assert sold_static == 0
    assert sold_opt >= 150
    assert rev_opt - dep_opt > rev_static - dep_static


def test_evaluate_4h_regret_metrics_is_strictly_causal():
    dh = 500500
    quotes = {}
    # 10 days of steady demand: 40 units/hour at 250c
    for h in range(dh - 10 * 24, dh + 10):
        # Poison future hours (> dh - 4) with 0 volume; causal evaluator must ignore them!
        vol = 0 if h > dh - 4 else 40
        quotes[h] = Quote(
            ts=h * HOUR, ask=250, second=255, listed=200, depth=50,
            sure=vol, low_trade=250 if vol else None,
            sure_trades=((250, vol),) if vol else (),
        )
    tape = _make_tape(7964, quotes)
    small = evaluate_4h_regret_metrics(
        tape, 7964, dh, live_ask=250, target=249, unit_cost_copper=180,
        qty=50, cast_seconds=250, unit_deposit_copper=2, lookback_days=10,
    )
    huge = evaluate_4h_regret_metrics(
        tape, 7964, dh, live_ask=250, target=249, unit_cost_copper=180,
        qty=500, cast_seconds=2500, unit_deposit_copper=2, lookback_days=10,
    )
    assert small is not None and huge is not None
    assert small["expected_4h_regret_ratio"] == 0.0
    assert small["expected_4h_fill_rate"] > 0.99
    assert huge["expected_4h_regret_ratio"] > 0.50


def test_pareto_lot_indices_preserves_low_regret_and_regret_safe_extrema():
    frontier = [
        {
            "batches": i + 1,
            "funding": 1000.0 * (i + 1),
            "daily_turnover": 1000.0 * (i + 1),
            "robust_daily_total": 100.0 * (i + 1),
            "daily_model_sharpe_proxy": 1.0 + 0.05 * i,
            "robust_pnl_per_copper_hour": 0.01,
            "expected_4h_regret_ratio": 0.01 * i,
        }
        for i in range(20)
    ]
    selected = pareto_lot_indices(frontier, maximum=6)
    # Must include index 0 (0% regret) and index 5 (highest funding with <= 5% regret)
    assert 0 in selected
    assert 5 in selected


def test_allocate_enforces_portfolio_4h_regret_budget():
    rng = np.random.default_rng(42)
    # Candidate A: 0% regret (e.g., craft-to-vendor / high-velocity), cost=10000 (1g), robust_pnl=200
    # Candidate B: 12% regret (oversized craft), cost=10000 (1g), robust_pnl=1500
    c_safe = Candidate(
        key="safe", item=4306, name="Safe Bandage", strategy="craft", cluster="first_aid",
        cost=10000, deposit=10, target=10500, output=1, minutes=1.0,
        mean_pnl=250, robust_pnl=200, pnl_sd=50, fill_probability=0.99,
        listing_hours=8, max_batches=10, inputs={}, input_caps={},
        recipe=None, input_prices={}, sigma=0.05, history_n=30, live_depth=100, blockers=[],
        forecast={
            "indivisible_lot": False,
            "state_batches": 1,
            "capital_turns_per_day": 1.0,
            "expected_4h_regret_copper": 0.0,
            "expected_4h_regret_ratio": 0.0,
        },
    )
    c_risky = Candidate(
        key="risky", item=7964, name="Oversized Stone", strategy="craft", cluster="bs",
        cost=10000, deposit=10, target=12500, output=1, minutes=1.0,
        mean_pnl=1600, robust_pnl=1500, pnl_sd=400, fill_probability=0.70,
        listing_hours=8, max_batches=10, inputs={}, input_caps={},
        recipe=None, input_prices={}, sigma=0.05, history_n=30, live_depth=100, blockers=[],
        forecast={
            "indivisible_lot": False,
            "state_batches": 1,
            "capital_turns_per_day": 1.0,
            "expected_4h_regret_copper": 1200.0,  # 12% regret!
            "expected_4h_regret_ratio": 0.12,
        },
    )
    scenarios = np.column_stack([
        rng.normal(250, 50, size=256),
        rng.normal(1600, 400, size=256),
    ])
    base = np.zeros(256)
    cfg = {
        "equity_gold": 20.0,
        "liquid_gold": 20.0,
        "cash_reserve_fraction": 0.0,
        "relist_reserve_cycles": 0.0,
        "execution_mode": "continuous",
        "optimizer_horizon_hours": 4,
        "portfolio_objective": "net_pnl",
        "joint_target_attainment": True,
        "minimum_deployed_equity_fraction": 1.0,
        "minimum_daily_equity_turnover": 1.0,
        "max_item_equity_fraction": 1.0,
        "max_cluster_equity_fraction": 1.0,
        "daily_volatility_target": None,
        "min_profit_gold": 0.0,
        "max_portfolio_4h_regret_ratio": 0.05,
    }
    plan, summary = allocate([c_safe, c_risky], scenarios, base, [], cfg)
    assert len(plan) >= 1
    assert summary["portfolio_expected_4h_regret_ratio"] <= 0.05 + 1e-6
    # Verify risky alone wasn't allowed to breach 5%, and safe was mixed in to preserve volume!
    assert summary["portfolio_input_basis_copper"] >= 50000.0
    # Verify helper agrees
    by_item = {row["item"]: row["batches"] for row in plan}
    x = np.array([by_item.get(4306, 0), by_item.get(7964, 0)], dtype=float)
    check = portfolio_regret_summary([c_safe, c_risky], x, np.ones(2))
    assert check["portfolio_expected_4h_regret_ratio"] <= 0.05 + 1e-6


def test_deployment_preserving_4h_regret_minimizes_regret_without_losing_deployment():
    rng = np.random.default_rng(7)
    # Candidate A: 2% regret, lower profit
    # Candidate B: 40% regret, higher profit (baseline net_pnl picks 100% B!)
    c_low_reg = Candidate(
        key="low_reg", item=2841, name="Bronze Bar", strategy="craft", cluster="smelt",
        cost=10000, deposit=10, target=10600, output=1, minutes=1.0,
        mean_pnl=300, robust_pnl=250, pnl_sd=60, fill_probability=0.98,
        listing_hours=8, max_batches=10, inputs={}, input_caps={},
        recipe=None, input_prices={}, sigma=0.05, history_n=30, live_depth=100, blockers=[],
        forecast={
            "indivisible_lot": False, "state_batches": 1, "capital_turns_per_day": 1.0,
            "expected_4h_regret_copper": 200.0, "expected_4h_regret_ratio": 0.02,
        },
    )
    c_high_reg = Candidate(
        key="high_reg", item=7964, name="Solid Stone", strategy="craft", cluster="bs",
        cost=10000, deposit=10, target=13000, output=1, minutes=1.0,
        mean_pnl=2000, robust_pnl=1800, pnl_sd=400, fill_probability=0.55,
        listing_hours=24, max_batches=10, inputs={}, input_caps={},
        recipe=None, input_prices={}, sigma=0.05, history_n=30, live_depth=100, blockers=[],
        forecast={
            "indivisible_lot": False, "state_batches": 1, "capital_turns_per_day": 1.0,
            "expected_4h_regret_copper": 4000.0, "expected_4h_regret_ratio": 0.40,
        },
    )
    scenarios = np.column_stack([rng.normal(300, 60, size=256), rng.normal(2000, 400, size=256)])
    base = np.zeros(256)
    base_cfg = {
        "equity_gold": 10.0, "liquid_gold": 10.0, "cash_reserve_fraction": 0.0,
        "relist_reserve_cycles": 0.0, "execution_mode": "continuous", "optimizer_horizon_hours": 24,
        "portfolio_objective": "net_pnl", "joint_target_attainment": True,
        "minimum_deployed_equity_fraction": 1.0, "minimum_daily_equity_turnover": 1.0,
        "max_item_equity_fraction": 1.0, "max_cluster_equity_fraction": 1.0,
        "daily_volatility_target": None, "min_profit_gold": 0.0,
    }
    _, s_base = allocate([c_low_reg, c_high_reg], scenarios, base, [], base_cfg)
    dp_cfg = dict(
        base_cfg,
        deployment_preserving_4h_regret_enabled=True,
        min_deployment_retention_fraction=0.95,
        target_portfolio_4h_regret_ratio=0.05,
    )
    _, s_opt = allocate([c_low_reg, c_high_reg], scenarios, base, [], dp_cfg)
    # Deployment must be preserved (>= 95% of baseline) AND regret must drop dramatically!
    assert s_opt["cash_required_gold"] >= 0.95 * s_base["cash_required_gold"] - 1e-6
    assert s_opt["portfolio_expected_4h_regret_ratio"] < s_base["portfolio_expected_4h_regret_ratio"]
    assert s_opt["portfolio_expected_4h_regret_ratio"] <= 0.05 + 1e-6


def test_pareto_lot_indices_preserves_wallet_feasible_high_ticket_state():
    # High-ticket item (like Mithril Bar): 20 lots from 5g to 100g, wallet is 35g (350,000c).
    frontier = [
        {
            "batches": (i + 1) * 50,
            "funding": 50_000.0 * (i + 1),
            "daily_turnover": 50_000.0 * (i + 1),
            "robust_daily_total": 3_000.0 * (i + 1),
            "daily_model_sharpe_proxy": 1.0,
            "robust_pnl_per_copper_hour": 0.01,
            "expected_4h_regret_ratio": 0.25 + 0.02 * i,
        }
        for i in range(20)
    ]
    # Index 6 has funding = 350,000c (largest wallet-feasible state!).
    selected = pareto_lot_indices(frontier, maximum=6, wallet_cap=350_000.0)
    assert 6 in selected


def test_craft_to_vendor_carry_plan_routes_dry_powder_with_zero_regret():
    from wowquant.forecasts import Recipe
    from wowquant.vendor_arbitrage import craft_to_vendor_carry_plan

    base_h = 500000
    t0 = base_h * HOUR
    # Silk Cloth (4306) at 185c (second=195c) with 500 depth -> Silk Bandage (6450) NPC vendor 200c (+15c/unit, 0% regret!)
    tape = Tape({
        4306: {base_h: Quote(ts=t0, ask=185, second=195, listed=1000, depth=500, sure=200, low_trade=185)},
    })
    infos = {
        6450: {"item": 6450, "name": "Silk Bandage", "class": 0, "bind_type": 0, "vendor": 200},
        4306: {"item": 4306, "name": "Silk Cloth", "class": 7, "bind_type": 0, "vendor": 150},
    }
    specs = [Recipe(item=6450, key="craft:6450:7928", inputs={4306: 1}, output=1, cluster="first_aid")]
    cfg = {
        "craft_to_vendor_carry_enabled": True,
        "craft_to_vendor_max_slots": 20,
        "craft_to_vendor_depth_fraction": 0.5,
        "max_input_market_share": 0.5,
        "faction_cut": 0.05,
    }
    res = craft_to_vendor_carry_plan(tape, infos, specs, base_h, t0, starting_cash=100_000, cfg=cfg)
    assert res["expected_4h_regret_ratio"] == 0.0
    assert len(res["actions"]) == 1
    action = res["actions"][0]
    assert action["item"] == 6450
    assert action["exit_channel"] == "npc_vendor"
    assert action["gross_profit_copper"] > 0
    assert action["spend_copper"] <= 100_000
    assert res["pnl_per_copper_hour"] > 0


def test_next_task_and_compact_decision_dispatch_vendor_carry():
    from types import SimpleNamespace
    from wowquant.executor_decision import build_compact_decision
    from wowquant.next_task import _Decision

    fake = SimpleNamespace(
        cfg={"craft_to_vendor_carry_enabled": True, "house": 111},
        character="Steve-?",
        report={
            "vendor_arbitrage": {
                "craft_to_vendor_carry": {
                    "actions": [{
                        "strategy": "craft_to_vendor_carry",
                        "exit_channel": "npc_vendor",
                        "item": 6450,
                        "name": "Silk Bandage",
                        "batches": 400,
                        "output_units": 400,
                        "inputs": {4306: 400},
                        "vendor_copper_per_unit": 200,
                        "spend_copper": 77600,
                        "vendor_proceeds_copper": 80000,
                        "gross_profit_copper": 2400,
                        "roi": 2400 / 77600,
                        "expected_4h_regret_ratio": 0.0,
                    }]
                }
            }
        },
        bags={},
        spendable_cash=340000,
        now=1796691766,
        station="auction_house",
        vendor_at=None,
        report_ts=1796691766,
        balance={"cash": 340000, "receivables": 0, "blocking_reasons": []},
        book_at=1796691700,
        owned_at=1796691700,
        bags_at=1796691700,
        mail_at=1796691700,
        bank_at=1796691700,
        only_future_mail=False,
        receipt_candidates=[],
        mail_times=[],
        ensure_mailbox_state=lambda: {
            "observed_at": 1796691700, "mailbox_at": 1796691700,
            "complete": True, "estimated_collectible_copper": 0,
        },
        live_book_at=1796691700,
        bag_at=1796691700,
        wallet_at=1796691700,
        owned_auction_at=1796691700,
        progress_bag=None,
        bag={"at": 1796691700},
        depth_pass=None,
        active_claim=None,
        running_auction_queue=False,
        ordinary_free_slots=20,
    )
    task = _Decision.vendor_carry_task(fake)
    assert task is not None
    assert task["kind"] == "craft_to_vendor_carry"
    assert task["item"] == 6450
    assert task["spend_copper"] == 77600
    compact = build_compact_decision(fake, task)
    assert compact["status"] == "ready"
    assert compact["action"] == "craft_to_vendor_carry"
    assert compact["limits"]["expected_4h_regret_ratio"] == 0.0
    assert compact["limits"]["exit_channel"] == "npc_vendor"
