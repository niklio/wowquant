from wowquant.forecasts import (
    Recipe,
    Session,
    historical_price_limit,
    ordinary_discovery_control,
    pareto_lot_indices,
    price_frontier_targets,
)

from tests.test_thin_lot_capacity import (
    CURRENT_HOUR,
    INPUT,
    OUTPUT,
    _settings,
    _tape,
)


def test_price_grid_keeps_strict_undercut_and_drops_losing_discounts():
    assert price_frontier_targets(100, 1, 89, .05, [.01, .05, .10, .15]) == [99, 95]
    # Even a wholly unprofitable family retains ask-1 as an explicit rejected
    # diagnostic instead of silently disappearing.
    assert price_frontier_targets(100, 1, 200, .05, [.15]) == [99]


def test_deeper_price_replay_is_relative_but_remains_first_ask():
    assert historical_price_limit(200, 100, 99, 99) == 199
    assert historical_price_limit(200, 100, 85, 99) == 170
    assert historical_price_limit(80, 100, 85, 99) == 68


def test_lot_frontier_preserves_turnover_deployment_and_sharpe_extrema():
    frontier = [
        {"batches": 1, "funding": 10, "daily_turnover": 80,
         "robust_daily_total": 6, "daily_model_sharpe_proxy": 2},
        {"batches": 2, "funding": 20, "daily_turnover": 100,
         "robust_daily_total": 10, "daily_model_sharpe_proxy": 1.5},
        {"batches": 3, "funding": 30, "daily_turnover": 90,
         "robust_daily_total": 9, "daily_model_sharpe_proxy": 1},
    ]

    assert pareto_lot_indices(frontier, 12) == [0, 1, 2]


def test_predict_emits_indivisible_price_duration_lot_modes():
    cfg = _settings()
    cfg.update(
        price_frontier_enabled=True,
        price_frontier_adaptive_breakpoints=False,
        price_frontier_adaptive_research_enabled=False,
        rolling_first_ask_enabled=False,
        price_discount_grid=[.05, .15],
        price_frontier_max_lot_states=4,
        price_frontier_max_states_per_item=48,
    )
    tape, decision_time = _tape(confirmed=40, rate=.99)
    infos = {
        INPUT: {"name": "Input", "vendor": 1},
        OUTPUT: {"name": "Output", "vendor": 1},
    }
    spec = Recipe(OUTPUT, "spell", {INPUT: 1}, 2, "test")
    rows = Session(tape, cfg, infos, [spec], CURRENT_HOUR, decision_time).predict(spec)

    assert len(rows) > 3
    assert {row.candidate.target for row in rows} == {99, 95, 85}
    assert all(row.candidate.max_batches == 1 for row in rows)
    assert all(row.candidate.forecast["indivisible_lot"] for row in rows)
    assert all(row.candidate.forecast["state_batches"] >= 1 for row in rows)
    assert len({row.candidate.forecast["mode_id"] for row in rows}) == len(rows)
    assert all(
        row.candidate.forecast["ordinary_trial_id"]
        in {
            f"p{row.candidate.target}:d{row.candidate.listing_hours}",
            f"p{row.candidate.target}:d{row.candidate.listing_hours}:confirmed",
        }
        for row in rows
    )
    assert any(
        row.candidate.forecast["pricing_rule"]=="confirmed_trade_anchor"
        for row in rows
    )

    ordinary_discovery_control(rows, .10)
    distinct_trials = len({row.candidate.forecast["ordinary_trial_id"] for row in rows})
    assert all(row.candidate.forecast["ordinary_price_duration_trials"] == distinct_trials
               for row in rows)
    assert distinct_trials < len(rows)
    hypotheses=rows[0].candidate.forecast["ordinary_price_duration_lot_hypotheses"]
    assert hypotheses > distinct_trials


def test_family_control_retains_all_tested_trials_after_mode_compression():
    cfg = _settings()
    cfg.update(
        price_frontier_enabled=True,
        price_frontier_adaptive_breakpoints=False,
        price_frontier_adaptive_research_enabled=False,
        rolling_first_ask_enabled=False,
        price_discount_grid=[.05, .15],
        price_frontier_max_lot_states=3,
        price_frontier_max_states_per_item=4,
    )
    tape, decision_time = _tape(confirmed=40, rate=.99)
    infos = {
        INPUT: {"name": "Input", "vendor": 1},
        OUTPUT: {"name": "Output", "vendor": 1},
    }
    spec = Recipe(OUTPUT, "spell", {INPUT: 1}, 2, "test")
    rows = Session(tape, cfg, infos, [spec], CURRENT_HOUR, decision_time).predict(spec)
    retained_trials={row.candidate.forecast["ordinary_trial_id"] for row in rows}
    tested=rows[0].candidate.forecast["ordinary_price_duration_trials_tested"]

    assert len(rows) == 4
    assert tested > len(retained_trials)
    ordinary_discovery_control(rows, .10)
    assert all(row.candidate.forecast["ordinary_price_duration_trials"] == tested
               for row in rows)
    assert all(row.candidate.forecast["ordinary_price_duration_lot_hypotheses"] > tested
               for row in rows)


def test_max_t_evidence_is_frozen_before_lot_and_price_compression():
    tape,decision_time=_tape(confirmed=40,rate=.99)
    infos={
        INPUT:{"name":"Input","vendor":1},
        OUTPUT:{"name":"Output","vendor":1},
    }
    spec=Recipe(OUTPUT,"spell",{INPUT:1},2,"test")
    variants=[]
    for lot_states,price_states in ((1,1),(12,48)):
        cfg=_settings()
        cfg.update(
            price_frontier_enabled=True,
            price_frontier_adaptive_breakpoints=False,
            price_frontier_adaptive_research_enabled=False,
            rolling_first_ask_enabled=False,
            price_discount_grid=[.05,.15],
            price_frontier_max_lot_states=lot_states,
            price_frontier_max_states_per_item=price_states,
        )
        rows=Session(
            tape,cfg,infos,[spec],CURRENT_HOUR,decision_time
        ).predict(spec)
        ordinary_discovery_control(rows,.10)
        variants.append(rows)

    compact,wide=variants
    fields=(
        "ordinary_family_p_method",
        "ordinary_family_max_t_seed",
        "ordinary_family_max_t_states_tested",
        "ordinary_family_max_t_effective_states",
        "ordinary_family_max_t_exceedances",
        "ordinary_family_max_t_critical_95",
        "ordinary_price_duration_family_p",
        "ordinary_fdr_q",
    )
    assert len(wide) > len(compact)
    assert compact[0].candidate.forecast[
        "ordinary_family_p_method"
    ] == "paired_circular_moving_block_max_t"
    assert compact[0].candidate.forecast[
        "ordinary_family_max_t_states_tested"
    ] > len(compact)
    for field in fields:
        assert compact[0].candidate.forecast[field] == (
            wide[0].candidate.forecast[field]
        )
