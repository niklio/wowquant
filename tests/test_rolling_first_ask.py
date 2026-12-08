import pytest

from wowquant.forecasts import (
    Recipe,
    Session,
    causal_price_breakpoint_targets,
    ordinary_discovery_control,
    rolling_first_ask_events,
    rolling_first_ask_sequential_events,
)
from wowquant.tape import HOUR, Quote, Tape

from tests.test_thin_lot_capacity import (
    CURRENT_HOUR,
    INPUT,
    OUTPUT,
    _settings,
    _tape,
)


def _quote(hour, ask, sure=0, low=None):
    return Quote(hour * HOUR + 60, ask, ask + 1, 100, 20,
                 sure, ask if low is None else low)


def test_rolling_reprice_is_causal_and_charges_cancelled_deposit():
    hour = 10
    tape = Tape({1: {
        hour: _quote(hour, 100),
        # This closing quote reveals the undercut. It cannot retroactively
        # fill the old 99-copper listing or be used to repost in this interval.
        hour + 1: _quote(hour + 1, 90, 10, 90),
        # Cancellation mail is still unavailable for this interval.
        hour + 2: _quote(hour + 2, 90, 10, 90),
        # Repost at 89 from the prior observable 90 ask, then fill.
        hour + 3: _quote(hour + 3, 90, 10, 89),
    }})

    result = rolling_first_ask_events(
        tape, 1, hour, 24, 100, 99, 99, 10,
        deposit_per_unit=2, future_competition_multiple=1,
        mail_latency_hours=1, horizon_hours=4,
    )

    assert result["events"] == [(tape.get(1, hour + 3).ts, 10)]
    assert result["priced_events"] == [
        (tape.get(1, hour + 3).ts, 10, 89, 89)
    ]
    assert result["limits"] == [99, 89]
    assert result["gross_posting_deposits"] == 40
    assert result["lost_deposits"] == 20
    assert result["postings"] == 2
    assert result["cancellations"] == 1
    assert result["unavailable_hours"] == 1


def test_rolling_reprice_uses_only_confirmed_price_compatible_units():
    hour = 10
    opening = _quote(hour, 100)
    mixed = Quote(
        (hour + 1) * HOUR + 60, 100, 101, 100, 20, 10, 98,
        sure_trades=((98, 6), (100, 4)),
    )
    result = rolling_first_ask_events(
        Tape({1: {hour: opening, hour + 1: mixed}}),
        1, hour, 24, 100, 99, 99, 10, horizon_hours=1,
    )

    assert result["events"] == [(mixed.ts, 4)]
    assert result["priced_events"] == [(mixed.ts, 4, 99, 99)]


def test_rolling_replay_stops_when_reserved_deposit_cash_is_exhausted():
    hour = 10
    tape = Tape({1: {
        hour: _quote(hour, 100),
        hour + 1: _quote(hour + 1, 90, 1, 90),
        hour + 2: _quote(hour + 2, 90, 1, 90),
        hour + 3: _quote(hour + 3, 80, 1, 80),
        hour + 4: _quote(hour + 4, 80, 10, 80),
        hour + 5: _quote(hour + 5, 80, 10, 79),
    }})

    # Ten units at 2c need 20c for each post. Only the initial and one relist
    # are funded, so the second attempted relist must remain unlisted.
    result = rolling_first_ask_events(
        tape, 1, hour, 24, 100, 99, 99, 10,
        deposit_per_unit=2, future_competition_multiple=1,
        mail_latency_hours=1, horizon_hours=6,
        gross_posting_deposit_limit=40,
    )

    assert result["gross_posting_deposits"] == 40
    assert result["deposit_cash_exhausted"] is True
    assert result["postings"] == 2
    assert result["cancellations"] == 2


def test_rolling_horizon_forfeits_active_listing_deposit_once():
    hour = 10
    tape = Tape({1: {
        hour: _quote(hour, 100),
        hour + 1: _quote(hour + 1, 100),
    }})

    result = rolling_first_ask_events(
        tape, 1, hour, 24, 100, 99, 99, 10,
        deposit_per_unit=2, horizon_hours=1,
    )

    assert result["events"] == []
    assert result["gross_posting_deposits"] == 20
    assert result["lost_deposits"] == 20
    assert result["expirations"] == 1


def test_sequential_rolling_discards_same_interval_residual_flow():
    hour = 10
    tape = Tape({1: {
        hour: _quote(hour, 100),
        hour + 1: _quote(hour + 1, 100, 20, 99),
        hour + 2: _quote(hour + 2, 100, 0, 99),
    }})

    result = rolling_first_ask_sequential_events(
        tape, 1, hour, 24, 100, 99, 99, 10, 2,
        sale_settlement_hours=0, horizon_hours=2,
    )

    assert result["events"] == [(tape.get(1, hour + 1).ts, 10)]
    assert result["cycles_started"] == 2
    assert result["cycles_completed"] == 1
    assert result["ending_units"] == 10


def test_sequential_rolling_waits_for_sale_settlement_before_second_lot():
    hour = 10
    tape = Tape({1: {
        hour: _quote(hour, 100),
        hour + 1: _quote(hour + 1, 100, 2, 99),
        hour + 2: _quote(hour + 2, 100, 2, 99),
        hour + 3: _quote(hour + 3, 100, 2, 99),
    }})

    result = rolling_first_ask_sequential_events(
        tape, 1, hour, 24, 100, 99, 99, 2, 2,
        sale_settlement_hours=1, horizon_hours=3,
    )

    assert result["events"] == [
        (tape.get(1, hour + 1).ts, 2),
        (tape.get(1, hour + 3).ts, 2),
    ]
    assert result["cycles_started"] == result["cycles_completed"] == 2
    assert result["unavailable_hours"] == 1


def test_sequential_rolling_partial_fill_never_starts_parallel_lot():
    hour = 10
    tape = Tape({1: {
        hour: _quote(hour, 100),
        hour + 1: _quote(hour + 1, 100, 5, 99),
        hour + 2: _quote(hour + 2, 100, 20, 99),
        hour + 3: _quote(hour + 3, 100, 0, 99),
    }})

    result = rolling_first_ask_sequential_events(
        tape, 1, hour, 24, 100, 99, 99, 10, 3,
        sale_settlement_hours=1, horizon_hours=3,
    )

    assert result["events"] == [
        (tape.get(1, hour + 1).ts, 5),
        (tape.get(1, hour + 2).ts, 5),
    ]
    assert result["cycles_started"] == 1


def test_sequential_rolling_uses_distinct_cancel_and_sale_latencies():
    hour = 10
    tape = Tape({1: {
        hour: _quote(hour, 100),
        hour + 1: _quote(hour + 1, 90, 1, 90),
        hour + 2: _quote(hour + 2, 90, 1, 89),
        hour + 3: _quote(hour + 3, 90, 1, 89),
        hour + 4: _quote(hour + 4, 90, 1, 89),
    }})

    result = rolling_first_ask_sequential_events(
        tape, 1, hour, 24, 100, 99, 99, 1, 2,
        cancel_mail_latency_hours=2, sale_settlement_hours=0,
        horizon_hours=4,
    )

    assert result["events"][0] == (tape.get(1, hour + 4).ts, 1)
    assert result["cancellations"] == 1
    assert result["unavailable_hours"] == 2


def test_sequential_rolling_stops_when_prior_sale_cannot_fund_input():
    hour = 10
    tape = Tape({1: {
        hour: _quote(hour, 100),
        hour + 1: _quote(hour + 1, 100, 1, 99),
        hour + 2: _quote(hour + 2, 100, 1, 99),
    }})

    result = rolling_first_ask_sequential_events(
        tape, 1, hour, 24, 100, 99, 99, 1, 3,
        sale_settlement_hours=0, horizon_hours=2,
        cycle_cost=100, faction_cut=.05,
    )

    assert result["cycles_started"] == 1
    assert result["cycles_completed"] == 1
    assert result["cycle_funding_exhausted"] is True


def test_sequential_rolling_reuses_peak_relist_reserve_across_cycles():
    hour = 10
    tape = Tape({1: {
        hour: _quote(hour, 100),
        hour + 1: _quote(hour + 1, 90, 1, 90),
        hour + 2: _quote(hour + 2, 90, 1, 89),
        hour + 3: _quote(hour + 3, 90, 1, 89),
        hour + 4: _quote(hour + 4, 90, 1, 89),
        hour + 5: _quote(hour + 5, 90, 1, 89),
    }})

    result = rolling_first_ask_sequential_events(
        tape, 1, hour, 24, 100, 99, 99, 1, 2,
        deposit_per_unit=2, cancel_mail_latency_hours=1,
        sale_settlement_hours=0, horizon_hours=5,
        cycle_cost=80, faction_cut=.05,
        per_cycle_gross_posting_deposit_limit=4,
    )

    assert result["cycles_started"] == result["cycles_completed"] == 2
    assert result["gross_posting_deposits"] == 6
    assert result["lost_deposits"] == 2
    assert result["deposit_cash_exhausted"] is False


def test_rolling_live_equivalent_prices_scale_without_mixing_cost_regimes():
    hour = 10
    tape = Tape({1: {
        hour: _quote(hour, 100),
        hour + 1: _quote(hour + 1, 90, 1, 90),
        hour + 2: _quote(hour + 2, 90, 1, 90),
        hour + 3: _quote(hour + 3, 90, 1, 89),
    }})

    base = rolling_first_ask_events(
        tape, 1, hour, 24, 100, 99, 99, 1,
        mail_latency_hours=1, horizon_hours=4,
    )
    doubled = rolling_first_ask_events(
        tape, 1, hour, 24, 200, 199, 199, 1,
        mail_latency_hours=1, horizon_hours=4,
    )

    assert base["limits"] == doubled["limits"] == [99, 89]
    assert base["live_equivalent_limits"] == [99, 89]
    # The strict initial tick is 199 rather than 198; subsequent relative
    # competitor moves scale exactly back into today's 200-copper regime.
    assert doubled["live_equivalent_limits"] == [199, 178]
    assert doubled["priced_events"][0][3] == 2 * base["priced_events"][0][3]


def test_rolling_confirmed_anchor_is_a_literal_copper_cap():
    hour = 10
    tape = Tape({1: {
        hour: _quote(hour, 200),
        hour + 1: _quote(hour + 1, 140, 0, 140),
        hour + 2: _quote(hour + 2, 140, 0, 140),
        hour + 3: _quote(hour + 3, 140, 0, 140),
    }})

    result = rolling_first_ask_events(
        tape, 1, hour, 24, 200, 150, 199, 1,
        mail_latency_hours=1, horizon_hours=4,
        absolute_target_cap=True,
    )

    assert result["limits"] == [150, 139]
    assert result["live_equivalent_limits"] == [150, 139]


def test_causal_breakpoints_include_interior_239_target_and_deeper_tail():
    item = 1
    day = 0
    quotes = {day: _quote(day, 264)}
    for hour in range(1, 25):
        quotes[hour] = _quote(hour, 239 if hour == 1 else 220, 1,
                              239 if hour == 1 else 220)
    targets, detail = causal_price_breakpoint_targets(
        Tape({item: quotes}), item, [(day, 100)], 264,
        [263, 261, 258, 250, 237, 224], 1, 167, .05,
    )

    assert 239 in targets
    assert any(target < 224 for target in targets)
    assert detail["causal_breakpoints"] == len(targets)


def test_causal_breakpoints_include_confirmed_prices_inside_a_mixed_hour():
    item = 1
    day = 0
    quotes = {day: _quote(day, 264)}
    for hour in range(1, 25):
        quotes[hour] = Quote(
            hour * HOUR + 60, 220, 221, 100, 20, 2, 210,
            sure_trades=((210, 1), (239, 1)),
        )
    targets, _ = causal_price_breakpoint_targets(
        Tape({item: quotes}), item, [(day, 100)], 264,
        [263, 250, 237, 224], 1, 167, .05,
    )

    assert 239 in targets


def test_signature_compression_counts_every_searched_target_and_rolling_trial():
    cfg = _settings()
    cfg.update(
        price_frontier_enabled=True,
        price_frontier_adaptive_breakpoints=True,
        rolling_first_ask_enabled=True,
        rolling_first_ask_production_enabled=True,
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
    rows = Session(tape, cfg, infos, [spec], CURRENT_HOUR,
                   decision_time).predict(spec)
    detail = rows[0].candidate.forecast

    assert detail["price_frontier_pre_signature_target_count"] == 3
    assert detail["price_frontier_signature_representatives"] == 1
    # Three searched static targets x three durations, even though only one
    # static signature ran through the expensive lot frontier, plus three
    # fixed-copper confirmed-anchor durations and three exact one-cycle
    # rolling-anchor durations. Every production-search state is charged.
    assert detail["ordinary_price_duration_trials_tested"] == 15
    assert detail["ordinary_price_duration_lot_hypotheses_tested"] > 15
    assert detail["rolling_first_ask_research_trials_tested"] == 3
    assert detail["rolling_first_ask_research_lot_hypotheses_tested"] > 3
    assert detail["rolling_first_ask_research_only"] is False
    assert detail["rolling_first_ask_one_cycle_enabled"] is True
    assert detail["rolling_first_ask_sequential_enabled"] is True
    witness = detail["rolling_first_ask_research_opening_cycle_witness"]
    assert witness is None or witness["capital_turns_per_day"] >= 1
    rolling = [row for row in rows
               if row.candidate.forecast.get("rolling_first_ask")]
    assert rolling
    assert all(row.candidate.forecast[
        "rolling_sequential_recycling_exact"
    ] is True for row in rolling)
    assert all(row.candidate.forecast["current_target_has_confirmed_trade_support"]
               for row in rolling)


def test_production_rolling_search_is_included_in_family_q():
    tape, decision_time = _tape(confirmed=40, rate=.99)
    infos = {
        INPUT: {"name": "Input", "vendor": 1},
        OUTPUT: {"name": "Output", "vendor": 1},
    }
    spec = Recipe(OUTPUT, "spell", {INPUT: 1}, 2, "test")
    variants = []
    for rolling in (False, True):
        cfg = _settings()
        cfg.update(
            price_frontier_enabled=True,
            price_frontier_adaptive_breakpoints=True,
            rolling_first_ask_enabled=rolling,
                rolling_first_ask_production_enabled=True,
            price_discount_grid=[.05, .15],
            price_frontier_max_states_per_item=48,
        )
        rows = Session(tape, cfg, infos, [spec], CURRENT_HOUR,
                       decision_time).predict(spec)
        ordinary_discovery_control(rows, .10)
        variants.append(rows)

    static_count=variants[0][0].candidate.forecast[
        "ordinary_price_duration_lot_hypotheses"
    ]
    rolling_count=variants[1][0].candidate.forecast[
        "ordinary_price_duration_lot_hypotheses"
    ]
    assert rolling_count > static_count
    assert variants[1][0].candidate.forecast[
        "ordinary_family_max_t_states_tested"
    ] == rolling_count
    # This fixture enables the legacy production-adaptive signature collapse,
    # which counts unevaluated fill-equivalent targets but cannot supply their
    # individual path vectors.  The new method must therefore fail closed.
    assert variants[1][0].candidate.forecast[
        "ordinary_family_p_method"
    ] == "bonferroni_fail_closed"
    assert variants[1][0].candidate.forecast[
        "ordinary_family_max_t_fallback_reason"
    ] == "production_state_count_mismatch"
    assert variants[1][0].candidate.forecast["ordinary_fdr_q"] >= (
        variants[0][0].candidate.forecast["ordinary_fdr_q"]
    )


def test_disabled_rolling_research_cannot_replace_or_charge_static_production():
    tape, decision_time = _tape(confirmed=40, rate=.99)
    infos = {
        INPUT: {"name": "Input", "vendor": 1},
        OUTPUT: {"name": "Output", "vendor": 1},
    }
    spec = Recipe(OUTPUT, "spell", {INPUT: 1}, 2, "test")
    variants=[]
    for research in (False,True):
        cfg = _settings()
        cfg.update(
            price_frontier_enabled=True,
            rolling_first_ask_enabled=research,
            rolling_first_ask_production_enabled=False,
            price_frontier_max_lot_states=4,
            price_frontier_max_states_per_item=48,
        )
        rows = Session(tape, cfg, infos, [spec], CURRENT_HOUR,
                       decision_time).predict(spec)
        ordinary_discovery_control(rows,.10)
        variants.append(rows)

    plain,research=variants
    assert plain and research
    assert not any(row.candidate.forecast.get("rolling_first_ask")
                   for row in research)
    assert research[0].candidate.forecast[
        "rolling_first_ask_research_lot_hypotheses_tested"
    ] > 0
    assert research[0].candidate.forecast[
        "rolling_first_ask_research_only"
    ] is True
    assert research[0].candidate.forecast[
        "price_frontier_all_generated_modes_before_compression"
    ] > research[0].candidate.forecast[
        "price_frontier_modes_before_compression"
    ]
    # The research-only state can be stronger than a static state, but it is
    # absent from both production compression and production multiplicity.
    assert research[0].candidate.forecast[
        "ordinary_price_duration_lot_hypotheses"
    ] == plain[0].candidate.forecast[
        "ordinary_price_duration_lot_hypotheses"
    ]
    assert research[0].candidate.forecast["ordinary_fdr_q"] == pytest.approx(
        plain[0].candidate.forecast["ordinary_fdr_q"]
    )
    for field in (
        "ordinary_family_p_method",
        "ordinary_family_max_t_seed",
        "ordinary_family_max_t_states_tested",
        "ordinary_family_max_t_effective_states",
        "ordinary_family_max_t_exceedances",
        "ordinary_family_max_t_critical_95",
        "ordinary_price_duration_family_p",
    ):
        assert research[0].candidate.forecast[field] == (
            plain[0].candidate.forecast[field]
        )


def test_adaptive_research_search_cannot_change_production_family_q():
    tape, decision_time = _tape(confirmed=40, rate=.99)
    infos = {
        INPUT: {"name": "Input", "vendor": 1},
        OUTPUT: {"name": "Output", "vendor": 1},
    }
    spec = Recipe(OUTPUT, "spell", {INPUT: 1}, 2, "test")
    variants = []
    for research in (False, True):
        cfg = _settings()
        cfg.update(
            price_frontier_enabled=True,
            price_frontier_adaptive_breakpoints=False,
            price_frontier_adaptive_research_enabled=research,
            rolling_first_ask_enabled=False,
            price_discount_grid=[.05, .15],
            price_frontier_max_states_per_item=48,
        )
        rows = Session(tape, cfg, infos, [spec], CURRENT_HOUR,
                       decision_time).predict(spec)
        ordinary_discovery_control(rows, .10)
        variants.append(rows)

    plain=variants[0][0].candidate.forecast
    researched=variants[1][0].candidate.forecast
    assert plain["ordinary_price_duration_lot_hypotheses"] == researched[
        "ordinary_price_duration_lot_hypotheses"
    ]
    assert plain["ordinary_fdr_q"] == pytest.approx(researched["ordinary_fdr_q"])
    for field in (
        "ordinary_family_p_method",
        "ordinary_family_max_t_seed",
        "ordinary_family_max_t_states_tested",
        "ordinary_family_max_t_effective_states",
        "ordinary_family_max_t_exceedances",
        "ordinary_family_max_t_critical_95",
        "ordinary_price_duration_family_p",
    ):
        assert researched[field] == plain[field]
    assert researched["adaptive_price_research_only"] is True
    assert researched["adaptive_price_research_lot_hypotheses_tested"] >= (
        researched["ordinary_price_duration_lot_hypotheses"]
    )


def test_direct_rolling_forecast_exports_cash_only_reserve_contract():
    cfg = _settings()
    cfg.update(execution_mode="continuous")
    tape, decision_time = _tape(confirmed=40, rate=.99)
    infos = {
        INPUT: {"name": "Input", "vendor": 1},
        OUTPUT: {"name": "Output", "vendor": 1},
    }
    spec = Recipe(OUTPUT, "spell", {INPUT: 1}, 2, "test")
    rows = Session(tape, cfg, infos, [spec], CURRENT_HOUR,
                   decision_time).predict(
                       spec, _target_limit=99, _frontier_mode=True,
                       _rolling_first_ask=True,
                   )

    assert rows
    lot_turns = {(row.candidate.forecast["state_batches"],
                  row.candidate.forecast["capital_turns_per_day"]) for row in rows}
    assert {(1, 10), (2, 5), (10, 1)} <= lot_turns
    for row in rows:
        forecast = row.candidate.forecast
        assert forecast["pricing_rule"] == "rolling_hourly_first_ask"
        assert forecast["mode_id"].endswith(":roll1h")
        assert forecast["rolling_sequential_recycling_exact"] is True
        assert forecast["rolling_repeat_cycles_modeled"] is (
            forecast["capital_turns_per_day"] > 1
        )
        assert forecast["input_daily_batches_priced"] == (
            forecast["state_batches"]*forecast["capital_turns_per_day"]
        )
        if forecast["capital_turns_per_day"] > 1:
            assert (forecast["expected_cash_release_hours"] * forecast["state_total_funding"]
                    < forecast["state_locked_copper_hours"])
        assert forecast["state_additional_reprice_deposit_cash"] >= 0
        assert row.candidate.deposit > 0


def test_sequential_forecast_consumes_two_tier_input_ladder_once():
    cfg = _settings()
    cfg.update(execution_mode="continuous")
    tape, decision_time = _tape(
        confirmed=1000, compatible=1000, rate=.99, input_ask=10,
    )
    quote=tape.get(INPUT,CURRENT_HOUR)
    tape.levels[(INPUT,quote.ts)]=[(
        decision_time,[[10,1,1],[20,3,3]]
    )]
    infos = {
        INPUT: {"name": "Input", "vendor": 1},
        OUTPUT: {"name": "Output", "vendor": 1},
    }
    spec = Recipe(OUTPUT, "spell", {INPUT: 1}, 1, "test")
    rows = Session(tape, cfg, infos, [spec], CURRENT_HOUR,
                   decision_time).predict(
                       spec, _target_limit=99, _frontier_mode=True,
                       _rolling_first_ask=True,
                   )

    assert rows
    assert any(row.candidate.forecast["rolling_input_capacity_binding"]
               for row in rows)
    for row in rows:
        forecast=row.candidate.forecast
        batches=forecast["state_batches"]
        turns=forecast["capital_turns_per_day"]
        assert forecast["input_daily_batches_priced"] == batches*turns
        assert forecast["input_daily_batches_priced"] <= 4
        # Reconstruct the exact sorted ladder. The exported cash gate must use
        # the worst marginal cycle, never the cheaper opening-prefix average.
        def spend(units):
            return min(units,1)*10 + max(0,units-1)*20
        marginal=[
            spend((cycle+1)*batches)-spend(cycle*batches)
            for cycle in range(turns)
        ]
        assert forecast[
            "rolling_maximum_marginal_cycle_input_cost_copper"
        ] == max(marginal)

