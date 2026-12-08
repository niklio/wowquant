from copy import deepcopy

import pytest

from wowquant.jit_input_shadow import chronological_jit_input_shadow
from wowquant.report import chronological_jit_input_shadow_section
from wowquant.tape import HOUR, Quote, Tape


INPUT = 10
START = 100 * HOUR + 30 * 60
DAY = 96


def _quote(ts, ask):
    return Quote(ts, ask, ask + 1, 100, 100, 0, None)


def _tape(*books):
    items = {}
    levels = {}
    for item, ts, seen, tiers in books:
        hour = ts // HOUR
        items.setdefault(item, {})[hour] = _quote(ts, tiers[0][0])
        levels.setdefault((item, ts), []).append((seen, tiers))
    return Tape(items, levels=levels)


def _trade(item=20, *, units=5, receipts=100, lost=0, ceiling=1_000,
           priority_alpha=100):
    return {
        "item": item,
        "name": f"Output {item}",
        "strategy": "craft",
        "batches": units,
        "inputs": {INPUT: 1},
        "cash_required": 100,
        "expected_daily_pnl": priority_alpha,
        "forecast": {
            "model": "continuous-auction-market-sales-29",
            "rolling_first_ask": True,
            "capital_turns_per_day": 2,
            "rolling_maximum_marginal_cycle_input_cost_copper": ceiling,
            "rolling_cycle_summaries_by_path": {
                str(DAY): [
                    {
                        "cycle_index": 0,
                        "start_ts": START - 2 * HOUR,
                        "completion_ts": START - HOUR,
                        "settled_ts": START,
                        "sold_units": units,
                        "fee_net_receipts": receipts,
                        "lost_deposits": lost,
                        "remaining_units": 0,
                    },
                    {
                        "cycle_index": 1,
                        "start_ts": START,
                        "completion_ts": None,
                        "settled_ts": None,
                        "sold_units": 0,
                        "fee_net_receipts": 0,
                        "lost_deposits": 0,
                        "remaining_units": units,
                    },
                ]
            },
        },
    }


def _risk():
    return {
        "deployed_capital_gold": 1,
        "capital_utilization_fraction": .5,
        "daily_notional_turnover_gold": 2,
        "robust_expected_new_pnl_gold": .1,
    }


def test_missing_complete_ladder_is_coverage_miss_not_economic_failure():
    result = chronological_jit_input_shadow(Tape({}), [_trade()], _risk())

    nominal = result["portfolio"]["nominal"]
    assert nominal["requests"] == 1
    assert nominal["covered_requests"] == 0
    assert nominal["conditional_economic_pass_rate"] is None
    assert nominal["abort_reasons"] == {"MISSING_COMPLETE_LADDER": 1}
    assert result["official_metrics_inclusion"] is False


def test_stale_complete_ladder_fails_closed():
    stale = (INPUT, 98 * HOUR, 98 * HOUR + 60, [[5, 10, 1]])
    result = chronological_jit_input_shadow(
        _tape(stale), [_trade()], _risk(), max_ladder_age_minutes=90
    )

    row = result["requests"][0]["nominal"]
    assert row["covered"] is False
    assert row["abort_reason"] == "MISSING_COMPLETE_LADDER"


def test_nominal_decision_cannot_see_future_ladder():
    current = (INPUT, 100 * HOUR, 100 * HOUR + 60, [[5, 10, 1]])
    future = (INPUT, 102 * HOUR, 102 * HOUR + 60, [[500, 10, 1]])
    base = chronological_jit_input_shadow(_tape(current), [_trade()], _risk())
    poisoned = chronological_jit_input_shadow(
        _tape(current, future), [_trade()], _risk()
    )

    assert base["requests"][0]["nominal"] == (
        poisoned["requests"][0]["nominal"]
    )
    assert base["requests"][0]["nominal"]["input_cost_copper"] == 25


def test_one_hour_lag_stress_uses_newer_worse_complete_ladder():
    nominal = (INPUT, 100 * HOUR, 100 * HOUR + 60, [[5, 10, 1]])
    lag = (INPUT, 101 * HOUR, 101 * HOUR + 60, [[8, 10, 1]])
    result = chronological_jit_input_shadow(
        _tape(nominal, lag), [_trade()], _risk()
    )
    row = result["requests"][0]

    assert row["nominal"]["input_cost_copper"] == 25
    assert row["one_hour_lag_stress"]["input_cost_copper"] == 40
    assert row["one_hour_lag_stress"]["supported"] is True


def test_shared_complete_ladder_prefix_is_consumed_once():
    nominal = (INPUT, 100 * HOUR, 100 * HOUR + 60,
               [[5, 10, 1], [10, 10, 1]])
    first = _trade(20, units=6, priority_alpha=200)
    second = _trade(21, units=6, priority_alpha=100)
    result = chronological_jit_input_shadow(
        _tape(nominal), [first, second], _risk()
    )
    rows = result["requests"]

    assert [row["output_item"] for row in rows] == [20, 21]
    assert rows[0]["nominal"]["input_cost_copper"] == 30
    assert rows[1]["nominal"]["input_cost_copper"] == 40


@pytest.mark.parametrize(
    "receipts,ceiling,reason",
    [(100, 20, "INPUT_PRICE_CEILING"), (20, 100, "SETTLED_CASH_SHORTFALL")],
)
def test_price_or_cash_abort_has_zero_supported_turnover(receipts, ceiling,
                                                          reason):
    nominal = (INPUT, 100 * HOUR, 100 * HOUR + 60, [[5, 10, 1]])
    result = chronological_jit_input_shadow(
        _tape(nominal),
        [_trade(receipts=receipts, ceiling=ceiling)],
        _risk(),
    )

    row = result["requests"][0]["nominal"]
    assert row["abort_reason"] == reason
    assert row["supported"] is False
    assert result["portfolio"]["nominal"][
        "supported_cash_funding_copper"
    ] == 0


def test_sidecar_is_identity_for_official_plan_and_risk():
    nominal = (INPUT, 100 * HOUR, 100 * HOUR + 60, [[5, 10, 1]])
    plan = [_trade()]
    risk = _risk()
    frozen_plan, frozen_risk = deepcopy(plan), deepcopy(risk)

    result = chronological_jit_input_shadow(_tape(nominal), plan, risk)

    assert plan == frozen_plan
    assert risk == frozen_risk
    assert result["official_metrics_inclusion"] is False
    assert result["production_plan_mutation"] is False
    assert result["ledger"]["contingent_v29_multi_turn_upper_bound"][
        "daily_cash_funding_turnover_gold"
    ] == risk["daily_notional_turnover_gold"]
    assert result["ledger"]["official_funded_one_turn_floor"][
        "daily_cash_funding_turnover_gold"
    ] == pytest.approx(plan[0]["cash_required"] / 10000)

    section = chronological_jit_input_shadow_section({
        "chronological_jit_input_shadow": result
    })
    assert "## Chronological JIT input shadow" in section
    assert any("zero official-metric inclusion" in line for line in section)

