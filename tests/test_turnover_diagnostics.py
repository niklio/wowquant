import pytest

from wowquant.forward import summarize
from wowquant.turnover_diagnostics import (
    inter_cycle_return_correlation,
    rolling_cycle_diagnostics,
)


def candidate():
    return {
        "output":1,"cost":40,"deposit":1,"target":99,
        "forecast":{"state_batches":2},
    }


def outcome(first_pnl_shift=0, later_pnl_shift=0):
    # Two completely sold two-unit lots. Fee-net receipts already include the
    # auction cut, exactly as frozen_rolling_outcome supplies them.
    return {
        "rolling_sequential_recycling_exact":True,
        "mark_per_unit":30,
        "daily_pnl_copper":18+first_pnl_shift+later_pnl_shift,
        "trace":{"cycle_summaries":[
            {
                "cycle":0,"start_ts":0,"completion_ts":3600,
                "settled_ts":7200,"sold_units":2,
                "fee_net_receipts":94+first_pnl_shift,
                "lost_deposits":1,"remaining_units":0,
                "postings":2,"cancellations":1,"expirations":0,
                "priced_events":[(3600,2,99,50)],
            },
            {
                "cycle":1,"start_ts":7200,"completion_ts":10800,
                "settled_ts":14400,"sold_units":2,
                "fee_net_receipts":86+later_pnl_shift,
                "lost_deposits":1,"remaining_units":0,
                "postings":1,"cancellations":0,"expirations":0,
                "priced_events":[(10800,2,90,45)],
            },
        ]},
    }


def test_cycle_diagnostics_reconcile_timing_returns_and_relist_drag():
    diagnostic=rolling_cycle_diagnostics(outcome(),candidate())

    assert diagnostic["available"] is True
    assert diagnostic["cycle_count"]==2
    assert diagnostic["completed_cycle_count"]==2
    assert diagnostic["mean_completed_holding_hours"]==pytest.approx(1)
    assert diagnostic["mean_completed_capital_release_hours"]==pytest.approx(2)
    assert diagnostic["total_lost_deposits_copper"]==2
    assert diagnostic["lost_deposits_per_opening_batch_copper"]==1
    assert diagnostic["cycle_pnl_reconciles_to_daily_total"] is True
    assert diagnostic["inter_cycle_pair_available"] is True
    assert diagnostic["input_slippage_observed"] is False
    first,later=diagnostic["cycles"]
    assert first["pnl_copper"]==13
    assert later["pnl_copper"]==5
    assert first["listing_price_delta_vs_frozen_target_copper_per_unit"]==-49
    assert later["listing_price_delta_vs_frozen_target_copper_per_unit"]==-54


def test_cycle_diagnostics_fail_closed_without_exact_serial_trace():
    diagnostic=rolling_cycle_diagnostics(
        {"rolling_sequential_recycling_exact":False},candidate()
    )

    assert diagnostic["available"] is False
    assert diagnostic["reason"]=="exact_serial_cycle_trace_unavailable"
    assert diagnostic["input_slippage_observed"] is False


def test_inter_cycle_correlation_waits_for_three_pairs_and_never_sizes():
    rows=[
        rolling_cycle_diagnostics(outcome(shift,2*shift),candidate())
        for shift in (0,5,10)
    ]

    insufficient=inter_cycle_return_correlation(rows[:2])
    estimate=inter_cycle_return_correlation(rows)

    assert insufficient["correlation"] is None
    assert insufficient["status"]=="insufficient_paired_cycle_days"
    assert estimate["status"]=="diagnostic_estimate_available"
    assert estimate["correlation"]==pytest.approx(1)
    assert estimate["production_sizing_input"] is False


def test_forward_summary_exports_research_only_turnover_mechanism():
    diagnostic=rolling_cycle_diagnostics(outcome(),candidate())
    rows=[
        {"selected":True,"turnover_mechanism_diagnostics":diagnostic},
    ]

    research=summarize(rows,[])["turnover_mechanism_research"]

    assert research["production_sizing_input"] is False
    assert research["exact_serial_cycle_diagnostic_rows"]==1
    assert research["completed_serial_cycles"]==2
    assert research["mean_completed_holding_hours"]==pytest.approx(1)
    assert research["mean_completed_capital_release_hours"]==pytest.approx(2)
    assert research["observed_lost_relist_deposits_gold"]==pytest.approx(.0002)
    assert research["inter_cycle_return_correlation"]["correlation"] is None
    assert research["input_slippage_observed"] is False
