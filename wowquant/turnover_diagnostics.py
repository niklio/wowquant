"""Causal diagnostics for the mechanism behind repeated capital turns.

Turnover is not an allocator reward. These helpers expose the observed
serial-lot mechanics needed to test whether faster recycling eventually
improves out-of-sample Sharpe: per-cycle return, holding/release time, output
price drift and forfeited-deposit drag. They deliberately do not invent input
slippage from a public output tape.
"""

from __future__ import annotations

import math
from statistics import mean, stdev

from .tape import HOUR


def _finite_number(value):
    return (not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(value))


def rolling_cycle_diagnostics(outcome, candidate):
    """Return compact per-cycle evidence from one exact serial replay.

    ``frozen_rolling_outcome`` freezes the opening policy and applies later
    observations only after the decision. Its cycle summaries are therefore
    safe prospective diagnostics. Completion and settlement times remain
    hourly proxies because the public feed has no intra-hour auction identity.
    """
    unavailable={
        "available":False,
        "reason":"exact_serial_cycle_trace_unavailable",
        "input_slippage_observed":False,
        "input_slippage_blocker":(
            "public output flow does not identify the player's input fills; "
            "use complete decision-time and replacement input ladders"
        ),
    }
    if not isinstance(outcome, dict):
        return unavailable
    trace=outcome.get("trace") or {}
    summaries=trace.get("cycle_summaries")
    forecast=(candidate or {}).get("forecast") or {}
    if (outcome.get("rolling_sequential_recycling_exact") is not True
            or not isinstance(summaries, list) or not summaries):
        return unavailable
    numeric={
        "output":(candidate or {}).get("output"),
        "cost":(candidate or {}).get("cost"),
        "deposit":(candidate or {}).get("deposit"),
        "target":(candidate or {}).get("target"),
        "batches":forecast.get("state_batches"),
        "mark":outcome.get("mark_per_unit"),
    }
    if (any(not _finite_number(value) for value in numeric.values())
            or numeric["output"]<=0 or numeric["batches"]<=0
            or numeric["cost"]<0 or numeric["deposit"]<0
            or numeric["target"]<=0 or numeric["mark"]<0):
        return {**unavailable,"reason":"invalid_cycle_accounting_inputs"}

    output=float(numeric["output"])
    cost=float(numeric["cost"])
    deposit=float(numeric["deposit"])
    target=float(numeric["target"])
    batches=float(numeric["batches"])
    mark=float(numeric["mark"])
    funding=batches*(cost+deposit)
    cycles=[]
    for index,summary in enumerate(summaries):
        if not isinstance(summary,dict):
            return {**unavailable,"reason":"invalid_cycle_summary"}
        sold=float(summary.get("sold_units",0) or 0)
        receipts=float(summary.get("fee_net_receipts",0) or 0)
        lost=float(summary.get("lost_deposits",0) or 0)
        remaining=float(summary.get("remaining_units",0) or 0)
        if (not all(_finite_number(value)
                    for value in (sold,receipts,lost,remaining))
                or min(sold,receipts,lost,remaining)<0):
            return {**unavailable,"reason":"invalid_cycle_cash_flow"}
        sold_batches=sold/output
        unsold_batches=max(0.,batches-sold_batches)
        pnl=(receipts-sold_batches*cost
             +unsold_batches*(output*mark-cost)-lost)
        priced=summary.get("priced_events") or []
        priced_units=priced_notional=0.
        for event in priced:
            if (not isinstance(event,(tuple,list)) or len(event)!=4
                    or not _finite_number(event[1])
                    or not _finite_number(event[3])
                    or event[1]<0 or event[3]<=0):
                return {**unavailable,"reason":"invalid_cycle_priced_event"}
            priced_units+=float(event[1])
            priced_notional+=float(event[1])*float(event[3])
        average_price=(priced_notional/priced_units if priced_units else None)
        start=summary.get("start_ts")
        completion=summary.get("completion_ts")
        settled=summary.get("settled_ts")
        start=float(start) if _finite_number(start) else None
        completion=float(completion) if _finite_number(completion) else None
        settled=float(settled) if _finite_number(settled) else None
        completed=(completion is not None and settled is not None
                   and start is not None and completion>=start
                   and settled>=completion)
        holding=((completion-start)/HOUR if completed else None)
        release=((settled-start)/HOUR if completed else None)
        settlement=((settled-completion)/HOUR if completed else None)
        cycles.append({
            "cycle":int(summary.get("cycle",index)),
            "completed":completed,
            "sold_units":sold,
            "remaining_units":remaining,
            "holding_hours":holding,
            "capital_release_hours":release,
            "settlement_lag_hours":settlement,
            "pnl_copper":pnl,
            "pnl_per_opening_batch_copper":pnl/batches,
            "return_on_opening_funding":(pnl/funding if funding else None),
            "lost_deposits_copper":lost,
            "lost_deposits_per_opening_batch_copper":lost/batches,
            "postings":int(summary.get("postings",0) or 0),
            "cancellations":int(summary.get("cancellations",0) or 0),
            "expirations":int(summary.get("expirations",0) or 0),
            "average_realized_listing_price_copper":average_price,
            "listing_price_delta_vs_frozen_target_copper_per_unit":(
                average_price-target if average_price is not None else None
            ),
        })
    completed=[row for row in cycles if row["completed"]]
    returns=[row["return_on_opening_funding"] for row in cycles
             if row["return_on_opening_funding"] is not None]
    first=returns[0] if returns else None
    later=mean(returns[1:]) if len(returns)>1 else None
    total_pnl=sum(row["pnl_copper"] for row in cycles)
    reported=outcome.get("daily_pnl_copper")
    reconciled=(_finite_number(reported)
                and math.isclose(total_pnl,float(reported),rel_tol=0.,abs_tol=1e-7))
    return {
        "available":True,
        "basis":"causal_exact_serial_rolling_cycle_trace",
        "timing_resolution":"hourly_public_flow_proxy",
        "cycle_count":len(cycles),
        "completed_cycle_count":len(completed),
        "incomplete_cycle_count":len(cycles)-len(completed),
        "cycles":cycles,
        "first_cycle_return_on_opening_funding":first,
        "later_cycle_mean_return_on_opening_funding":later,
        "inter_cycle_pair_available":first is not None and later is not None,
        "mean_completed_holding_hours":(
            mean(row["holding_hours"] for row in completed)
            if completed else None
        ),
        "mean_completed_capital_release_hours":(
            mean(row["capital_release_hours"] for row in completed)
            if completed else None
        ),
        "total_lost_deposits_copper":sum(
            row["lost_deposits_copper"] for row in cycles
        ),
        "lost_deposits_per_opening_batch_copper":sum(
            row["lost_deposits_copper"] for row in cycles
        )/batches,
        "cycle_pnl_reconciles_to_daily_total":bool(reconciled),
        "input_slippage_observed":False,
        "input_slippage_blocker":unavailable["input_slippage_blocker"],
    }


def inter_cycle_return_correlation(diagnostics):
    """Estimate the pooled Cycle-1/later-cycle return relationship.

    The result is unavailable with fewer than three paired item-days or zero
    dispersion. It is an attribution diagnostic, not a sizing input.
    """
    pairs=[
        (float(row["first_cycle_return_on_opening_funding"]),
         float(row["later_cycle_mean_return_on_opening_funding"]))
        for row in diagnostics
        if (isinstance(row,dict) and row.get("available") is True
            and _finite_number(row.get("first_cycle_return_on_opening_funding"))
            and _finite_number(row.get("later_cycle_mean_return_on_opening_funding")))
    ]
    result={
        "paired_cycle_item_days":len(pairs),
        "minimum_pairs_required":3,
        "correlation":None,
        "production_sizing_input":False,
    }
    if len(pairs)<3:
        return {**result,"status":"insufficient_paired_cycle_days"}
    first=[row[0] for row in pairs]
    later=[row[1] for row in pairs]
    first_sd=stdev(first)
    later_sd=stdev(later)
    if first_sd<=0 or later_sd<=0:
        return {**result,"status":"zero_pair_dispersion"}
    first_mean=mean(first)
    later_mean=mean(later)
    covariance=sum(
        (x-first_mean)*(y-later_mean) for x,y in pairs
    )/(len(pairs)-1)
    return {
        **result,
        "status":"diagnostic_estimate_available",
        "correlation":covariance/(first_sd*later_sd),
    }
