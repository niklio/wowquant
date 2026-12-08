"""Research-only evidence priorities across known and unknown craft sleeves.

The production allocator cannot value a market for which it has no confirmed
flow, and an acquisition family just outside its isolated FDR threshold is not
a production trade.  This module ranks the *next evidence action* for those two
cases on one disclosed scale.  It never changes either sleeve's eligibility,
q-value, candidate set, or allocation.

The score is deliberately a decision-value proxy rather than forecast alpha:

``turnover opportunity x evidence-resolution weight x (1 + edge quality)``.

For a known zero-flow craft, turnover opportunity is exactly one minimal 24h
probe lot and Profiteer's sell rate is the resolution-weight proxy.  For an
unknown recipe just outside the acquisition threshold, opportunity is its
already-reported market turnover upper bound and ``FDR level / q`` is only a
threshold-proximity weight.  A q-value is not a posterior probability, so the
result is explicitly not expected deployable turnover or a capacity claim.
"""
from __future__ import annotations

import math


SCHEMA = "cross-sleeve-information-priority-1"
MIN_ZERO_FLOW_DAYS = 9
MAX_ZERO_FLOW_DAYS = 14
NEAR_FDR_MULTIPLE = 1.25
MAX_QUEUE_ROWS = 8
MAX_KNOWN_PROBES = 3
MAX_ACQUISITION_COLLECTIONS = 5


def _number(value, default=None):
    if (isinstance(value,bool) or not isinstance(value,(int,float))
            or not math.isfinite(float(value))):
        return default
    return float(value)


def _bounded(value, lower=0., upper=1.):
    value=_number(value,lower)
    return min(upper,max(lower,value))


def _inputs(row):
    values=row.get("inputs")
    if isinstance(values,dict):
        source=values.keys()
    else:
        source=(entry.get("item") for entry in row.get("ingredients",())
                if isinstance(entry,dict))
    result=[]
    for value in source:
        try:
            item=int(value)
        except (TypeError,ValueError):
            continue
        if item>0:
            result.append(item)
    return sorted(set(result))


def known_probe_information_metrics(row):
    """Return the one-next-probe information metrics for a zero-flow craft."""
    days=row.get("complete_confirmed_days")
    sure=_number(row.get("confirmed_sure_units"))
    if (type(days) is not int or not MIN_ZERO_FLOW_DAYS<=days<=MAX_ZERO_FLOW_DAYS
            or sure is None or abs(sure)>1e-12):
        return None
    funding=_number(row.get("funding_required_copper"))
    rate=_number(row.get("profiteer_sell_rate"))
    hours=_number(row.get("listing_hours"),24.)
    if funding is None or funding<=0 or rate is None or rate<=0 or hours<=0:
        return None
    # A bounded evidence action is one lot, not faction-wide inferred demand.
    turns=min(1.,24./hours)
    opportunity=funding/10_000*turns
    resolution=_bounded(rate)
    gain=max(0.,_number(row.get("full_sale_net_gain_copper"),0.))/10_000
    edge_quality=(gain/(opportunity+gain)
                  if opportunity+gain>0 else 0.)
    weighted=opportunity*resolution
    score=weighted*(1.+edge_quality)
    return {
        "turnover_information_opportunity_gold_per_day":opportunity,
        "evidence_resolution_weight_proxy":resolution,
        "resolution_weight_source":"Profiteer sell rate",
        "marginal_turnover_information_gain_proxy_gold_per_day":weighted,
        "edge_quality_proxy":edge_quality,
        "marginal_information_priority_score":score,
        "score_is_expected_turnover_forecast":False,
        "score_is_production_capacity":False,
    }


def acquisition_information_metrics(row):
    """Return one-next-day metrics for an acquisition family near FDR pass."""
    if row.get("acquisition_fdr_pass") is not False:
        return None
    q=_number(row.get("acquisition_fdr_q"))
    level=_number(row.get("acquisition_fdr_level"))
    if (q is None or level is None or level<=0 or q<=level
            or q>level*NEAR_FDR_MULTIPLE+1e-12):
        return None
    turnover=_number(row.get("operational_daily_turnover_gold"))
    source="verified operational turnover"
    if turnover is None:
        turnover=_number(row.get(
            "market_daily_turnover_gold",row.get("daily_turnover_gold")
        ))
        source="market turnover upper bound"
        robust=_number(row.get(
            "market_robust_daily_pnl_gold",row.get("robust_daily_pnl_gold")
        ),0.)
    else:
        robust=_number(row.get("operational_robust_daily_pnl_gold"),0.)
    if turnover is None or turnover<=0 or robust<=0:
        return None
    # Threshold proximity is a ranking weight, not a probability that another
    # observation will cross the threshold.
    proximity=_bounded(level/q)
    edge_quality=max(0.,robust)/(turnover+max(0.,robust))
    weighted=turnover*proximity
    score=weighted*(1.+edge_quality)
    return {
        "turnover_information_opportunity_gold_per_day":turnover,
        "turnover_information_opportunity_source":source,
        "evidence_resolution_weight_proxy":proximity,
        "resolution_weight_source":"acquisition FDR threshold proximity (level / q)",
        "marginal_turnover_information_gain_proxy_gold_per_day":weighted,
        "edge_quality_proxy":edge_quality,
        "marginal_information_priority_score":score,
        "score_is_expected_turnover_forecast":False,
        "score_is_production_capacity":False,
    }


def _known_action(row,live):
    live=live or {}
    ready=live.get("execution_status")=="READY_FOR_MANUAL_EXPERIMENT"
    blockers=list(live.get("blockers") or [])
    ingredients=_inputs(live or row)
    return {
        "sleeve":"known_zero_confirmed_flow",
        "item":int(row["item"]),
        "name":str(row.get("name",row["item"])),
        "recipe":str(row.get("recipe") or ""),
        "complete_confirmed_days":int(row["complete_confirmed_days"]),
        "confirmed_sure_units":float(row["confirmed_sure_units"]),
        "next_action":(
            "post and track one minimal 24h exploration lot"
            if ready else
            "refresh the complete addon output/input books, then reprice one minimal 24h exploration lot"
        ),
        "actionable_data_collection":True,
        "capital_probe_ready":ready,
        "manual_experiment_ready":ready,
        "capital_execution_authorized":False,
        "production_execution_authorized":False,
        "capital_at_risk_gold":max(
            0.,_number((live or row).get("guaranteed_downside_copper"),0.)
        )/10_000,
        "required_item_ids":[int(row["item"]),*ingredients],
        "blockers":blockers,
        **known_probe_information_metrics(row),
    }


def _acquisition_action(row):
    missing=[str(value) for value in row.get("blockers",())
             if str(value)!="unknown_recipe"]
    return {
        "sleeve":"near_fdr_recipe_acquisition",
        "item":int(row["item"]),
        "name":str(row.get("name",row["item"])),
        "recipe":str(row.get("spell") or ""),
        "acquisition_fdr_q":float(row["acquisition_fdr_q"]),
        "acquisition_fdr_level":float(row["acquisition_fdr_level"]),
        "next_action":(
            "collect one additional complete paired output/input market-flow day and verify missing unlock/operation metadata"
        ),
        "actionable_data_collection":True,
        "capital_probe_ready":False,
        "manual_experiment_ready":False,
        "capital_execution_authorized":False,
        "production_execution_authorized":False,
        "capital_at_risk_gold":0.,
        "required_item_ids":[int(row["item"]),*_inputs(row)],
        "blockers":["unknown recipe",*missing],
        **acquisition_information_metrics(row),
    }


def _rank(rows):
    return sorted(
        rows,
        key=lambda row:(-row["marginal_information_priority_score"],
                        -row["marginal_turnover_information_gain_proxy_gold_per_day"],
                        row["item"],row["recipe"]),
    )


def _turnover_context(risk):
    risk=risk or {}
    fraction=_number(risk.get("daily_capital_turnover_fraction"))
    target=_number(risk.get("daily_capital_turnover_target"))
    notional=_number(risk.get("daily_notional_turnover_gold"))
    equity=None
    if fraction is not None and fraction>0 and notional is not None:
        equity=notional/fraction
    gap=(max(0.,(target-fraction)*equity)
         if target is not None and fraction is not None and equity is not None
         else None)
    return {
        "production_equity_gold":equity,
        "production_turnover_fraction":fraction,
        "production_turnover_target_fraction":target,
        "production_turnover_gap_gold_per_day":gap,
    }


def build_information_priority_queue(
        known_public, acquisition_rows, *, known_live=(), production_risk=None,
        production_report_ts=None, queue_limit=MAX_QUEUE_ROWS,
        known_limit=MAX_KNOWN_PROBES,
        acquisition_limit=MAX_ACQUISITION_COLLECTIONS):
    """Build a bounded deterministic evidence-action queue across both sleeves."""
    for name,value in (("queue_limit",queue_limit),("known_limit",known_limit),
                       ("acquisition_limit",acquisition_limit)):
        if type(value) is not int or value<0:
            raise ValueError(f"{name} must be a nonnegative integer")
    live_by_item={int(row["item"]):row for row in known_live
                  if isinstance(row,dict) and "item" in row}
    known=[]
    for row in known_public:
        metrics=known_probe_information_metrics(row)
        if metrics is not None:
            known.append(_known_action(row,live_by_item.get(int(row["item"]))))
    acquisition=[]
    for row in acquisition_rows:
        metrics=acquisition_information_metrics(row)
        if metrics is not None:
            acquisition.append(_acquisition_action(row))
    known_ranked=_rank(known)
    acquisition_ranked=_rank(acquisition)
    selected=[*known_ranked[:known_limit],
              *acquisition_ranked[:acquisition_limit]]
    selected=_rank(selected)[:queue_limit]
    for rank,row in enumerate(selected,1):
        row["priority_rank"]=rank
    context=_turnover_context(production_risk)
    return {
        "schema":SCHEMA,
        "research_only":True,
        "production_eligibility_modified":False,
        "production_fdr_universe_modified":False,
        "production_report_ts":production_report_ts,
        **context,
        "score_definition":(
            "turnover information opportunity x evidence-resolution weight proxy "
            "x (1 + bounded edge-quality proxy)"
        ),
        "score_interpretation":(
            "ranking proxy for the next evidence action; not expected alpha, "
            "deployable turnover, a posterior pass probability, or additive capacity"
        ),
        "limits":{
            "queue_rows":queue_limit,
            "known_capital_probes":known_limit,
            "acquisition_data_collections":acquisition_limit,
            "known_zero_flow_day_range":[MIN_ZERO_FLOW_DAYS,MAX_ZERO_FLOW_DAYS],
            "near_fdr_multiple":NEAR_FDR_MULTIPLE,
        },
        "candidate_counts":{
            "known_zero_flow":len(known_ranked),
            "near_fdr_acquisition":len(acquisition_ranked),
            "selected":len(selected),
        },
        "selected_resolution_weighted_proxy_sum_gold_per_day":sum(
            row["marginal_turnover_information_gain_proxy_gold_per_day"]
            for row in selected
        ),
        "selected_proxy_sum_is_additive_capacity":False,
        "queue":selected,
    }
