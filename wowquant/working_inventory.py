"""Fund future craft cycles without inflating the live auction lot.

The ordinary forecast sizes what can be crafted and posted now.  A profitable
recipe can nevertheless justify buying more of its raw materials while the
visible input curve is favorable.  This module keeps that working inventory a
separate plan row: raw inputs are bought and held, while the ordinary posting
cadence and output-impact estimate stay unchanged.

Capacity is not a NAV percentage.  Every possible buffer size is priced on the
remaining point-in-time input ladder.  The eventual per-batch forecast inherits
the ordinary, multiplicity-adjusted craft paths, pays the larger buffer basis, and
increases the probability of the explicit crash state over the lower-quartile
liquidation horizon.  The selected point globally maximizes robust eventual
P&L subject to the residual curve and genuinely idle cash.  After selecting a
buffer, every remaining craft is re-priced on the newly residual ladders, so
several independent buffers may be funded without reusing shared depth.
"""
from __future__ import annotations

import math

import numpy as np

from .forecasts import observed_buy_curve


WORKING_INVENTORY = "working_inventory"
CRASH_PROBABILITY_PER_DAY = .04


def _consume(levels, units):
    """Return a ladder after consuming ``units`` from its cheapest tiers."""
    left=int(units)
    residual=[]
    for price,quantity in levels:
        take=min(left,int(quantity))
        left-=take
        remaining=int(quantity)-take
        if remaining:
            residual.append((float(price),remaining))
    return residual if left==0 else []


def _curve_cost(levels, units):
    """Return exact cost and worst unit price for a ladder prefix."""
    left=int(units)
    total=0.
    worst=0.
    for price,quantity in levels:
        take=min(left,int(quantity))
        if take:
            total+=take*float(price)
            worst=float(price)
            left-=take
        if not left:
            return total,worst
    return None


def _forecast_lookup(session, plan_row):
    requested_mode=(plan_row.get("forecast") or {}).get("mode_id")
    for forecast in session.forecasts:
        candidate=forecast.candidate
        candidate_mode=(candidate.forecast or {}).get("mode_id")
        target_matches=(plan_row.get("target") is None
                        or candidate.target==plan_row.get("target"))
        mode_matches=(candidate_mode==requested_mode if requested_mode is not None
                      else target_matches)
        if (candidate.key==plan_row.get("key")
                and candidate.listing_hours==plan_row.get("listing_hours")
                and mode_matches):
            return forecast
    return None


def _mark_risk(session, inputs, total_cost):
    """Conservative one-day raw-input mark risk and CVaR-style tail loss.

    The current archive is short, so do not pretend the empirical lower tail is
    well estimated.  Blend ingredient price sigmas by current cost weight and
    retain the model's explicit 40% common-crash state.  This risk is reported
    and added to whole-book dispersion; it is not mislabeled as realized loss.
    """
    weights=[]
    for item,units in inputs.items():
        q=session.tape.get(item,session.hour)
        if not q or q.ask<=0:
            continue
        weights.append((units*q.ask,item))
    denom=sum(weight for weight,_ in weights)
    variance=0.
    for weight,item in weights:
        forecast=session.price_forecast(item)
        sigma=float((forecast or {}).get("sigma",session.cfg["cold_start_daily_volatility"]))
        variance+=(weight/denom if denom else 0.)*sigma**2
    sigma=math.sqrt(max(0.,variance))
    # With a 4% crash state, the worst 5% consists of 4% at -40% and 1% from
    # the ordinary two-sigma tail.  This is deliberately more conservative
    # than an iid normal CVaR fitted to a dozen daily observations.
    ordinary_tail=max(.0,2.05*sigma)
    cvar_fraction=(.04*.40+.01*ordinary_tail)/.05
    return sigma,total_cost*cvar_fraction


def _opportunity(session, core, forecast, plan, cash_budget):
    candidate=forecast.candidate
    # ``forecast.candidate`` is the unallocated source candidate.  The selected
    # core row is a copied candidate after the ordinary evidence haircut and
    # duration choice, so buffer economics must inherit that row rather than
    # resurrecting unweighted alpha from the source object.
    f=core.get("forecast") or {}
    evidence_weight=float(f.get("ordinary_evidence_weight",0) or 0)
    core_robust=float(core.get("robust_pnl",0))
    core_mean=float(core.get("mean_pnl",0))
    core_stress=float(core.get("stress_pnl",candidate.stress_pnl))
    core_cost=float(core.get("cost",candidate.cost))
    if (core.get("strategy")!="craft" or evidence_weight<=0
            or core_robust<=0 or f.get("cash_profit_if_sold",0)<=0):
        return None
    # Replenishable NPC inputs are available on demand at the modeled source
    # price. Warehousing them cannot create extra cheap-ladder capacity and
    # would only turn a sourcing assumption into misleading deployed capital.
    if f.get("vendor_input_sources"):
        return None
    quantiles=f.get("output_price_compatible_units_quantiles") or {}
    retained=float(f.get("output_capacity_ceiling_units_per_day",0))
    p50=min(float(quantiles.get("p50",0)),retained) if retained>0 else 0.
    p25=min(float(quantiles.get("p25",0)),retained) if retained>0 else 0.
    # A zero lower-quartile flow item has no evidence for a persistent buffer;
    # it may still be an excellent intermittent live trade.
    if p25<=0 or p50<=0:
        return None

    immediate={}
    for row in plan:
        # High-turn ordinary modes price and reserve one full day of inputs,
        # not only the opening lot. A staged buffer begins after that same
        # aggregate prefix so it cannot reuse cheap units already assigned to
        # intraday replenishment.
        priced_batches=int((row.get("forecast") or {}).get(
            "input_daily_batches_priced",row.get("batches",0)
        ))
        for item,units in row.get("inputs",{}).items():
            immediate[item]=immediate.get(item,0)+int(units)*priced_batches

    curves={}
    capacity=math.inf
    for item,required in candidate.inputs.items():
        q=session.tape.get(item,session.hour)
        curve=observed_buy_curve(session.tape,item,q,session.decision_time or q.ts if q else None)
        if not curve or curve.get("method")!="complete visible ask ladder":
            return None
        residual=_consume(curve["levels"],immediate.get(item,0))
        if not residual:
            return None
        available=sum(quantity for _,quantity in residual)
        capacity=min(capacity,available//required)
        curves[item]={"full":curve["levels"],"residual":residual,
                      "immediate":immediate.get(item,0),"required":required}
    if not math.isfinite(capacity) or capacity<1:
        return None

    best=None
    frontier=[]
    for batches in range(1,int(capacity)+1):
        component_costs={}
        component_worst={}
        buffer_cost=0.
        shared_cost_ceilings={}
        feasible=True
        for item,data in curves.items():
            units=batches*data["required"]
            priced=_curve_cost(data["residual"],units)
            combined=_curve_cost(data["full"],data["immediate"]+units)
            if priced is None or combined is None:
                feasible=False
                break
            cost,worst=priced
            component_costs[item]=cost
            component_worst[item]=worst
            shared_cost_ceilings[item]=combined[0]
            buffer_cost+=cost
        if not feasible or buffer_cost>cash_budget+1e-9:
            break
        average_cost=buffer_cost/batches
        cost_increase=average_cost-core_cost
        median_days=max(1.,batches*candidate.output/p50)
        lower_days=max(1.,batches*candidate.output/p25)
        # Size the systemic state on the slower, lower-quartile liquidation
        # path.  The p50 horizon remains the operating/base-case estimate, but
        # it is too optimistic for a stress-capacity decision.
        crash_probability=1-(1-CRASH_PROBABILITY_PER_DAY)**lower_days
        extra_crash=max(0.,crash_probability-CRASH_PROBABILITY_PER_DAY)
        # Candidate mean/robust/stress are already per recipe batch and include
        # fees, deposits, partial fills, HAC uncertainty and the base crash.
        robust_per_batch=(core_robust-cost_increase
                          -extra_crash*max(0.,core_mean-core_stress))
        total_robust=batches*robust_per_batch
        row={"batches":batches,"buffer_cost":buffer_cost,
             "average_cost":average_cost,"robust_per_batch":robust_per_batch,
             "robust_total":total_robust,"liquidation_days_p50":median_days,
             "liquidation_days_p25":lower_days,"crash_probability":crash_probability,
             "component_costs":component_costs,"component_worst":component_worst,
             "shared_cost_ceilings":shared_cost_ceilings}
        frontier.append(row)
        if robust_per_batch>0 and (best is None or total_robust>best["robust_total"]):
            best=row
    if best is None:
        return None

    inputs=dict(candidate.inputs)
    input_prices={item:math.ceil(best["component_worst"][item]) for item in inputs}
    daily_eventual=best["robust_total"]/best["liquidation_days_p50"]
    mark_sigma,mark_cvar=_mark_risk(
        session,{item:units*best["batches"] for item,units in inputs.items()},
        best["buffer_cost"],
    )
    core_batches=int(core.get("ordinary_post_batches",core.get("batches",0)))
    core_units=int(core.get("ordinary_post_units",core_batches*candidate.output))
    ordinary_hours=int(core.get("ordinary_post_listing_hours",
                                core.get("listing_hours",candidate.listing_hours)))
    row={
        "key":f"{WORKING_INVENTORY}:{candidate.item}:{candidate.recipe or 0}",
        "strategy":WORKING_INVENTORY,
        "item":candidate.item,
        "name":f"{candidate.name} raw-material buffer",
        "cluster":candidate.cluster,
        "recipe":candidate.recipe,
        "output":candidate.output,
        "inputs":inputs,
        "input_prices":input_prices,
        "input_caps":{item:sum(qty for _,qty in data["residual"])
                      for item,data in curves.items()},
        "cost":best["average_cost"],
        "deposit":0,
        "target":core.get("target",candidate.target),
        "fill_probability":core.get("fill_probability",candidate.fill_probability),
        "sigma":mark_sigma,
        "history_n":candidate.history_n,
        "max_batches":best["batches"],
        "minutes":0,
        "live_depth":False,
        "blockers":[],
        "mean_pnl":core_mean-(best["average_cost"]-core_cost),
        "robust_pnl":best["robust_per_batch"],
        "pnl_sd":mark_sigma*best["average_cost"],
        "stress_pnl":core_stress-(best["average_cost"]-core_cost),
        # This is the future liquidation policy for the staged inputs.  It may
        # differ from the ordinary lot posted today.
        "listing_hours":core.get("listing_hours",candidate.listing_hours),
        "batches":best["batches"],
        "quantity":best["batches"]*candidate.output,
        "cash_required":best["buffer_cost"],
        "relist_reserve":0.,
        "cash_required_with_relist_reserve":best["buffer_cost"],
        "expected_pnl":best["robust_total"],
        "expected_daily_pnl":daily_eventual,
        "capital_turns_per_day":1/best["liquidation_days_p50"],
        "status":"CONDITIONAL_RESEARCH_ONLY",
        "execution_status":"BLOCKED",
        "forecast":{
            "model":f.get("model"),
            "execution_mode":WORKING_INVENTORY,
            "working_inventory":True,
            "source_forecast_key":candidate.key,
            "source_listing_hours":core.get("listing_hours",candidate.listing_hours),
            "ordinary_evidence_weight":evidence_weight,
            "source_unweighted_robust_pnl":f.get("unweighted_robust_pnl"),
            "source_evidence_weighted_robust_pnl":core_robust,
            "ordinary_post_batches":core_batches,
            "ordinary_post_units":core_units,
            "ordinary_post_listing_hours":ordinary_hours,
            "input_curve_method":"complete visible ask ladder residual after immediate plan",
            # Live validation must re-price the same full daily ordinary
            # prefix that this residual frontier consumed.  Opening batches
            # alone are smaller for serial high-turn policies and would make
            # the combined buffer ceiling vacuous.
            "ordinary_input_prefix_units":{
                item:data["immediate"] for item,data in curves.items()
            },
            "input_total_costs":best["component_costs"],
            "shared_input_total_cost_ceilings":best["shared_cost_ceilings"],
            "average_input_cost_per_batch":best["average_cost"],
            "output_price_target":core.get("target",candidate.target),
            "minimum_fee_net_output_price":math.ceil(
                best["average_cost"]/(candidate.output*(1-session.cfg["faction_cut"]))
            ),
            "output_flow_units_p25":p25,
            "output_flow_units_p50":p50,
            "liquidation_days_p25":best["liquidation_days_p25"],
            "liquidation_days_p50":best["liquidation_days_p50"],
            "crash_horizon":"lower-quartile output-flow liquidation",
            "cumulative_crash_probability":best["crash_probability"],
            "robust_eventual_pnl_per_batch":best["robust_per_batch"],
            "robust_eventual_pnl_total":best["robust_total"],
            "daily_mark_sigma_fraction":mark_sigma,
            "daily_mark_cvar95":mark_cvar,
            "capacity_method":"global robust working-inventory frontier on residual input ladders",
            "frontier_points":len(frontier),
            "frontier_optimum_batches":best["batches"],
            "prospective_validation_status":"working_inventory_unvalidated",
        },
    }
    return row


def attach_working_inventory(session, plan, risk, cash, equity):
    """Append empirically supported raw-material buffers.

    The ordinary allocator runs first.  Only its genuinely discretionary idle
    cash is eligible, so this cannot consume the protected cancel/relist pool.
    Selection is sequential: after each highest-robust frontier is accepted,
    all remaining opportunities are re-priced against the augmented plan.
    Thus independent input curves can diversify the buffer, while recipes that
    share a reagent compete for the same exact ladder prefix.
    """
    # decide() may attach assessed alternate durations for this one pass.  The
    # payload is private and must never leak into JSON, shadow portfolios or
    # forward evidence.
    duration_sources=risk.get("_working_inventory_sources")
    base_risk={key:value for key,value in risk.items()
               if key!="_working_inventory_sources"}
    if not plan or equity<=0:
        return plan,base_risk
    budget=max(0.,float(base_risk.get("discretionary_idle_cash_gold",0))*10000)
    if budget<=0:
        return plan,base_risk
    cores=(list(duration_sources) if duration_sources is not None else
           [row for row in plan if row.get("strategy")=="craft"])
    out=list(plan)
    remaining=budget
    chosen=[]
    selected_sources=set()
    initial_opportunity_count=0
    while remaining>0:
        by_source={}
        for core in cores:
            # A recipe/output may expose several future liquidation durations,
            # but raw materials are funded only once.  Re-evaluate every mode
            # on the newly residual ladders, then retain the best duration for
            # this source family.
            source=(core.get("key"),core.get("item"),core.get("recipe"))
            if source in selected_sources:
                continue
            forecast=_forecast_lookup(session,core)
            if forecast:
                opportunity=_opportunity(session,core,forecast,out,remaining)
                if opportunity:
                    prior=by_source.get(source)
                    if (prior is None or
                            opportunity["forecast"]["robust_eventual_pnl_total"]
                            > prior[1]["forecast"]["robust_eventual_pnl_total"]):
                        by_source[source]=(core,opportunity)
        opportunities=list(by_source.values())
        if not chosen:
            initial_opportunity_count=len(opportunities)
        if not opportunities:
            break
        core,buffer=max(
            opportunities,
            key=lambda pair:pair[1]["forecast"]["robust_eventual_pnl_total"],
        )
        funding=float(buffer["cash_required"])
        if funding<=0 or funding>remaining+1e-9:
            break
        chosen.append(buffer)
        out.append(buffer)
        selected_sources.add((core.get("key"),core.get("item"),core.get("recipe")))
        remaining=max(0.,remaining-funding)
    if not chosen:
        return plan,base_risk
    funding=sum(float(buffer["cash_required"]) for buffer in chosen)
    updated=dict(base_risk)
    gold=funding/10000
    # These rows are an unfunded research frontier, not part of the selected
    # executable portfolio.  Keep every diagnostic under an explicit
    # ``research`` name so downstream consumers cannot mistake hypothetical
    # capacity for committed capital or target attainment.
    updated["working_inventory_research_funding_gold"]=gold
    updated["working_inventory_research_capacity_gold"]=gold
    updated["working_inventory_research_robust_eventual_pnl_gold"]=sum(
        buffer["forecast"]["robust_eventual_pnl_total"] for buffer in chosen
    )/10000
    updated["working_inventory_research_amortized_robust_pnl_gold"]=sum(
        buffer["expected_daily_pnl"] for buffer in chosen
    )/10000
    # This alpha is an eventual liquidation estimate for a multi-cycle raw
    # buffer.  Keep the allocator's one-day expected-P&L and turnover metrics
    # unchanged rather than mixing incompatible horizons.
    updated["working_inventory_in_official_daily_alpha"]=False
    updated["working_inventory_in_official_daily_turnover"]=False
    updated["working_inventory_in_official_deployment"]=False
    updated["working_inventory_research_buffer_count"]=len(chosen)
    updated["working_inventory_research_liquidation_days_p25"]=max(
        buffer["forecast"]["liquidation_days_p25"] for buffer in chosen
    )
    updated["working_inventory_research_liquidation_days_p50"]=max(
        buffer["forecast"]["liquidation_days_p50"] for buffer in chosen
    )
    updated["working_inventory_research_buffers"]=[{
        "key":buffer["key"],
        "item":buffer["item"],
        "name":buffer["name"],
        "funding_gold":buffer["cash_required"]/10000,
        "robust_eventual_pnl_gold":buffer["forecast"]["robust_eventual_pnl_total"]/10000,
        "amortized_robust_pnl_gold":buffer["expected_daily_pnl"]/10000,
        "liquidation_days_p50":buffer["forecast"]["liquidation_days_p50"],
        "liquidation_days_p25":buffer["forecast"]["liquidation_days_p25"],
        "daily_mark_cvar95_gold":buffer["forecast"]["daily_mark_cvar95"]/10000,
    } for buffer in chosen]
    largest=max(float(buffer["cash_required"]) for buffer in chosen)/funding
    updated["working_inventory_research_concentration"]={
        "largest_buffer_funding_fraction":largest,
        "initial_robust_positive_opportunities":initial_opportunity_count,
        "selected_buffers":len(chosen),
        "unavoidable_single_opportunity":(
            len(chosen)==1 and initial_opportunity_count==1
        ),
        "method":"sequential robust frontier with exact residual shared-input ladders",
    }
    # Sum, rather than root-sum-square, because the explicit crash state is
    # common and the short archive cannot establish safe diversification.
    daily_sd=sum(
        buffer["forecast"]["daily_mark_sigma_fraction"]*buffer["cash_required"]
        for buffer in chosen
    )/10000
    daily_cvar=sum(
        buffer["forecast"]["daily_mark_cvar95"] for buffer in chosen
    )/10000
    updated["working_inventory_research_daily_mark_sd_gold"]=daily_sd
    updated["working_inventory_research_daily_mark_cvar95_gold"]=daily_cvar
    # Deliberately do not mutate official cash, deployment, utilization,
    # mandate-attainment, alpha, turnover, book-risk, Sharpe or qualified-trade
    # fields.  A later joint optimizer may fund a validated buffer; this
    # research-only pass cannot.
    return out,updated
