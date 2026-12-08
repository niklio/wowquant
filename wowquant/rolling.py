"""Frozen-outcome accounting for hourly rolling first-ask policies.

Forecast construction and prospective scoring must use the same causal
cancel/repost rule.  This module converts the low-level event trace into
fee-net receipts, deposit cash flows, marked one-cycle P&L, and a daily
turnover/P&L diagnostic without ever treating an after-the-interval quote as
an executable price for that interval.
"""

from __future__ import annotations

import math

from .forecasts import (
    clear_events,
    craft_horizon_mark_quote,
    craft_post_limit,
    craft_post_quote,
    lot_receipts,
    rolling_first_ask_sequential_events,
    stock_mark,
)
from .tape import HOUR


ROLLING_PRICING_RULE = "rolling_hourly_first_ask"
ROLLING_EXECUTION_MODE = "continuous_hourly_rolling_first_ask"


def frozen_craft_lag_hours(forecast):
    """Read the delay from the frozen mode, preserving prior vintages."""
    lag=forecast.get("craft_purchase_to_post_lag_hours",0)
    if isinstance(lag,bool) or not isinstance(lag,(int,float)):
        return 0
    lag=float(lag)
    if not math.isfinite(lag) or lag<=0:
        return 0
    return int(lag) if lag.is_integer() else lag


def _frozen_price_basis(candidate):
    forecast=candidate["forecast"]
    model_ask=forecast.get("modeled_competing_ask",forecast.get("ask"))
    target=forecast.get("price_target",forecast.get("modeled_target",candidate["target"]))
    absolute=(forecast.get("pricing_rule")=="confirmed_trade_anchor"
              or forecast.get("rolling_absolute_target_cap") is True)
    if absolute:
        target=forecast.get("confirmed_trade_anchor_target") or target
    if any(isinstance(value,bool) or not isinstance(value,(int,float))
           or not math.isfinite(value) or value<=0 for value in (model_ask,target)):
        return None
    return float(model_ask),int(target),absolute


def frozen_delayed_craft_outcome(tape, candidate, hour, commit_ts, cfg, vendor,
                                 queue_multiple=1., future_competition_multiple=1.):
    """Score one fixed lot from paid inputs through a common commit horizon.

    A late opening quote chooses the price and queue; earlier flow earns
    nothing. A posting still active at the cutoff retains its deposit.
    """
    forecast=candidate.get("forecast") or {}
    lag=frozen_craft_lag_hours(forecast)
    basis=_frozen_price_basis(candidate) if lag else None
    if basis is None or is_rolling_forecast(forecast):
        return None
    item=int(candidate["item"])
    output=int(candidate["output"])
    lot=int(forecast.get("evaluated_lot_units") or 0)
    duration=int(candidate["listing_hours"])
    cost=float(candidate["cost"])
    deposit=float(candidate["deposit"])
    horizon=float(cfg.get("optimizer_horizon_hours",24))
    ending=craft_horizon_mark_quote(tape,item,hour,commit_ts,horizon)
    if (output<1 or lot<1 or lot%output or ending is None or ending.ask<=0
            or ending.ts>commit_ts+horizon*HOUR):
        return None
    batches=lot//output
    horizon_ts=commit_ts+horizon*HOUR
    post=craft_post_quote(tape,item,hour,commit_ts,lag,horizon)
    post_hour=post_ts=expiry_ts=limit=None
    events=[]
    if post is not None:
        post_hour,quote=post
        post_ts=quote.ts
        expiry_ts=post_ts+duration*HOUR
        model_ask,target,absolute=basis
        limit=craft_post_limit(quote.ask,model_ask,target,max(1,math.floor(model_ask)-1),absolute)
        events=clear_events(
            tape,item,post_hour,limit,duration,
            queue_multiple=queue_multiple,post_ts=post_ts,
            future_competition_multiple=future_competition_multiple,
            end_ts=horizon_ts,
        )
    sold,receipts=lot_receipts(events,lot,limit,cfg["faction_cut"]) if post else (0.,0.)
    mark=stock_mark(cost/output,ending.ask,vendor,cfg)
    unsold=lot-sold
    lost_deposit=unsold*deposit/output if expiry_ts is not None and expiry_ts<=horizon_ts else 0.
    locked_deposit=unsold*deposit/output if expiry_ts is not None and expiry_ts>horizon_ts else 0.
    pnl=receipts+unsold*mark-batches*cost-lost_deposit
    return {
        "craft_purchase_to_post_lag_hours":lag,
        "first_post_hour":post_hour,"first_post_ts":post_ts,
        "expiry_ts":expiry_ts,"commit_horizon_ts":horizon_ts,
        "posted_target_copper":limit,"events":events,
        "sold_units":sold,"fill_fraction":sold/lot,
        "fee_net_receipts":receipts,"mark_per_unit":mark,
        "lost_deposits_copper":lost_deposit,"locked_deposits_copper":locked_deposit,
        "pnl_copper":pnl,"pnl_per_opening_batch_copper":pnl/batches,
        "capital_turns_per_day":1.,"first_listing_sold_units":sold,
        "full_day_price_compatible_units":sum(units for _,units in events),
        "realized_daily_notional_turnover_copper":batches*(cost+(deposit if post else 0.)),
    }


def is_rolling_forecast(forecast):
    """Return whether a frozen forecast uses the hourly rolling policy."""
    return bool(
        isinstance(forecast, dict)
        and (
            forecast.get("pricing_rule") == ROLLING_PRICING_RULE
            or forecast.get("execution_mode") == ROLLING_EXECUTION_MODE
            or forecast.get("rolling_first_ask") is True
        )
    )


def priced_event_receipts(priced_events, cut, maximum_units=None):
    """Return sold units and fee-net receipts from variable-price fills."""
    if (isinstance(cut, bool) or not isinstance(cut, (int, float))
            or not math.isfinite(cut) or not 0 <= cut < 1):
        raise ValueError("cut must be a finite fraction")
    if maximum_units is None:
        left=math.inf
    elif (isinstance(maximum_units, bool)
          or not isinstance(maximum_units, (int, float))
          or not math.isfinite(maximum_units) or maximum_units < 0):
        raise ValueError("maximum_units must be finite and nonnegative")
    else:
        left=float(maximum_units)
    sold=receipts=0.
    for row in priced_events:
        if not isinstance(row, (tuple, list)) or len(row) != 4:
            raise ValueError("priced events must contain time, units, native and live prices")
        _,units,_,live_price=row
        if (isinstance(units, bool) or not isinstance(units, (int, float))
                or not math.isfinite(units) or units < 0
                or isinstance(live_price, bool)
                or not isinstance(live_price, (int, float))
                or not math.isfinite(live_price) or live_price <= 0):
            raise ValueError("invalid priced event")
        take=min(left,float(units))
        if take <= 0:
            continue
        sold+=take
        receipts+=math.floor(take*float(live_price)*(1-float(cut)))
        left-=take
        if left <= 1e-12:
            break
    return float(sold),float(receipts)


def rolling_gross_deposit_limit(candidate, cfg):
    """Return frozen total posting-deposit cash available to one state."""
    forecast=candidate.get("forecast") or {}
    output=float(candidate.get("output") or 0)
    lot=float(forecast.get("evaluated_lot_units") or 0)
    deposit=float(candidate.get("deposit") or 0)
    if output <= 0 or lot <= 0 or deposit < 0:
        return None
    initial=lot*deposit/output
    relists=float(cfg.get("relist_reserve_cycles",1))*initial
    extra=float(forecast.get("state_additional_reprice_deposit_cash",0) or 0)
    if not all(math.isfinite(value) and value >= 0
               for value in (initial,relists,extra)):
        return None
    return initial+relists+extra


def frozen_rolling_outcome(tape, candidate, hour, decision_ts, cfg, vendor,
                           queue_multiple=1., future_competition_multiple=1.,
                           gross_posting_deposit_limit=None):
    """Score one frozen rolling mode against its later hourly market path.

    The opening-lot result is the one-cycle proxy used by forward/backtest
    scoring.  The daily result measures release speed from actual fill times,
    caps recycled sales by a separate full-day rolling-flow trace and by the
    frozen input throughput, and applies the same variable sale prices and
    deposit-loss convention as forecast construction.
    """
    forecast=candidate.get("forecast") or {}
    if not is_rolling_forecast(forecast):
        return None
    numeric=(candidate.get("item"),candidate.get("output"),candidate.get("cost"),
             candidate.get("deposit"),candidate.get("target"),
             candidate.get("listing_hours"),forecast.get("evaluated_lot_units"),
             forecast.get("state_batches"),forecast.get("capital_turns_per_day"),
             forecast.get("input_daily_batches_priced"),decision_ts)
    if any(isinstance(value,bool) or not isinstance(value,(int,float))
           or not math.isfinite(value) or value<=0 for value in numeric):
        return None
    item=int(candidate["item"])
    output=int(candidate["output"])
    lot=float(forecast["evaluated_lot_units"])
    batches=float(forecast["state_batches"])
    cost=float(candidate["cost"])
    deposit=float(candidate["deposit"])
    target=int(candidate["target"])
    duration=int(candidate["listing_hours"])
    modeled_ask=forecast.get("modeled_competing_ask",forecast.get("ask"))
    if (isinstance(modeled_ask,bool) or not isinstance(modeled_ask,(int,float))
            or not math.isfinite(modeled_ask) or modeled_ask<=0):
        return None
    modeled_ask=float(modeled_ask)
    lag=frozen_craft_lag_hours(forecast)
    if lag:
        basis=_frozen_price_basis(candidate)
        if basis is None:
            return None
        modeled_ask,target,_=basis
    one_copper=max(1,int(math.floor(modeled_ask))-1)
    horizon=float(cfg.get("optimizer_horizon_hours",24))
    latency=max(1.,float(forecast.get(
        "rolling_cancel_mail_latency_hours",
        cfg.get("rolling_cancel_mail_latency_hours",cfg.get("settlement_hours",1)),
    )))
    deposit_per_unit=deposit/output
    last_support_hour=(int((decision_ts+horizon*HOUR)//HOUR) if lag
                       else hour+int(math.ceil(horizon)))
    support=[tape.get(item,h) for h in range(
        hour,last_support_hour+1
    )]
    if (not support or support[0] is None
            or any(quote is None or quote.sure is None for quote in support[1:])
            or any(not 0 < after.ts-before.ts <= 1.5*HOUR
                   for before,after in zip(support,support[1:]))):
        return None
    gross_limit=(rolling_gross_deposit_limit(candidate,cfg)
                 if gross_posting_deposit_limit is None
                 else gross_posting_deposit_limit)
    if (gross_limit is not None
            and (isinstance(gross_limit,bool)
                 or not isinstance(gross_limit,(int,float))
                 or not math.isfinite(gross_limit) or gross_limit<0)):
        return None
    predicted=float(forecast["capital_turns_per_day"])
    sequential=forecast.get("rolling_sequential_recycling_exact") is True
    if (sequential and (int(predicted)!=predicted or predicted<1)):
        return None
    maximum_cycles=(int(predicted) if sequential else 1)
    cycle_cost=forecast.get(
        "rolling_maximum_marginal_cycle_input_cost_copper",
        batches*cost,
    )
    if (isinstance(cycle_cost,bool)
            or not isinstance(cycle_cost,(int,float))
            or not math.isfinite(cycle_cost) or cycle_cost<0):
        return None
    trace=rolling_first_ask_sequential_events(
        tape,item,hour,duration,modeled_ask,target,one_copper,lot,
        maximum_cycles,deposit_per_unit=deposit_per_unit,
        queue_multiple=max(0.,float(queue_multiple)),post_ts=decision_ts,
        future_competition_multiple=max(0.,float(future_competition_multiple)),
        cancel_mail_latency_hours=latency,
        sale_settlement_hours=max(0.,float(forecast.get(
            "rolling_sale_settlement_hours",cfg.get("settlement_hours",1)
        ))),
        horizon_hours=horizon,
        absolute_target_cap=(
            forecast.get("rolling_absolute_target_cap") is True
        ),
        cycle_cost=float(cycle_cost),faction_cut=cfg["faction_cut"],
        **({"purchase_to_post_lag_hours":lag,"normalize_posting_prices":False}
           if lag else {}),
        **({"per_cycle_gross_posting_deposit_limit":gross_limit}
           if gross_limit is not None else {}),
    )
    sold,receipts=priced_event_receipts(
        trace.get("priced_events",()),cfg["faction_cut"]
    )
    opening=tape.get(item,hour)
    ending=(craft_horizon_mark_quote(tape,item,hour,decision_ts,horizon) if lag
            else tape.price(item,hour+int(round(horizon))))
    if opening is None or ending is None or ending.ask<=0:
        return None
    if lag and ending.ts>decision_ts+horizon*HOUR:
        return None
    mark=stock_mark(cost/output,ending.ask,float(vendor),cfg)
    funding=batches*(cost+deposit)
    cycles=float(trace.get("cycles_started",0))
    if cycles<1:
        return None
    batch_exposures=batches*cycles
    sold_batches=sold/output
    unsold_batches=max(0.,batch_exposures-sold_batches)
    daily_total=(receipts-sold_batches*cost
                 +unsold_batches*(output*mark-cost)
                 -float(trace.get("lost_deposits",0)))
    first=(trace.get("cycle_summaries") or [{}])[0]
    first_sold=float(first.get("sold_units",0))
    first_receipts=float(first.get("fee_net_receipts",0))
    first_unsold=max(0.,batches-first_sold/output)
    one_cycle_total=(first_receipts-(first_sold/output)*cost
                     +first_unsold*(output*mark-cost)
                     -float(first.get("lost_deposits",0)))
    observed_funding=funding*cycles
    if lag:
        posted_cycles=sum(summary.get("first_post_ts") is not None
                          for summary in trace.get("cycle_summaries",()))
        observed_funding=batches*(cost*cycles+deposit*posted_cycles)
    return {
        "trace":trace,
        "flow_trace":None,
        "sold_units":first_sold,
        "fee_net_receipts":first_receipts,
        "fill_fraction":first_sold/lot,
        "mark_per_unit":mark,
        "one_cycle_pnl_copper":one_cycle_total,
        "one_cycle_pnl_per_batch_copper":one_cycle_total/batches,
        "capital_turns_per_day":cycles,
        "release_speed_turns_per_day":cycles,
        "price_compatible_flow_turns_per_day":cycles,
        "input_priced_turns_per_day":float(
            forecast.get("input_daily_batches_priced",batches)
        )/batches,
        "capital_cycle_hours":horizon/cycles,
        "first_listing_sold_units":first_sold,
        "full_day_price_compatible_units":sold,
        "daily_sold_units":sold,
        "daily_fill_fraction":sold/(cycles*lot),
        "daily_fee_net_receipts":receipts,
        "daily_pnl_copper":daily_total,
        "daily_pnl_per_opening_batch_copper":daily_total/batches,
        "predicted_capital_turns_per_day":predicted,
        "capital_turns_realization_ratio":cycles/predicted,
        "opening_funding_copper":funding,
        "predicted_daily_notional_turnover_copper":funding*predicted,
        "realized_daily_notional_turnover_copper":observed_funding,
        **({"first_post_ts":first.get("first_post_ts"),
            "posted_target_copper":(trace["limits"][0] if trace["limits"] else None)} if lag else {}),
        "rolling_opening_cycle_exact":True,
        "rolling_one_cycle_exact":bool(predicted==1),
        "rolling_sequential_recycling_exact":sequential,
        "rolling_daily_recycling_basis":(
            "causal_serial_self_funded_lots"
            if sequential else "one_funded_opening_lot_only"
        ),
    }
