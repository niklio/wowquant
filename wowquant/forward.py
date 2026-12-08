"""Prospective scoring of immutable daily decision reports.

The stored report is the prediction vintage.  For each exact model generation,
a day's first research-only shadow report is preferred over the first live-only
report during rollout; later shadow reports never replace it.  Model evidence
clocks never blend.  Market outcomes enter only after the full one-day horizon
has matured.
"""
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev

from .forecasts import (clear_events, comparable, lot_receipts,
                        realized_repeat_turns, repeat_turns_daily_pnl,
                        stock_mark)
from .rolling import (frozen_craft_lag_hours, frozen_delayed_craft_outcome,
                      frozen_rolling_outcome, is_rolling_forecast)
from .expiry import forced_vendor_exit
from .store import ROOT, item_map
from .tape import BOOK, FLOW, HOUR, Quote, Tape
from .turnover_diagnostics import (
    inter_cycle_return_correlation,
    rolling_cycle_diagnostics,
)


MIN_MODEL_GENERATION = 6
SUPPORTED_STRATEGIES = {"craft", "flip"}


def _mode_identity(row):
    """Identify one frozen price/duration/lot mode with legacy fallback."""
    forecast=row.get("forecast") or {}
    mode=forecast.get("mode_id",row.get("mode_id"))
    if mode is not None:
        return (row["key"],"mode",str(mode))
    return (row["key"],"duration",int(row["listing_hours"]))


def _mode_batches(candidate, lot):
    """Recipe batches represented by the frozen evaluated output lot."""
    forecast=candidate.get("forecast") or {}
    if forecast.get("indivisible_lot",False):
        batches=forecast.get("state_batches")
    else:
        batches=candidate.get("max_batches")
    if (isinstance(batches,bool) or not isinstance(batches,(int,float))
            or not math.isfinite(batches) or int(batches)!=batches or batches<1):
        output=int(candidate.get("output") or 0)
        batches=(lot//output if output>0 and lot%output==0 else 0)
    return int(batches)


def _repeat_outcome(tape, candidate, hour, decision_ts, cfg, vendor,
                    queue_multiple, future_competition_multiple):
    """Score observed support for a frozen forecast's intraday recycling.

    Rolling forecasts replay the same serial state machine used at fit time:
    later lots wait for settled proceeds, cannot reuse an interval's flow and
    remain bounded by the frozen cumulative input/deposit limits.
    """
    forecast=candidate.get("forecast") or {}
    if is_rolling_forecast(forecast):
        outcome=frozen_rolling_outcome(
            tape,candidate,hour,decision_ts,cfg,vendor,
            queue_multiple=queue_multiple,
            future_competition_multiple=future_competition_multiple,
        )
        if outcome is None:
            return None
        return {
            **outcome,
            "pnl_copper":outcome["daily_pnl_copper"],
            "pnl_per_opening_batch_copper":(
                outcome["daily_pnl_per_opening_batch_copper"]
            ),
            "rolling_sequential_recycling_exact":outcome[
                "rolling_sequential_recycling_exact"
            ],
        }
    predicted=forecast.get("capital_turns_per_day")
    priced=forecast.get("input_daily_batches_priced")
    lot=forecast.get("evaluated_lot_units")
    output=candidate.get("output")
    batches=_mode_batches(candidate,int(lot or 0))
    required=(predicted,priced,lot,output,batches)
    if (forecast.get("execution_mode")!="continuous"
            or any(isinstance(value,bool) or not isinstance(value,(int,float))
                   or not math.isfinite(value) or value<=0 for value in required)):
        return None
    if (isinstance(hour,bool) or not isinstance(hour,int) or hour<=0):
        return None
    if frozen_craft_lag_hours(forecast):
        outcome=frozen_delayed_craft_outcome(
            tape,candidate,hour,decision_ts,cfg,vendor,
            queue_multiple=queue_multiple,
            future_competition_multiple=future_competition_multiple,
        )
        if outcome is None:
            return None
        funding=batches*(candidate["cost"]+candidate["deposit"])
        return {
            **outcome,"predicted_capital_turns_per_day":float(predicted),
            "capital_turns_realization_ratio":1/float(predicted),
            "opening_funding_copper":funding,
            "predicted_daily_notional_turnover_copper":funding*float(predicted),
        }
    consumed=max(0.,float(forecast.get("opening_consumed_units",0)))
    duration=int(candidate["listing_hours"])
    target=candidate["target"]
    events=clear_events(
        tape,int(candidate["item"]),hour,target,duration,
        queue_multiple=queue_multiple,post_ts=decision_ts,
        consumed_units=consumed,
        future_competition_multiple=future_competition_multiple,
    )
    full_day=clear_events(
        tape,int(candidate["item"]),hour,target,24,
        queue_multiple=queue_multiple,post_ts=decision_ts,
        consumed_units=consumed,
        future_competition_multiple=future_competition_multiple,
    )
    measured=realized_repeat_turns(
        events,full_day,int(lot),int(output),batches,decision_ts,cfg,priced,
    )
    if measured is None:
        return None
    ending=tape.price(int(candidate["item"]),hour+24)
    if ending is None or ending.ask<=0:
        return None
    mark=(float(vendor) if forced_vendor_exit(forecast) else
          stock_mark(candidate["cost"]/output,ending.ask,vendor,cfg))
    pnl=repeat_turns_daily_pnl(
        full_day,measured["capital_turns_per_day"],batches,output,
        target,candidate["cost"],candidate["deposit"],mark,cfg["faction_cut"],
    )
    if pnl is None:
        return None
    return {
        **measured,
        **pnl,
        "predicted_capital_turns_per_day":float(predicted),
        "capital_turns_realization_ratio":(
            measured["capital_turns_per_day"]/float(predicted)
        ),
        "opening_funding_copper":batches*(candidate["cost"]+candidate["deposit"]),
        "predicted_daily_notional_turnover_copper":(
            batches*(candidate["cost"]+candidate["deposit"])*float(predicted)
        ),
        "realized_daily_notional_turnover_copper":(
            batches*(candidate["cost"]+candidate["deposit"])
            *measured["capital_turns_per_day"]
        ),
    }


def model_generation(model):
    """Return a supported model generation without aliasing model clocks."""
    if not isinstance(model, str):
        return None
    match = re.fullmatch(
        r"(?:daily|continuous)-auction-market-sales-([1-9][0-9]*)", model
    )
    if match is None:
        return None
    return int(match.group(1))


def _scan_daily_vintages(db, minimum_generation, model=None):
    """Choose one immutable report per model and UTC day, preferring the shadow launch."""
    chosen = {}
    for row in db.execute("SELECT ts,payload FROM reports ORDER BY ts"):
        report = json.loads(row["payload"])
        if report.get("account_revalidation"):
            continue
        if ((model is not None and report.get("model") != model)
                or model_generation(report.get("model")) is None
                or model_generation(report["model"]) < minimum_generation):
            continue
        # Trust the immutable database key for ordering and day assignment; a
        # payload timestamp cannot move a vintage into a more favorable day.
        report["ts"] = int(row["ts"])
        day = datetime.fromtimestamp(row["ts"], timezone.utc).date().isoformat()
        slot = chosen.setdefault((report["model"], day), {"fallback":None, "shadow":None})
        slot["fallback"] = slot["fallback"] or report
        shadow = report.get("shadow") or {}
        valid_shadow = (shadow.get("research_only") is True
                        and isinstance(shadow.get("plan"), list)
                        and isinstance(shadow.get("spread_plan"), list))
        if valid_shadow and slot["shadow"] is None:
            slot["shadow"] = report
    return [slot["shadow"] or slot["fallback"] for slot in chosen.values()]


def _scan_policy_daily_vintages(db, minimum_generation):
    """Choose the first immutable Challenger report per policy ID and UTC day.

    This is deliberately independent of :func:`daily_vintages`.  A portfolio
    policy introduced partway through a forecast-model generation starts its
    own evidence clock on the first report that actually contains that frozen
    policy; it cannot inherit earlier Champion or legacy 10g-shadow days.
    """
    chosen={}
    for row in db.execute("SELECT ts,payload FROM reports ORDER BY ts"):
        report=json.loads(row["payload"])
        generation=model_generation(report.get("model"))
        if generation is None or generation<minimum_generation:
            continue
        shadow=report.get("shadow") or {}
        challenger=shadow.get("diagnostic_net_sharpe_challenger") or {}
        policy_id=challenger.get("portfolio_policy_id")
        namespace=(challenger.get("forward_evidence") or {}).get(
            "evidence_namespace"
        )
        policy_config=challenger.get("portfolio_policy_config") or {}
        valid=(shadow.get("research_only") is True
               and challenger.get("research_only") is True
               and challenger.get("immutable") is True
               and challenger.get("official_metrics_inclusion") is False
               and isinstance(policy_id,str) and bool(policy_id)
               and namespace==policy_id
               and isinstance(challenger.get("plan"),list)
               and isinstance(challenger.get("paired_champion_plan"),list)
               and isinstance(policy_config,dict)
               and policy_config.get("forecast_model")==report.get("model"))
        if not valid:
            continue
        report["ts"]=int(row["ts"])
        day=datetime.fromtimestamp(
            int(row["ts"]),timezone.utc
        ).date().isoformat()
        chosen.setdefault((policy_id,day),report)
    return list(chosen.values())


def _forward_index_available(db):
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='forward_report_index'"
    ).fetchone() is not None


def _load_forward_reports(db, timestamps):
    for stamp in timestamps:
        row = db.execute("SELECT payload FROM reports WHERE ts=?", (stamp,)).fetchone()
        report = json.loads(row["payload"])
        report["ts"] = stamp
        yield report


def _account_refresh_filter(db):
    exists=db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='account_only_report_vintages'"
    ).fetchone()
    return "ts NOT IN (SELECT ts FROM account_only_report_vintages)" if exists else "1"


def daily_vintages(db, minimum_generation=MIN_MODEL_GENERATION, *, model=None):
    """Choose the first shadow or qualifying live report per model and UTC day."""
    if not _forward_index_available(db):
        return _scan_daily_vintages(db, minimum_generation, model)
    chosen = {}
    query = "SELECT ts,model,has_shadow FROM forward_report_index WHERE " + _account_refresh_filter(db)
    params = ()
    if model is not None:
        query += " AND model=?"
        params = (model,)
    for row in db.execute(query + " ORDER BY ts", params):
        generation = model_generation(row["model"])
        if generation is None or generation < minimum_generation:
            continue
        stamp = row["ts"]
        slot = chosen.setdefault((row["model"], stamp // (24 * HOUR)), [stamp, None])
        if row["has_shadow"] and slot[1] is None:
            slot[1] = stamp
    return list(_load_forward_reports(db, (shadow or live for live, shadow in chosen.values())))


def policy_daily_vintages(db, minimum_generation=MIN_MODEL_GENERATION):
    """Choose the first report for each immutable policy ID and UTC day."""
    if not _forward_index_available(db):
        return _scan_policy_daily_vintages(db, minimum_generation)
    chosen = {}
    for row in db.execute("SELECT ts,model,policy_id FROM forward_report_index WHERE policy_id IS NOT NULL AND "
                          + _account_refresh_filter(db) + " ORDER BY ts"):
        generation = model_generation(row["model"])
        if generation is None or generation < minimum_generation:
            continue
        stamp = row["ts"]
        chosen.setdefault((row["policy_id"], stamp // (24 * HOUR)), stamp)
    return list(_load_forward_reports(db, chosen.values()))


def _outcome_tape_key(cfg):
    """Return the configuration fields that change :meth:`Tape.load` output.

    Stored reports retain many allocator and execution settings, but Tape.load
    only uses this small history/market subset. Prospective scoring evaluates
    every model generation against the same outcome timestamp, so rebuilding
    an identical several-hundred-thousand-row tape for every vintage is pure
    duplication.
    """
    return (
        str(cfg.get("region", "us")),
        int(cfg["house"]),
        int(cfg.get("max_history_days", 90)),
        tuple(cfg.get("strategies", ())),
        int(cfg.get("seasonal_lookback_weeks", 26)),
    )


def _decision_items(report):
    """Items whose opening quote can enter one frozen forward comparison."""
    shadow=report.get("shadow") or {}
    if shadow.get("research_only") is not True:
        shadow={}
    challenger=(shadow.get("diagnostic_net_sharpe_challenger") or {})
    challenger_plan=(challenger.get("plan",[])
                     if challenger.get("immutable") is True else [])
    rows=[
        *report.get("candidates", []),
        *report.get("plan", []),
        *shadow.get("plan", report.get("plan", [])),
        *shadow.get("spread_plan", []),
        *challenger_plan,
    ]
    items=set()
    for row in rows:
        item=row.get("item") if isinstance(row,dict) else None
        if (not isinstance(item,bool) and isinstance(item,(int,float))
                and math.isfinite(item) and int(item)==item and item>0):
            items.add(int(item))
    return items


def _decision_opening_tape(db, report):
    """Load only causally available opening quotes needed by one vintage.

    ``score_vintage`` combines these frozen opening quotes with the later
    outcome tape. It never reads the decision tape outside the report's feed
    hour, so a full 90-day Tape.load is unnecessary. Ordering exactly matches
    Tape.load: later timestamps/revisions replace earlier rows and hourly flow
    wins over the overview at an identical timestamp.
    """
    cfg=report["config"]
    decision_ts=int(report["ts"])
    feed_ts=int(report.get("feed_ts") or 0)
    items=sorted(_decision_items(report))
    if feed_ts<=0 or not items:
        return Tape({})
    hour=feed_ts//HOUR
    placeholders=",".join("?" for _ in items)
    query=f"""SELECT provider,item,payload FROM history_points
               WHERE region=? AND house=? AND provider IN (?,?)
                 AND item IN ({placeholders}) AND ts>=? AND ts<?
                 AND observed_at<=?
               ORDER BY ts,
                 CASE WHEN provider=? THEN 1 ELSE 0 END,
                 observed_at"""
    params=(
        cfg.get("region","us"),int(cfg["house"]),FLOW,BOOK,*items,
        hour*HOUR,(hour+1)*HOUR,decision_ts,FLOW,
    )
    rows={}
    for stored in db.execute(query,params):
        quote=Quote(**json.loads(stored["payload"]))
        rows.setdefault(int(stored["item"]),{})[quote.ts//HOUR]=quote
    return Tape(rows)


def _decision_tape(decision, outcome, items, hour):
    """Freeze opening quotes at the report vintage while retaining later flows."""
    rows = dict(outcome.items)
    hours = set(outcome.hours)
    for item in items:
        opening = decision.get(item, hour)
        if opening is not None:
            rows[item] = {**outcome.items.get(item, {}), hour: opening}
            hours.add(hour)
    return Tape(rows, outcome.curves, outcome.supplementary, outcome.overview_hours,
                outcome.levels, outcome.sales, hours=sorted(hours))


def score_vintage(report, decision_tape, outcome_tape, infos, now):
    """Score one frozen report; return rows and a decision-day block."""
    decision_ts = int(report["ts"])
    feed_ts = int(report.get("feed_ts") or 0)
    hour = feed_ts // HOUR
    shadow = report.get("shadow") or {}
    if shadow.get("research_only") is not True:
        shadow = {}
    model_plan = shadow.get("plan", report.get("plan", []))
    spread_plan = shadow.get("spread_plan", [])
    selected = {_mode_identity(row): row for row in model_plan}
    spread_selected = {_mode_identity(row): row for row in spread_plan}
    supported_selected = {key for key, row in selected.items()
                          if row.get("strategy") in SUPPORTED_STRATEGIES}
    supported_spread = {key for key, row in spread_selected.items()
                        if row.get("strategy") in SUPPORTED_STRATEGIES}
    block = {
        "decision":datetime.fromtimestamp(decision_ts, timezone.utc).isoformat(),
        "decision_ts":decision_ts,
        "feed_ts":feed_ts,
        "model":report["model"],
        "selection_source":"shadow_flat_account" if shadow else "live_account",
        "selected_tickets":len(selected),
        "supported_selected_tickets":len(supported_selected),
        "scored_selected_tickets":0,
        "spread_selected_tickets":len(spread_selected),
        "spread_scored_selected_tickets":0,
        "matured":False,
        "complete":False,
        "spread_complete":False,
        "turns_validation_complete":False,
        "spread_turns_validation_complete":False,
        "turns_validated_selected_tickets":0,
        "turns_validated_spread_tickets":0,
        "predicted_mean_pnl_copper":0.0,
        "predicted_robust_pnl_copper":0.0,
        "actual_proxy_pnl_copper":0.0,
        "double_queue_actual_proxy_pnl_copper":0.0,
        "spread_actual_proxy_pnl_copper":0.0,
        "incremental_vs_spread_copper":None,
        "predicted_daily_pnl_copper":0.0,
        "turns_gated_actual_daily_pnl_copper":0.0,
        "turns_gated_double_queue_daily_pnl_copper":0.0,
        "turns_gated_spread_daily_pnl_copper":0.0,
        "turns_gated_incremental_vs_spread_copper":None,
        "predicted_daily_notional_turnover_copper":0.0,
        "realized_daily_notional_turnover_copper":0.0,
        "turnover_target_ratio":None,
    }
    if not feed_ts or now < decision_ts + 24 * HOUR:
        return [], block

    # Shadow plans are full frozen candidate records and may choose a duration
    # different from the live wallet's report row.  Union them without ever
    # rebuilding the forecast from later state.
    frozen_candidates = {}
    for row in [*report.get("candidates", []), *model_plan, *spread_plan]:
        generation = model_generation(row.get("forecast", {}).get("model"))
        if row.get("strategy") in SUPPORTED_STRATEGIES and generation is not None and generation >= MIN_MODEL_GENERATION:
            frozen_candidates[_mode_identity(row)] = row
    candidates = list(frozen_candidates.values())
    frozen = _decision_tape(decision_tape, outcome_tape,
                            {int(row["item"]) for row in candidates}, hour)
    cfg = report["config"]
    rows = []
    scored = set()
    spread_scored = set()
    turns_scored = set()
    spread_turns_scored = set()
    for candidate in candidates:
        forecast = candidate["forecast"]
        item = int(candidate["item"])
        duration = int(candidate["listing_hours"])
        lot = int(forecast.get("evaluated_lot_units") or 0)
        opening = frozen.get(item, hour)
        rolling=is_rolling_forecast(forecast)
        lag=frozen_craft_lag_hours(forecast)
        horizon=float(cfg.get("optimizer_horizon_hours",24))
        last_hour=hour+(int(math.ceil(horizon)) if rolling else duration)
        if lag:
            last_hour=int((decision_ts+horizon*HOUR)//HOUR)
        periods = [frozen.get(item, h) for h in range(
            hour+1,last_hour+1,
        )]
        if (lot < 1 or opening is None or opening.ts > decision_ts
                or any(q is None or q.sure is None for q in periods)
                or (lag and now<decision_ts+horizon*HOUR)
                or (not lag and not comparable(frozen, item, hour))):
            continue
        base_queue = max(0., float(forecast.get("queue_multiple", 1.)))
        consumed = max(0., float(forecast.get("opening_consumed_units", 0)))
        stress_queue = max(2., 2*base_queue)
        ending = frozen.price(item, hour + 24)
        vendor = infos.get(item, {}).get("vendor") or 0
        batches=_mode_batches(candidate,lot)
        if batches<1 or candidate["output"]<=0:
            continue
        repeat=stressed_repeat=None
        if rolling:
            rolling_outcome=frozen_rolling_outcome(
                frozen,candidate,hour,decision_ts,cfg,vendor,
                queue_multiple=base_queue,future_competition_multiple=1.,
            )
            stressed_rolling_outcome=frozen_rolling_outcome(
                frozen,candidate,hour,decision_ts,cfg,vendor,
                queue_multiple=stress_queue,future_competition_multiple=2.,
            )
            if rolling_outcome is None or stressed_rolling_outcome is None:
                continue
            sold=rolling_outcome["sold_units"]
            fraction=rolling_outcome["daily_fill_fraction" if lag else "fill_fraction"]
            stressed_sold=stressed_rolling_outcome["sold_units"]
            stressed_fraction=stressed_rolling_outcome["daily_fill_fraction" if lag else "fill_fraction"]
            actual=rolling_outcome["one_cycle_pnl_per_batch_copper"]
            stressed_actual=(
                stressed_rolling_outcome["one_cycle_pnl_per_batch_copper"]
            )
        elif lag:
            repeat=_repeat_outcome(
                frozen,candidate,hour,decision_ts,cfg,vendor,base_queue,1.,
            )
            stressed_repeat=_repeat_outcome(
                frozen,candidate,hour,decision_ts,cfg,vendor,stress_queue,2.,
            )
            if repeat is None or stressed_repeat is None:
                continue
            fraction=repeat["fill_fraction"]
            stressed_fraction=stressed_repeat["fill_fraction"]
            actual=repeat["pnl_per_opening_batch_copper"]
            stressed_actual=stressed_repeat["pnl_per_opening_batch_copper"]
        else:
            events = clear_events(
                frozen,item,hour,candidate["target"],duration,
                queue_multiple=base_queue,post_ts=decision_ts,
                consumed_units=consumed,future_competition_multiple=1.,
            )
            sold,receipts=lot_receipts(
                events,lot,candidate["target"],cfg["faction_cut"]
            )
            fraction=sold/lot
            stressed_events=clear_events(
                frozen,item,hour,candidate["target"],duration,
                queue_multiple=stress_queue,post_ts=decision_ts,
                consumed_units=consumed,future_competition_multiple=2.,
            )
            stressed_sold,stressed_receipts=lot_receipts(
                stressed_events,lot,candidate["target"],cfg["faction_cut"]
            )
            stressed_fraction=stressed_sold/lot
            if forced_vendor_exit(forecast):
                unit_deposit=candidate["deposit"]/candidate["output"]
                actual=((receipts+(lot-sold)*(vendor-unit_deposit))/batches
                        -candidate["cost"])
                stressed_actual=(
                    (stressed_receipts
                     +(lot-stressed_sold)*(vendor-unit_deposit))/batches
                    -candidate["cost"]
                )
            else:
                mark=stock_mark(
                    candidate["cost"]/candidate["output"],ending.ask,vendor,cfg
                )
                actual=(receipts/batches
                        +(1-fraction)*(candidate["output"]*mark-candidate["deposit"])
                        -candidate["cost"])
                stressed_actual=(
                    stressed_receipts/batches
                    +(1-stressed_fraction)
                    *(candidate["output"]*mark-candidate["deposit"])
                    -candidate["cost"]
                )
        if repeat is None:
            repeat=_repeat_outcome(
                frozen,candidate,hour,decision_ts,cfg,vendor,base_queue,1.,
            )
            stressed_repeat=_repeat_outcome(
                frozen,candidate,hour,decision_ts,cfg,vendor,stress_queue,2.,
            )
        cycle_diagnostic=rolling_cycle_diagnostics(repeat,candidate)
        key = _mode_identity(candidate)
        selection = selected.get(key)
        spread_selection = spread_selected.get(key)
        selected_batches = int(selection.get("batches", 0)) if selection else 0
        spread_batches = int(spread_selection.get("batches", 0)) if spread_selection else 0
        if selection:
            scored.add(key)
        if spread_selection:
            spread_scored.add(key)
        turns_available=(repeat is not None and stressed_repeat is not None)
        if selection and turns_available and selected_batches==batches:
            turns_scored.add(key)
        if spread_selection and turns_available and spread_batches==batches:
            spread_turns_scored.add(key)
        predicted_turns=(float(forecast.get("capital_turns_per_day",1))
                         if turns_available else None)
        delay_details={}
        if lag:
            delay_details={
                "craft_purchase_to_post_lag_hours":lag,
                "actual_first_post_ts":repeat.get("first_post_ts") if repeat else None,
                "actual_first_post_target_copper":repeat.get("posted_target_copper") if repeat else None,
                "actual_opening_fill_fraction":repeat.get("fill_fraction") if repeat else None,
            }
        rows.append({
            "decision_ts":decision_ts,
            "feed_ts":feed_ts,
            "model":report["model"],
            "key":candidate["key"],
            "strategy":candidate["strategy"],
            "item":item,
            "listing_hours":duration,
            "mode_id":forecast.get("mode_id"),
            **delay_details,
            "predicted_fill_fraction":candidate["fill_probability"],
            "actual_fill_fraction":fraction,
            "double_queue_actual_fill_fraction":stressed_fraction,
            "predicted_mean_pnl_copper":candidate["mean_pnl"],
            "predicted_robust_pnl_copper":candidate["robust_pnl"],
            "actual_proxy_pnl_copper":actual,
            "double_queue_actual_proxy_pnl_copper":stressed_actual,
            "turns_validation_available":turns_available,
            "predicted_capital_turns_per_day":predicted_turns,
            "realized_capital_turns_per_day":(
                repeat["capital_turns_per_day"] if repeat else None
            ),
            "double_queue_realized_capital_turns_per_day":(
                stressed_repeat["capital_turns_per_day"]
                if stressed_repeat else None
            ),
            "capital_turns_realization_ratio":(
                repeat["capital_turns_realization_ratio"] if repeat else None
            ),
            "first_listing_sold_units_for_turns":(
                repeat["first_listing_sold_units"] if repeat else None
            ),
            "full_day_price_compatible_units_for_turns":(
                repeat["full_day_price_compatible_units"] if repeat else None
            ),
            "predicted_daily_pnl_copper":(
                candidate["mean_pnl"]*predicted_turns
                if predicted_turns is not None else None
            ),
            "turns_gated_actual_daily_pnl_copper":(
                repeat["pnl_per_opening_batch_copper"] if repeat else None
            ),
            "turns_gated_double_queue_daily_pnl_copper":(
                stressed_repeat["pnl_per_opening_batch_copper"]
                if stressed_repeat else None
            ),
            "predicted_daily_notional_turnover_copper":(
                (candidate["cost"]+candidate["deposit"])*predicted_turns
                if predicted_turns is not None else None
            ),
            "realized_daily_notional_turnover_copper":(
                (repeat["realized_daily_notional_turnover_copper"]/batches
                 if lag else (candidate["cost"]+candidate["deposit"])
                 *repeat["capital_turns_per_day"]) if repeat else None
            ),
            "forecast_queue_multiple":base_queue,
            "stress_queue_multiple":stress_queue,
            "rolling_first_ask":rolling,
            "rolling_deposit_cash_exhausted":(
                rolling_outcome["trace"].get("deposit_cash_exhausted")
                if rolling else None
            ),
            "rolling_sequential_recycling_exact":(
                (rolling_outcome["rolling_sequential_recycling_exact"]
                 if rolling and rolling_outcome else None)
            ),
            # Research attribution only. This exact causal serial trace is
            # what can eventually test whether faster cycles diversify P&L;
            # it is never read by allocation or execution.
            "turnover_mechanism_diagnostics":cycle_diagnostic,
            "selected":selection is not None,
            "selected_batches":selected_batches,
            "spread_selected":spread_selection is not None,
            "spread_selected_batches":spread_batches,
        })

    block["matured"] = True
    block["scored_selected_tickets"] = len(scored)
    block["spread_scored_selected_tickets"] = len(spread_scored)
    block["complete"] = len(supported_selected) == len(selected) and scored == supported_selected
    block["spread_complete"] = bool(shadow) and len(supported_spread) == len(spread_selected) and spread_scored == supported_spread
    block["turns_validated_selected_tickets"]=len(turns_scored)
    block["turns_validated_spread_tickets"]=len(spread_turns_scored)
    block["turns_validation_complete"]=(
        block["complete"] and turns_scored==supported_selected
    )
    block["spread_turns_validation_complete"]=(
        block["spread_complete"] and spread_turns_scored==supported_spread
    )
    block["predicted_mean_pnl_copper"] = sum(
        row["predicted_mean_pnl_copper"] * row["selected_batches"] for row in rows if row["selected"])
    block["predicted_robust_pnl_copper"] = sum(
        row["predicted_robust_pnl_copper"] * row["selected_batches"] for row in rows if row["selected"])
    block["actual_proxy_pnl_copper"] = sum(
        row["actual_proxy_pnl_copper"] * row["selected_batches"] for row in rows if row["selected"])
    block["double_queue_actual_proxy_pnl_copper"] = sum(
        row["double_queue_actual_proxy_pnl_copper"] * row["selected_batches"] for row in rows if row["selected"])
    block["spread_actual_proxy_pnl_copper"] = sum(
        row["actual_proxy_pnl_copper"] * row["spread_selected_batches"] for row in rows if row["spread_selected"])
    if block["complete"] and block["spread_complete"]:
        block["incremental_vs_spread_copper"] = (block["actual_proxy_pnl_copper"]
                                                  - block["spread_actual_proxy_pnl_copper"])
    if block["turns_validation_complete"]:
        block["predicted_daily_pnl_copper"]=sum(
            row["predicted_daily_pnl_copper"]*row["selected_batches"]
            for row in rows if row["selected"]
        )
        block["turns_gated_actual_daily_pnl_copper"]=sum(
            row["turns_gated_actual_daily_pnl_copper"]*row["selected_batches"]
            for row in rows if row["selected"]
        )
        block["turns_gated_double_queue_daily_pnl_copper"]=sum(
            row["turns_gated_double_queue_daily_pnl_copper"]*row["selected_batches"]
            for row in rows if row["selected"]
        )
        block["predicted_daily_notional_turnover_copper"]=sum(
            row["predicted_daily_notional_turnover_copper"]*row["selected_batches"]
            for row in rows if row["selected"]
        )
        block["realized_daily_notional_turnover_copper"]=sum(
            row["realized_daily_notional_turnover_copper"]*row["selected_batches"]
            for row in rows if row["selected"]
        )
        equity_setting=cfg.get("equity_gold")
        if (isinstance(equity_setting,(int,float))
                and not isinstance(equity_setting,bool)
                and math.isfinite(float(equity_setting))
                and equity_setting>0):
            equity=float(equity_setting)*10000
        else:
            recorded=(report.get("balance_sheet") or {}).get("risk_equity",0)
            equity=(float(recorded)
                    if isinstance(recorded,(int,float))
                    and not isinstance(recorded,bool)
                    and math.isfinite(float(recorded))
                    and recorded>0 else 0.)
        target=float(cfg.get("minimum_daily_equity_turnover",0))
        if equity>0:
            block["predicted_daily_capital_turnover_fraction"]=(
                block["predicted_daily_notional_turnover_copper"]/equity
            )
            block["realized_daily_capital_turnover_fraction"]=(
                block["realized_daily_notional_turnover_copper"]/equity
            )
            if target>0:
                block["turnover_target_ratio"]=(
                    block["realized_daily_capital_turnover_fraction"]/target
                )
    if block["spread_turns_validation_complete"]:
        block["turns_gated_spread_daily_pnl_copper"]=sum(
            row["turns_gated_actual_daily_pnl_copper"]*row["spread_selected_batches"]
            for row in rows if row["spread_selected"]
        )
    if (block["turns_validation_complete"]
            and block["spread_turns_validation_complete"]):
        block["turns_gated_incremental_vs_spread_copper"]=(
            block["turns_gated_actual_daily_pnl_copper"]
            -block["turns_gated_spread_daily_pnl_copper"]
        )
    return rows, block


def _supported_policy_plan(rows):
    """Return only rows the public-flow forward proxy can settle."""
    return [row for row in rows if isinstance(row,dict)
            and row.get("strategy") in SUPPORTED_STRATEGIES]


def _policy_score_report(report, plan):
    """Present one frozen policy plan to the existing causal scorer."""
    return {
        **report,
        "shadow":{
            "research_only":True,
            "plan":_supported_policy_plan(plan),
            "spread_plan":[],
        },
    }


def _opening_cash_turnover_copper(plan):
    """Frozen one-cycle cash funding for a policy's supported tickets."""
    total=0.
    for row in _supported_policy_plan(plan):
        cash=row.get("cash_required")
        if (isinstance(cash,(int,float)) and not isinstance(cash,bool)
                and math.isfinite(float(cash)) and cash>=0):
            total+=float(cash)
            continue
        batches=row.get("batches",0)
        cost=row.get("cost",0)
        deposit=row.get("deposit",0)
        values=(batches,cost,deposit)
        if all(isinstance(value,(int,float)) and not isinstance(value,bool)
               and math.isfinite(float(value)) and value>=0
               for value in values):
            total+=float(batches)*(float(cost)+float(deposit))
    return total


def score_policy_vintage(report, decision_tape, outcome_tape, infos, now):
    """Score one Champion/Challenger pair under one immutable policy ID.

    Both plans use the exact same frozen opening tape, later outcome tape and
    decision NAV.  Continuous generations use only the settlement/throughput-
    validated daily P&L path; fixed-hour generations retain the established
    opening-listing proxy.  This function never promotes a policy.
    """
    shadow=report.get("shadow") or {}
    challenger=shadow.get("diagnostic_net_sharpe_challenger") or {}
    policy_id=challenger.get("portfolio_policy_id")
    metrics=challenger.get("metrics") or {}
    nav_gold=metrics.get("decision_nav_gold")
    if (not isinstance(nav_gold,(int,float)) or isinstance(nav_gold,bool)
            or not math.isfinite(float(nav_gold)) or nav_gold<=0):
        nav_gold=None
    nav_copper=(float(nav_gold)*10000 if nav_gold is not None else None)
    config_nav=report.get("config",{}).get("equity_gold")
    same_nav=(nav_gold is not None
              and isinstance(config_nav,(int,float))
              and not isinstance(config_nav,bool)
              and math.isfinite(float(config_nav))
              and math.isclose(float(config_nav),float(nav_gold),
                               rel_tol=0.,abs_tol=1e-8))

    champion_plan=_supported_policy_plan(
        challenger.get("paired_champion_plan",[])
    )
    challenger_plan=_supported_policy_plan(challenger.get("plan",[]))
    champion_rows,champion=score_vintage(
        _policy_score_report(report,champion_plan),
        decision_tape,outcome_tape,infos,now,
    )
    challenger_rows,challenger_block=score_vintage(
        _policy_score_report(report,challenger_plan),
        decision_tape,outcome_tape,infos,now,
    )
    generation=model_generation(report.get("model"))
    turns_required=(isinstance(report.get("model"),str)
                    and report["model"].startswith("continuous-")
                    and generation is not None and generation>=18)
    champion_complete=(champion.get("turns_validation_complete",False)
                       if turns_required else champion.get("complete",False))
    challenger_complete=(challenger_block.get(
        "turns_validation_complete",False
    ) if turns_required else challenger_block.get("complete",False))
    champion_pnl=(champion.get("turns_gated_actual_daily_pnl_copper",0.)
                  if turns_required else champion.get(
                      "actual_proxy_pnl_copper",0.
                  ))
    challenger_pnl=(challenger_block.get(
        "turns_gated_actual_daily_pnl_copper",0.
    ) if turns_required else challenger_block.get(
        "actual_proxy_pnl_copper",0.
    ))
    champion_opening=_opening_cash_turnover_copper(champion_plan)
    challenger_opening=_opening_cash_turnover_copper(challenger_plan)
    complete=bool(same_nav and champion_complete and challenger_complete)
    block={
        "decision":datetime.fromtimestamp(
            int(report["ts"]),timezone.utc
        ).isoformat(),
        "decision_ts":int(report["ts"]),
        "feed_ts":int(report.get("feed_ts") or 0),
        "model":report.get("model"),
        "portfolio_policy_id":policy_id,
        "evidence_namespace":policy_id,
        "decision_nav_gold":nav_gold,
        "same_live_nav":same_nav,
        "return_scope":"new_decision_tickets_only",
        "inherited_holdings_pnl_in_scored_return":False,
        "turns_validation_required":turns_required,
        "matured":bool(champion.get("matured")
                       and challenger_block.get("matured")),
        "complete":complete,
        "champion_complete":bool(champion_complete),
        "challenger_complete":bool(challenger_complete),
        "champion_selected_tickets":champion.get("selected_tickets",0),
        "challenger_selected_tickets":challenger_block.get(
            "selected_tickets",0
        ),
        "champion_opening_cash_turnover_copper":champion_opening,
        "challenger_opening_cash_turnover_copper":challenger_opening,
        "champion_active":bool(complete and champion_opening>0),
        "challenger_active":bool(complete and challenger_opening>0),
        "champion_actual_proxy_pnl_copper":(
            float(champion_pnl) if complete else None
        ),
        "challenger_actual_proxy_pnl_copper":(
            float(challenger_pnl) if complete else None
        ),
        "champion_daily_return":(
            float(champion_pnl)/nav_copper if complete else None
        ),
        "challenger_daily_return":(
            float(challenger_pnl)/nav_copper if complete else None
        ),
        "paired_daily_return_difference":(
            (float(challenger_pnl)-float(champion_pnl))/nav_copper
            if complete else None
        ),
        "automatic_promotion":False,
    }
    tagged_rows=[
        {**row,"portfolio_policy_id":policy_id,
         "portfolio_role":"champion"}
        for row in champion_rows
    ]+[
        {**row,"portfolio_policy_id":policy_id,
         "portfolio_role":"challenger"}
        for row in challenger_rows
    ]
    return tagged_rows,block


def summarize_policy_blocks(blocks):
    """Summarize paired daily returns without claiming a promotion test."""
    complete=[block for block in blocks if block.get("complete")]
    champion=[block["champion_daily_return"] for block in complete]
    challenger=[block["challenger_daily_return"] for block in complete]
    differences=[block["paired_daily_return_difference"] for block in complete]

    def sharpe(values):
        if len(values)<2:
            return None
        sigma=stdev(values)
        return mean(values)/sigma if sigma>0 and math.isfinite(sigma) else None

    champion_sharpe=sharpe(champion)
    challenger_sharpe=sharpe(challenger)
    return {
        "daily_vintages":len(blocks),
        "matured_daily_vintages":sum(bool(block.get("matured"))
                                      for block in blocks),
        "complete_paired_blocks":len(complete),
        "incomplete_or_pending_blocks":len(blocks)-len(complete),
        "same_live_nav_complete_blocks":sum(
            bool(block.get("same_live_nav")) for block in complete
        ),
        "champion_active_days":sum(bool(block.get("champion_active"))
                                    for block in complete),
        "challenger_active_days":sum(bool(block.get("challenger_active"))
                                      for block in complete),
        "champion_oos_daily_sharpe_point_estimate":champion_sharpe,
        "challenger_oos_daily_sharpe_point_estimate":challenger_sharpe,
        "challenger_minus_champion_sharpe_point_estimate":(
            challenger_sharpe-champion_sharpe
            if challenger_sharpe is not None
            and champion_sharpe is not None else None
        ),
        "paired_daily_return_difference_mean":(
            mean(differences) if differences else None
        ),
        "paired_daily_return_difference_sd":(
            stdev(differences) if len(differences)>1 else None
        ),
        "finite_nonzero_champion_variance":(
            len(champion)>1 and stdev(champion)>0
        ),
        "finite_nonzero_challenger_variance":(
            len(challenger)>1 and stdev(challenger)>0
        ),
        "finite_nonzero_paired_difference_variance":(
            len(differences)>1 and stdev(differences)>0
        ),
        "selection_adjusted":False,
        "prospective_validated":False,
        "automatic_promotion":False,
        "return_scope":"new_decision_tickets_only",
        "inherited_holdings_pnl_in_scored_return":False,
    }


def scores_by_policy_id(blocks):
    """Keep every immutable portfolio-policy evidence namespace separate."""
    ids=sorted({block.get("portfolio_policy_id") for block in blocks
                if block.get("portfolio_policy_id")})
    return {
        policy_id:summarize_policy_blocks([
            block for block in blocks
            if block.get("portfolio_policy_id")==policy_id
        ])
        for policy_id in ids
    }


def summarize(rows, blocks):
    complete = [row for row in blocks if row["complete"]]
    daily = [row["actual_proxy_pnl_copper"] for row in complete]
    stressed_daily = [row["double_queue_actual_proxy_pnl_copper"] for row in complete]
    selected = [row for row in rows if row["selected"]]
    comparison = [row for row in blocks if row.get("incremental_vs_spread_copper") is not None]
    incremental = [row["incremental_vs_spread_copper"] for row in comparison]
    turns_complete=[row for row in blocks
                    if row.get("turns_validation_complete")]
    turns_daily=[row["turns_gated_actual_daily_pnl_copper"]
                 for row in turns_complete]
    turns_stressed=[row["turns_gated_double_queue_daily_pnl_copper"]
                    for row in turns_complete]
    turns_comparison=[row for row in blocks
                      if row.get("turns_gated_incremental_vs_spread_copper") is not None]
    turns_incremental=[row["turns_gated_incremental_vs_spread_copper"]
                       for row in turns_comparison]
    turnover_ratios=[row["turnover_target_ratio"] for row in turns_complete
                     if row.get("turnover_target_ratio") is not None]
    cycle_diagnostics=[
        row.get("turnover_mechanism_diagnostics") or {}
        for row in selected
        if (row.get("turnover_mechanism_diagnostics") or {}).get("available")
        is True
    ]
    completed_cycles=[
        cycle for diagnostic in cycle_diagnostics
        for cycle in diagnostic.get("cycles",()) if cycle.get("completed")
    ]
    cycle_correlation=inter_cycle_return_correlation(cycle_diagnostics)
    def lower95(values):
        return (mean(values)-1.96*stdev(values)/math.sqrt(len(values))
                if len(values)>1 else None)
    lower = None
    if len(daily) > 1:
        lower = mean(daily) - 1.96 * stdev(daily) / math.sqrt(len(daily))
    stressed_lower = None
    if len(stressed_daily) > 1:
        stressed_lower = mean(stressed_daily) - 1.96 * stdev(stressed_daily) / math.sqrt(len(stressed_daily))
    incremental_lower = None
    if len(incremental) > 1:
        incremental_lower = mean(incremental) - 1.96 * stdev(incremental) / math.sqrt(len(incremental))
    turns_lower=lower95(turns_daily)
    turns_stressed_lower=lower95(turns_stressed)
    turns_incremental_lower=lower95(turns_incremental)
    turnover_ratio_lower=lower95(turnover_ratios)
    return {
        "candidate_outcomes":len(rows),
        "selected_outcomes":len(selected),
        "daily_vintages":len(blocks),
        "matured_daily_vintages":sum(row["matured"] for row in blocks),
        "complete_decision_blocks":len(complete),
        "incomplete_or_pending_blocks":len(blocks) - len(complete),
        "selected_predicted_mean_pnl_gold":sum(row["predicted_mean_pnl_copper"] for row in complete) / 10000,
        "selected_predicted_robust_pnl_gold":sum(row["predicted_robust_pnl_copper"] for row in complete) / 10000,
        "selected_actual_proxy_pnl_gold":sum(daily) / 10000,
        "positive_decision_blocks":sum(value > 0 for value in daily),
        "mean_daily_actual_proxy_pnl_gold":mean(daily) / 10000 if daily else None,
        "daily_actual_proxy_pnl_lower_95_gold":lower / 10000 if lower is not None else None,
        "double_queue_actual_proxy_pnl_gold":sum(stressed_daily) / 10000,
        "mean_daily_double_queue_proxy_pnl_gold":mean(stressed_daily) / 10000 if stressed_daily else None,
        "daily_double_queue_proxy_pnl_lower_95_gold":stressed_lower / 10000 if stressed_lower is not None else None,
        "spread_comparison_blocks":len(comparison),
        "incremental_vs_spread_gold":sum(incremental) / 10000,
        "mean_daily_incremental_vs_spread_gold":mean(incremental) / 10000 if incremental else None,
        "daily_incremental_vs_spread_lower_95_gold":incremental_lower / 10000 if incremental_lower is not None else None,
        "turns_validation_complete_blocks":len(turns_complete),
        "turns_gated_actual_proxy_pnl_gold":sum(turns_daily)/10000,
        "mean_daily_turns_gated_proxy_pnl_gold":(
            mean(turns_daily)/10000 if turns_daily else None
        ),
        "daily_turns_gated_proxy_pnl_lower_95_gold":(
            turns_lower/10000 if turns_lower is not None else None
        ),
        "turns_gated_double_queue_proxy_pnl_gold":sum(turns_stressed)/10000,
        "daily_turns_gated_double_queue_lower_95_gold":(
            turns_stressed_lower/10000 if turns_stressed_lower is not None else None
        ),
        "turns_gated_spread_comparison_blocks":len(turns_comparison),
        "turns_gated_incremental_vs_spread_gold":sum(turns_incremental)/10000,
        "daily_turns_gated_incremental_lower_95_gold":(
            turns_incremental_lower/10000
            if turns_incremental_lower is not None else None
        ),
        "mean_realized_daily_capital_turnover_fraction":(
            mean(row["realized_daily_capital_turnover_fraction"]
                 for row in turns_complete
                 if row.get("realized_daily_capital_turnover_fraction") is not None)
            if any(row.get("realized_daily_capital_turnover_fraction") is not None
                   for row in turns_complete) else None
        ),
        "turnover_target_ratio_lower_95":turnover_ratio_lower,
        "turnover_target_hit_blocks":sum(value>=1 for value in turnover_ratios),
        "turnover_mechanism_research":{
            "production_sizing_input":False,
            "exact_serial_cycle_diagnostic_rows":len(cycle_diagnostics),
            "completed_serial_cycles":len(completed_cycles),
            "mean_completed_holding_hours":(
                mean(row["holding_hours"] for row in completed_cycles)
                if completed_cycles else None
            ),
            "mean_completed_capital_release_hours":(
                mean(row["capital_release_hours"] for row in completed_cycles)
                if completed_cycles else None
            ),
            "observed_lost_relist_deposits_gold":sum(
                float(row.get("lost_deposits_copper",0))
                for diagnostic in cycle_diagnostics
                for row in diagnostic.get("cycles",())
            )/10000,
            "inter_cycle_return_correlation":cycle_correlation,
            "input_slippage_observed":False,
            "input_slippage_blocker":(
                "public output flow does not identify the player's input "
                "fills; complete decision-time and replacement input ladders "
                "are required"
            ),
        },
    }


def scores_by_model(rows, blocks):
    """Keep evidence clocks independent across exact forecast generations."""
    models = sorted({row["model"] for row in blocks}, key=lambda model:(model_generation(model), model))
    return {model:summarize([row for row in rows if row["model"] == model],
                            [row for row in blocks if row["model"] == model])
            for model in models}


def alpha_evidence(model, score):
    lower = score["daily_actual_proxy_pnl_lower_95_gold"]
    stressed_lower = score["daily_double_queue_proxy_pnl_lower_95_gold"]
    spread_lower = score["daily_incremental_vs_spread_lower_95_gold"]
    opening_pass=(score["complete_decision_blocks"] >= 21
                  and lower is not None and lower > 0
                  and stressed_lower is not None and stressed_lower > 0
                  and score["spread_comparison_blocks"] >= 21
                  and spread_lower is not None and spread_lower > 0)
    generation=model_generation(model)
    turns_required=(isinstance(model,str) and model.startswith("continuous-")
                    and generation is not None and generation>=18)
    turns_lower=score.get("daily_turns_gated_proxy_pnl_lower_95_gold")
    turns_stressed=score.get("daily_turns_gated_double_queue_lower_95_gold")
    turns_incremental=score.get("daily_turns_gated_incremental_lower_95_gold")
    turnover_lower=score.get("turnover_target_ratio_lower_95")
    turns_pass=(score.get("turns_validation_complete_blocks",0)>=21
                and turns_lower is not None and turns_lower>0
                and turns_stressed is not None and turns_stressed>0
                and score.get("turns_gated_spread_comparison_blocks",0)>=21
                and turns_incremental is not None and turns_incremental>0)
    turnover_pass=(turnover_lower is not None and turnover_lower>=1)
    return {"model":model,
            "passed":opening_pass and (not turns_required or (turns_pass and turnover_pass)),
            "opening_listing_evidence_passed":opening_pass,
            "turns_validation_required":turns_required,
            "turns_validation_passed":turns_pass if turns_required else None,
            "turnover_target_evidence_passed":turnover_pass if turns_required else None,
            "required_complete_blocks":21}


def prospective(db, now=None, *, shared_outcome_tape=None, model=None):
    """Evaluate first-of-day forward vintages at the supplied outcome cutoff.

    The live alpha gate requests its exact model generation. The full ledger
    also scores other generations and independent portfolio policy IDs.
    """

    now = int(now or time.time())
    infos = item_map(db)
    ledger, blocks = [], []
    policy_ledger,policy_blocks=[],[]
    outcome_tapes={}
    if shared_outcome_tape is not None:
        cfg, tape = shared_outcome_tape
        outcome_tapes[_outcome_tape_key(cfg)] = tape
    vintages = daily_vintages(db) if model is None else daily_vintages(db, model=model)
    for report in vintages:
        cfg = report["config"]
        matured = now >= report["ts"] + 24 * HOUR
        decision = _decision_opening_tape(db,report) if matured else None
        outcome_key=_outcome_tape_key(cfg)
        outcome=outcome_tapes.get(outcome_key)
        if outcome is None and matured:
            outcome=Tape.load(db,cfg,now)
            outcome_tapes[outcome_key]=outcome
        rows, block = score_vintage(report, decision, outcome, infos, now)
        ledger.extend(rows)
        blocks.append(block)
    policy_vintages = policy_daily_vintages(db) if model is None else ()
    for report in policy_vintages:
        cfg=report["config"]
        decision=_decision_opening_tape(db,report)
        outcome_key=_outcome_tape_key(cfg)
        outcome=outcome_tapes.get(outcome_key)
        if outcome is None:
            outcome=Tape.load(db,cfg,now)
            outcome_tapes[outcome_key]=outcome
        rows,block=score_policy_vintage(
            report,decision,outcome,infos,now
        )
        policy_ledger.extend(rows)
        policy_blocks.append(block)
    by_model = scores_by_model(ledger, blocks)
    by_policy=scores_by_policy_id(policy_blocks)
    latest_model = max(by_model, key=lambda model:(model_generation(model), model), default=None)
    latest_policy=(max(
        policy_blocks,key=lambda block:block["decision_ts"]
    ).get("portfolio_policy_id") if policy_blocks else None)
    score = by_model.get(latest_model, summarize([], []))
    evidence = {model:alpha_evidence(model, model_score) for model,model_score in by_model.items()}
    return {
        "created_at":now,
        "minimum_model_generation":MIN_MODEL_GENERATION,
        "latest_model":latest_model,
        "selection_rule":"For each exact model generation, use its first stored research-only shadow report in each UTC day, or its first qualifying live report when that day has no shadow. Later shadow reports never replace it.",
        "outcome":"Public-flow proxy after fees, deposits and conservative residual inventory marking; not personal realized fills. Continuous-model evidence separately gates daily P&L and turnover on fill-timestamp settlement, frozen input throughput and observed 24-hour price-compatible flow rather than multiplying the opening listing.",
        "scores":score,
        "scores_by_model":by_model,
        "alpha_evidence":evidence.get(latest_model, alpha_evidence(None, score)),
        "alpha_evidence_by_model":evidence,
        "decision_blocks":blocks,
        "candidate_ledger":ledger,
        "portfolio_policy_selection_rule":(
            "For each immutable portfolio policy ID, use the first stored "
            "report containing that policy on each UTC day. Score its "
            "Challenger and the deep-frozen pre-ticket Champion baseline on "
            "the same frozen opening tape, matured outcome tape and decision "
            "NAV. Policy "
            "evidence never inherits model-generation or legacy 10g-shadow "
            "days and cannot promote automatically."
        ),
        "latest_portfolio_policy_id":latest_policy,
        "portfolio_policy_scores":by_policy.get(
            latest_policy,summarize_policy_blocks([])
        ),
        "portfolio_policy_scores_by_id":by_policy,
        "portfolio_policy_decision_blocks":policy_blocks,
        "portfolio_policy_candidate_ledger":policy_ledger,
    }


def write_forward(result, directory=None):
    """Publish the derived forward ledger without mutating its prediction vintages."""
    from .report import publish
    directory = Path(directory or ROOT / "reports")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "forward.json"
    publish(path, json.dumps(result, indent=2, allow_nan=False) + "\n")
    score = result["scores"]
    lines = [
        "# Prospective alpha ledger", "",
        f"Latest generation `{result['latest_model'] or 'none'}`: "
        f"**{'passed' if result['alpha_evidence']['passed'] else 'not passed'}.** "
        f"{score['complete_decision_blocks']} complete decision blocks; "
        f"{result['alpha_evidence']['required_complete_blocks']} are required.", "",
        result["selection_rule"], "", result["outcome"], "",
        "| Model generation | Complete blocks | Opening lower 95% | Turns-gated lower 95% | Realized turnover | Turnover-target lower 95% | Gate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model, model_score in result["scores_by_model"].items():
        def value(key):
            number = model_score[key]
            return f"{number:+.4f}g" if number is not None else "—"
        realized_turnover=model_score["mean_realized_daily_capital_turnover_fraction"]
        realized_turnover_text=(f"{realized_turnover:.2f}x"
                                if realized_turnover is not None else "—")
        turnover_lower=model_score["turnover_target_ratio_lower_95"]
        turnover_lower_text=(f"{turnover_lower:.1%}"
                             if turnover_lower is not None else "—")
        lines.append(f"| {model} | {model_score['complete_decision_blocks']} | "
                     f"{value('daily_actual_proxy_pnl_lower_95_gold')} | "
                     f"{value('daily_turns_gated_proxy_pnl_lower_95_gold')} | "
                     f"{realized_turnover_text} | {turnover_lower_text} | "
                     f"{'PASS' if result['alpha_evidence_by_model'][model]['passed'] else 'FAIL'} |")
    policy_scores=result.get("portfolio_policy_scores_by_id",{})
    lines += ["", "## Paired portfolio-policy Sharpe evidence", "",
              result.get("portfolio_policy_selection_rule",(
                  "No policy-keyed scorer is available."
              )), "",
              "| Policy ID | Complete pairs | Champion active | Challenger active | Champion OOS Sharpe | Challenger OOS Sharpe | Difference | Validated |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for policy_id,policy_score in policy_scores.items():
        def ratio(key):
            value=policy_score.get(key)
            return f"{value:+.4f}" if value is not None else "—"
        lines.append(
            f"| {policy_id} | {policy_score['complete_paired_blocks']} | "
            f"{policy_score['champion_active_days']} | "
            f"{policy_score['challenger_active_days']} | "
            f"{ratio('champion_oos_daily_sharpe_point_estimate')} | "
            f"{ratio('challenger_oos_daily_sharpe_point_estimate')} | "
            f"{ratio('challenger_minus_champion_sharpe_point_estimate')} | "
            f"{'yes' if policy_score['prospective_validated'] else 'no'} |"
        )
    if not policy_scores:
        lines.append("| — | 0 | 0 | 0 | — | — | — | no |")
    lines += ["",
        "| Decision (UTC) | Model | Source | Matured | Model tickets | Model proxy P&L | Double-queue P&L | Spread proxy P&L | Incremental |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for block in result["decision_blocks"]:
        incremental = block.get("incremental_vs_spread_copper")
        incremental_text = f"{incremental/10000:+.4f}g" if incremental is not None else "—"
        lines.append(f"| {block['decision']} | {block['model']} | {block['selection_source']} | "
                     f"{'yes' if block['matured'] else 'no'} | {block['selected_tickets']} | "
                     f"{block['actual_proxy_pnl_copper']/10000:+.4f}g | "
                     f"{block['double_queue_actual_proxy_pnl_copper']/10000:+.4f}g | "
                     f"{block['spread_actual_proxy_pnl_copper']/10000:+.4f}g | {incremental_text} |")
    lines += ["", "Candidate-level frozen predictions and matured outcomes are in [forward.json](forward.json).", ""]
    publish(directory / "forward.md", "\n".join(lines))
    return path
