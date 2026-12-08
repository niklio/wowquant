"""Matched calendar effects for commodity resales on the character's own AH."""
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from functools import lru_cache
import json
from math import ceil, comb, exp, floor, log, sqrt
from statistics import median
from zoneinfo import ZoneInfo

import numpy as np

from .forecasts import (Forecast, VERSION, buy_bound, clear_events, comparable,
                        lot_fills, lot_receipts, payoff_moments, stock_mark, unit_deposit)
from .model import Candidate
from .tape import HOUR

NIGHT = "overnight"
WEEK = "weekday_weekend"
RULES = (NIGHT, WEEK)
LABELS = {NIGHT: "Overnight to daytime", WEEK: "Wednesday to Saturday"}
SCHEDULE = {NIGHT: "Buy from 10 p.m. through 5:59 a.m. and immediately post a 24-hour limit targeting 10 a.m. to 6 p.m.",
            WEEK: "Buy on Wednesday, hold through Friday and post for 8 hours at the same local hour on Saturday."}


@lru_cache(maxsize=16384)
def local_hour(hour, zone):
    return datetime.fromtimestamp(hour*HOUR, zone)


def wall_hour(day, hour, zone):
    # The first occurrence is canonical on the autumn clock change. A skipped
    # spring hour is missing evidence and is never silently advanced.
    local = datetime.combine(day,time(hour),zone)
    h = int(local.timestamp()//HOUR)
    return h if local_hour(h,zone).replace(tzinfo=None)==local.replace(tzinfo=None) else None


def in_window(rule, hour, zone):
    local = local_hour(hour,zone)
    if local.fold:
        return False
    return local.hour>=22 or local.hour<6 if rule==NIGHT else local.weekday()==2


@dataclass(frozen=True)
class Window:
    entry: int
    first: int
    last: int
    post: int
    duration: int
    control_entry: int
    control_first: int
    control_last: int

    @property
    def end(self):
        return self.post+self.duration


def window(rule, entry, zone):
    local = local_hour(entry,zone)
    day = local.date()
    if rule==NIGHT:
        daytime = day+timedelta(days=int(local.hour>=22))
        first,last = wall_hour(daytime,10,zone),wall_hour(daytime,17,zone)
        return Window(entry,first,last,entry,24,entry-12,first-12,last-12)
    sale = wall_hour(day+timedelta(days=3),local.hour,zone)
    control = wall_hour(day-timedelta(days=3),local.hour,zone)
    if sale is None or control is None:
        return None
    return Window(entry,sale,sale,sale,8,control,entry,entry)


def reference_entry(rule, hour, zone):
    local = local_hour(hour,zone)
    if rule==WEEK:
        day = local.date()-timedelta(days=(local.weekday()-2)%7)
        return wall_hour(day,local.hour,zone)
    return next(h for h in range(hour,hour-25,-1) if in_window(rule,h,zone))


def target_ask(tape, item, first, last):
    quotes = [q.ask for h in range(first,last+1) if (q:=tape.price(item,h)) and q.ask>0]
    return median(quotes) if len(quotes)>=ceil(.75*(last-first+1)) else None


def inside_daytime(tape,item,stamp,first,last):
    before=tape.get(item,stamp//HOUR-1)
    return bool(before and before.ts>=first*HOUR and stamp<=(last+1)*HOUR)


@dataclass
class Cycle:
    window: Window
    opening: int
    closing: float
    market_units: int
    move: float
    excess: float


def measure(tape, item, w):
    entry,control,close = tape.get(item,w.entry),tape.price(item,w.control_entry),tape.price(item,w.end)
    if not entry or not entry.ask or not entry.depth or not control or not control.ask or not close or not close.ask:
        return None
    sale = tape.get(item,w.post)
    if not sale or not sale.ask or not sale.depth:
        return None
    target = target_ask(tape,item,w.first,w.last)
    other = target_ask(tape,item,w.control_first,w.control_last)
    if target is None or other is None:
        return None
    volumes = [q.sure for h in range(w.post+1,w.end+1) if (q:=tape.get(item,h)) and q.sure is not None]
    if len(volumes)<ceil(w.duration*2/3):
        return None
    move = log(target/entry.ask)
    return Cycle(w,entry.ask,close.ask,sum(volumes),move,move-log(other/control.ask))


def sign_probability(values):
    wins = sum(v>1e-10 for v in values)
    n = sum(abs(v)>1e-10 for v in values)
    return sum(comb(n,k) for k in range(wins,n+1))/2**n


def discoveries(rows, level):
    # Benjamini–Yekutieli step-up correction, across all testable items in the
    # family, including losing items. Material prices can be strongly dependent.
    ranked = sorted(rows,key=lambda r:r["p"])
    m = len(ranked)
    allowance = level/sum(1/i for i in range(1,m+1)) if m else 0
    keep = max((i for i,r in enumerate(ranked,1) if r["p"]<=allowance*i/m),default=0)
    return {r["item"] for r in ranked[:keep]}


def past_schedule(rule, ref, asof, cfg, zone):
    local = local_hour(ref,zone)
    stride = 7 if rule==WEEK else 1
    n = cfg.get("seasonal_lookback_weeks",26) if rule==WEEK else cfg.get("forecast_lookback_days",21)
    windows = []
    for k in range(n+1):
        h = wall_hour(local.date()-timedelta(days=k*stride),local.hour,zone)
        w = window(rule,h,zone) if h is not None else None
        if w and w.end<=asof:
            windows.append(w)
    return windows[:n]


def build_forecast(session, rule, spec, current, row, cycles, cost, capacity):
    cfg,tape,item = session.cfg,session.tape,spec.item
    q = tape.get(item,current.entry)
    microstructure = session.microstructure(item)
    queue_multiple = max(1., microstructure["queue_multiple_floor"])
    median_units = median(c.market_units for c in cycles)
    maximum_lot = min(capacity, floor(median_units*microstructure["capacity_retention"]))
    if maximum_lot<1:
        return None
    limit = max(1,floor(row["target_ask"])-1)
    vendor = session.infos[item]["vendor"] or 0
    deposit = unit_deposit(vendor,current.duration,cfg)
    stress = stock_mark(cost,.60*q.ask,vendor,cfg)-deposit-cost
    days = (current.end-current.entry)/24

    def evaluate_lot(lot):
        paths,unsold_values,fractions={},{},[]
        daytime_units=sold_units=0
        for cycle in cycles:
            w=cycle.window
            historic_limit=max(1,round(cycle.opening*limit/q.ask))
            events=clear_events(
                tape,item,w.post,historic_limit,w.duration,
                queue_multiple=queue_multiple,future_competition_multiple=1.,
            )
            sold,net=lot_receipts(events,lot,limit,cfg["faction_cut"])
            if rule==NIGHT:
                sold_units+=sold
                daytime_units+=sum(
                    qty for ts,qty in lot_fills(events,lot)
                    if inside_daytime(tape,item,ts,w.first,w.last)
                )
            fraction=sold/lot
            mark=stock_mark(cost,q.ask*cycle.closing/cycle.opening,vendor,cfg)
            unsold_values[w.entry]=mark-deposit
            paths[w.entry]=net/lot+(1-fraction)*(mark-deposit)-cost
            fractions.append(fraction)
        mean,se,trade_sd=payoff_moments(paths,stress)
        return {"lot":lot,"paths":paths,"unsold_values":unsold_values,
                "fractions":fractions,"daytime_units":daytime_units,
                "sold_units":sold_units,"mean":mean,"se":se,"sd":trade_sd,
                "robust_total":lot*(mean-se)/days}

    # The historical replay itself is the impact curve. Stop at the first
    # batch whose robust total contribution is nonpositive. A one-unit result
    # is retained even when unprofitable so diagnostics do not disappear.
    frontier=[]
    selected=None
    previous_total=0.
    for lot in range(1,maximum_lot+1):
        evaluated=evaluate_lot(lot)
        marginal=evaluated["robust_total"]-previous_total
        frontier.append({"lot":lot,
                         "mean_fill":sum(evaluated["fractions"])/len(evaluated["fractions"]),
                         "robust_total_daily_pnl":evaluated["robust_total"],
                         "marginal_robust_daily_pnl":marginal})
        if lot==1:
            selected=evaluated
        elif marginal<=0:
            break
        else:
            selected=evaluated
        previous_total=evaluated["robust_total"]

    lot=selected["lot"]
    paths=selected["paths"]
    unsold_values=selected["unsold_values"]
    fractions=selected["fractions"]
    daytime_units=selected["daytime_units"]
    sold_units=selected["sold_units"]
    mean,se,trade_sd=selected["mean"],selected["se"],selected["sd"]
    robust = (mean-se)/days
    price = session.price_forecast(item)
    risk_paths = paths
    residuals={}
    if rule==WEEK:
        # The new holding initially has ordinary item price exposure. Use the
        # same dated daily returns as every existing position, and charge the
        # entire cash loss in the shared crash scenario.
        risk_paths = {d:cost*float(np.clip(tape.price(item,d+24).ask/tape.price(item,d).ask-1,-.8,1))
                      for d in session.days if comparable(tape,item,d)}
        # Isolate the historical cash impact of uncertain sell-through at
        # each cycle's own closing price. The optimizer samples a shared week
        # for these residuals in addition to the shared daily market move.
        fill_rate=sum(fractions)/len(fractions)
        cash_on_sale=floor(lot*limit*(1-cfg["faction_cut"]))/lot
        for day,actual in paths.items():
            fixed_fill=fill_rate*cash_on_sale+(1-fill_rate)*unsold_values[day]-cost
            residuals[day]=(actual-fixed_fill)/sqrt(days)
        center=sum(residuals.values())/len(residuals)
        residuals={day:p-center for day,p in residuals.items()}
    f = {**price,"model":VERSION,"calendar_rule":rule,"target_ask":row["target_ask"],
         "entry_hour":current.entry,"scheduled_post_hour":current.post,"target_first_hour":current.first,
         "target_last_hour":current.last,"holding_days":days,"trade_robust_pnl":mean-se,"trade_sd":trade_sd,
         "control_adjusted_median_log_move":row["excess"],"paired_sign_p":row["p"],
         "analog_days":len(cycles),"evaluated_lot_units":lot,"forecast_se":se/days,
         "median_confirmed_units_per_listing":median_units,"cash_profit_if_sold":floor(limit*(1-cfg["faction_cut"]))-cost,
         "entry_cost":cost,"price_target":limit,"listing_hours":current.duration,
         "microstructure":microstructure,"queue_multiple":queue_multiple,
         "capacity_method":"marginal price-compatible replay",
         "maximum_empirical_lot_units":maximum_lot,
         "output_impact_frontier":frontier}
    if rule==NIGHT:
        f["daytime_share_of_filled_units"]=daytime_units/sold_units if sold_units else None
    if residuals:
        f["daily_execution_sd"]=float(np.std(list(residuals.values()),ddof=1))
    sd = max(trade_sd/days, cost*price["sigma"]) if rule==WEEK else trade_sd
    c = Candidate(f"{rule}:{item}",rule,item,session.infos[item]["name"],spec.cluster,None,
                  1,{item:1},{item:cost},{item:capacity},cost,deposit,limit,sum(fractions)/len(fractions),
                  price["sigma"],len(cycles),lot,.01,False,[],mean/days,robust,sd,stress,current.duration,f)
    return Forecast(c,risk_paths,stress,residuals)


@dataclass
class CalendarFit:
    forecasts: list = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)
    predictions: dict = field(default_factory=dict)


def fit_calendar(session):
    cfg,tape = session.cfg,session.tape
    zone = ZoneInfo(cfg["timezone"])
    result = CalendarFit()
    specs = {s.item:s for s in session.specs if s.strategy=="flip"}
    for rule in RULES:
        if rule not in cfg["strategies"]:
            continue
        active = in_window(rule,session.hour,zone)
        if session.decision_time is not None:
            active = active and in_window(rule,session.decision_time//HOUR,zone)
        minimum = cfg.get("seasonal_min_nights",7) if rule==NIGHT else cfg.get("seasonal_min_weeks",5)
        diag = {"active":active,"minimum_cycles":minimum,"max_cycles":0,"with_pairs":0,"tested":0,
                "positive_premiums":0,"corrected_signals":0,"priced":0,"net_positive":0,"examples":[],"screened":[]}
        result.diagnostics[rule]=diag
        if not active and session.decision_time is None:
            continue
        ref = reference_entry(rule,session.hour,zone)
        current = window(rule,ref,zone) if ref is not None else None
        if not current:
            continue
        diag["reference_hour"]=ref
        at = session if ref==session.hour else type(session)(tape,cfg,session.infos,session.specs,ref)
        history = past_schedule(rule,ref,ref,cfg,zone)
        rows,inputs,examples = [],{},[]
        for item,spec in specs.items():
            q = tape.get(item,ref)
            if not q or not q.ask or q.ts<spec.first_seen:
                continue
            bound = buy_bound(q,cfg,tape.curves.get((item,q.ts)),session.decision_time if active and session.decision_time else q.ts)
            if not bound:
                continue
            cycles = [cycle for w in history if (cycle:=measure(tape,item,w))]
            n = len(cycles)
            if not n:
                continue
            diag["with_pairs"]+=1
            diag["max_cycles"]=max(diag["max_cycles"],n)
            moves = [c.move for c in cycles]
            excesses = [c.excess for c in cycles]
            gross,excess = median(moves),median(excesses)
            # A rising market alone does not establish a calendar effect.
            # The smaller signed estimate limits the price target, then shrinks toward flat.
            change = min(gross,excess)*n/(n+minimum)
            row = {"item":item,"name":session.infos[item]["name"],"cycles":n,"ask":q.ask,"gross":gross,
                   "excess":excess,"target_ask":q.ask*exp(change),
                   "p":max(sign_probability(moves),sign_probability(excesses))}
            examples.append(row)
            if n>=minimum:
                rows.append(row)
                inputs[item] = (cycles,*bound)
        accepted = discoveries(rows,cfg.get("seasonal_fdr",.1))
        diag.update(tested=len(rows),positive_premiums=sum(min(r["gross"],r["excess"])>0 for r in rows),
                    corrected_signals=len(accepted),
                    examples=sorted(examples,key=lambda r:(-r["cycles"],r["p"],-min(r["gross"],r["excess"])))[:3])
        if active:
            result.predictions[rule] = (current,rows)
        for row in rows:
            if row["item"] not in accepted or min(row["gross"],row["excess"])<=0:
                continue
            item=row["item"]
            forecast=build_forecast(at,rule,specs[item],current,row,*inputs[item])
            if forecast:
                c=forecast.candidate
                diag["priced"]+=1
                diag["net_positive"]+=int(c.robust_pnl>0 and c.robust_pnl/c.cost>=cfg["min_robust_roi"])
                diag["screened"].append({"name":c.name,"item":item,"cost":c.cost,"target":c.target,
                                         "fraction":c.fill_probability,"lot":c.max_batches,
                                         "trade_pnl":c.forecast["trade_robust_pnl"],"daily_pnl":c.robust_pnl,
                                         "daytime_share":c.forecast.get("daytime_share_of_filled_units")})
                if active:
                    result.forecasts.append(forecast)
    return result


def saved_tickets(db, report_ts, item, strategy):
    row=db.execute("SELECT payload FROM reports WHERE ts=?",(report_ts,)).fetchone()
    if row:
        report=json.loads(row["payload"])
        plans=report.get("plan",[])+(report.get("after_mail") or {}).get("plan",[])
        return [t for t in plans if t["item"]==item and t["strategy"]==strategy]
    return []


def saved_deferred_ticket(db, report_ts, item, strategy):
    return next((t for t in saved_tickets(db,report_ts,item,strategy) if "scheduled_post_hour" in t["forecast"]),None)


def scheduled_positions(db, now, strategies):
    """Only a recorded acquisition or production of the finished units creates a scheduled exit."""
    positions={}
    slots=",".join("?" for _ in strategies)
    rows=db.execute(f"""SELECT e.report_ts,e.item,e.strategy,e.side,e.qty,e.unit_price,e.ts,
                            s.id IS NOT NULL AS timing_recorded,s.post_hour
                        FROM executions e LEFT JOIN execution_schedules s ON s.id=e.id
                        WHERE e.strategy IN ({slots}) AND e.ts<=? ORDER BY e.ts,e.rowid""",(*strategies,now))
    for r in rows:
        if r["strategy"]=="upstream_craft" and (r["side"]=="buy" or (r["timing_recorded"] and r["post_hour"] is None)):
            continue
        key=(r["report_ts"],r["item"],r["strategy"])
        if key not in positions:
            ticket=saved_deferred_ticket(db,*key)
            if ticket is None:
                continue
            positions[key]={"report_ts":key[0],"item":key[1],"strategy":key[2],"name":ticket["name"],"cluster":ticket["cluster"],
                            "exit_rule":ticket["forecast"].get("exit_rule","fixed"),
                            "post_hour":r["post_hour"] if r["timing_recorded"] else ticket["forecast"]["scheduled_post_hour"],
                            "price":ticket["target"],
                            "deposit":ticket["deposit"]/ticket.get("output",1),"held":0,"posted":0,"basis":0}
        lot=positions[key]
        n=r["qty"]
        acquisition="craft" if r["strategy"]=="upstream_craft" else "buy"
        if r["side"]==acquisition:
            existing=lot["held"]+lot["posted"]
            lot["basis"]=(lot["basis"]*existing+n*r["unit_price"])/(existing+n)
            lot["held"]+=n
        elif r["side"]=="post":
            posted=min(n,lot["held"])
            lot["held"]-=posted
            lot["posted"]+=posted
        elif r["side"]=="sell":
            posted=min(n,lot["posted"])
            lot["posted"]-=posted
            lot["held"]=max(0,lot["held"]-(n-posted))
        elif r["side"] in ("expire","cancel"):
            returned=min(n,lot["posted"])
            lot["posted"]-=returned
            lot["held"]+=returned
        lot["last_event"]=r["ts"]
    return [p for p in positions.values() if p["held"] or p["posted"]]


def weekend_positions(db,now):
    return scheduled_positions(db,now,(WEEK,))
