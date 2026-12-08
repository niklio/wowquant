"""Event study and next-session reagent resale after a wide craft spread opens."""
from bisect import bisect_right
from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
from datetime import timedelta
from functools import cached_property
from math import ceil, floor, log, sqrt
from statistics import mean, median, stdev
from zoneinfo import ZoneInfo

import numpy as np

from .forecasts import (Forecast, VERSION, buy_bound, clear_events, comparable, lot_receipts,
                        payoff_moments, stock_mark, unit_deposit)
from .model import Candidate, group
from .seasonality import local_hour, wall_hour
from .tape import HOUR

CROWD = "reagent_demand"
HOLD, LIST = 24, 8
END = HOLD+LIST
HORIZONS = (6,12,24,48)
CASES = (3484,3478)


def vendor_exclusions(account):
    limited=account.get("vendorLimited",{})
    return sorted(int(i) for i,p in account.get("vendorPrices",{}).items()
                  if p and not limited.get(i))


@dataclass(frozen=True,slots=True)
class Spread:
    roi: float
    basket: float
    reagent: int | None


@dataclass(frozen=True,slots=True)
class Event:
    hour: int
    spell: str
    item: int
    roi: float


@dataclass(frozen=True,slots=True)
class Trade:
    cost: int
    post: int
    unsold_value: float
    net: float
    fraction: float
    roi: float
    next_move: float


class SpreadIndex:
    def __init__(self,tape,specs,cfg,infos):
        self.tape,self.cfg,self.infos=tape,cfg,infos
        self.zone=ZoneInfo(cfg["timezone"])
        self.recipes={s.key:s for s in specs if s.key is not None}
        self.panels={}
        self._events={}
        self._crossings={}
        self._volumes={}
        self._lots={}
        self._trades={}
        self._quiet={}
        self._relative={}
        self.excluded_vendors=set(cfg.get("crowding_vendor_items",[]))
        for spell,spec in self.recipes.items():
            inputs=list(spec.inputs.items())
            market_inputs={i for i,_ in inputs if infos.get(i,{}).get("class")==7 and i not in self.excluded_vendors}
            panel={}
            for h,q in tape.items.get(spec.item,{}).items():
                if q.ask<=0 or q.listed<=0 or q.ts<spec.first_seen:
                    continue
                parts={}
                for i,units in inputs:
                    a=tape.get(i,h)
                    if not a or a.ask<=0 or a.listed<=0 or a.ts!=q.ts:
                        break
                    parts[i]=a.ask*units
                else:
                    cost=sum(parts.values())
                    if cost:
                        reagent=max(market_inputs,key=lambda i:(parts[i],-i),default=None)
                        roi=q.ask*spec.output*(1-cfg["faction_cut"])/cost-1
                        panel[h]=Spread(roi,cost,reagent)
            self.panels[spell]=panel

    def crossings(self, threshold):
        if threshold in self._crossings:
            return self._crossings[threshold]
        candidates=[]
        for spell,panel in self.panels.items():
            for h,p in panel.items():
                prev=panel.get(h-1)
                if prev and prev.roi<threshold<=p.roi:
                    q=self.tape.get(self.recipes[spell].item,h)
                    old=self.tape.get(self.recipes[spell].item,h-1)
                    if 0<q.ts-old.ts<=1.5*HOUR:
                        candidates.append((h,spell,p))
        self._crossings[threshold]=sorted(candidates,key=lambda row:(row[0],-row[2].roi,row[1]))
        return self._crossings[threshold]

    def events(self, threshold):
        if threshold in self._events:
            return self._events[threshold]
        # Same-hour ties are settled using only information then visible.
        # A recipe or raw material cannot contribute overlapping trade windows.
        last_item,last_recipe={},{}
        accepted=[]
        for hour,spell,opening in self.crossings(threshold):
            if not opening.reagent:
                continue
            e=Event(hour,spell,opening.reagent,opening.roi)
            if min(e.hour-last_item.get(e.item,-10**9),e.hour-last_recipe.get(e.spell,-10**9))<END:
                continue
            accepted.append(e)
            last_item[e.item]=last_recipe[e.spell]=e.hour
        self._events[threshold]=accepted
        return accepted

    def open_at(self,e,h,threshold):
        if not 0<=h-e.hour<HOLD:
            return False
        panel=self.panels[e.spell]
        # Once the quoted spread closes, a later rebound needs its own event.
        return all(k in panel and panel[k].roi>=threshold for k in range(e.hour,h+1))

    def prior_sale_volume(self,item,h):
        if (item,h) in self._volumes:
            return self._volumes[item,h]
        # Size from completed earlier 8h windows at the same session hour.
        earlier=[]
        for day in range(1,15):
            first=h-24*day
            vols=[x.sure for k in range(first+1,first+LIST+1)
                  if (x:=self.tape.get(item,k)) and x.sure is not None]
            if len(vols)>=ceil(2*LIST/3):
                earlier.append(sum(vols))
        volume=median(earlier) if earlier else 0
        self._volumes[item,h]=volume
        return volume

    @cached_property
    def upstream(self):
        from .upstream import UpstreamIndex
        return UpstreamIndex(self)

    def lot(self,item,h,asof=None):
        q=self.tape.get(item,h)
        if not q or not q.ask:
            return None
        stamp=q.ts if asof is None else asof
        key=(item,h,stamp)
        if key in self._lots:
            return self._lots[key]
        # Ten units is a computational/current-depth ceiling, not a market-share
        # assumption. Historical event/control replays evaluate the exact lot.
        limit=min(10,floor(self.prior_sale_volume(item,h)))
        bound=buy_bound(q,self.cfg,self.tape.curves.get((item,q.ts)),stamp,max_units=limit)
        self._lots[key]=bound
        return bound

    def trade(self,item,h,qty,queue_multiple=1.):
        key=item,h,qty,queue_multiple
        if key in self._trades:
            return self._trades[key]
        result=None
        q=self.tape.get(item,h); sale=self.tape.get(item,h+HOLD); end=self.tape.get(item,h+END)
        bound=self.lot(item,h)
        filled_data=sum(x is not None and x.sure is not None
                        for x in (self.tape.get(item,k) for k in range(h+HOLD+1,h+END+1)))
        if (q and sale and sale.ask>0 and sale.depth>0 and end and end.ask>0 and bound and 0<qty<=bound[1]
                and filled_data>=ceil(2*LIST/3)):
            cost=buy_bound(q,self.cfg,self.tape.curves.get((item,q.ts)),q.ts,max_units=qty)[0]
            price=max(1,sale.ask-1)
            vendor=self.infos[item].get("vendor") or 0
            dep=unit_deposit(vendor,LIST,self.cfg)
            fills,net=lot_receipts(
                clear_events(self.tape,item,h+HOLD,price,LIST,
                             queue_multiple=queue_multiple),
                qty,price,self.cfg["faction_cut"])
            frac=fills/qty
            residual=stock_mark(cost,end.ask,vendor,self.cfg)-dep
            pnl=net/qty+(1-frac)*residual-cost
            result=Trade(cost,price,residual,pnl,frac,pnl/cost,sale.ask/q.ask-1)
        self._trades[key]=result
        return result

    def control(self,e,h,qty,threshold,queue_multiple=1.):
        key=(e.spell,e.item,h,qty,threshold,queue_multiple)
        if key in self._quiet:
            return self._quiet[key]
        local=local_hour(h,self.zone)
        panel=self.panels[e.spell]
        # A control is selected on its own entry data; its whole 32h outcome
        # must already be observable before the event entry. Later shocks stay in.
        past=[v.hour for v in self.events(threshold) if v.item==e.item]
        candidates=[]
        level=self.relative_price(e.item,h)
        for days in range(2,15):
            c=wall_hour(local.date()-timedelta(days=days),local.hour,self.zone)
            if c is None or c+END>h or c not in panel or panel[c].roi>threshold/2:
                continue
            last=bisect_right(past,c)
            if last and c-past[last-1]<HOLD:
                continue
            relative=self.relative_price(e.item,c)
            if level is None or relative is None or abs(level-relative)>log(1.15):
                continue
            candidates.append((abs(level-relative),days,c))
        result=None
        for _,_,c in sorted(candidates):
            tr=self.trade(e.item,c,qty,queue_multiple)
            if tr:
                result=(c,tr)
                break
        self._quiet[key]=result
        return result

    def relative_price(self,item,h):
        key=item,h
        if key not in self._relative:
            q=self.tape.get(item,h)
            previous=[p.ask for k in range(h-24,h) if (p:=self.tape.price(item,k)) and p.ask>0]
            self._relative[key]=log(q.ask/median(previous)) if q and q.ask and len(previous)>=12 else None
        return self._relative[key]

    def raw_flow(self,item,h):
        obs=[self.tape.get(item,k) for k in range(h-5,h+1)]
        return sum(q.sure for q in obs) if all(q and q.sure is not None for q in obs) else None

    def opening_driver(self,e):
        panel=self.panels[e.spell]
        output=self.recipes[e.spell].item
        rise=log(self.tape.get(output,e.hour).ask/self.tape.get(output,e.hour-1).ask)
        cheaper=log(panel[e.hour-1].basket/panel[e.hour].basket)
        return "output price" if rise>=cheaper else "cheaper inputs"

    def changes(self,e,h,horizon):
        a=self.panels[e.spell].get(h);b=self.panels[e.spell].get(h+horizon)
        if not a or not b:
            return None
        out=self.recipes[e.spell].item
        q0,q1=self.tape.get(out,h),self.tape.get(out,h+horizon)
        i0,i1=self.tape.get(e.item,h),self.tape.get(e.item,h+horizon)
        return {"output":q1.ask/q0.ask-1,"supply":q1.listed/q0.listed-1,
                "input":i1.ask/i0.ask-1,"basket":b.basket/a.basket-1,"spread_change":b.roi-a.roi}

    def study(self,at,threshold):
        data=[]
        for e in self.events(threshold):
            if e.hour>at:
                break
            rec={"hour":e.hour,"spell":e.spell,"output":self.recipes[e.spell].item,
                 "reagent":e.item,"spread":e.roi,"paths":{}}
            rec["opening_driver"]=self.opening_driver(e)
            if e.hour+6<=at:
                before=self.raw_flow(e.item,e.hour);after=self.raw_flow(e.item,e.hour+6)
                if before is not None and after is not None:
                    rec.update(raw_bought_before_6h=before,raw_bought_after_6h=after)
            for horizon in HORIZONS:
                if e.hour+horizon<=at:
                    ch=self.changes(e,e.hour,horizon)
                    if ch: rec["paths"][str(horizon)]=ch
            if e.hour+END<=at and (bound:=self.lot(e.item,e.hour)):
                qty=bound[1]
                tr=self.trade(e.item,e.hour,qty)
                if tr:
                    rec.update(qty=qty,trade=asdict(tr))
                    control=self.control(e,e.hour,qty,threshold)
                    if control:
                        c,ctr=control
                        rec.update(control_hour=c,control_roi=ctr.roi,excess_net=tr.roi-ctr.roi,
                                   control_input_24h=ctr.next_move,excess_input_24h=tr.next_move-ctr.next_move)
                        quiet_path=self.changes(e,c,HOLD)
                        if quiet_path and str(HOLD) in rec["paths"]:
                            rec["control_path_24h"]=quiet_path
            data.append(rec)
        return data

    def examples(self,at,rows):
        last_day=local_hour(at,self.zone).date()-timedelta(days=1)
        examples=[]
        for spell,spec in self.recipes.items():
            if spec.item not in CASES:
                continue
            panel=self.panels[spell]
            hours=[h for h in panel if h<=at and local_hour(h,self.zone).date()==last_day]
            example={"item":spec.item,"name":self.infos[spec.item]["name"],"spell":spell,"observed_hours":len(hours),
                     "all_openings":summarize_events([r for r in rows if r["spell"]==spell],self.zone),
                     "ingredients":{i:{"name":self.infos.get(i,{}).get("name",str(i)),"qty":n} for i,n in spec.inputs.items()},"points":[]}
            if hours:
                peak=max(hours,key=lambda h:(panel[h].roi,-h))
                for name,h in [("previous day's highest observed spread",peak),("3h later",peak+3),("6h later",peak+6),
                               ("12h later",peak+12),("24h later",peak+24),("latest",at)]:
                    if h>at or h not in panel:
                        continue
                    q=self.tape.get(spec.item,h)
                    example["points"].append({"label":name,"hour":h,"ask":q.ask,"listed":q.listed,"basket":panel[h].basket,
                                              "roi":panel[h].roi,"inputs":{i:self.tape.get(i,h).ask for i in spec.inputs}})
            examples.append(example)
        return sorted(examples,key=lambda x:x["item"])

    def report_data(self,at):
        threshold=self.cfg.get("crowding_roi",.5)
        rows=self.study(at,threshold)
        return {"hour":at,"timezone":self.cfg["timezone"],"model":VERSION,"market":self.cfg.get("house"),
                "threshold":threshold,"recipe_count":len(self.recipes),"summary":summarize_events(rows,self.zone),
                "sensitivity":{str(t):summarize_events(self.study(at,t),self.zone) for t in (.25,.95) if t!=threshold},
                "drivers":{cause:summarize_events([r for r in rows if r["opening_driver"]==cause],self.zone)
                           for cause in ("output price","cheaper inputs")},
                "examples":self.examples(at,rows),"events":rows}


def summarize_events(rows,zone):
    result={"events":len(rows),"dates":len({local_hour(r["hour"],zone).date() for r in rows}),"horizons":{}}
    for n in HORIZONS:
        paths=[r["paths"][str(n)] for r in rows if str(n) in r["paths"]]
        if paths:
            result["horizons"][str(n)]={"n":len(paths),**{k:median(p[k] for p in paths) for k in paths[0]},
                "output_down_input_up":mean(p["output"]<0 and p["input"]>0 for p in paths)}
    trades=[r["trade"] for r in rows if "trade" in r]
    paired=[r for r in rows if "excess_net" in r]
    result.update(priced=len(trades),paired=len(paired))
    if trades:
        result.update(median_net=median(t["roi"] for t in trades),mean_net=mean(t["roi"] for t in trades),positive_fraction=mean(t["net"]>0 for t in trades),
                      median_fill=median(t["fraction"] for t in trades))
        returns_by_date=defaultdict(list)
        for r in rows:
            if "trade" in r:
                returns_by_date[local_hour(r["hour"],zone).date()].append(r["trade"]["roi"])
        if len(returns_by_date)>1:
            total=sum(t["roi"] for t in trades)
            omitted=[(total-sum(d))/(len(trades)-len(d)) for d in returns_by_date.values()]
            result["omit_one_date_mean_range"]=[min(omitted),max(omitted)]
    measured=[r for r in rows if "raw_bought_before_6h" in r]
    if measured:
        result.update(raw_flow_pairs=len(measured),raw_volume_increased=mean(r["raw_bought_after_6h"]>r["raw_bought_before_6h"] for r in measured))
    if paired:
        by_day=defaultdict(list)
        for r in paired:
            by_day[str(local_hour(r["hour"],zone).date())].append(r["excess_net"])
        result.update(paired_event_net=median(r["trade"]["roi"] for r in paired),
                      paired_control_net=median(r["control_roi"] for r in paired),
                      median_excess_net=median(r["excess_net"] for r in paired),
                      median_excess_input_24h=median(r["excess_input_24h"] for r in paired),
                      paired_dates=len(by_day),median_date_excess=median(median(v) for v in by_day.values()))
        paths=[r for r in paired if "control_path_24h" in r]
        if paths:
            result.update(paired_paths=len(paths),
                          excess_output_24h=median(r["paths"]["24"]["output"]-r["control_path_24h"]["output"] for r in paths),
                          excess_supply_24h=median(r["paths"]["24"]["supply"]-r["control_path_24h"]["supply"] for r in paths))
    return result


@dataclass
class CrowdingFit:
    forecasts: list = field(default_factory=list)
    mechanical: list = field(default_factory=list)
    signals: list = field(default_factory=list)


def fit_crowding(session,index):
    result=CrowdingFit()
    cfg,tape,h=session.cfg,session.tape,session.hour
    threshold=cfg.get("crowding_roi",.50)
    minimum=cfg.get("crowding_min_events",5)
    events=index.events(threshold)
    for e in events:
        if not index.open_at(e,h,threshold):
            continue
        item=e.item
        spec=index.recipes[e.spell]
        info=session.infos[item]
        driver=index.opening_driver(e)
        row={"output":spec.item,"recipe_name":session.infos[spec.item]["name"],"reagent":item,"name":info["name"],
             "hour":e.hour,"age_hours":h-e.hour,"opening_driver":driver,"spread":index.panels[e.spell][h].roi,
             "prior_pairs":0,"status":"insufficient recorded depth or volume"}
        result.signals.append(row)
        bound=index.lot(item,h,session.decision_time)
        if not bound:
            continue
        cost,raw_qty=bound
        microstructure=session.microstructure(item)
        queue_multiple=max(1.,microstructure["queue_multiple_floor"])
        qty=floor(raw_qty*microstructure["capacity_retention"])
        if qty<1:
            row["status"]="capacity below one unit after flow-regime haircut"
            continue
        dep=unit_deposit(info.get("vendor") or 0,LIST,cfg)
        price=session.price_forecast(item)
        f={**price,"model":VERSION,"entry_hour":h,"scheduled_post_hour":h+HOLD,"holding_days":END/24,"exit_rule":"next_ask",
           "listing_hours":LIST,"evaluated_lot_units":qty,"entry_cost":cost,"analog_days":0,"cash_profit_if_sold":0,
           "trigger_spell":e.spell,"trigger_output":spec.item,"trigger_hour":e.hour,"trigger_roi":row["spread"],"opening_driver":driver,
           "trigger_inputs":dict(spec.inputs),"trigger_yield":spec.output,
           "microstructure":microstructure,"queue_multiple":queue_multiple}
        c=Candidate(f"{CROWD}:{item}:{e.spell}",CROWD,item,info["name"],group(item,info),None,1,{item:1},{item:cost},
                    {item:qty},cost,dep,max(1,price["ask"]-1),0,price["sigma"],0,qty,.01,False,[],listing_hours=LIST,forecast=f)
        # This ticket belongs only to the benchmark that ignores evidence of an edge.
        result.mechanical.append(c)
        matches=[]
        for old in events:
            entry=old.hour+row["age_hours"]
            if entry+END>h:
                break
            if ((e.spell,e.item)!=(old.spell,old.item) or index.opening_driver(old)!=driver
                    or not index.open_at(old,entry,threshold)):
                continue
            actual=index.trade(item,entry,qty,queue_multiple)
            control=index.control(old,entry,qty,threshold,queue_multiple) if actual else None
            if control:
                matches.append((entry,actual,control[1]))
        row["prior_pairs"]=len(matches)
        if len(matches)<minimum:
            row["status"]="too few completed matched openings"
            continue
        differences=[tr.roi-ctr.roi for _,tr,ctr in matches]
        lower=mean(differences)-stdev(differences)/sqrt(len(differences))
        row["paired_edge_after_se"]=lower
        if lower<=0:
            row["status"]="no positive net advantage over quiet entries after uncertainty"
            continue
        paths={d:cost*tr.roi for d,tr,_ in matches}
        stress=stock_mark(cost,price["ask"]*.6,info.get("vendor") or 0,cfg)-dep-cost
        expected,se,sd=payoff_moments(paths,stress)
        days=END/24
        robust=(expected-se)/days
        fill=mean(tr.fraction for _,tr,_ in matches)
        limit=max(1,floor(price["ask"]*(1+median(tr.next_move for _,tr,_ in matches)))-1)
        forecast={**f,"next_ask":price["ask"]*(1+median(tr.next_move for _,tr,_ in matches)),"price_target":limit,
                  "analog_days":len(matches),"trade_robust_pnl":expected-se,"forecast_se":se/days,
                  "cash_profit_if_sold":floor(limit*(1-cfg["faction_cut"]))-cost,"paired_edge_after_se":lower}
        fitted=replace(c,target=limit,forecast=forecast,fill_probability=fill,history_n=len(matches),mean_pnl=expected/days,
                       robust_pnl=robust,pnl_sd=max(sd/days,cost*price["sigma"]),stress_pnl=stress)
        market_paths={d:cost*float(np.clip(tape.price(item,d+24).ask/tape.price(item,d).ask-1,-.8,1))
                      for d in session.days if comparable(tape,item,d)}
        residuals={d:cost*(tr.fraction-fill)*(tr.post*(1-cfg["faction_cut"])-tr.unsold_value)/tr.cost/sqrt(days)
                   for d,tr,_ in matches}
        center=mean(residuals.values())
        result.forecasts.append(Forecast(fitted,market_paths,stress,{d:v-center for d,v in residuals.items()}))
        row.update(status="forecast available",daily_net_copper=robust)
    return result
