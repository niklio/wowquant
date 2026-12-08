"""Chronological daily portfolio replay using the production forecast and allocator."""
import json
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .balance import addon_balance
from .forecasts import (Session, VERSION, catalog, clear_events, comparable,
                        lot_fills, lot_receipts, realized_repeat_turns,
                        repeat_turns_daily_pnl, stock_mark, unit_deposit)
from .rolling import (frozen_craft_lag_hours, frozen_delayed_craft_outcome,
                      frozen_rolling_outcome, is_rolling_forecast,
                      rolling_gross_deposit_limit)
from .expiry import forced_vendor_exit
from .store import ROOT, item_map, saved
from .strategy import decide
from .crowding import CROWD, SpreadIndex, vendor_exclusions
from .upstream import BENCHMARKS, UPSTREAM
from .seasonality import NIGHT, RULES, LABELS, inside_daytime, target_ask
from .tape import HOUR, Tape


def iso_hour(hour):
    return datetime.fromtimestamp(hour*HOUR,timezone.utc).strftime("%Y-%m-%d %H:00 UTC")


@dataclass
class Lot:
    item: int
    qty: int
    basis: float
    cluster: str
    hours: int
    post_hour: int | None = None
    target: int | None = None
    earmarked: float = 0
    strategy: str = ""
    vendor_after: int | None = None
    queue_multiple: float = 1.
    pricing_rule: str | None = None
    price_ratio_to_competing_ask: float | None = None
    forecast: dict = field(default_factory=dict)
    output: int = 1
    active_listing: dict | None = None
    repost_after: float | None = None


def carried_target(lot, live_ask):
    """Reapply the funded price policy when carried inventory is relisted."""
    ask=max(1,int(math.floor(float(live_ask))))
    first_ask=max(1,ask-1)
    if lot.pricing_rule=="confirmed_trade_anchor":
        anchor=lot.forecast.get(
            "confirmed_trade_anchor_target",lot.target
        )
        try:
            anchor=int(math.floor(float(anchor)))
        except (TypeError,ValueError):
            return first_ask
        return max(1,min(first_ask,anchor))
    if lot.pricing_rule!="relative_discount":
        return first_ask
    try:
        ratio=float(lot.price_ratio_to_competing_ask)
    except (TypeError,ValueError):
        return first_ask
    if not math.isfinite(ratio) or ratio<=0:
        return first_ask
    return min(first_ask,max(1,int(math.floor(ask*ratio))))


@dataclass
class Account:
    cash: float
    inventory: dict = field(default_factory=dict)
    mail: list = field(default_factory=list)
    log: list = field(default_factory=list)
    entries: list = field(default_factory=list)

    @property
    def earmarked(self):
        return sum(lot.earmarked for lot in self.inventory.values())

    @property
    def refundable_listing_deposits(self):
        return sum(lot.active_listing["locked_deposit_copper"]
                   for lot in self.inventory.values() if lot.active_listing)

    def collect(self,ts):
        self.cash+=sum(amount for due,amount in self.mail if due<=ts)
        self.mail=[(due,amount) for due,amount in self.mail if due>ts]

    def marked(self,session,hour):
        result=[]
        for lot in self.inventory.values():
            q=session.tape.price(lot.item,hour)
            vendor=session.infos[lot.item]["vendor"] or 0
            mark=vendor if lot.vendor_after is not None else stock_mark(lot.basis,q.ask if q else 0,vendor,session.cfg)
            result.append({"item":lot.item,"cluster":lot.cluster,"qty":lot.qty,"value":mark*lot.qty})
        return result

    def nav(self,session,hour):
        return (self.cash+self.earmarked+self.refundable_listing_deposits
                +sum(x[1] for x in self.mail)
                +sum(h["value"] for h in self.marked(session,hour)))


def settle_carried_listing(account, session, lot, through):
    """Settle a late craft posting that remained active at the last cutoff."""
    listing=lot.active_listing
    if listing is None or through<=listing["scored_through_ts"]:
        return
    events=clear_events(
        session.tape,lot.item,int(listing["post_ts"]//HOUR),listing["limit"],
        lot.hours,listing["queue_multiple"],post_ts=listing["post_ts"],
        future_competition_multiple=listing["future_competition_multiple"],
        end_ts=min(through,listing["expiry_ts"]),
    )
    new_events=[event for event in events if event[0]>listing["scored_through_ts"]]
    unit_deposit=listing["locked_deposit_copper"]/lot.qty
    sold=0.
    for fill_ts,quantity in lot_fills(new_events,lot.qty):
        refund=quantity*unit_deposit
        proceeds=math.floor(quantity*listing["limit"]*(1-session.cfg["faction_cut"]))+refund
        account.mail.append((fill_ts+session.cfg["settlement_hours"]*HOUR,proceeds))
        listing["locked_deposit_copper"]-=refund
        sold+=quantity
    listing["scored_through_ts"]=through
    lot.qty-=sold
    expired=through>=listing["expiry_ts"]
    lost_deposit=max(0.,listing["locked_deposit_copper"]) if expired else 0.
    if sold or expired:
        account.log.append({
            "action":"carried_listing_settlement","item":lot.item,
            "hour":session.hour,"qty":lot.qty+sold,"sold_units":sold,
            "expired_units":lot.qty if expired else 0.,
            "deposit_lost":lost_deposit,
            "input_cost":0.,"deposit":0.,
        })
    if lot.qty<=1e-12:
        del account.inventory[lot.item]
    elif expired:
        lot.active_listing=None
        lot.repost_after=listing["expiry_ts"]+session.cfg.get("rolling_cancel_mail_latency_hours",1)*HOUR


def settle_order(account,session,order,queue_multiple):
    """Apply later market evidence only after all this session's orders are frozen."""
    cfg,item=session.cfg,order["item"]
    qty,price,hours=order["qty"],order["price"],order["hours"]
    unit_dep=order["deposit"]/qty
    sold=0
    net_proceeds=0
    fills=[]
    base_queue=max(0.,float(order.get("forecast_queue_multiple",1.)))
    effective_queue=(base_queue if queue_multiple<=1
                     else max(float(queue_multiple),float(queue_multiple)*base_queue))
    forecast=order.get("forecast") or {}
    rolling=is_rolling_forecast(forecast)
    lag=frozen_craft_lag_hours(forecast)
    opening=session.tape.get(item,session.hour)
    commit_ts=order.get("commit_ts",opening.ts if opening else session.hour*HOUR)
    active_listing=None
    delayed_outcome=None
    rolling_outcome=None
    deposit_cash_shortfall=0.
    if rolling:
        candidate={
            "item":item,"output":order.get("output",1),
            "cost":order.get("batch_cost",order.get("input_cost",0)),
            # A partially sold carried lot need not contain an integer number
            # of recipe batches. Preserve its actual per-unit deposit.
            "deposit":unit_dep*max(1,float(order.get("output",1))),
            "target":price,"listing_hours":hours,"forecast":forecast,
        }
        planned_gross_limit=rolling_gross_deposit_limit(candidate,cfg)
        available_gross_limit=(
            order["deposit"]+account.cash
            if planned_gross_limit is None else
            min(planned_gross_limit,order["deposit"]+account.cash)
        )
        rolling_outcome=frozen_rolling_outcome(
            session.tape,candidate,session.hour,
            commit_ts,
            cfg,session.infos[item].get("vendor") or 0,
            queue_multiple=effective_queue,
            future_competition_multiple=max(1.,float(queue_multiple)),
            gross_posting_deposit_limit=available_gross_limit,
        )
        if rolling_outcome is None:
            events=[]
            priced=[]
            trace={"gross_posting_deposits":order["deposit"],
                   "lost_deposits":order["deposit"],
                   "deposit_cash_exhausted":True}
        else:
            trace=rolling_outcome["trace"]
            events=trace.get("events",[])
            priced=trace.get("priced_events",[])
        deposit_trace=trace
        if lag:
            # Only the opening lot is booked into this fixed-session account.
            # Recycled lots remain a separate chronological turnover proxy.
            first=(trace.get("cycle_summaries") or [{}])[0]
            priced=first.get("priced_events",[])
            deposit_trace=first
            active_listing=first.get("active_listing")
        extra=float(deposit_trace.get("gross_posting_deposits",0))-order["deposit"]
        if not lag:
            extra=max(0.,extra)
        deposit_cash_shortfall=(
            max(0.,float(planned_gross_limit)-available_gross_limit)
            if planned_gross_limit is not None
            and trace.get("deposit_cash_exhausted") else 0.
        )
        account.cash-=extra
        fill_rows=[]
        left=float(qty)
        for ts,units,_,live_price in priced:
            take=min(left,float(units))
            if take<=0:
                continue
            fill_rows.append((ts,take,live_price))
            left-=take
            if left<=0:
                break
    elif lag:
        candidate={
            "item":item,"output":order["output"],"cost":order["batch_cost"],
            "deposit":unit_dep*order["output"],"target":price,"listing_hours":hours,
            "forecast":{**forecast,"evaluated_lot_units":qty},
        }
        delayed_outcome=frozen_delayed_craft_outcome(
            session.tape,candidate,session.hour,commit_ts,cfg,
            session.infos[item].get("vendor") or 0,
            queue_multiple=effective_queue,
            future_competition_multiple=max(1.,float(queue_multiple)),
        )
        events=delayed_outcome["events"] if delayed_outcome else []
        target=delayed_outcome["posted_target_copper"] if delayed_outcome else None
        fill_rows=[(stamp,take,target) for stamp,take in lot_fills(events,qty)]
        if target is None:
            account.cash+=order["deposit"]
        elif delayed_outcome["locked_deposits_copper"]>0:
            active_listing={
                "post_ts":delayed_outcome["first_post_ts"],"limit":target,
                "expiry_ts":delayed_outcome["expiry_ts"],
                "locked_deposit_copper":delayed_outcome["locked_deposits_copper"],
            }
        trace=None
    else:
        events=clear_events(
            session.tape,item,session.hour,price,hours,effective_queue,
            consumed_units=max(0.,float(order.get("opening_consumed_units",0))),
            future_competition_multiple=max(1.,float(queue_multiple)),
        )
        fill_rows=[(ts,fill,price) for ts,fill in lot_fills(events,qty)]
        trace=None
    for ts,fill,execution_price in fill_rows:
        proceeds=(math.floor(fill*execution_price*(1-cfg["faction_cut"]))
                  +fill*unit_dep)
        due=ts+cfg["settlement_hours"]*HOUR
        account.mail.append((due,proceeds))
        detail={"interval_end":ts,"qty":fill,"settled_at":due,
                "execution_price":execution_price,
                "proceeds_with_refund":proceeds}
        if order["action"]==NIGHT:
            detail["wholly_in_daytime"]=inside_daytime(session.tape,item,ts,order["target_first_hour"],order["target_last_hour"])
        fills.append(detail)
        net_proceeds+=proceeds
        sold+=fill
    if sold:
        lot=account.inventory[item]
        lot.qty-=sold
        if lot.qty==0:
            del account.inventory[item]
    if active_listing and item in account.inventory:
        account.inventory[item].active_listing={
            **active_listing,
            "scored_through_ts":commit_ts+float(cfg.get("optimizer_horizon_hours",24))*HOUR,
            "queue_multiple":effective_queue,
            "future_competition_multiple":max(1.,float(queue_multiple)),
        }
    turns_validation=None
    predicted_turns=order.get("forecast_capital_turns_per_day")
    priced_batches=order.get("forecast_input_daily_batches_priced")
    state_batches=order.get("state_batches")
    output=order.get("output")
    batch_cost=order.get("batch_cost")
    if rolling and rolling_outcome is not None:
        turns_validation={
            **rolling_outcome,
            "pnl_copper":rolling_outcome["daily_pnl_copper"],
            "pnl_per_opening_batch_copper":(
                rolling_outcome["daily_pnl_per_opening_batch_copper"]
            ),
            "not_realized_in_account_nav":True,
            "rolling_sequential_recycling_exact":rolling_outcome[
                "rolling_sequential_recycling_exact"
            ],
        }
    elif delayed_outcome:
        turns_validation={
            **delayed_outcome,
            "predicted_daily_notional_turnover_copper":(
                order["input_cost"]+order["deposit"]
            )*float(forecast.get("capital_turns_per_day",1)),
            "not_realized_in_account_nav":True,
        }
    elif (not lag and order.get("forecast_execution_mode")=="continuous"
            and all(not isinstance(value,bool) and isinstance(value,(int,float))
                    and math.isfinite(value) and value>0
                    for value in (predicted_turns,priced_batches,state_batches,
                                  output,batch_cost))):
        full_day_events=clear_events(
            session.tape,item,session.hour,price,24,effective_queue,
            consumed_units=max(0.,float(order.get("opening_consumed_units",0))),
            future_competition_multiple=max(1.,float(queue_multiple)),
        )
        opening=session.tape.get(item,session.hour)
        measured=realized_repeat_turns(
            events,full_day_events,qty,output,state_batches,
            opening.ts if opening else session.hour*HOUR,cfg,priced_batches,
        )
        ending=session.tape.price(item,session.hour+24)
        if measured is not None and ending is not None and ending.ask>0:
            vendor=session.infos[item]["vendor"] or 0
            mark=stock_mark(batch_cost/output,ending.ask,vendor,cfg)
            pnl=repeat_turns_daily_pnl(
                full_day_events,measured["capital_turns_per_day"],state_batches,
                output,price,batch_cost,order["deposit"]/state_batches,mark,
                cfg["faction_cut"],
            )
            if pnl is not None:
                funding=state_batches*(batch_cost+order["deposit"]/state_batches)
                turns_validation={
                    **measured,**pnl,
                    "predicted_capital_turns_per_day":float(predicted_turns),
                    "capital_turns_realization_ratio":(
                        measured["capital_turns_per_day"]/float(predicted_turns)
                    ),
                    "predicted_daily_notional_turnover_copper":(
                        funding*float(predicted_turns)
                    ),
                    "realized_daily_notional_turnover_copper":(
                        funding*measured["capital_turns_per_day"]
                    ),
                    "not_realized_in_account_nav":True,
                }
    if rolling:
        deposit_lost=float(deposit_trace.get("lost_deposits",0))
    elif lag:
        deposit_lost=delayed_outcome["lost_deposits_copper"] if delayed_outcome else 0.
    else:
        deposit_lost=(qty-sold)*unit_dep
    posted=True
    if lag and rolling:
        posted=bool(deposit_trace.get("postings"))
    elif lag:
        posted=bool(delayed_outcome and delayed_outcome["first_post_ts"] is not None)
    account.log.append({**order,"hour":session.hour,"effective_queue_multiple":effective_queue,
                        "future_competition_multiple":max(1.,float(queue_multiple)),
                        "sold_units":sold,"expired_units":qty-sold if posted and not active_listing else 0.,
                        "deposit_lost":deposit_lost,"mail_proceeds":net_proceeds,
                        "rolling_first_ask":rolling,
                        "rolling_deposit_cash_shortfall":deposit_cash_shortfall,
                        **({"craft_purchase_to_post_lag_hours":lag,
                            "posted":posted,
                            "refundable_listing_deposit_copper":(
                                active_listing["locked_deposit_copper"] if active_listing else 0.
                            )} if lag else {}),
                        "fills":fills,"turns_validation":turns_validation})


def daily_step(account,session,mode,queue_multiple,floor_override=None):
    tape,hour,cfg=session.tape,session.hour,session.cfg
    # The public market has one common broadcast time per snapshot.
    ts=max((q.ts for item in tape.items if (q:=tape.get(item,hour))),default=hour*HOUR)
    for lot in list(account.inventory.values()):
        settle_carried_listing(account,session,lot,ts)
    account.collect(ts)
    session_minutes=math.inf if cfg.get("session_minutes") is None else cfg["session_minutes"]
    trade_limit=cfg.get("max_trades")
    def limit_reached(count):
        return trade_limit is not None and count>=trade_limit
    vendor_exits=[]
    for item, lot in list(account.inventory.items()):
        if lot.vendor_after is None or ts<lot.vendor_after:
            continue
        if limit_reached(len(vendor_exits)) or session_minutes<cfg["ticket_overhead_minutes"]:
            break
        proceeds=lot.qty*(session.infos[item]["vendor"] or 0)
        account.cash+=proceeds
        vendor_exits.append({"item":item,"qty":lot.qty,"proceeds":proceeds})
        del account.inventory[item]
        session_minutes-=cfg["ticket_overhead_minutes"]
    equity=account.nav(session,hour)
    reserve=account.cash*cfg["cash_reserve_fraction"]
    before=account.marked(session,hour)
    orders=[]
    locked=set(account.inventory)
    relist_cycles=float(cfg.get("relist_reserve_cycles",1))
    # Preserve another complete deposit cycle for every ordinary lot carried
    # through this decision.  Scheduled first-post earmarks are separate.
    existing_relist_reserve=relist_cycles*sum(
        unit_deposit(session.infos[lot.item]["vendor"] or 0,lot.hours,cfg)*lot.qty
        for lot in account.inventory.values() if lot.vendor_after is None
    )
    # Give previously funded inventory first use of this session's posting time.
    for lot in sorted(account.inventory.values(),key=lambda x:x.basis*x.qty,reverse=True):
        if (lot.vendor_after is not None or lot.active_listing is not None
                or (lot.repost_after is not None and ts<lot.repost_after)
                or (lot.post_hour is not None and hour<lot.post_hour)):
            continue
        q=tape.get(lot.item,hour)
        if not q or q.ask<1 or limit_reached(len(orders)+len(vendor_exits)) or session_minutes<cfg["ticket_overhead_minutes"]:
            continue
        fresh_ask=lot.strategy in (CROWD,UPSTREAM)
        if (fresh_ask and q.depth<1) or (not fresh_ask and q.ask==1):
            continue
        dep=unit_deposit(session.infos[lot.item]["vendor"] or 0,lot.hours,cfg)
        posting_cash=account.cash-reserve-existing_relist_reserve+lot.earmarked
        qty=min(lot.qty,max(0,math.floor(posting_cash/dep)))
        if qty<=0:
            continue
        scheduled=lot.post_hour is not None
        on_time=scheduled and hour<=lot.post_hour+2
        price=(lot.target if on_time and not fresh_ask else
               carried_target(lot,q.ask) if not fresh_ask else max(1,q.ask-1))
        action="repost"
        if scheduled:
            action={CROWD:"reagent_post",UPSTREAM:"upstream_post"}.get(lot.strategy,"weekend_post") if on_time else "overdue_exit"
        carried_forecast=dict(lot.forecast or {})
        carried_forecast.pop("craft_purchase_to_post_lag_hours",None)
        if is_rolling_forecast(carried_forecast):
            carried_batches=qty/max(1,lot.output)
            carried_forecast.update(
                evaluated_lot_units=qty,
                state_batches=carried_batches,
                input_daily_batches_priced=carried_batches,
                capital_turns_per_day=1.,
                modeled_competing_ask=q.ask,
                state_additional_reprice_deposit_cash=0.,
            )
        orders.append({"item":lot.item,"qty":qty,"hours":lot.hours,"price":price,"deposit":dep*qty,
                       "input_cost":0,"action":action,
                       "forecast_queue_multiple":lot.queue_multiple,
                       "forecast":carried_forecast,
                       "forecast_execution_mode":carried_forecast.get("execution_mode"),
                       "forecast_capital_turns_per_day":carried_forecast.get("capital_turns_per_day"),
                       "forecast_input_daily_batches_priced":carried_forecast.get("input_daily_batches_priced"),
                       "state_batches":(
                           qty/max(1,lot.output)
                           if is_rolling_forecast(carried_forecast) else
                           max(1,math.ceil(qty/max(1,lot.output)))
                       ),
                       "output":lot.output,
                       "batch_cost":lot.basis*lot.output})
        account.cash+=lot.earmarked-dep*qty
        lot.earmarked,lot.post_hour,lot.target,lot.repost_after=0,None,None,None
        session_minutes-=cfg["ticket_overhead_minutes"]
    adjusted={**cfg,
              "session_minutes":None if cfg.get("session_minutes") is None else session_minutes,
              "max_trades":None if trade_limit is None else trade_limit-len(orders)-len(vendor_exits)}
    # Reproduce the live allocator's operating-cash boundary.  Every ordinary
    # lot still carried at the decision point may need one more full deposit
    # after its current listing expires (or after its already-earmarked first
    # scheduled post).  The current posting deposit has already been debited
    # above, so this amount must remain liquid rather than being offered to new
    # tickets.  Only legacy lots with an explicit forced-vendor disposition are
    # excluded; discounted book prefixes are ordinary carried inventory.
    adjusted["existing_relist_reserve_gold"]=existing_relist_reserve/10000
    if orders:
        adjusted["cash_reserve_fraction"]=min(1,reserve/account.cash) if account.cash else 1
    if floor_override is not None:
        adjusted["min_profit_gold"]=floor_override
    plan=[]
    if (adjusted["max_trades"] is None or adjusted["max_trades"]>0) and session_minutes>=cfg["ticket_overhead_minutes"]:
        plan,decision_risk,_=decide(session,before,account.cash,equity,locked,policy=mode,sizing_cfg=adjusted)
    else:
        decision_risk={}
    funded_entries=[]
    for t in plan:
        qty,price=t["quantity"],t["target"]
        basis=t["cost"]/t["output"]
        funding=t["cash_required"]
        if funding>account.cash+1e-6 or t["item"] in account.inventory:
            raise ValueError("Invalid funded replay order")
        account.cash-=funding
        forecast_queue=max(0.,float(t["forecast"].get("queue_multiple",1.)))
        lot=Lot(t["item"],qty,basis,t["cluster"],t["listing_hours"],strategy=t["strategy"],
                queue_multiple=forecast_queue,
                pricing_rule=t["forecast"].get("pricing_rule"),
                price_ratio_to_competing_ask=t["forecast"].get(
                    "price_ratio_to_competing_ask"
                ),forecast=dict(t["forecast"]),output=t["output"])
        account.inventory[t["item"]]=lot
        post_hour=t["forecast"].get("scheduled_post_hour",hour)
        funded_entries.append({"strategy":t["strategy"],"item":t["item"],"qty":qty,"hour":hour,"post_hour":post_hour,
                               "input_cost":t["cost"]*t["batches"],"deposit_budget":t["deposit"]*t["batches"]})
        signal=t["forecast"].get("signal")
        lag=frozen_craft_lag_hours(t["forecast"])
        if lag:
            funded_entries[-1].update(
                craft_purchase_to_post_lag_hours=lag,earliest_post_ts=ts+lag*HOUR,
            )
        if signal:
            funded_entries[-1]["signal"]=signal
        if forced_vendor_exit(t["forecast"]):
            lot.vendor_after=ts+t["listing_hours"]*HOUR
        if t["strategy"]==UPSTREAM:
            funded_entries[-1].update(recipe=t["recipe"], batches=t["batches"], trigger=t["forecast"]["trigger_output"],
                                      trigger_hour=t["forecast"]["trigger_hour"], inputs={i:{"qty":n*t["batches"],"unit_cost":t["input_prices"][i]}
                                                                                         for i,n in t["inputs"].items()})
        if post_hour>hour:
            lot.post_hour,lot.target,lot.earmarked=post_hour,price,t["deposit"]*t["batches"]
            continue
        order={"item":t["item"],"qty":qty,"hours":t["listing_hours"],"price":price,
                       "deposit":t["deposit"]*t["batches"],"input_cost":basis*qty,"action":t["strategy"],
                       "forecast_fraction":t["fill_probability"],"forecast_robust_pnl":t["robust_pnl"]*t["batches"],
                       "forecast_queue_multiple":forecast_queue,
                       "opening_consumed_units":t["forecast"].get("opening_consumed_units",0),
                       "forecast_execution_mode":t["forecast"].get("execution_mode"),
                       "forecast_capital_turns_per_day":t["forecast"].get("capital_turns_per_day"),
                       "forecast_input_daily_batches_priced":t["forecast"].get("input_daily_batches_priced"),
                       "state_batches":t["batches"],"output":t["output"],
                       "batch_cost":t["cost"],"forecast":dict(t["forecast"])}
        if lag:
            order["commit_ts"]=ts
        if signal:
            order["signal"]=signal
        if t["strategy"]==NIGHT:
            order.update({k:t["forecast"][k] for k in ("target_first_hour","target_last_hour")})
        orders.append(order)
    account.entries.extend(funded_entries)
    first_order_log=len(account.log)
    for order in orders:
        settle_order(account,session,order,queue_multiple)
    posts=sum(row.get("posted",True) for row in account.log[first_order_log:])
    end=hour+24
    last_ts=max((q.ts for item in tape.items if (q:=tape.get(item,end))),default=end*HOUR)
    for lot in list(account.inventory.values()):
        settle_carried_listing(account,session,lot,last_ts)
    account.collect(last_ts)
    selected=[{"key":t["key"],"strategy":t["strategy"],"item":t["item"],
               "listing_hours":t["listing_hours"],"batches":t["batches"],
               "target":t.get("target"),
               **({"mode_id":t["forecast"]["mode_id"]}
                  if t["forecast"].get("mode_id") else {}),
               **({"signal":t["forecast"]["signal"]} if t["forecast"].get("signal") else {})}
              for t in plan]
    return {"decision":iso_hour(hour),"start_nav_gold":equity/10000,
            "end_nav_gold":account.nav(session,end)/10000,"end_cash_gold":(account.cash+account.earmarked)/10000,
            "end_earmarked_deposits_gold":account.earmarked/10000,
            "end_refundable_listing_deposits_gold":account.refundable_listing_deposits/10000,
            "end_receivables_gold":sum(x[1] for x in account.mail)/10000,
            "end_inventory_gold":sum(x["value"] for x in account.marked(session,end))/10000,
            "decision_existing_relist_reserve_gold":existing_relist_reserve/10000,
            "decision_planned_relist_reserve_gold":decision_risk.get("planned_relist_reserve_gold",0),
            "decision_total_relist_reserve_gold":decision_risk.get(
                "total_relist_reserve_gold",existing_relist_reserve/10000),
            "decision_planned_additional_reprice_deposit_cash_gold":decision_risk.get(
                "planned_additional_reprice_deposit_cash_gold",0
            ),
            "decision_total_operational_reserve_gold":decision_risk.get(
                "total_operational_reserve_gold",existing_relist_reserve/10000
            ),
            "new_tickets":len(plan),"posts":posts,"vendor_exits":vendor_exits,
            "selected_forecasts":selected}


def summarize(account,start,daily):
    curve=[start/10000]+[d["end_nav_gold"] for d in daily]
    arr=np.asarray(curve)
    ret=arr[1:]/arr[:-1]-1 if len(arr)>1 else []
    draw=float(np.max(1-arr/np.maximum.accumulate(arr)))
    turns=[row["turns_validation"] for row in account.log
           if row.get("turns_validation") is not None]
    return {"starting_gold":start/10000,"ending_nav_gold":curve[-1],"pnl_gold":curve[-1]-curve[0],
            "daily_mean_over_sd":float(np.mean(ret)/np.std(ret,ddof=1)) if len(ret)>1 and np.std(ret,ddof=1)>1e-10 else None,
            "max_drawdown_fraction":draw,"new_tickets":sum(d["new_tickets"] for d in daily),
            "posted_units_including_reposts":sum(t["qty"] for t in account.log
                                                 if t["action"]!="carried_listing_settlement"
                                                 and t.get("posted",True)),
            "proxy_filled_units":sum(t["sold_units"] for t in account.log),
            "forfeited_deposits_gold":sum(t["deposit_lost"] for t in account.log)/10000,
            "ending_cash_gold":(account.cash+account.earmarked)/10000,"ending_receivables_gold":sum(p[1] for p in account.mail)/10000,
            "ending_refundable_listing_deposits_gold":account.refundable_listing_deposits/10000,
            "ending_inventory_gold":daily[-1]["end_inventory_gold"] if daily else 0,
            "turns_validation_orders":len(turns),
            "predicted_daily_notional_turnover_gold":sum(
                row["predicted_daily_notional_turnover_copper"] for row in turns
            )/10000,
            "realized_daily_notional_turnover_gold":sum(
                row["realized_daily_notional_turnover_copper"] for row in turns
            )/10000,
            "turns_gated_daily_proxy_pnl_gold":sum(
                row["pnl_copper"] for row in turns
            )/10000,
            "turns_validation_note":(
                "Observed-flow validation. Exact rolling one-cycle orders equal "
                "the physical funded lot; any repeated static proxy cycles are "
                "diagnostics and are not posted into account cash or NAV."
            ),
            "days":daily,"orders":account.log,"entries":account.entries}


def evaluate(session, selected=()):
    """Score predictions made at t against the archived interval strictly after t."""
    actual,persistence,fill_errors=[],[],[]
    commit_ts=session.decision_time or max(
        (quote.ts for item in session.tape.items
         if (quote:=session.tape.get(item,session.hour))),default=session.hour*HOUR,
    )
    available={s.item for s in session.specs if (q:=session.tape.get(s.item,session.hour)) and q.ts>=s.first_seen}
    for item in available:
        if comparable(session.tape,item,session.hour):
            p=session.price_forecast(item)
            if p["days"]<session.cfg.get("forecast_min_days",5):
                continue
            next_ask=session.tape.price(item,session.hour+24).ask
            actual.append(abs(math.log(next_ask/p["next_ask"])))
            persistence.append(abs(math.log(next_ask/p["ask"])))
    # One fee-aware quantity forecast per output/duration, not one vote per recipe.
    seen=set()
    def selected_identity(row):
        mode=row.get("mode_id") or (row.get("forecast") or {}).get("mode_id")
        return ((row["key"],str(mode)) if mode is not None else
                (row["key"],row["listing_hours"]))

    selected_by_key={selected_identity(row):row for row in selected}
    candidate_rows=[]
    scored_selected=set()
    for f in session.forecasts:
        c=f.candidate
        if c.strategy in RULES or c.strategy in (CROWD,UPSTREAM):
            continue
        rolling=is_rolling_forecast(c.forecast)
        lag=frozen_craft_lag_hours(c.forecast)
        key=(c.item,c.target,c.listing_hours,c.forecast["evaluated_lot_units"],
             c.forecast.get("pricing_rule"))
        horizon=float(session.cfg.get("optimizer_horizon_hours",24))
        last_hour=session.hour+(math.ceil(horizon) if rolling else c.listing_hours)
        if lag:
            last_hour=int((commit_ts+horizon*HOUR)//HOUR)
        periods=[session.tape.get(c.item,h) for h in range(
            session.hour+1,last_hour+1,
        )]
        if any(q is None or q.sure is None for q in periods):
            continue
        lot=c.forecast["evaluated_lot_units"]
        base_queue=max(0.,float(c.forecast.get("queue_multiple",1.)))
        opening=session.tape.price(c.item,session.hour)
        rolling_outcome=None
        delayed_outcome=None
        if rolling:
            score_ts=(session.decision_time or opening.ts) if opening else session.hour*HOUR
            rolling_outcome=frozen_rolling_outcome(
                session.tape,asdict(c),session.hour,
                commit_ts if lag else score_ts,
                session.cfg,session.infos[c.item]["vendor"] or 0,
                queue_multiple=base_queue,future_competition_multiple=1.,
            )
            if rolling_outcome is None:
                continue
            sold=rolling_outcome["sold_units"]
            receipts=rolling_outcome["fee_net_receipts"]
            observed=rolling_outcome["daily_fill_fraction" if lag else "fill_fraction"]
        elif lag:
            delayed_outcome=frozen_delayed_craft_outcome(
                session.tape,asdict(c),session.hour,commit_ts,
                session.cfg,session.infos[c.item]["vendor"] or 0,
                queue_multiple=base_queue,future_competition_multiple=1.,
            )
            if delayed_outcome is None:
                continue
            sold=delayed_outcome["sold_units"]
            receipts=delayed_outcome["fee_net_receipts"]
            observed=delayed_outcome["fill_fraction"]
        else:
            events=clear_events(
                session.tape,c.item,session.hour,c.target,c.listing_hours,
                queue_multiple=base_queue,
                consumed_units=max(0.,float(c.forecast.get("opening_consumed_units",0))),
                future_competition_multiple=1.,
            )
            sold,receipts=lot_receipts(
                events,lot,c.target,session.cfg["faction_cut"]
            )
            observed=min(1,sold/lot)
        if key not in seen:
            seen.add(key)
            fill_errors.append(abs(observed-c.fill_probability))
        if not lag and not comparable(session.tape,c.item,session.hour):
            continue
        ending=session.tape.price(c.item,session.hour+24)
        if not lag and (not opening or not ending or opening.ask<=0 or ending.ask<=0):
            continue
        vendor=session.infos[c.item]["vendor"] or 0
        state_batches=(int(c.forecast.get("state_batches",1))
                       if c.forecast.get("indivisible_lot",False)
                       else max(1,int(c.max_batches)))
        if rolling:
            realized=rolling_outcome["one_cycle_pnl_per_batch_copper"]
        elif delayed_outcome:
            realized=delayed_outcome["pnl_per_opening_batch_copper"]
        elif forced_vendor_exit(c.forecast):
            unit_dep=c.deposit/c.output
            realized=(receipts+(lot-sold)*(vendor-unit_dep))/state_batches-c.cost
        else:
            mark=stock_mark(c.cost/c.output,ending.ask,vendor,session.cfg)
            realized=receipts/state_batches+(1-observed)*(c.output*mark-c.deposit)-c.cost
        selection_key=((c.key,str(c.forecast["mode_id"]))
                       if c.forecast.get("mode_id") is not None else
                       (c.key,c.listing_hours))
        selection=selected_by_key.get(selection_key)
        batches=selection["batches"] if selection else 0
        if selection:
            scored_selected.add(selection_key)
        candidate_rows.append({
            "decision_hour":session.hour,
            "decision":iso_hour(session.hour),
            "key":c.key,
            "strategy":c.strategy,
            "item":c.item,
            "listing_hours":c.listing_hours,
            "mode_id":c.forecast.get("mode_id"),
            **({"craft_purchase_to_post_lag_hours":lag} if lag else {}),
            "history_days":c.history_n,
            "predicted_fill_fraction":c.fill_probability,
            "actual_fill_fraction":observed,
            "predicted_mean_pnl_copper":c.mean_pnl,
            "predicted_robust_pnl_copper":c.robust_pnl,
            "actual_proxy_pnl_copper":realized,
            "prediction_error_copper":realized-c.mean_pnl,
            "passes_forecast_hurdle":bool(c.forecast["cash_profit_if_sold"]>0
                                             and c.forecast.get("market_rate_pnl",1)>0 and c.robust_pnl>0
                                             and c.robust_pnl/c.cost>=session.cfg["min_robust_roi"]),
            "selected":bool(selection),
            "selected_batches":batches,
            "rolling_first_ask":rolling,
            "rolling_opening_cycle_exact":(
                rolling_outcome["rolling_opening_cycle_exact"]
                if rolling_outcome else None
            ),
            "rolling_sequential_recycling_exact":(
                rolling_outcome["rolling_sequential_recycling_exact"]
                if rolling_outcome else None
            ),
            "rolling_deposit_cash_exhausted":(
                rolling_outcome["trace"].get("deposit_cash_exhausted")
                if rolling_outcome else None
            ),
            "actual_fee_net_receipts_copper":receipts,
            "actual_lost_deposits_copper":(
                rolling_outcome["trace"].get("lost_deposits")
                if rolling_outcome else delayed_outcome["lost_deposits_copper"]
                if delayed_outcome else None
            ),
        })
    supported_selected={selected_identity(row) for row in selected
                        if row["strategy"] not in RULES and row["strategy"] not in (CROWD,UPSTREAM)}
    block={
        "decision_hour":session.hour,
        "decision":iso_hour(session.hour),
        "selected_tickets":len(selected),
        "supported_selected_tickets":len(supported_selected),
        "scored_selected_tickets":len(scored_selected),
        "complete":len(supported_selected)==len(selected) and scored_selected==supported_selected,
        "predicted_mean_pnl_copper":sum(row["predicted_mean_pnl_copper"]*row["selected_batches"]
                                         for row in candidate_rows if row["selected"]),
        "predicted_robust_pnl_copper":sum(row["predicted_robust_pnl_copper"]*row["selected_batches"]
                                           for row in candidate_rows if row["selected"]),
        "actual_proxy_pnl_copper":sum(row["actual_proxy_pnl_copper"]*row["selected_batches"]
                                       for row in candidate_rows if row["selected"]),
    }
    return actual,persistence,fill_errors,candidate_rows,block


def summarize_candidate_scores(rows, blocks):
    """Aggregate correlated candidate outcomes and selected tickets by decision day."""
    predicted=np.asarray([row["predicted_mean_pnl_copper"] for row in rows],dtype=float)
    realized=np.asarray([row["actual_proxy_pnl_copper"] for row in rows],dtype=float)
    selected=[row for row in rows if row["selected"]]
    complete=[block for block in blocks if block["complete"]]
    daily=np.asarray([block["actual_proxy_pnl_copper"] for block in complete],dtype=float)
    if len(predicted)>1 and np.std(predicted)>1e-12 and np.std(realized)>1e-12:
        correlation=float(np.corrcoef(predicted,realized)[0,1])
    else:
        correlation=None
    if len(daily)>1:
        lower=float(np.mean(daily)-1.96*np.std(daily,ddof=1)/math.sqrt(len(daily)))
    else:
        lower=None
    hurdles=[row for row in rows if row["passes_forecast_hurdle"]]
    return {
        "candidate_outcomes":len(rows),
        "mean_absolute_pnl_error_gold":float(np.mean(np.abs(realized-predicted))/10000) if len(rows) else None,
        "pnl_correlation":correlation,
        "forecast_hurdle_outcomes":len(hurdles),
        "forecast_hurdle_positive_fraction":float(np.mean([row["actual_proxy_pnl_copper"]>0 for row in hurdles])) if hurdles else None,
        "selected_outcomes":len(selected),
        "selected_mean_absolute_pnl_error_gold":float(np.mean([abs(row["prediction_error_copper"]) for row in selected])/10000) if selected else None,
        "complete_decision_blocks":len(complete),
        "incomplete_decision_blocks":len(blocks)-len(complete),
        "selected_predicted_mean_pnl_gold":sum(block["predicted_mean_pnl_copper"] for block in complete)/10000,
        "selected_predicted_robust_pnl_gold":sum(block["predicted_robust_pnl_copper"] for block in complete)/10000,
        "selected_actual_proxy_pnl_gold":sum(block["actual_proxy_pnl_copper"] for block in complete)/10000,
        "positive_decision_blocks":sum(block["actual_proxy_pnl_copper"]>0 for block in complete),
        "mean_daily_actual_proxy_pnl_gold":float(np.mean(daily)/10000) if len(daily) else None,
        "daily_actual_proxy_pnl_lower_95_gold":lower/10000 if lower is not None else None,
    }


def lower_95(values):
    values=np.asarray(values,dtype=float)
    if len(values)<2:
        return None
    return float(np.mean(values)-1.96*np.std(values,ddof=1)/math.sqrt(len(values)))


def summarize_policy_alpha(results):
    """Paired daily policy evidence; a market day, not a ticket, is one observation."""
    def pnl(key):
        return np.asarray([day["end_nav_gold"]-day["start_nav_gold"]
                           for day in results[key]["days"]],dtype=float)
    model,spread,stressed=pnl("model"),pnl("spread_rank"),pnl("twice_the_queue")
    uplift=model-spread
    return {
        "decision_blocks":len(model),
        "model_mean_daily_pnl_gold":float(np.mean(model)) if len(model) else None,
        "model_daily_pnl_lower_95_gold":lower_95(model),
        "double_queue_mean_daily_pnl_gold":float(np.mean(stressed)) if len(stressed) else None,
        "double_queue_daily_pnl_lower_95_gold":lower_95(stressed),
        "model_minus_spread_mean_daily_pnl_gold":float(np.mean(uplift)) if len(uplift) else None,
        "model_minus_spread_daily_lower_95_gold":lower_95(uplift),
    }


def session_hours(tape,phase,warmup_days):
    first=tape.hours[0]+(phase-tape.hours[0])%24+24*warmup_days
    return range(first,tape.portfolio_hour-23,24)


def reagent_session_times(index,start):
    """Run funded spread-based strategies at every possible fixed daily UTC hour."""
    enabled=[mode for mode in (CROWD,UPSTREAM) if mode in index.cfg["strategies"]]
    modes=[]
    if CROWD in enabled:
        modes.extend((CROWD,"crowding_every_opening"))
    if UPSTREAM in enabled:
        modes.extend((UPSTREAM,*BENCHMARKS))
    cfg={**index.cfg,"strategies":enabled}
    tape=index.tape
    results=[]
    for phase in range(24):
        hours=session_hours(tape,phase,cfg.get("forecast_min_days",5))
        if not hours:
            continue
        accounts={mode:Account(start) for mode in modes}
        daily={mode:[] for mode in accounts}
        for h in hours:
            s=Session(tape,cfg,index.infos,[],h,spread_index=index)
            for mode,account in accounts.items():
                daily[mode].append(daily_step(account,s,mode,1))
        result={"hour_utc":phase,"sessions":len(hours),"first_decision":iso_hour(hours[0]),
                "last_valuation":iso_hour(hours[-1]+24)}
        for mode,account in accounts.items():
            metrics=summarize(account,start,daily[mode])
            result[mode]={k:metrics[k] for k in ("new_tickets","pnl_gold","max_drawdown_fraction","daily_mean_over_sd")}
        results.append(result)
    return results


def replay(db,cfg,now=None,start_gold=None,hour_utc=None,all_reagent_hours=True):
    now=int(now or time.time())
    tape=Tape.load(db,cfg,now)
    if not tape.hours:
        return {"model":VERSION,"status":"insufficient_history","sessions":0}
    balance=addon_balance(db,cfg,[],now)
    start=float(start_gold*10000 if start_gold is not None else balance["cash"]+balance["receivables"])
    if start_gold is None and start<=0:
        return {"model":VERSION,"status":"no_recorded_starting_capital","sessions":0}
    if not math.isfinite(start) or start<=0:
        raise ValueError("Replay needs a positive initial flat cash balance")
    account_data=saved(db)
    cfg={**cfg,"learned_deposit_rates":account_data.get("depositRates",{}),"crowding_vendor_items":vendor_exclusions(account_data)}
    specs,infos=catalog(db,cfg),item_map(db)
    spread_index=SpreadIndex(tape,specs,cfg,infos) if {CROWD,UPSTREAM}.intersection(cfg["strategies"]) else None
    phase=tape.portfolio_hour%24 if hour_utc is None else hour_utc
    if not 0<=phase<24:
        raise ValueError("UTC decision hour must be 0 to 23")
    hours=session_hours(tape,phase,cfg.get("forecast_min_days",5))
    settings={"model":("model",1,cfg["min_profit_gold"]),"twice_the_queue":("model",2,cfg["min_profit_gold"]),
              "previous_ticket_floor":("model",1,.01),"spread_rank":("gross",1,cfg["min_profit_gold"])}
    if any(rule in cfg["strategies"] for rule in RULES):
        settings["core_only"]=("core_only",1,cfg["min_profit_gold"])
        settings.update({rule:(rule,1,cfg["min_profit_gold"]) for rule in RULES if rule in cfg["strategies"]})
    if CROWD in cfg["strategies"]:
        for policy in (CROWD,"without_crowding","crowding_every_opening","avoid_crowded_crafts"):
            settings[policy]=(policy,1,cfg["min_profit_gold"])
    if UPSTREAM in cfg["strategies"]:
        for policy in (UPSTREAM,"without_upstream",*BENCHMARKS):
            settings[policy]=(policy,1,cfg["min_profit_gold"])
    accounts={k:Account(start) for k in settings}
    daily={k:[] for k in settings}
    price_errors,baseline_errors,fill_errors=[],[],[]
    candidate_rows,candidate_blocks=[],[]
    calendar_scores={rule:{"entry_sessions":0,"completed_cycles_at_fit":0,"tests":0,"signals":0,"outcomes":0,
                           "forecast_error_sum":0.,"flat_error_sum":0.} for rule in RULES if rule in cfg["strategies"]}
    for h in hours:
        s=Session(tape,cfg,infos,specs,h,spread_index=spread_index)
        # Future outcomes are accessed only by settlement and the scorer, after
        # deciding. Every forecast uses completed prior windows ending by h.
        for k,(mode,queue,floor) in settings.items():
            daily[k].append(daily_step(accounts[k],s,mode,queue,floor_override=floor))
        a,b,f,rows,block=evaluate(s,daily["model"][-1]["selected_forecasts"])
        price_errors.extend(a)
        baseline_errors.extend(b)
        fill_errors.extend(f)
        candidate_rows.extend(rows)
        candidate_blocks.append(block)
        for rule,(w,rows) in s.calendar.predictions.items():
            score=calendar_scores[rule]
            diag=s.calendar.diagnostics[rule]
            score["entry_sessions"]+=1
            score["completed_cycles_at_fit"]=max(score["completed_cycles_at_fit"],diag["max_cycles"])
            score["tests"]+=diag["tested"]
            score["signals"]+=diag["corrected_signals"]
            # Never score an unfinished daytime or weekend window, even if some quotes exist.
            if w.last>tape.hours[-1]:
                continue
            for row in rows:
                actual=target_ask(tape,row["item"],w.first,w.last)
                if actual:
                    score["outcomes"]+=1
                    score["forecast_error_sum"]+=abs(math.log(actual/row["target_ask"]))
                    score["flat_error_sum"]+=abs(math.log(actual/row["ask"]))
    for score in calendar_scores.values():
        n=score["outcomes"]
        for source,key in (("forecast_error_sum","forecast_mae_log"),("flat_error_sum","persistence_mae_log")):
            total=score.pop(source)
            score[key]=total/n if n else None
    results={k:summarize(accounts[k],start,daily[k]) for k in settings}
    results["cash"]={"starting_gold":start/10000,"ending_nav_gold":start/10000,"pnl_gold":0,"new_tickets":0,
                     "max_drawdown_fraction":0,"daily_mean_over_sd":None}
    candidate_scores=summarize_candidate_scores(candidate_rows,candidate_blocks)
    policy_scores=summarize_policy_alpha(results)
    lower=candidate_scores["daily_actual_proxy_pnl_lower_95_gold"]
    gate_checks={
        "at_least_21_complete_decision_blocks":candidate_scores["complete_decision_blocks"]>=21,
        "all_selected_tickets_scored":candidate_scores["incomplete_decision_blocks"]==0,
        "positive_selected_proxy_lower_95":lower is not None and lower>0,
        "positive_portfolio_daily_lower_95":policy_scores["model_daily_pnl_lower_95_gold"] is not None
                                             and policy_scores["model_daily_pnl_lower_95_gold"]>0,
        "positive_double_queue_daily_lower_95":policy_scores["double_queue_daily_pnl_lower_95_gold"] is not None
                                                and policy_scores["double_queue_daily_pnl_lower_95_gold"]>0,
        "beats_spread_rank_daily_lower_95":policy_scores["model_minus_spread_daily_lower_95_gold"] is not None
                                           and policy_scores["model_minus_spread_daily_lower_95_gold"]>0,
    }
    return {"model":VERSION,"status":"retrospective_quote_and_flow_replay" if len(hours) else "insufficient_history",
            "created_at":now,"sessions":len(hours),"hour_utc":phase,"warmup_days":cfg.get("forecast_min_days",5),
            "first_decision":iso_hour(hours[0]) if len(hours) else None,
            "last_valuation":iso_hour(hours[-1]+24) if len(hours) else None,
            "capital_source":"explicit flat test balance" if start_gold is not None else "flat scenario seeded with recorded cash plus receivables",
            "source":"Auction House / Blizzard Battle.net API","market":f"{cfg.get('region','us')}-{cfg['house']}",
            "price_scores":{"item_days":len(price_errors),"mean_absolute_log_error":float(np.mean(price_errors)) if price_errors else None,
                            "persistence_error":float(np.mean(baseline_errors)) if baseline_errors else None},
            "fill_proxy_scores":{"forecasts":len(fill_errors),"mean_absolute_fraction_error":float(np.mean(fill_errors)) if fill_errors else None},
            "candidate_scores":candidate_scores,"candidate_decision_blocks":candidate_blocks,
            "candidate_ledger":candidate_rows,
            "policy_alpha_scores":policy_scores,
            "alpha_evidence_gate":{"passed":all(gate_checks.values()),"checks":gate_checks,
                                   "note":"Research gate only; public market flow is not realized personal execution."},
            "policies":results,"calendar_scores":calendar_scores,
            "reagent_session_times":reagent_session_times(spread_index,start) if spread_index and all_reagent_hours else [],
            "assumptions":["Crafts and archive-only flips enter the replay no earlier than their recorded discovery dates; the retrieved archive remains retrospective.",
                           "One decision per UTC day. Buy within recorded five-percent depth. Each posted lot pays its deposit and each sale pays commission.",
                           "Competing depth must clear on later observed market trades. Personal fill rates and queue position remain unobserved.",
                           "Unsold lots carry to the next session. Residual inventory is valued at the lower of paid cost and a discounted exit mark.",
                           "Settlement waits one hour. Funding, inventory, time, shared reagents and position limits are enforced before the next day's outcomes.",
                           "The replay starts with flat inventory. Real holdings and unresolved auction outcomes affect current sizing.",
                           "The double-queue policy independently carries its cash and stock forward, so later allocations may differ.",
                           "An overnight lot posts immediately. A Wednesday purchase earmarks its deposit, carries price risk and can first post on Saturday.",
                           "A reagent purchase holds until the next daily session, then posts for eight hours one copper below the new market ask."]}


def compare_session_hour(db,cfg,result,now,start_gold,hour):
    if not result.get("sessions") or hour==result["hour_utc"]:
        return
    other=replay(db,cfg,now,start_gold,hour,all_reagent_hours=False)
    if other.get("sessions"):
        result["timing_check"]={"hour_utc":hour,"sessions":other["sessions"],
            "first_decision":other["first_decision"],"last_valuation":other["last_valuation"],
            "calendar_scores":other["calendar_scores"],
            "policies":{k:{m:v[m] for m in ("new_tickets","pnl_gold","max_drawdown_fraction","daily_mean_over_sd")}
                        for k,v in other["policies"].items()}}


def write_replay(result, directory=None):
    from .report import publish
    directory=Path(directory or ROOT/"reports")
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/"backtest.json"
    publish(path,json.dumps(result,indent=2,allow_nan=False)+"\n")
    if not result.get("sessions"):
        publish(directory/"backtest.md","# Daily portfolio replay\n\nInsufficient completed market sessions for evaluation.\n")
        return path
    lines=["# Daily portfolio replay","",
           f"{result['sessions']} daily decisions from {result['first_decision']} through final valuation at {result['last_valuation']}. "
           f"The first {result['warmup_days']} sessions supply training history. Model `{result['model']}`.","",
           f"Starting capital **{result['policies']['model']['starting_gold']:.4f}g**. "
           f"The {result['capital_source']} starts with zero inventory.","",
           "| Policy | New tickets | Economic P&L | Ending cash | Mail | Inventory mark | Worst drawdown | Daily mean / SD |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    labels={"model":"Portfolio model","twice_the_queue":"Portfolio model with double the competing queue",
            "previous_ticket_floor":"Portfolio model with 1s minimum expected ticket profit",
            "spread_rank":"Highest quoted spread first, 8h posts","cash":"Cash",
            "core_only":"Crafts and ordinary flips only",CROWD:"Screened reagent-demand trades only",
            "without_crowding":"Portfolio without the reagent-demand strategy",
            "crowding_every_opening":"Buy reagents at every eligible spread opening, subject to budgets",
            UPSTREAM:"Screened upstream crafting only",
            "without_upstream":"Portfolio without upstream crafting",
            "upstream_post_now":"Craft intermediates at wide downstream spreads and post immediately",
            "upstream_post_tomorrow":"Craft intermediates at wide downstream spreads and post next day",
            "upstream_margin_now":"Require profitable quoted conversion and post immediately",
            "upstream_margin_tomorrow":"Require profitable quoted conversion and post next day",
            "avoid_crowded_crafts":"Portfolio skipping new crafts with an active crowding signal",
            **{k:LABELS[k]+" only" for k in RULES}}
    for key,v in result["policies"].items():
        ratio=v["daily_mean_over_sd"]
        lines.append(f"| {labels[key]} | {v['new_tickets']} | {v['pnl_gold']:+.4f}g | {v.get('ending_cash_gold',v['ending_nav_gold']):.4f}g | "
                     f"{v.get('ending_receivables_gold',0):.4f}g | {v.get('ending_inventory_gold',0):.4f}g | "
                     f"{v['max_drawdown_fraction']:.2%} | {format(ratio,'.2f') if ratio is not None else '—'} |")
    gate=result["alpha_evidence_gate"]
    gate_labels={
        "at_least_21_complete_decision_blocks":"At least 21 complete daily decision blocks",
        "all_selected_tickets_scored":"Every selected ticket has a supported matured outcome",
        "positive_selected_proxy_lower_95":"Selected-ticket daily proxy P&L has a positive 95% lower bound",
        "positive_portfolio_daily_lower_95":"Portfolio daily P&L has a positive 95% lower bound",
        "positive_double_queue_daily_lower_95":"Double-queue daily P&L has a positive 95% lower bound",
        "beats_spread_rank_daily_lower_95":"Daily P&L uplift over quoted-spread ranking has a positive 95% lower bound",
    }
    lines+=["","## Alpha evidence gate","",
            f"**{'Passed' if gate['passed'] else 'Not passed'}.** This is a research evidence gate, not a claim about realized personal fills.","",
            "| Check | Result |","|---|---:|"]
    for key,passed in gate["checks"].items():
        lines.append(f"| {gate_labels[key]} | {'PASS' if passed else 'FAIL'} |")
    policy=result["policy_alpha_scores"]
    uplift=policy["model_minus_spread_daily_lower_95_gold"]
    if uplift is not None:
        lines+=["",f"Mean daily uplift over quoted-spread ranking was "
                f"{policy['model_minus_spread_mean_daily_pnl_gold']:+.4f}g; the paired 95% lower bound was {uplift:+.4f}g."]
    p,f=result["price_scores"],result["fill_proxy_scores"]
    if p["item_days"]:
        lines+=["",f"Average absolute log price error across {p['item_days']} held-out item-days was "
                f"{p['mean_absolute_log_error']:.4f} for the next-day ask forecast and {p['persistence_error']:.4f} for unchanged prices."]
    if f["forecasts"]:
        lines+=["",f"The expected fraction of a lot sold missed the subsequent public volume proxy by "
                f"{100*f['mean_absolute_fraction_error']:.1f} percentage points on average across {f['forecasts']} scored forecasts."]
    c=result["candidate_scores"]
    if c["candidate_outcomes"]:
        lower=c["daily_actual_proxy_pnl_lower_95_gold"]
        if lower is not None:
            block_summary=(f"Across {c['complete_decision_blocks']} complete daily blocks, selected tickets produced "
                           f"{c['selected_actual_proxy_pnl_gold']:+.4f}g of public-flow proxy P&L versus "
                           f"{c['selected_predicted_mean_pnl_gold']:+.4f}g forecast. The mean daily proxy P&L was "
                           f"{c['mean_daily_actual_proxy_pnl_gold']:+.4f}g; its normal-approximation 95% lower bound was "
                           f"{lower:+.4f}g.")
        else:
            block_summary=(f"Across {c['complete_decision_blocks']} complete daily blocks there is not enough "
                           "variation to compute a 95% lower bound.")
        lines+=["","## Candidate-level net P&L calibration","",
                f"The ledger contains {c['candidate_outcomes']} matured candidate outcomes and {c['selected_outcomes']} selected outcomes. "
                f"Mean absolute per-batch net P&L error was {c['mean_absolute_pnl_error_gold']:.4f}g.","",
                block_summary,"",
                "Candidate rows and listing-duration variants are correlated. The confidence check therefore uses decision-day blocks, not item rows."]
    times=result.get("reagent_session_times",[])
    if times and CROWD in times[0]:
        naive=[r["crowding_every_opening"]["pnl_gold"] for r in times]
        screened=[r[CROWD] for r in times]
        lines+=["","## Buying reagents after a spread opens","",
                f"Across {len(times)} fixed daily session times, {sum(v>1e-8 for v in naive)} finished ahead, "
                f"{sum(v < -1e-8 for v in naive)} lost gold, and {sum(abs(v)<=1e-8 for v in naive)} broke even "
                f"when buying every eligible signal. Economic P&L ranged from {min(naive):+.4f}g to {max(naive):+.4f}g. "
                f"The evidence-screened rule placed a trade at {sum(v['new_tickets']>0 for v in screened)} session hours. "
                "These schedules share market days and open inventory is marked at the final valuation. "
                "[Event definitions and matched controls](crowding.md)","",
                "| Daily visit (UTC) | Sessions | Unscreened trades | Unscreened P&L | Screened trades | Screened P&L |",
                "|---|---:|---:|---:|---:|---:|"]
        for r in times:
            if r["hour_utc"]%6==0:
                base,qualified=r["crowding_every_opening"],r[CROWD]
                lines.append(f"| {r['hour_utc']:02}:00 | {r['sessions']} | {base['new_tickets']} | {base['pnl_gold']:+.4f}g | "
                             f"{qualified['new_tickets']} | {qualified['pnl_gold']:+.4f}g |")
    if times and UPSTREAM in times[0]:
        lines+=["","## Manufacturing the inputs to a downstream craft","",
                "Each schedule buys the upstream materials, manufactures the intermediate and funds its own account. "
                "A visit may see a fresh crossing or a spread that was already wide. Each new posting lasts eight hours. "
                "The 24 visit times share market days. "
                "[Conversion margins, matched controls and the Iron Bar case](upstream.md)","",
                "| Rule | Profitable schedules | Losing schedules | Flat schedules | P&L range |",
                "|---|---:|---:|---:|---:|"]
        for mode in (*BENCHMARKS,UPSTREAM):
            values=[row[mode]["pnl_gold"] for row in times]
            lines.append(f"| {labels[mode]} | {sum(v>1e-8 for v in values)} | {sum(v < -1e-8 for v in values)} | "
                         f"{sum(abs(v)<=1e-8 for v in values)} | {min(values):+.4f}g to {max(values):+.4f}g |")
    if result.get("calendar_scores"):
        lines+=["","## Calendar effects","",
                "Each item gets one paired observation per night or per week. Forecast errors compare the target-window ask to the entry ask as a flat-price baseline.","",
                "| Strategy | Entry sessions | Most prior cycles | Item forecasts scored | Signals after multiple testing | Mean absolute log error | Flat-price error |",
                "|---|---:|---:|---:|---:|---:|---:|"]
        for rule,score in result["calendar_scores"].items():
            model=score["forecast_mae_log"];flat=score["persistence_mae_log"]
            lines.append(f"| {LABELS[rule]} | {score['entry_sessions']} | {score['completed_cycles_at_fit']} | "
                         f"{score['outcomes']} | {score['signals']} | {format(model,'.4f') if model is not None else '—'} | "
                         f"{format(flat,'.4f') if flat is not None else '—'} |")
    other=result.get("timing_check")
    if other:
        lines+=["",f"At {other['hour_utc']:02}:00 UTC there were {other['sessions']} evaluation sessions. "
                f"The same portfolio policy earned {other['policies']['model']['pnl_gold']:+.4f}g, the double-queue case "
                f"{other['policies']['twice_the_queue']['pnl_gold']:+.4f}g, and spread ranking "
                f"{other['policies']['spread_rank']['pnl_gold']:+.4f}g. These runs share market days."]
        if CROWD in other["policies"]:
            screened=other["policies"][CROWD];mechanical=other["policies"]["crowding_every_opening"]
            defensive=other["policies"]["avoid_crowded_crafts"]
            lines+=["",f"Reagent-demand screening placed {screened['new_tickets']} tickets for {screened['pnl_gold']:+.4f}g. "
                    f"Buying eligible spread openings without the historical edge test placed {mechanical['new_tickets']} "
                    f"tickets for {mechanical['pnl_gold']:+.4f}g. Skipping new crafts with an active crowding signal "
                    f"earned {defensive['pnl_gold']:+.4f}g."]
        for rule,score in other.get("calendar_scores",{}).items():
            p=other["policies"][rule]
            line=(f"{LABELS[rule]} at {other['hour_utc']:02}:00 UTC selected {p['new_tickets']} purchases "
                  f"across {score['entry_sessions']} eligible sessions.")
            if score["outcomes"]:
                line+=(f" Target-window forecast error was {score['forecast_mae_log']:.4f} against a flat-price error "
                       f"of {score['persistence_mae_log']:.4f} across {score['outcomes']} item forecasts.")
            lines+=["",line]
    lines+=["","The daily mean divided by standard deviation describes these simulated sessions. Items share market days. "
            "Public volume cannot identify an individual player's fills or queue position.","","## Assumptions",""]
    lines.extend("- "+a for a in result["assumptions"])
    lines+=["","Order-level costs, proxy fills, cash, deposits, and daily inventory marks are in [the replay ledger](backtest.json). "
            "[Public market data](https://auctionhouse.tk.gg/data/)",""]
    publish(directory/"backtest.md","\n".join(lines))
    return path
