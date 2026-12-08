from dataclasses import replace
from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest
import numpy as np

from wowquant.backtest import Account, daily_step
from wowquant.forecasts import Recipe, Session
from wowquant.seasonality import (NIGHT, WEEK, discoveries, in_window, inside_daytime,
                                  wall_hour, weekend_positions, window)
from wowquant.store import config, connect, jdump
from wowquant.strategy import decide, risk_paths
from wowquant.tape import BOOK, FLOW, HOUR, Quote, Tape, store_response


ZONE = ZoneInfo("America/New_York")


def synthetic(rule, premium=200, start_date=date(2026,6,1)):
    cfg=config()
    # Calendar tests isolate entry/exit timing from the production mandate and
    # its finite-history Sharpe-confidence gate.
    cfg.update(
        strategies=[rule],
        max_cluster_equity_fraction=.75,
        max_item_equity_fraction=.5,
        portfolio_objective="net_pnl",
        minimum_deployed_equity_fraction=0,
        minimum_daily_equity_turnover=0,
        joint_target_attainment=False,
    )
    at=wall_hour(date(2026,8,12),1 if rule==NIGHT else 14,ZONE)  # Wednesday
    rows={}
    for h in range(wall_hour(start_date,0,ZONE),at+5*24+1):
        local=datetime.fromtimestamp(h*HOUR,ZONE)
        ask=100
        if rule==NIGHT and 10<=local.hour<18 or rule==WEEK and local.weekday()==5:
            ask=premium
        if rule==WEEK and local.weekday()==6:
            ask=150
        rows[h]=Quote(h*HOUR+60,ask,ask*2,2000,10,1000,ask)
    tape=Tape({1:rows})
    return Session(tape,cfg,{1:{"name":"Ore","vendor":1}},[Recipe(1,None,{1:1},1,"metal")],at)


def next_session(s,h,tape=None):
    return Session(tape or s.tape,s.cfg,s.infos,s.specs,h)


def test_overnight_posts_once_and_credits_only_feasible_daytime_fills():
    s=synthetic(NIGHT)
    plan=decide(s,[],10000,10000,policy=NIGHT)[0]
    assert len(plan)==1 and plan[0]["strategy"]==NIGHT
    assert 100<plan[0]["target"]<200
    assert plan[0]["forecast"]["daytime_share_of_filled_units"]==1  # the queue clears after 10 a.m.
    assert not decide(s,[],10000,10000,policy="core_only")[0]
    assert not decide(s,[],10000,10000,policy="gross")[0]
    acct=Account(10000)
    day=daily_step(acct,s,NIGHT,1)
    assert day["new_tickets"]==day["posts"]==1
    assert acct.log[0]["sold_units"]==plan[0]["quantity"]
    assert acct.log[0]["fills"][0]["settled_at"]>acct.log[0]["fills"][0]["interval_end"]
    w=window(NIGHT,s.hour,ZONE)
    assert not inside_daytime(s.tape,1,w.first*HOUR+60,w.first,w.last)
    assert inside_daytime(s.tape,1,(w.first+1)*HOUR+60,w.first,w.last)
    assert not next_session(s,s.hour+12).calendar.forecasts
    closed=Session(s.tape,s.cfg,s.infos,s.specs,s.hour,decision_time=(s.hour+8)*HOUR)
    assert not closed.calendar.forecasts


def test_weekday_buy_remains_funded_until_saturday_and_future_prices_cannot_change_entry():
    s=synthetic(WEEK)
    plan=decide(s,[],10000,10000,policy=WEEK)[0]
    assert len(plan)==1
    trade=plan[0]; f=trade["forecast"]; post=s.hour+72
    assert f["scheduled_post_hour"]==post
    assert trade["robust_pnl"]==pytest.approx(f["trade_robust_pnl"]/((72+8)/24))
    poisoned=Tape({1:{h:(replace(q,ask=10,sure=0,low_trade=1) if h>s.hour else q)
                       for h,q in s.tape.items[1].items()}})
    assert decide(next_session(s,s.hour,poisoned),[],10000,10000,policy=WEEK)[0]==plan
    accounts=[]
    for tape in (s.tape,poisoned):
        acct=Account(10000)
        for offset in range(4):
            day=daily_step(acct,next_session(s,s.hour+24*offset,tape),WEEK,1)
            assert day["end_nav_gold"]==pytest.approx(day["end_cash_gold"]+day["end_receivables_gold"]+day["end_inventory_gold"])
            if offset<3:
                assert not acct.log and acct.cash==10000-trade["cash_required"]
                assert acct.earmarked==trade["deposit"]*trade["batches"]
                assert len(acct.entries)==1
        assert acct.log[0]["hour"]==post and acct.log[0]["action"]=="weekend_post"
        assert acct.log[0]["price"]==trade["target"] and not acct.earmarked
        accounts.append(acct)
    assert not accounts[0].inventory and accounts[0].cash>10000
    assert accounts[1].inventory and accounts[1].log[0]["expired_units"]==trade["quantity"]


def test_week_sample_counts_weeks_and_cheap_looking_spreads_still_pay_commission():
    short=synthetic(WEEK,start_date=date(2026,8,1))
    d=short.calendar.diagnostics[WEEK]
    assert d["max_cycles"]==1 and d["tested"]==0
    assert not short.calendar.forecasts
    tiny=synthetic(NIGHT,premium=104)
    assert tiny.calendar.diagnostics[NIGHT]["corrected_signals"]==1
    assert tiny.calendar.forecasts[0].candidate.forecast["cash_profit_if_sold"]<0
    assert not decide(tiny,[],10000,10000)[0]


def test_weekly_liquidity_uncertainty_enters_shared_portfolio_scenarios():
    s=synthetic(WEEK)
    series={}
    for h,q in s.tape.items[1].items():
        local=datetime.fromtimestamp(h*HOUR,ZONE)
        low_flow=local.weekday()==5 and local.isocalendar().week%3==0
        series[h]=replace(q,sure=0) if low_flow else q
    varied=next_session(s,s.hour,Tape({1:series}))
    forecast=varied.calendar.forecasts[0]
    assert forecast.candidate.forecast["daily_execution_sd"]>0
    with_liquidity,_=risk_paths(varied,[forecast,forecast],[])
    price_only,_=risk_paths(varied,[replace(forecast,execution_residuals={})],[])
    assert np.array_equal(with_liquidity[:,0],with_liquidity[:,1])
    assert not np.allclose(with_liquidity[:,0],price_only[:,0])


def test_calendar_forecast_uses_flow_regime_capacity_and_queue():
    original=synthetic(NIGHT)
    original.cfg["max_input_market_share"]=.2
    # Low absolute flow makes the item-specific retention estimate bind below
    # the current 100-unit input-depth ceiling.
    tape=Tape({1:{h:replace(q,depth=100,listed=10,sure=2)
                  for h,q in original.tape.items[1].items()}})
    def fitted(retention,queue):
        session=next_session(original,original.hour,tape)
        session.microstructure=lambda _item:{"status":"complete","regime":"test",
                                             "capacity_retention":retention,
                                             "queue_multiple_floor":queue}
        return session.calendar.forecasts[0].candidate
    diffuse=fitted(1.,1.)
    contested=fitted(.25,2.)
    assert contested.max_batches<diffuse.max_batches
    assert contested.forecast["queue_multiple"]==2
    assert contested.forecast["microstructure"]["capacity_retention"]==.25


def test_calendar_impact_frontier_stops_before_negative_marginal_units():
    original=synthetic(NIGHT)
    original.cfg["max_input_market_share"]=.2
    rows={}
    for h,q in original.tape.items[1].items():
        local=datetime.fromtimestamp(h*HOUR,ZONE)
        # Most observed flow trades below the daytime limit. Only eight units
        # per cycle are price-compatible, despite much larger total volume.
        rows[h]=replace(q,depth=100,sure=1 if 10<=local.hour<18 else 10)
    fitted=next_session(original,original.hour,Tape({1:rows})).calendar.forecasts[0].candidate
    frontier=fitted.forecast["output_impact_frontier"]

    assert fitted.max_batches<100
    assert fitted.forecast["capacity_method"]=="marginal price-compatible replay"
    assert frontier[-1]["marginal_robust_daily_pnl"]<=0
    assert fitted.max_batches==frontier[-2]["lot"]


def test_calendar_controls_multiple_testing_and_dst():
    rows=[{"item":i,"p":.005 if i==1 else .9} for i in range(11)]
    assert not discoveries(rows,.1)
    rows[1]["p"]=.001
    assert discoveries(rows,.1)=={1}
    assert wall_hour(date(2026,3,8),2,ZONE) is None
    first=wall_hour(date(2026,11,1),1,ZONE)
    assert in_window(NIGHT,first,ZONE) and not in_window(NIGHT,first+1,ZONE)
    w=window(NIGHT,wall_hour(date(2026,10,31),23,ZONE),ZONE)
    assert datetime.fromtimestamp(w.first*HOUR,ZONE).hour==10
    assert w.end-w.entry==24


def test_off_hours_research_cannot_use_outcomes_after_its_reference_entry():
    s=synthetic(NIGHT)
    ref=s.hour+4  # 5 a.m.
    midday=s.hour+12
    mutated=Tape({1:{h:(replace(q,ask=10,sure=0) if h>ref else q)
                    for h,q in s.tape.items[1].items()}})
    for tape in (s.tape,mutated):
        a=Session(tape,s.cfg,s.infos,s.specs,midday,midday*HOUR+60)
        assert not a.calendar.forecasts
        diag=a.calendar.diagnostics[NIGHT]
        assert diag["reference_hour"]==ref and len(diag["screened"])==1
        if tape is s.tape:
            baseline=diag
        else:
            assert diag==baseline


def test_one_refreshed_item_does_not_replace_the_market_wide_snapshot(tmp_path):
    cfg=config(); db=connect(tmp_path/"db")
    now=100*24*HOUR
    q=Quote(now-HOUR+60,100,101,200,5)
    recent=replace(q,ts=q.ts+HOUR)
    store_response(db,cfg,BOOK,0,[(1,q),(2,q)],"url",b"book1",now)
    store_response(db,cfg,FLOW,1,[(1,recent)],"url",b"item",now+100)
    a=Tape.load(db,cfg,now+120)
    assert a.hours[-1]==recent.ts//HOUR and a.portfolio_hour==q.ts//HOUR
    store_response(db,cfg,BOOK,0,[(1,recent),(2,recent)],"url",b"book2",now+140)
    assert Tape.load(db,cfg,now+150).portfolio_hour==recent.ts//HOUR


def test_real_exit_schedule_requires_a_recorded_buy_and_tracks_partial_postings(tmp_path):
    db=connect(tmp_path/"db")
    ticket={"item":1,"strategy":WEEK,"name":"Ore","cluster":"metal","target":140,
            "deposit":5,"forecast":{"scheduled_post_hour":777}}
    db.execute("INSERT INTO reports VALUES (?,?,?)",(100,"ok",jdump({"plan":[ticket]})))
    assert not weekend_positions(db,1000)
    def event(ts,side,qty):
        db.execute("INSERT INTO executions VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                   (str(ts),ts,100,WEEK,1,side,qty,100,0,0,"actual"))
    event(110,"buy",10);event(111,"post",6);event(112,"sell",4);event(113,"expire",2)
    lot=weekend_positions(db,112)[0]
    assert (lot["held"],lot["posted"],lot["post_hour"])==(4,2,777)
    lot=weekend_positions(db,113)[0]
    assert (lot["held"],lot["posted"])==(6,0)
    event(115,"sell",6)
    assert not weekend_positions(db,116)
