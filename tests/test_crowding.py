from dataclasses import replace
from datetime import date
from zoneinfo import ZoneInfo

import pytest

from wowquant.backtest import Account, Lot, daily_step
from wowquant.crowding import CROWD, END, SpreadIndex, vendor_exclusions
from wowquant.forecasts import Recipe, Session
from wowquant.live import ticket_checks
from wowquant.seasonality import scheduled_positions, wall_hour
from wowquant.store import config, connect, jdump
from wowquant.strategy import decide
from wowquant.tape import HOUR, Quote, Tape


def market(exit_ask=180):
    cfg=config()
    cfg.update(strategies=[CROWD], max_item_equity_fraction=.5, max_cluster_equity_fraction=.75)
    start=wall_hour(date(2026,6,1),9,ZoneInfo(cfg["timezone"]))
    openings=[start+24*(7+4*k) for k in range(8)]
    raw,finished={},{}
    for h in range(start,openings[-1]+2*24+1):
        age=(h-openings[0])%(4*24) if h>=openings[0] else -1
        ask=exit_ask if 24<=age<=32 else 100
        output=420 if 0<=age<24 else 190
        raw[h]=Quote(h*HOUR+60,ask,2*ask,2000,12,1000,ask)
        finished[h]=Quote(h*HOUR+60,output,2*output,100 if 0<=age<24 else 500,10,100,output)
    infos={1:{"name":"Raw stone","class":7,"subclass":7,"vendor":1},
           2:{"name":"Grinding stone","class":7,"subclass":7,"vendor":1}}
    return cfg,Tape({1:raw,2:finished}),infos,[Recipe(2,"grind",{1:2},1,"metals-and-blacksmithing")],openings


def test_crossings_require_synchronous_basket_and_rearm_without_overlapping_shared_inputs():
    cfg,tape,infos,specs,openings=market()
    h=openings[0]
    tape.items[2][h]=replace(tape.items[2][h],ts=h*HOUR+61)
    # The next quote is still high, but with a missing previous basket it cannot establish a crossing.
    idx=SpreadIndex(tape,specs,cfg,infos)
    assert [e.hour for e in idx.events(.5)]==openings[1:]
    h=openings[1]; event=idx.events(.5)[0]
    assert idx.open_at(event,h+23,.5) and not idx.open_at(event,h+24,.5)
    other=3
    tape.items[other]={k:replace(q,ask=q.ask+30) for k,q in tape.items[2].items()}
    joint=SpreadIndex(tape,specs+[Recipe(other,"competing grind",{1:2},1,"metals-and-blacksmithing")],cfg,infos)
    assert [(e.hour,e.spell) for e in joint.events(.5)]==[(k,"competing grind") for k in openings[1:]]
    assert vendor_exclusions({"vendorPrices":{"1":8,"2":2},"vendorLimited":{"2":True}})==[1]
    excluded=SpreadIndex(tape,specs,{**cfg,"crowding_vendor_items":[1]},infos)
    assert not excluded.events(.5)


def test_event_outcomes_use_matured_windows_and_match_raw_valuation_to_quiet_dates():
    cfg,tape,infos,specs,openings=market()
    idx=SpreadIndex(tape,specs,cfg,infos)
    e=idx.events(.5)[2]
    assert "trade" not in idx.study(e.hour+END-1,.5)[-1]
    row=idx.study(e.hour+END,.5)[-1]
    assert row["paths"]["24"]["output"]<0 and row["paths"]["24"]["supply"]>0
    assert row["trade"]["fraction"]==1 and 0<row["qty"]<=10
    assert row["control_hour"]+END<e.hour and (e.hour-row["control_hour"])%24==0
    assert row["trade"]["roi"]>0>row["control_roi"]
    assert row["opening_driver"]=="output price"
    assert idx.raw_flow(e.item,e.hour)==6000
    raw=tape.items[1]
    raw[e.hour]=replace(raw[e.hour],ask=60,sure=None)
    altered=SpreadIndex(tape,specs,cfg,infos)
    assert altered.control(e,e.hour,1,.5) is None
    assert altered.raw_flow(e.item,e.hour) is None
    raw[e.hour]=replace(raw[e.hour],sure=0)
    assert altered.raw_flow(e.item,e.hour)==5000


def test_future_poison_cannot_change_funded_entry_and_next_session_reprices_actual_exit():
    cfg,tape,infos,specs,openings=market()
    h=openings[-1]
    session=Session(tape,cfg,infos,specs,h)
    plan=decide(session,[],10000,10000,policy=CROWD)[0]
    assert len(plan)==1
    assert not decide(session,[],10000,10000,policy="without_crowding")[0]
    ticket=plan[0]
    assert ticket["forecast"]["scheduled_post_hour"]==h+24 and ticket["listing_hours"]==8
    assert ticket["forecast"]["analog_days"]>=5 and ticket["forecast"]["exit_rule"]=="next_ask"
    assert ticket["robust_pnl"]==pytest.approx(ticket["forecast"]["trade_robust_pnl"]/(END/24))
    early=Session(tape,cfg,infos,specs,openings[3])
    assert not early.crowding.forecasts
    # Later quotes collapse, then partial fills are all the observed flow supports.
    revised_raw={k:replace(q,ask=60,second=120,sure=0,low_trade=60) if k>h else q
                 for k,q in tape.items[1].items()}
    # A strict undercut starts ahead of the opening book, so only two observed
    # purchases are needed for the intended two-unit partial fill.
    revised_raw[h+25]=replace(revised_raw[h+25],sure=2)
    revised=Tape({**tape.items,1:revised_raw})
    changed=Session(revised,cfg,infos,specs,h)
    assert ticket==decide(changed,[],10000,10000,policy=CROWD)[0][0]
    assert session.crowding.signals==changed.crowding.signals
    accounts=[]
    for s in (session,changed):
        account=Account(10000)
        buy=daily_step(account,s,CROWD,1)
        assert buy["new_tickets"]==1 and buy["posts"]==0
        assert account.cash==10000-ticket["cash_required"] and account.earmarked==ticket["deposit"]*ticket["batches"]
        exit_session=Session(s.tape,cfg,infos,specs,h+24)
        day=daily_step(account,exit_session,CROWD,1)
        posting=account.log[0]
        assert posting["action"]=="reagent_post" and posting["hour"]==h+24
        assert posting["price"]==s.tape.get(1,h+24).ask-1
        assert not account.earmarked and not day["new_tickets"]
        assert day["end_cash_gold"]+day["end_receivables_gold"]+day["end_inventory_gold"]==pytest.approx(day["end_nav_gold"])
        accounts.append(account)
    assert not accounts[0].inventory and accounts[0].cash>10000
    partial=accounts[1].log[0]
    assert partial["sold_units"]==2 and partial["price"]!=ticket["target"]
    assert accounts[1].inventory[1].qty==partial["expired_units"] and partial["deposit_lost"]>0


def test_output_glut_with_flat_reagent_fails_after_costs_but_benchmark_buys():
    cfg,tape,infos,specs,openings=market(exit_ask=100)
    s=Session(tape,cfg,infos,specs,openings[-1])
    assert s.crowding.signals[0]["prior_pairs"]>=5
    assert not decide(s,[],10000,10000,policy=CROWD)[0]
    assert decide(s,[],10000,10000,policy="crowding_every_opening")[0]
    e=s.spread_index.events(.5)[2]
    assert s.spread_index.changes(e,e.hour,24)["output"]<0
    assert s.spread_index.trade(1,e.hour,10).net<0


def test_crowding_forecast_uses_flow_regime_capacity_and_queue():
    cfg,tape,infos,specs,openings=market()
    def fitted(retention,queue):
        session=Session(tape,cfg,infos,specs,openings[-1])
        session.microstructure=lambda _item:{"status":"complete","regime":"test",
                                             "capacity_retention":retention,
                                             "queue_multiple_floor":queue}
        return session.crowding.forecasts[0].candidate
    diffuse=fitted(1.,1.)
    contested=fitted(.5,2.)
    assert contested.max_batches<diffuse.max_batches
    assert contested.forecast["queue_multiple"]==2
    assert contested.forecast["microstructure"]["capacity_retention"]==.5


def test_recorded_reagent_buy_keeps_next_session_exit_rule_and_tracks_postings(tmp_path):
    db=connect(tmp_path/"ledger")
    ticket={"item":1,"strategy":CROWD,"name":"Stone","cluster":"metals","target":140,"deposit":2,
            "forecast":{"scheduled_post_hour":777,"exit_rule":"next_ask"}}
    db.execute("INSERT INTO reports VALUES (?,?,?)",(100,"ok",jdump({"plan":[ticket]})))
    for ts,side,qty in [(101,"buy",10),(102,"post",6),(103,"sell",4)]:
        db.execute("INSERT INTO executions VALUES (?,?,?,?,?,?,?,?,?,?,?)",(str(ts),ts,100,CROWD,1,side,qty,99,0,0,""))
    lot=scheduled_positions(db,104,(CROWD,))[0]
    assert (lot["held"],lot["posted"],lot["exit_rule"],lot["post_hour"])==(4,2,"next_ask",777)


def test_one_copper_exits_and_missing_competitor_depth():
    cfg,tape,infos,specs,openings=market()
    h=openings[2]
    for k in range(h+24,h+33):
        q=tape.items[1][k]
        tape.items[1][k]=replace(q,ask=1,second=2,low_trade=1)
    idx=SpreadIndex(tape,specs,cfg,infos)
    tr=idx.trade(1,h,5)
    assert tr.post==1 and tr.roi<-.98
    def held_lot():
        return Account(1000,{1:Lot(1,5,100,"metals",8,post_hour=h+24,target=179,earmarked=5,strategy=CROWD)})
    acct=held_lot()
    daily_step(acct,Session(tape,cfg,infos,specs,h+24),CROWD,1)
    assert acct.log[0]["price"]==1 and not acct.earmarked
    tape.items[1][h+24]=replace(tape.items[1][h+24],depth=0)
    held=held_lot()
    daily_step(held,Session(tape,cfg,infos,specs,h+24),CROWD,1)
    assert held.earmarked==5 and not held.log


def test_live_ticket_requires_open_spread_at_competing_books(tmp_path,monkeypatch):
    cfg,tape,infos,specs,openings=market()
    h=openings[-1]
    s=Session(tape,cfg,infos,specs,h)
    db=connect(tmp_path/"ledger")
    def book(price,qty):
        return {"tiers":{"1":{"price":price,"qty":qty,"own":0}}}
    books={1:book(100,25),2:book(420,1)}
    monkeypatch.setattr("wowquant.live.depth_book",lambda db,c,i,t:books.get(i))
    plan=decide(s,[],10000,10000,policy=CROWD)[0]
    def check():
        ticket_checks(db,cfg,plan,h*HOUR+60,h*HOUR+60,[],[])
        return plan[0]
    assert check()["status"]=="READY_FOR_MANUAL_REVIEW"
    books[2]=book(200,1)
    assert "fresh recipe spread has closed" in check()["blockers"]
    del books[2]
    assert not check()["live_depth"] and plan[0]["status"]=="CONDITIONAL_RESEARCH_ONLY"
