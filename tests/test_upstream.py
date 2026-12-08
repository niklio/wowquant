from dataclasses import replace
from datetime import date
from math import floor
from zoneinfo import ZoneInfo

import pytest

from wowquant.backtest import Account, daily_step
from wowquant.crowding import SpreadIndex
from wowquant.forecasts import Recipe, Session, stock_mark, unit_deposit
from wowquant.live import ticket_checks
from wowquant.seasonality import scheduled_positions, wall_hour
from wowquant.store import config, connect, jdump
from wowquant.strategy import decide
from wowquant.tape import FLOW, HOUR, Quote, Tape, current_levels, store_response
from wowquant.upstream import UPSTREAM, WIDE


def auction_market(delay, routine_sales=False):
    cfg=config()
    cfg.update(strategies=[UPSTREAM],max_item_equity_fraction=.5,max_cluster_equity_fraction=.75)
    start=wall_hour(date(2026,6,1),10,ZoneInfo(cfg["timezone"]))
    openings=[start+24*(7+5*k) for k in range(8)]
    rows={i:{} for i in range(1,6)}
    for h in range(start,openings[-1]+49):
        age=(h-openings[0])%120 if h>=openings[0] else -1
        boosted=delay==24 and 24<=age<=32 and not routine_sales
        bar=180 if boosted else 100
        prices={1:40,2:bar,3:3000 if 0<=age<24 else 1000,4:350,5:10}
        fill=routine_sales or delay<age<=delay+8
        for item,price in prices.items():
            low=price if item!=2 or fill else 1
            rows[item][h]=Quote(h*HOUR+60,price,price*2,4000,30,500,low)
    infos={i:{"name":name,"vendor":7,"class":7,"subclass":7}
           for i,name in enumerate(("", "Ore","Bars","Boots","Gem","Flux")) if i}
    group="metals-and-blacksmithing"
    specs=[Recipe(2,"smelt",{1:2,5:1},2,group),Recipe(3,"boots",{2:4,4:2},1,group)]
    return cfg,Tape(rows),infos,specs,openings


def test_every_craftable_input_is_linked_and_shared_parent_openings_are_pooled_once():
    cfg,tape,infos,specs,openings=auction_market(0)
    # The higher-value gem is uncraftable. The bars must still be identified.
    spreads=SpreadIndex(tape,specs,cfg,infos)
    assert spreads.panels["boots"][openings[-1]].reagent==4
    assert spreads.upstream.links["boots"]==["smelt"]
    assert [e.hour for e in spreads.upstream.openings]==openings
    related=replace(specs[1],item=6,key="other boots")
    tape.items[6]={h:replace(q,ask=q.ask+10) for h,q in tape.items[3].items()}
    multiple=SpreadIndex(tape,[*specs,related],cfg,{**infos,6:infos[3]}).upstream
    assert len(multiple.openings)==2*len(openings)
    assert len(multiple.pooled)==len(openings) and {e.spell for e in multiple.pooled}=={"other boots"}
    h=openings[2]
    tape.items[1][h]=replace(tape.items[1][h],ts=h*HOUR+61)
    broken=SpreadIndex(tape,specs,cfg,infos).upstream
    assert broken.basket("smelt",h) is None
    assert not SpreadIndex(tape,specs,{**cfg,"crowding_vendor_items":[2]},infos).upstream.openings
    assert not SpreadIndex(tape,[specs[1]],cfg,infos).upstream.openings


def test_partial_sales_price_every_material_respect_yield_and_require_matured_comparisons():
    cfg,tape,infos,specs,openings=auction_market(0)
    h=openings[2]
    for k in range(h+1,h+9):
        # The 99 listing strictly undercuts the 100 opening ask and therefore
        # begins ahead of that book; three observed purchases create 3 fills.
        tape.items[2][k]=replace(tape.items[2][k],sure=3 if k==h+1 else 0)
    index=SpreadIndex(tape,specs,cfg,infos).upstream
    e=index.openings[2]
    b=index.basket("smelt",h)
    assert b.cost==90 and b.batches==10
    tr=index.outcome("smelt",h,b.batches,0)
    dep=unit_deposit(7,8,cfg)
    leftovers=17*(stock_mark(45,100,7,cfg)-dep)
    assert tr.fills==(3,) and tr.roi==pytest.approx((floor(3*99*.95)+leftovers)/900-1)
    assert index.study_row(e,h+7)["timings"]=={}
    assert set(index.study_row(e,h+8)["timings"])=={"0"}
    assert set(index.study_row(e,h+32)["timings"])=={"0","24"}
    quiet=index.control(e,h,10,0)
    assert quiet and quiet[0]+8<=h and (h-quiet[0])%24==0
    tape.items[1][h]=replace(tape.items[1][h],ask=200,second=400)
    expensive=SpreadIndex(tape,specs,cfg,infos).upstream
    assert expensive.control(e,h,10,0) is None


@pytest.mark.parametrize("delay",[0,24])
def test_selected_timing_uses_only_past_signals_and_debits_actual_raw_materials(delay):
    cfg,tape,infos,specs,openings=auction_market(delay)
    h=openings[-1]
    s=Session(tape,cfg,infos,specs,h)
    plan=decide(s,[],20000,20000,policy=UPSTREAM)[0]
    assert len(plan)==1
    t=plan[0]
    assert t["item"]==2 and t["recipe"]=="smelt" and t["inputs"]=={1:2,5:1}
    assert t["quantity"]==2*t["batches"] and t["forecast"]["trigger_output"]==3
    assert t["forecast"]["post_delay_hours"]==delay and t["forecast"]["analog_days"]>=5
    assert not decide(s,[],20000,20000,policy="without_upstream")[0]
    assert not decide(s,[{"item":1,"qty":1,"cluster":t["cluster"],"value":16000}],20000,20000)[0]
    bad=Tape({i:{k:(replace(q,ask=10,second=20,sure=0,low_trade=1) if k>h else q)
                 for k,q in series.items()} for i,series in tape.items.items()})
    assert decide(Session(bad,cfg,infos,specs,h),[],20000,20000,policy=UPSTREAM)[0]==plan
    assert not Session(tape,cfg,infos,specs,openings[2]).upstream.forecasts
    for market,success in ((tape,True),(bad,False)):
        account=Account(20000)
        today=daily_step(account,Session(market,cfg,infos,specs,h),UPSTREAM,1)
        assert today["new_tickets"]==1
        entry=account.entries[0]
        assert entry["inputs"]=={1:{"qty":2*t["batches"],"unit_cost":40},5:{"qty":t["batches"],"unit_cost":10}}
        assert entry["post_hour"]-entry["hour"]==delay
        if delay:
            assert not account.log and account.cash==20000-t["cash_required"]
            assert account.earmarked==t["deposit"]*t["batches"]
            today=daily_step(account,Session(market,cfg,infos,specs,h+24),UPSTREAM,1)
        order=account.log[0]
        assert order["hour"]==h+delay and order["price"]==market.get(2,h+delay).ask-1
        assert order["sold_units"]==(t["quantity"] if success else 0)
        assert account.earmarked==0
        assert today["end_cash_gold"]+today["end_receivables_gold"]+today["end_inventory_gold"]==pytest.approx(today["end_nav_gold"])


def test_profitable_routine_craft_is_not_a_downstream_edge_and_live_checks_cover_both_baskets(tmp_path,monkeypatch):
    cfg,tape,infos,specs,openings=auction_market(0,routine_sales=True)
    h=openings[-1]
    s=Session(tape,cfg,infos,specs,h)
    assert not decide(s,[],20000,20000,policy=UPSTREAM)[0]
    assert s.upstream.signals[0]["timings"]["0"]["matched"]>=5
    assert decide(s,[],20000,20000,policy="upstream_post_now")[0]
    cfg,tape,infos,specs,openings=auction_market(0)
    s=Session(tape,cfg,infos,specs,h)
    orders=decide(s,[],20000,20000,policy=UPSTREAM)[0]
    db=connect(tmp_path/"db")
    books={i:{"tiers":{"1":{"qty":1000,"own":0,"price":q[h].ask}}} for i,q in tape.items.items()}
    monkeypatch.setattr("wowquant.live.depth_book",lambda db,cfg,i,now:books.get(i))
    def verify():
        ticket_checks(db,cfg,orders,h*HOUR+60,h*HOUR+60,[],[])
        return orders[0]
    assert verify()["status"]=="READY_FOR_MANUAL_REVIEW"
    books[1]["tiers"]["1"]["price"]=80
    assert any("within the buy ceiling" in v for v in verify()["blockers"])
    del books[4]
    assert not verify()["live_depth"]


def test_upstream_forecast_uses_flow_regime_capacity_and_queue():
    cfg,tape,infos,specs,openings=auction_market(0)
    def fitted(retention,queue):
        session=Session(tape,cfg,infos,specs,openings[-1])
        session.microstructure=lambda _item:{"status":"complete","regime":"test",
                                             "capacity_retention":retention,
                                             "queue_multiple_floor":queue}
        return session.upstream.forecasts[0].candidate
    diffuse=fitted(1.,1.)
    contested=fitted(.5,2.)
    assert contested.max_batches<diffuse.max_batches
    assert contested.forecast["queue_multiple"]==2
    assert contested.forecast["microstructure"]["capacity_retention"]==.5


def test_confirmed_production_tracks_output_units_and_per_unit_deposits(tmp_path):
    db=connect(tmp_path/"db")
    ticket={"item":2,"strategy":UPSTREAM,"cluster":"metals","name":"Bars","output":2,"deposit":4,"target":179,
            "forecast":{"scheduled_post_hour":777,"exit_rule":"next_ask"}}
    db.execute("INSERT INTO reports VALUES (?,?,?)",(100,"saved",jdump({"plan":[ticket]})))
    for ts,side,item,qty in [(102,"buy",1,20),(103,"craft",2,20),(104,"post",2,9),(105,"sell",2,5)]:
        db.execute("INSERT INTO executions VALUES (?,?,?,?,?,?,?,?,?,?,?)",(str(ts),ts,100,UPSTREAM,item,side,qty,45,0,0,"actual"))
    lot=scheduled_positions(db,106,(UPSTREAM,))[0]
    assert (lot["held"],lot["posted"],lot["deposit"],lot["basis"],lot["post_hour"])==(11,4,2,45,777)


def test_persistent_spread_survives_the_daily_visit_without_reusing_its_own_episode():
    cfg,tape,infos,specs,openings=auction_market(0)
    cfg["forecast_lookback_days"]=45
    for h,q in tape.items[3].copy().items():
        if h>=openings[0] and 24<=(h-openings[0])%120<60:
            tape.items[3][h]=replace(q,ask=3000,second=6000)
    s=Session(tape,cfg,infos,specs,openings[-1]+36)
    idx=s.spreads.upstream
    signal=next(idx.at_visit(s.hour))
    assert signal.kind==WIDE and signal.hour==s.hour
    assert s.upstream.mechanical and s.upstream.signals[0]["kind"]==WIDE
    matches=list(idx.examples_for_fit(signal,s.hour,1,0))
    episodes={idx.episodes["boots",h] for h,_,_ in matches}
    assert len(matches)==len(episodes)>=5 and openings[-1] not in episodes
    # Missing the crossing still leaves the observed level available on arrival.
    del tape.items[4][openings[-1]-1]
    missed=SpreadIndex(tape,specs,cfg,infos).upstream
    assert next(missed.at_visit(openings[-1])).kind==WIDE


def test_unprofitable_current_conversion_rejects_both_spot_margin_benchmarks():
    cfg,tape,infos,specs,openings=auction_market(0)
    h=openings[-1]
    tape.items[1][h]=replace(tape.items[1][h],ask=200,second=400)
    s=Session(tape,cfg,infos,specs,h)
    for unfiltered,filtered in (("upstream_post_now","upstream_margin_now"),("upstream_post_tomorrow","upstream_margin_tomorrow")):
        assert decide(s,[],20000,20000,policy=unfiltered)[0]
        assert not decide(s,[],20000,20000,policy=filtered)[0]
    assert not decide(s,[],20000,20000,policy=UPSTREAM)[0]


def test_actual_fill_command_distinguishes_immediate_and_deferred_variants(tmp_path,monkeypatch):
    from wowquant import __main__ as cli
    db=connect(tmp_path/"db")
    common={"item":2,"strategy":UPSTREAM,"cluster":"metals","name":"Bars","output":2,"deposit":4,"target":179}
    now={**common,"forecast":{"post_delay_hours":0}}
    later={**common,"forecast":{"post_delay_hours":24,"scheduled_post_hour":777,"exit_rule":"next_ask"}}
    db.execute("INSERT INTO reports VALUES (?,?,?)",(100,"saved",jdump({"plan":[now],"after_mail":{"plan":[later]}})))
    monkeypatch.setattr(cli,"connect",lambda:db)
    def execute(side,item,qty,delay=None):
        args=["wowq","fill","--strategy",UPSTREAM,"--report-ts","100","--item",str(item),"--qty",str(qty),
              "--side",side,"--price","0.0045","--note","test"]
        if delay is not None:
            args+=["--post-in",str(delay)]
        monkeypatch.setattr("sys.argv",args)
        cli.main()
    execute("buy",1,30)
    with pytest.raises(SystemExit):
        execute("craft",2,4)
    execute("craft",2,4,0)
    assert not scheduled_positions(db,10**10,(UPSTREAM,))
    execute("craft",2,6,24)
    execute("post",2,2,0)
    execute("post",2,3,24)
    lot=scheduled_positions(db,10**10,(UPSTREAM,))[0]
    assert (lot["held"],lot["posted"],lot["basis"],lot["deposit"])==(3,3,45,2)


def test_public_price_levels_tighten_the_buy_ceiling_only_after_observation(tmp_path):
    cfg,tape,infos,specs,openings=auction_market(0)
    h=openings[-1]
    raw=tape.items[1][h]=replace(tape.items[1][h],second=41,listed=1000)
    source={"bookT":raw.ts*1000,"book":[[40,9,1],[41,991,3]],"bookMore":0}
    levels=current_levels(source,[(1,raw)])
    assert levels and current_levels({**source,"bookT":(raw.ts+1)*1000},[(1,raw)]) is None
    db=connect(tmp_path/"books")
    received=raw.ts+90
    store_response(db,cfg,FLOW,1,[(1,raw)],"example",b"quotes",received,levels)
    loaded=Tape.load(db,cfg,received)
    assert not loaded.sweep(1,raw,10,received-1)
    assert loaded.sweep(1,raw,10,received)==401
    assert not loaded.sweep(1,raw,1100,received)
    tape.levels=loaded.levels
    index=SpreadIndex(tape,specs,cfg,infos).upstream
    assert index.basket("smelt",h,5,received).prices[1]==41
    assert index.basket("smelt",h,5,received-1).prices[1]==42
