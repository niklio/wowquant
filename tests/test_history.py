import json
from copy import deepcopy

import numpy as np
import pytest

from wowquant.history import (AUCTION_ATOMS, DAY, PROVIDER, Client, RateLimited,
                              acquisition_research_panel, closing_panel,
                              fit_beta, ingest_auction_atoms, ingest_history, iso,
                              parse_auction_atoms, parse_history,
                              paired_feed_completion_holdovers, refresh,
                              signal_diagnostics, signal_pairs, universe)
from wowquant.forecasts import catalog
from wowquant.model import historical, correlation, simulate
from wowquant.performance import walk_forward
from wowquant.store import config, connect, item_map, jdump, setmeta


def response(prices, start=10, item=1):
    return {'house': {'region':'us','house_id':111,'ruleset_id':2,'house_type':'real','house_key':3},
            'item':{'item_id':item},'resolution':'hour',
            'points':[{'ts':iso((start+i)*DAY+23*3600),'min_unit':p,'p10_unit':p,
                       'median_unit':p,'mean_unit':p,'quantity':100,'listings':10}
                      for i,p in enumerate(prices)]}


def auction_atoms(item=1):
    return {
        "as_of":"1970-01-02T00:00:00Z",
        "total_auctions":3,"total_quantity":8,
        "rows":[
            {"house_key":3,"house_id":111,"quantity":2,"count":2,
             "buyout":10,"unit_buyout":5,"bid":None,"unit_bid":None,
             "time_left":"LONG"},
            {"house_key":3,"house_id":111,"quantity":4,"count":1,
             "buyout":36,"unit_buyout":9,"bid":20,"unit_bid":5,
             "time_left":"SHORT"},
        ],
    }


@pytest.fixture
def db(tmp_path,monkeypatch):
    monkeypatch.setattr('wowquant.history.ROOT',tmp_path)
    return connect(tmp_path/'research.sqlite3')


@pytest.mark.parametrize('change', ['region','house','item','daily','future','negative','nan','conflict','structure'])
def test_history_response_fails_atomically_on_identity_or_quality_error(db,change):
    d=response([100,110]);cfg=config();now=20*DAY
    if change=='region':d['house']['region']='eu'
    if change=='house':d['house']['house_id']=114
    if change=='item':d['item']['item_id']=2
    if change=='daily':d['resolution']='day'
    if change=='future':d['points'][-1]['ts']=iso(now+1)
    if change=='negative':d['points'][-1]['quantity']=-1
    if change=='nan':d['points'][-1]['mean_unit']=float('nan')
    if change=='conflict':d['points'].append({**d['points'][0],'quantity':101})
    if change=='structure':d=[]
    with pytest.raises(ValueError):ingest_history(db,cfg,1,d,now)
    assert db.execute('SELECT count(*) FROM history_points').fetchone()[0]==0


def test_retrieval_time_idempotence_and_revision_preserve_asof(db):
    cfg=config();d=response([100,110])
    assert ingest_history(db,cfg,1,d,20*DAY)==2
    assert ingest_history(db,cfg,1,d,21*DAY)==0
    assert historical(db,cfg,[1],19*DAY)[1][1]['n']==0
    assert historical(db,cfg,[1],20*DAY)[0][1][11]==pytest.approx(.1)
    corrected=response([100,150])
    assert ingest_history(db,cfg,1,corrected,22*DAY)==1
    assert historical(db,cfg,[1],21*DAY)[0][1][11]==pytest.approx(.1)
    assert historical(db,cfg,[1],22*DAY)[0][1][11]==pytest.approx(.5)
    assert db.execute('SELECT min(observed_at) FROM history_points').fetchone()[0]==20*DAY


def test_anonymous_auction_atoms_preserve_exact_stacks_but_never_ownership(db):
    cfg=config(); data=auction_atoms(); observed_at=2*DAY

    parsed=parse_auction_atoms(data,cfg,1,observed_at,3)
    assert parsed["total_auctions"]==3
    assert parsed["stack_partition_exact"] is True
    assert parsed["ownership_verified"] is False
    assert parsed["auction_ids_available"] is False
    assert ingest_auction_atoms(db,cfg,1,data,observed_at,3)==1
    assert ingest_auction_atoms(db,cfg,1,data,observed_at+1,3)==0
    stored=db.execute(
        "SELECT payload FROM history_points WHERE provider=?",
        (AUCTION_ATOMS,),
    ).fetchone()
    assert json.loads(stored["payload"])["rows"][0]["quantity"]==2

    malformed=deepcopy(data); malformed["total_quantity"]+=1
    with pytest.raises(ValueError,match="reconcile"):
        parse_auction_atoms(malformed,cfg,1,observed_at,3)


def test_null_correction_removes_quote_and_no_backward_fill(db):
    cfg=config();d=response([100,110,120]);ingest_history(db,cfg,1,d,20*DAY)
    d['points'][1]['min_unit']=None
    ingest_history(db,cfg,1,d,21*DAY)
    assert historical(db,cfg,[1],21*DAY)[1][1]['n']==0  # cannot bridge day 11
    assert historical(db,cfg,[1],20*DAY)[1][1]['n']==2


def test_missing_latest_quote_does_not_reuse_an_earlier_ask(db):
    cfg=config();d=response([100,110])
    d['points'].append({**d['points'][-1],'ts':iso(11*DAY+23*3600+1800),'quantity':0})
    ingest_history(db,cfg,1,d,20*DAY)
    assert historical(db,cfg,[1],20*DAY)[1][1]['n']==0


def test_late_revision_does_not_erase_contemporaneous_evidence(db):
    cfg=config();d=response([100])
    ingest_history(db,cfg,1,d,10*DAY+23*3600+60)
    corrected=response([200]);ingest_history(db,cfg,1,corrected,20*DAY)
    assert closing_panel(db,cfg,[1],21*DAY)[1][0]['price']==200
    assert closing_panel(db,cfg,[1],21*DAY,contemporaneous_only=True)[1][0]['price']==100


def test_hourly_daily_duplicate_and_boundary_handling(db):
    cfg=config();d=response([100,110,120,130]);now=13*DAY+3600
    # Last day is partial. Day 12's only quote is too early to be a close.
    d['points'][2]['ts']=iso(12*DAY+15*3600)
    d['points'][3]['ts']=iso(13*DAY+1800)
    d['points'].append({**d['points'][0],'ts':iso(10*DAY+22*3600),'min_unit':90})
    ingest_history(db,cfg,1,d,now)
    db.execute('INSERT INTO daily VALUES (?,?,?,?,?,?,?)',
               (111,'1970-01-12',1,11*DAY+23*3600,now,110,'{}'))
    returns,stats=historical(db,cfg,[1],now)
    assert stats[1]['n']==1 and returns[1][11]==pytest.approx(.1)
    # No future availability pretended for the archival quotes.
    assert not closing_panel(db,cfg,[1],now,contemporaneous_only=True)


def test_twenty_four_hourly_quotes_count_as_one_close(db):
    d=response([100,110]);cfg=config();d['points']=[]
    for day in (10,11):
        for h in range(24):
            d['points'].append({**response([100 if day==10 else 110])['points'][0], 'ts':iso(day*DAY+h*3600)})
    ingest_history(db,cfg,1,d,12*DAY)
    assert historical(db,cfg,[1],12*DAY)[1][1]['n']==1


def test_history_drives_shrunk_risk_and_correlations_and_simulation(db):
    cfg=config();prices=[100,180,90,150,120,240,100,170,80,150,110,200,100,190,90]
    for item,values in [(1,prices),(2,[p*2 for p in prices])]:
        ingest_history(db,cfg,item,response(values,item=item),30*DAY)
    ret,stats=historical(db,cfg,[1,2],30*DAY)
    n=len(prices)-1;sample=np.std(np.clip(np.array(prices[1:])/prices[:-1]-1,-.8,1),ddof=1)
    expected=(n/(n+30)*sample**2+30/(n+30)*.2**2)**.5
    assert stats[1]['n']==14 and stats[1]['sigma']==pytest.approx(expected)
    assert stats[1]['reversion_beta']==0 and not stats[1]['signal_validated']
    corr=correlation([1,2],['a','b'],ret)
    assert corr[0,1]>.25 and np.linalg.eigvalsh(corr).min()>0
    holdings=[{'item':1,'cluster':'a','value':10000},{'item':2,'cluster':'b','value':10000}]
    _,old=simulate([],holdings,{1:{'sigma':.2},2:{'sigma':.2}},{},cfg)
    _,new=simulate([],holdings,stats,ret,cfg)
    assert new.std()>old.std()*1.2


def test_recovery_features_are_causal_and_reset_after_a_gap():
    rows=[{'day':i,'price':100 if i%2==0 else 80} for i in range(50)]
    pairs=signal_pairs(rows)
    changed=deepcopy(rows);changed[-1]['price']=90000
    assert signal_pairs(changed)[:-1]==pairs[:-1]
    # Fold i may use outcomes strictly preceding the forecast outcome only.
    diag=signal_diagnostics(pairs[:25],config())
    assert diag['evaluations']==4 and not diag['validated']
    broken=rows[:8]+[{'day':r['day']+2,'price':r['price']} for r in rows[8:16]]
    assert len(signal_pairs(broken))==2  # one feature/next-day pair per segment


def test_retrospective_and_observed_validation_are_separate(db,monkeypatch):
    cfg=config();d=response([100 if i%2==0 else 80 for i in range(50)])
    ingest_history(db,cfg,1,d,70*DAY)
    monkeypatch.setattr('wowquant.history.universe',lambda *a:{1:['owned']})
    result=walk_forward(db,cfg,70*DAY)
    assert result['observations']==0
    assert result['retrospective_archive']['observations']>0
    assert result['retrospective_archive']['distinct_evaluation_days']==result['retrospective_archive']['observations']


def test_refresh_cache_avoids_network(db,monkeypatch):
    import time
    now=int(time.time());cfg=config();d=response([100])
    ingest_history(db,cfg,1,d,now)
    monkeypatch.setattr('wowquant.history.universe',lambda *a:{1:['owned']})
    monkeypatch.setattr(Client,'get',lambda *a:pytest.fail('cache hit must not use network'))
    assert refresh(db,cfg)['status']=='cached'


def test_transient_failure_keeps_existing_history_and_backs_off(db,monkeypatch):
    import time
    cfg=config();now=int(time.time())
    ingest_history(db,cfg,1,response([100,110]),now-DAY)
    monkeypatch.setattr('wowquant.history.universe',lambda *a:{1:['owned']})
    def fail(*a):raise OSError('offline')
    monkeypatch.setattr(Client,'get',fail)
    r=refresh(db,cfg)
    assert r['status']=='error' and r['added']==0
    assert db.execute('SELECT count(*) FROM history_points').fetchone()[0]==2
    assert refresh(db,cfg)['status']=='backoff'


def test_rate_limit_respects_retry_after_without_sleeping_worker(db,monkeypatch):
    import time
    from wowquant.store import getmeta
    now=int(time.time());cfg=config()
    monkeypatch.setattr('wowquant.history.universe',lambda *a:{1:['owned']})
    def limited(*a):raise RateLimited(7200)
    monkeypatch.setattr(Client,'get',limited)
    assert refresh(db,cfg)['status']=='error'
    assert getmeta(db,'history_retry_after')>=now+7200
    assert refresh(db,cfg)['status']=='backoff'


def test_universe_includes_held_stock_and_all_known_recipe_inputs(db):
    cfg=config();a={'crafts':{'10':{'99':{'known':{'Steve':True},'reagents':{'1':{'itemID':20,'count':2}}}}}}
    db.execute('INSERT INTO personal VALUES (?,?,?,?)',('account',100,100,jdump(a)))
    assert universe(db,cfg,100)=={10:['known recipe'],20:['known reagent']}


def test_unknown_equipment_recipe_panel_is_bounded_ranked_and_not_production(db):
    cfg=config()
    cfg["history_acquisition_universe_limit"]=1
    items=[
        (10,"High edge unknown armor",1,0,4,0,1,0),
        (11,"Lower edge unknown armor",1,0,4,0,1,0),
        (12,"Unknown consumable",1,0,0,0,20,0),
        (20,"Research reagent",1,0,7,0,20,0),
        (30,"Known armor",1,0,4,0,1,0),
        (40,"Known reagent",1,0,7,0,20,0),
    ]
    db.executemany("INSERT INTO items VALUES (?,?,?,?,?,?,?,?)",items)
    db.execute("INSERT INTO snapshots VALUES (?,?,?,?,?)",(111,90,90,1,"x"))
    def quote(price,quantity=20,rate=50,daily=10):
        return jdump({
            "min_buyout":price,"quantity":quantity,"auctions":quantity,
            "market_value":price,"normal_7d":price,
            "sold_per_day_7d":daily,"sales_days_7d":7,
            "sell_rate_7d":rate,
        })
    db.executemany("INSERT INTO prices VALUES (?,?,?,?)",[
        (111,90,10,quote(1000)),
        (111,90,11,quote(900,rate=10)),
        # A non-equipment recipe has better displayed economics but remains
        # outside the acquisition collection panel so it cannot appear as a
        # newly discovered ordinary flip.
        (111,90,12,quote(10000,quantity=1,rate=100,daily=100)),
        (111,90,20,quote(100,quantity=20,rate=0,daily=0)),
        (111,90,30,quote(500,quantity=1,rate=0,daily=0)),
        (111,90,40,quote(50,quantity=20,rate=0,daily=0)),
    ])
    def recipe(known,reagent,profession="Blacksmithing"):
        return {
            "known":{"Steve":known},"qtyMin":1,"prof":profession,
            "reagents":{"1":{"itemID":reagent,"count":2}},
        }
    account={"crafts":{
        "10":{"100":recipe(False,20)},
        "11":{"101":recipe(False,20)},
        "12":{"102":recipe(False,20,"Cooking")},
        "30":{"103":recipe(True,40)},
    }}
    db.execute("INSERT INTO personal VALUES (?,?,?,?)",
               ("account",90,90,jdump(account)))

    panel=acquisition_research_panel(account,item_map(db),{
        row["item"]:json.loads(row["payload"])
        for row in db.execute("SELECT item,payload FROM prices")
    },cfg,100)
    assert [(row.item,row.key) for row in panel]==[(10,"100")]
    wanted=universe(db,cfg,100)
    assert wanted[10]==["acquisition recipe research"]
    assert "acquisition reagent research" in wanted[20]
    assert 11 not in wanted and 12 not in wanted
    # Collection eligibility does not change the character's recipe flags or
    # admit the unknown equipment output to the production catalog.
    production={(row.item,row.key) for row in catalog(db,cfg)}
    assert (30,"103") in production
    assert not any(item in (10,11,12) for item,_ in production)


def test_unknown_equipment_panel_prioritizes_positive_alpha_funding_turnover():
    cfg=config()
    cfg["history_acquisition_universe_limit"]=1
    infos={
        10:{"name":"High-profit slow armor","class":4,"bind_type":0,"vendor":0},
        11:{"name":"Low-margin fast armor","class":4,"bind_type":0,"vendor":0},
        20:{"name":"Shared reagent","class":7,"bind_type":0,"vendor":0},
    }
    recipe=lambda: {
        "known":{"Steve":False},"qtyMin":1,"prof":"Blacksmithing",
        "reagents":{"1":{"itemID":20,"count":1}},
    }
    account={"crafts":{"10":{"100":recipe()},"11":{"101":recipe()}}}

    def quote(price,quantity,rate,daily):
        return {
            "min_buyout":price,"quantity":quantity,"auctions":quantity,
            "market_value":price,"normal_7d":price,
            "sold_per_day_7d":daily,"sales_days_7d":7,
            "sell_rate_7d":rate,
        }

    prices={
        # One expected batch has much more profit but only one batch of
        # expected funding throughput.
        10:quote(1100,1,100,1),
        # A one-copper positive margin across 100 expected batches carries
        # about 100x the funding turnover and therefore has more information
        # value for the turnover mandate.
        11:quote(107,100,100,100),
        20:quote(100,1000,0,0),
    }

    panel=acquisition_research_panel(
        account,infos,prices,cfg,100,equity_copper=10_000
    )
    assert [(row.item,row.key) for row in panel]==[(11,"101")]


def test_paired_feed_holdovers_are_bounded_causal_and_expiring(db):
    cfg=config()
    cfg.update(
        paired_feed_completion_limit=2,
        paired_feed_completion_expiry_hours=24,
    )
    now=100*DAY
    db.execute(
        "INSERT INTO snapshots VALUES (?,?,?,?,?)",
        (cfg["house"],now-10,now-10,1,"prices"),
    )

    def quote(price,daily):
        return jdump({
            "min_buyout":price,"quantity":100,"auctions":100,
            "market_value":price,"normal_7d":price,"normal_30d":price,
            "sold_per_day_7d":daily,"sales_days_7d":7,
            "sell_rate_7d":100,
        })

    db.executemany("INSERT INTO prices VALUES (?,?,?,?)",[
        (cfg["house"],now-10,1,quote(1000,100)),
        (cfg["house"],now-10,2,quote(100,1)),
        (cfg["house"],now-10,3,quote(900,100)),
        (cfg["house"],now-10,4,quote(800,100)),
        (cfg["house"],now-10,5,quote(700,100)),
        (cfg["house"],now-10,6,quote(600,100)),
        (cfg["house"],now-10,7,quote(500,100)),
        (cfg["house"],now-10,8,quote(400,100)),
    ])

    def request(provider,item,stamp,status="ok"):
        db.execute(
            """INSERT INTO history_requests
               (provider,region,house,item,fetched_at,url,status)
               VALUES (?,?,?,?,?,?,?)""",
            (provider,"us",cfg["house"],item,stamp,"fixture",status),
        )

    flow="auctionhouse-tk-hourly"
    hour=3600
    for item in (1,2,3,4,7):
        request(PROVIDER,item,now-hour)
    request(PROVIDER,5,now-25*hour)  # expired source nomination
    request(PROVIDER,6,now+hour)     # future source cannot leak backward
    request(flow,4,now-hour)         # already paired
    request(flow,7,now-30*60,"error")  # target retry cadence still binds

    assert paired_feed_completion_holdovers(
        db,cfg,now,source_provider=PROVIDER,target_provider=flow,
        current_items={3},target_retry_seconds=hour,
    )==[1,2]

    # The same scheduler is symmetric: a FLOW-first item can retain a bounded
    # Forever-AH counterpart slot without becoming a universe member.
    request(flow,8,now-hour)
    assert paired_feed_completion_holdovers(
        db,{**cfg,"paired_feed_completion_limit":1},now,
        source_provider=flow,target_provider=PROVIDER,
        current_items={1,2,3,4,5,6,7},target_retry_seconds=hour,
    )==[8]
