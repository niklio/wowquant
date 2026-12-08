import wowquant.capacity as capacity
from wowquant.capacity import (
    Supply, capacity_report, impact_frontier, replay, sale_terms,
    sale_terms_diagnostic,
)
from wowquant.store import config
from wowquant.tape import HOUR, Quote, Tape


def test_merchant_sale_terms_use_absolute_independent_flow_bounds():
    cfg=config()
    hour=100
    item=999000
    rows={h:Quote(h*HOUR+60,100,101,1000,100,10,100)
          for h in range(hour-72,hour+1)}
    stamp=rows[hour].ts
    tape=Tape({item:rows},sales={(item,hour):(stamp,stamp,(.8,150))})
    terms=sale_terms(tape,Supply(item,25,1,"merchant","test"),hour,cfg)

    assert terms["confirmed_daily"]==240
    assert terms["sales"]==(.8,150)
    assert terms["capacity"]==150


def test_merchant_sale_diagnostic_explains_incomplete_flow_and_spread():
    cfg=config()
    hour=100
    item=999010
    rows={h:Quote(h*HOUR+60,29,30,100,10,1,29)
          for h in range(hour-4,hour+1)}
    tape=Tape({item:rows})

    diagnostic=sale_terms_diagnostic(
        tape,Supply(item,25,1,"merchant","test"),hour,cfg,hour*HOUR+60
    )

    assert diagnostic["terms"] is None
    assert diagnostic["window_coverage"][-1]==4
    assert diagnostic["current_fee_net_gain_per_unit"]==1
    assert any("required intervals" in reason for reason in diagnostic["reasons"])
    assert any("10% merchant-resale hurdle" in reason
               for reason in diagnostic["reasons"])


def test_merchant_replay_applies_retained_capacity_and_relative_queue_stress(monkeypatch):
    cfg=config()
    hour=100
    item=999001
    tape=Tape({item:{hour:Quote(hour*HOUR+60,100,101,100,10)}})
    offer=Supply(item,25,1,"merchant","test")
    monkeypatch.setattr(capacity,"sale_terms",
                        lambda *_args,**_kwargs:{"target":100,"capacity":10})
    queues=[]

    def clears(_tape,_item,_hour,_target,_duration,queue_multiple,post_ts=None,
               future_competition_multiple=0):
        queues.append((queue_multiple,future_competition_multiple))
        return []

    monkeypatch.setattr(capacity,"clear_events",clears)
    normal=replay(tape,offer,1,[hour],1000,cfg,
                  capacity_retention=.5,queue_multiple=1.5)
    stressed=replay(tape,offer,1,[hour],1000,cfg,True,
                    capacity_retention=.5,queue_multiple=1.5)

    assert normal["bought"]==stressed["bought"]==5
    assert queues==[(1.5,1.0),(3.0,2.0)]


def test_capacity_report_uses_and_exposes_session_microstructure(monkeypatch):
    cfg=config()
    hour=1000
    item=999002
    offer=Supply(item,25,1,"merchant","test")
    tape=Tape({item:{hour:Quote(hour*HOUR+60,100,101,100,10)}})
    profile={"status":"complete","regime":"block_concentrated",
             "capacity_retention":.4,"queue_multiple_floor":1.5}

    class Session:
        decision_time=hour*HOUR+60
        infos={item:{"name":"Test supply","vendor":1,"class":7,"subclass":8}}

        def __init__(self):
            self.cfg=cfg
            self.tape=tape
            self.hour=hour

        def microstructure(self,wanted):
            assert wanted==item
            return profile

    monkeypatch.setattr(capacity,"SUPPLIES",(offer,))
    monkeypatch.setattr(capacity,"BY_ITEM",{item:offer})
    monkeypatch.setattr(capacity,"sale_terms",
                        lambda *_args,**_kwargs:{"target":100,"capacity":10,
                                                "confirmed_daily":50,"sales":(.8,100)})
    calls=[]

    def fake_replay(*_args,stressed=False,capacity_retention=1.,queue_multiple=1.,
                    **_kwargs):
        stressed=bool(_args[6]) if len(_args)>6 else stressed
        calls.append((stressed,capacity_retention,queue_multiple))
        return {"net":_args[4],"filled":1,"bought":1,"remaining":0,
                "daily":[1],"mean_over_sd":None}

    monkeypatch.setattr(capacity,"replay",fake_replay)
    report=capacity_report(Session(),[],set(),0,0,1_000_000,[])
    row=report["rows"][0]

    assert row["unadjusted_capacity"]==10
    assert row["retained_capacity"]==4
    assert row["capacity"]==row["maximum"]==4
    assert row["capacity_method"]=="marginal price-compatible merchant-pack replay"
    assert [point["lot_units"] for point in row["impact_frontier"]]==[1,2,3,4]
    assert row["marginal_capacity_cutoff_units"] is None
    assert row["microstructure"]==profile
    assert row["capacity_retention"]==.4
    assert row["queue_multiple"]==1.5
    assert row["stress_queue_multiple"]==3.0
    assert len(calls)==16
    assert set(calls)=={(False,.4,1.5),(True,.4,1.5)}


def test_capacity_report_uses_residual_cash_once_and_keeps_zero_diagnostics(
        monkeypatch):
    cfg=config()
    cfg["existing_relist_reserve_gold"]=999
    cfg["cash_reserve_fraction"]=0
    hour=1000
    accepted=999020
    rejected=999021
    offers=(Supply(accepted,25,1,"merchant","accepted"),
            Supply(rejected,25,1,"merchant","rejected"))
    tape=Tape({
        accepted:{hour:Quote(hour*HOUR+60,100,101,100,10)},
        rejected:{hour:Quote(hour*HOUR+60,20,21,100,10)},
    })
    profile={"status":"complete","regime":"test",
             "capacity_retention":1.,"queue_multiple_floor":1.}

    class Session:
        decision_time=hour*HOUR+60
        infos={
            accepted:{"name":"Accepted","vendor":1,"class":7,"subclass":8},
            rejected:{"name":"Rejected","vendor":1,"class":7,"subclass":8},
        }
        def __init__(self):
            self.cfg=cfg; self.tape=tape; self.hour=hour
        def microstructure(self,_item):
            return profile

    monkeypatch.setattr(capacity,"SUPPLIES",offers)
    monkeypatch.setattr(capacity,"BY_ITEM",{offer.item:offer for offer in offers})
    monkeypatch.setattr(
        capacity,"sale_terms",
        lambda _tape,offer,*_args,**_kwargs:
        ({"target":100,"capacity":1,"confirmed_daily":10,"sales":(.8,10)}
         if offer.item==accepted else None),
    )
    monkeypatch.setattr(capacity,"unit_deposit",lambda *_args:1)
    monkeypatch.setattr(
        capacity,"replay",
        lambda *_args,**_kwargs:{"net":10,"filled":1,"bought":1,
                                "remaining":0,"daily":[10],
                                "mean_over_sd":None},
    )

    report=capacity_report(Session(),[],set(),27,0,1_000_000,[])

    assert report["wallet_source"]=="post-production discretionary idle cash"
    assert report["wallet"]["budget"]==27
    assert report["wallet"]["funding"]==26
    assert report["wallet"]["planned_relist_reserve"]==1
    assert report["wallet"]["cash_required_with_relist_reserve"]==27
    assert len(report["wallet"]["plan"])==1
    assert len(report["diagnostics"])==2
    rejected_row=next(row for row in report["diagnostics"]
                      if row["item"]==rejected)
    assert rejected_row["research_status"]=="REJECTED"
    assert rejected_row["rejection_reasons"]
    assert report["official_turnover_inclusion"] is False
    assert report["full_fill_ceiling"]["official_turnover_inclusion"] is False


def test_merchant_impact_frontier_stops_before_nonpositive_marginal_pack(monkeypatch):
    cfg=config()
    offer=Supply(999003,25,1,"merchant","test")
    scores={1:10,2:18,3:24,4:23,5:40}

    def fake_replay(_tape,_offer,_vendor,_hours,budget,_cfg,stressed=False,
                    capacity_retention=1.,queue_multiple=1.,**_kwargs):
        lot=budget//(_offer.cost+1)
        return {"net":scores[lot],"filled":lot,"bought":lot,
                "remaining":0,"daily":[scores[lot]],"mean_over_sd":None}

    monkeypatch.setattr(capacity,"unit_deposit",lambda *_args:1)
    monkeypatch.setattr(capacity,"replay",fake_replay)
    selected,frontier,cutoff=impact_frontier(
        object(),offer,1,list(range(10)),5,cfg,
        capacity_retention=.6,queue_multiple=1.5,
    )

    assert selected[0]==3
    assert cutoff==4
    assert [point["lot_units"] for point in frontier]==[1,2,3,4]
    assert frontier[-1]["marginal_robust_total"]==-1
