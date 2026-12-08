import csv
import io
import json

from wowquant.exploration import (
    PROBE_STRATEGY,
    exploration_frontier,
    probe_lifecycle_evidence,
    public_probe_candidates,
    select_information_knapsack,
)
from wowquant.forecasts import Recipe
from wowquant.report import exploration_probe_csv, exploration_probe_section
from wowquant.store import config, connect, jdump
from wowquant.tape import HOUR, Quote, Tape


OUTPUT=900_002
INPUT=900_001


class ProbeSession:
    def __init__(self, confirmed=0, sales=(.5,4.0)):
        self.cfg=config()
        self.hour=100
        stamp=self.hour*HOUR+60
        self.tape=Tape({
            INPUT:{self.hour:Quote(stamp,40,50,100,10)},
            OUTPUT:{self.hour:Quote(stamp,500,520,100,10)},
        })
        self.decision_time=stamp+30
        self.specs=[Recipe(OUTPUT,"recipe-1",{INPUT:2},1,"test")]
        self.infos={
            INPUT:{"name":"Input","vendor":1},
            OUTPUT:{"name":"Output","vendor":50},
        }
        self._confirmed=confirmed
        self._sales=sales

    def past_windows(self,item):
        return [(day,self._confirmed) for day in range(5)]

    def market_sales(self,item):
        return self._sales


def _row(item,loss,value):
    return {
        "item":item,"recipe":f"r-{item}",
        "guaranteed_downside_copper":loss,
        "information_priority_score":value,
    }


def _book(db,cfg,now,item,tiers,identity):
    db.execute(
        "INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
        (identity,now-10,now-5,cfg["house"],item,"commodity",1,
         jdump({"tiers":{str(i+1):tier for i,tier in enumerate(tiers)}})),
    )


def test_exact_information_knapsack_uses_downside_not_nav_fraction():
    rows=[_row(1,6,9),_row(2,5,8),_row(3,5,8)]

    selected,summary=select_information_knapsack(rows,10)

    assert selected=={(2,"r-2"),(3,"r-3")}
    assert summary["selected_guaranteed_downside_copper"]==10
    assert summary["selected_information_priority_score"]==16
    assert summary["objective_is_alpha"] is False


def test_public_probe_requires_zero_confirmed_capacity_and_positive_economics():
    rows=public_probe_candidates(ProbeSession())

    assert len(rows)==1
    row=rows[0]
    assert row["strategy"]==PROBE_STRATEGY
    assert row["batches"]==1 and row["output_quantity"]==1
    assert row["confirmed_sure_units"]==0
    assert row["profiteer_is_capacity"] is False
    assert row["input_cost_copper"]==80
    assert row["full_sale_net_gain_copper"]==394
    assert row["guaranteed_downside_copper"]==60

    assert public_probe_candidates(ProbeSession(confirmed=1))==[]
    assert public_probe_candidates(ProbeSession(sales=(0,4)))==[]


def test_live_frontier_uses_exact_addon_books_and_expiry_salvage_downside(tmp_path):
    db=connect(tmp_path/"research.sqlite3")
    session=ProbeSession()
    cfg=session.cfg
    now=session.decision_time+30
    _book(db,cfg,now,OUTPUT,[
        {"price":500,"qty":2,"own":0},
    ],"out")
    _book(db,cfg,now,INPUT,[
        {"price":40,"qty":1,"own":0},
        {"price":60,"qty":3,"own":0},
    ],"in")

    result=exploration_frontier(
        session,{"robust_expected_new_pnl_gold":.02},db=db,now=now,
        balance_checks=(),wallet_cash_copper=1_000,holdings=(),
        production_plan=(),unresolved_outputs=(),scheduled_outputs=(),
    )

    assert result["experiments_not_alpha_claims"] is True
    assert "portfolio allocator" in result["excluded_from_production"]
    assert result["information_risk_budget_copper"]==200
    assert result["live_frontier_summary"]["selected"]==1
    assert result["live_frontier_summary"]["risk_budget_respected"] is True
    live=result["live_frontier"][0]
    assert live["input_cost_copper"]==100
    assert live["live_competing_ask_copper"]==500
    assert live["live_target_copper"]==499
    assert live["posting_deposit_copper"]==30
    assert live["npc_salvage_copper"]==50
    assert live["guaranteed_downside_copper"]==80
    assert live["execution_status"]=="READY_FOR_MANUAL_EXPERIMENT"


def test_live_probe_blocks_same_output_exposure_and_stale_wallet(tmp_path):
    db=connect(tmp_path/"research.sqlite3")
    session=ProbeSession()
    cfg=session.cfg
    now=session.decision_time+30
    _book(db,cfg,now,OUTPUT,[{"price":500,"qty":2,"own":0}],"out")
    _book(db,cfg,now,INPUT,[{"price":40,"qty":3,"own":0}],"in")

    result=exploration_frontier(
        session,{"robust_expected_new_pnl_gold":.02},db=db,now=now,
        balance_checks=("refresh wallet",),wallet_cash_copper=None,
        holdings=({"item":OUTPUT,"qty":1,"stale":False},),
    )

    live=result["live_frontier"][0]
    assert live["selected_for_manual_probe"] is False
    assert live["execution_status"]=="BLOCKED"
    assert "same output is already held or posted" in live["blockers"]
    assert result["live_frontier_summary"]["selected"]==0


def test_live_probe_blocks_own_output_visible_in_fresh_book(tmp_path):
    db=connect(tmp_path/"research.sqlite3")
    session=ProbeSession()
    cfg=session.cfg
    now=session.decision_time+30
    _book(db,cfg,now,OUTPUT,[
        {"price":450,"qty":1,"own":1},
        {"price":500,"qty":2,"own":0},
    ],"out")
    _book(db,cfg,now,INPUT,[{"price":40,"qty":3,"own":0}],"in")

    result=exploration_frontier(
        session,{"robust_expected_new_pnl_gold":.02},db=db,now=now,
        balance_checks=(),wallet_cash_copper=1_000,holdings=(),
    )

    live=result["live_frontier"][0]
    assert live["execution_status"]=="BLOCKED"
    assert "same output already appears in the fresh addon order book" in live["blockers"]


def test_logged_probe_actions_keep_same_item_events_explicitly_ambiguous(tmp_path):
    db=connect(tmp_path/"research.sqlite3")
    cfg=config()
    now=20_000
    db.execute(
        "INSERT INTO executions VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        ("execution",19_000,18_500,PROBE_STRATEGY,OUTPUT,"post",1,499,0,30,
         "one-lot information experiment"),
    )
    payload={
        "epoch":1,"seq":1,"at":19_500,"kind":"quantity_decrease",
        "character":"Steve","realm":"Icecrown","house":cfg["house"],
        "auctionID":77,"item":OUTPUT,"beforeQuantity":1,"afterQuantity":0,
        "units":1,"unitPrice":499,"market":"faction",
    }
    db.execute(
        """INSERT INTO personal_auction_events
           (id,event_ts,observed_at,epoch,seq,character,realm,house,kind,
            auction_id,item,quantity,unit_price,payload)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("event",19_500,19_600,1,1,"Steve","Icecrown",cfg["house"],
         "quantity_decrease",77,OUTPUT,0,499,jdump(payload)),
    )

    evidence=probe_lifecycle_evidence(db,cfg,OUTPUT,now)

    assert evidence["logged_actions"]==1
    assert evidence["personal_lifecycle_events"]==0
    assert evidence["matched_lifecycle_events"]==0
    assert evidence["quantity_decrease_units"]==0
    assert evidence["candidate_personal_lifecycle_events"]==1
    assert evidence["candidate_quantity_decrease_units"]==1
    assert evidence["matching_status"]=="ambiguous_without_logged_auction_id"
    assert evidence["validation_authorized"] is False


def test_probe_evidence_uses_latest_report_and_bounded_post_window(tmp_path):
    db=connect(tmp_path/"research-window.sqlite3")
    cfg=config()
    cfg["exploration_probe_evidence_window_hours"]=1
    now=30_000
    for ident,ts,report in (("old",10_000,9_000),("new",20_000,19_000)):
        db.execute(
            "INSERT INTO executions VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (ident,ts,report,PROBE_STRATEGY,OUTPUT,"post",1,499,0,30,"probe"),
        )
    for ident,event_ts in (("before_latest",15_000),("inside",20_100),
                           ("after_window",24_000)):
        payload={
            "kind":"quantity_decrease","units":1,"item":OUTPUT,
            "unitPrice":499,
        }
        db.execute(
            """INSERT INTO personal_auction_events
               (id,event_ts,observed_at,epoch,seq,character,realm,house,kind,
                auction_id,item,quantity,unit_price,payload)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (ident,event_ts,event_ts+1,1,1,"Steve","Icecrown",cfg["house"],
             "quantity_decrease",77,OUTPUT,0,499,jdump(payload)),
        )

    evidence=probe_lifecycle_evidence(db,cfg,OUTPUT,now)

    assert evidence["report_timestamps"]==[19_000]
    assert evidence["first_logged_action_at"]==20_000
    assert evidence["evidence_window_ends_at"]==23_600
    assert evidence["candidate_personal_lifecycle_events"]==1


def test_probe_report_and_csv_are_explicitly_outside_production():
    row={
        "strategy":PROBE_STRATEGY,"research_only":True,"alpha_claim":False,
        "item":OUTPUT,"name":"Output","recipe":"recipe-1","batches":1,
        "output_quantity":1,"listing_hours":24,"ingredients":[],
        "profiteer_sell_rate":.5,"profiteer_units_per_day":4,
        "complete_confirmed_days":5,"confirmed_sure_units":0,
        "funding_required_copper":110,"full_sale_net_gain_copper":374,
        "guaranteed_downside_copper":80,
        "selected_for_manual_probe":True,
        "execution_status":"READY_FOR_MANUAL_EXPERIMENT","blockers":[],
        "lifecycle_evidence":{"status":"collecting","logged_actions":1,
                              "personal_lifecycle_events":2},
    }
    result={"exploration_probes":{
        "information_risk_budget_copper":200,
        "unique_output_candidates":1,
        "public_frontier":[{**row,"selected_public_research_frontier":True}],
        "public_frontier_summary":{"selected_guaranteed_downside_copper":80},
        "live_frontier":[row],
        "live_frontier_summary":{
            "status":"ready_for_manual_experiment","selected":1,
            "selected_funding_copper":110,
            "selected_guaranteed_downside_copper":80,"global_blockers":[],
        },
    }}

    body="\n".join(exploration_probe_section(result))
    exported=list(csv.DictReader(io.StringIO(exploration_probe_csv(result))))

    assert "information experiments, not alpha claims or production trades" in body
    assert "excluded from the production forecast family and FDR" in body
    assert len(exported)==1
    assert exported[0]["frontier"]=="live_exact"
    assert exported[0]["production_plan_member"]=="False"
    assert exported[0]["alpha_claim"]=="False"
    assert exported[0]["execution_status"]=="READY_FOR_MANUAL_EXPERIMENT"
