import csv
import io
import json
import time

import pytest

from wowquant.report import (
    vendor_arbitrage_public_scan_csv,
    vendor_arbitrage_section,
    vendor_arbitrage_turnover_target_csv,
)
from wowquant.history import universe
from wowquant.store import connect, jdump
from wowquant.tape import Quote, Tape, book_refresh_universe
from wowquant.vendor_arbitrage import (
    _live_minimum_action_subset,
    _sequence,
    live_execution_checklist,
    live_turnover_target_plan,
    official_portfolio_integration,
    operational_gate,
    public_auction_atom_diagnostic,
    public_book_upper_bound,
    public_turnover_target_diagnostic,
    turnover_target_context,
    vendor_price,
)


def info(item=1, **changes):
    row={
        "item":item,"name":f"Item {item}","vendor":10,"class":7,
        "subclass":0,"stack":20,"bind_type":0,
    }
    row.update(changes)
    return row


def cfg(**changes):
    row={
        "house":111,"max_depth_age_minutes":15,"max_feed_age_hours":2,
        "vendor_arbitrage_public_book_max_age_minutes":120,
        "vendor_arbitrage_operations_max_age_hours":24,
        "inventory_exclusions":[],"vendor_arbitrage_exclusions":[],
        "vendor_arbitrage_operations":{"verified":False},
    }
    row.update(changes)
    return row


def test_exact_public_full_book_and_sequential_cash_recycling():
    ts=9_900
    hour=ts//3600
    quote=Quote(ts,5,9,2,2)
    tape=Tape(
        {1:{hour:quote}},overview_hours={hour},
        levels={(1,ts):[(9_950,[[5,1,1],[9,1,1]])]},
    )

    result=public_book_upper_bound(tape,{1:info()},hour,10_000,5,cfg())

    upper=result["book_upper_bound"]
    sequence=result["cash_constrained_sequence"]
    assert result["opportunity_items"]==1
    assert result["minimum_starting_cash_for_full_sweep_copper"]==5
    assert upper["gross_purchase_turnover_copper"]==14
    assert upper["vendor_proceeds_copper"]==20
    assert upper["deterministic_gross_profit_copper"]==6
    assert sequence["units"]==2
    assert sequence["gross_purchase_turnover_copper"]>sequence["starting_cash_copper"]
    assert sequence["ending_cash_copper"]==11
    assert sequence["ah_fee_copper"]==sequence["deposit_copper"]==0


def test_public_bound_rejects_incomplete_future_and_stale_books():
    ts=9_900
    hour=ts//3600
    quote=Quote(ts,5,9,3,3)
    infos={1:info()}

    incomplete=Tape(
        {1:{hour:quote}},overview_hours={hour},
        levels={(1,ts):[(9_950,[[5,1,1],[9,1,1]])]},
    )
    assert not public_book_upper_bound(
        incomplete,infos,hour,10_000,100,cfg()
    )["tiers"]

    future=Tape(
        {1:{hour:quote}},overview_hours={hour},
        levels={(1,ts):[(10_001,[[5,1,1],[9,2,1]])]},
    )
    assert not public_book_upper_bound(
        future,infos,hour,10_000,100,cfg()
    )["tiers"]

    stale=Tape(
        {1:{hour:quote}},overview_hours={hour},
        levels={(1,ts):[(9_950,[[5,1,1],[9,2,1]])]},
    )
    assert not public_book_upper_bound(
        stale,infos,hour,20_000,100,
        cfg(vendor_arbitrage_public_book_max_age_minutes=1),
    )["tiers"]


def test_strict_vendor_price_and_unsafe_items_are_excluded():
    assert vendor_price(info(vendor=0),cfg()) is None
    assert vendor_price(info(bind_type=1),cfg()) is None
    assert vendor_price(info(bind_type=4),cfg()) is None
    assert vendor_price(info(bind_type=5),cfg()) is None
    assert vendor_price(info(**{"class":12}),cfg()) is None
    assert vendor_price(info(),cfg(vendor_arbitrage_exclusions=[1])) is None

    ts=9_900
    hour=ts//3600
    quote=Quote(ts,9,10,2,2)
    tape=Tape(
        {1:{hour:quote}},overview_hours={hour},
        levels={(1,ts):[(9_950,[[9,1,1],[10,1,1]])]},
    )
    result=public_book_upper_bound(tape,{1:info()},hour,10_000,100,cfg())
    assert result["book_upper_bound"]["units"]==1
    assert result["book_upper_bound"]["deterministic_gross_profit_copper"]==1


def test_live_book_excludes_owned_bid_only_and_nonprofitable_units(tmp_path):
    db=connect(tmp_path/"research.sqlite3")
    now=10_000
    payload={
        "ts":9_950,"market":"faction","house":111,"item":1,
        "kind":"commodity","complete":True,"ownershipSafe":True,
        "tiers":{
            "1":{"price":4,"qty":5,"own":5,"unbuyable":True,
                 "ownershipSafe":True},
            "2":{"price":5,"qty":3,"own":0,"unbuyable":False,
                 "ownershipSafe":True},
            "3":{"price":6,"qty":4,"own":0,"bidOnly":True,
                 "unbuyable":False,"ownershipSafe":True},
            "4":{"price":10,"qty":7,"own":0,"unbuyable":False,
                 "ownershipSafe":True},
        },
    }
    with db:
        db.execute(
            "INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
            ("book",9_950,9_960,111,1,"commodity",1,jdump(payload)),
        )
    result=live_execution_checklist(
        db,cfg(),{1:info()},[1],now,5,10_000,()
    )
    sequence=result["sequence"]
    assert sequence["units"]==3
    assert sequence["gross_purchase_turnover_copper"]==15
    assert sequence["vendor_proceeds_copper"]==30
    assert sequence["deterministic_gross_profit_copper"]==15
    assert sequence["ah_fee_copper"]==sequence["deposit_copper"]==0
    assert result["execution_status"]=="BLOCKED"
    assert result["operational_throughput"]["daily_turnover_copper"] is None


def test_malformed_or_variant_item_book_fails_closed(tmp_path):
    db=connect(tmp_path/"research.sqlite3")
    now=10_000
    malformed={
        "ts":9_950,"market":"faction","house":111,"item":1,
        "kind":"item","variant":False,"complete":True,"ownershipSafe":True,
        "itemKey":{"itemID":1,"itemSuffix":0},
        "tiers":{"1":{"price":5,"qty":1,"own":0,"auctionID":7,
                            "auctionCount":1,"indivisible":True,
                            "ownershipSafe":True,"unbuyable":False}},
    }
    variant={
        **malformed,"item":2,"variant":True,
        "itemKey":{"itemID":2,"itemSuffix":8},
        "tiers":{"1":{"price":5,"qty":1,"own":0,"auctionID":8,
                       "auctionCount":1,"indivisible":True,
                       "ownershipSafe":True,"unbuyable":False,
                       "link":"|Hitem:2:8|h[x]|h"}},
    }
    with db:
        db.execute(
            "INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
            ("bad",9_950,9_960,111,1,"item",1,jdump(malformed)),
        )
        db.execute(
            "INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
            ("variant",9_950,9_960,111,2,"item",1,jdump(variant)),
        )
    result=live_execution_checklist(
        db,cfg(),{1:info(),2:info(2)},[1,2],now,100,10_000,()
    )
    assert not result["tiers"]
    assert result["execution_status"]=="BLOCKED"
    assert result["rejected_books"]==[
        {"item":1,"reason":"malformed live tier; entire item failed closed"}
    ]


def test_operational_gate_requires_five_measured_cycles_and_observed_turnover():
    profile={
        "verified":True,"buyer_mail_p75_minutes":2.5,
        "ah_vendor_service_p75_minutes":7.5,"matched_cycles":5,
        "observed_daily_turnover_copper":30_000,"as_of":9_900,
    }
    result=operational_gate(
        cfg(vendor_arbitrage_operations=profile),100_000,10_000
    )
    assert result["verified"] is True
    assert result["daily_turnover_copper"]==30_000
    assert result["daily_equity_turnover_fraction"]==pytest.approx(.3)
    profile["matched_cycles"]=4
    assert operational_gate(
        cfg(vendor_arbitrage_operations=profile),100_000,10_000
    )["daily_turnover_copper"] is None


def test_operational_gate_rejects_future_and_stale_measurements():
    profile={
        "verified":True,"buyer_mail_p75_minutes":2.5,
        "ah_vendor_service_p75_minutes":7.5,"matched_cycles":5,
        "observed_daily_turnover_copper":30_000,"as_of":10_001,
    }
    future=operational_gate(
        cfg(vendor_arbitrage_operations=profile),100_000,10_000
    )
    assert future["verified"] is False
    assert "future-dated or stale" in " ".join(future["blockers"])

    profile["as_of"]=9_000
    stale=operational_gate(
        cfg(vendor_arbitrage_operations=profile,
            vendor_arbitrage_operations_max_age_hours=.25),
        100_000,10_000,
    )
    assert stale["verified"] is False
    assert stale["daily_turnover_copper"] is None


def test_live_item_auction_is_indivisible_and_grouped_remainder_is_blocked(tmp_path):
    db=connect(tmp_path/"research.sqlite3")
    now=10_000
    payload={
        "ts":9_950,"market":"faction","house":111,"item":1,
        "kind":"item","variant":False,"complete":True,"ownershipSafe":True,
        "unresolvedGroupedItemQuantity":2,
        "itemKey":{"itemID":1,"itemSuffix":0},
        "tiers":{"1":{
            "price":5,"qty":1,"own":0,"auctionID":7,"auctionCount":1,
            "indivisible":True,"ownershipSafe":True,"unbuyable":False,
            "groupedResult":True,"unresolvedQuantity":2,
            "link":"|Hitem:1:0|h[x]|h",
        }},
    }
    with db:
        db.execute(
            "INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
            ("grouped",9_950,9_960,111,1,"item",1,jdump(payload)),
        )
    result=live_execution_checklist(
        db,cfg(),{1:info()},[1],now,5,10_000,()
    )
    assert result["sequence"]["units"]==1
    assert result["sequence"]["auction_count"]==1
    assert result["tiers"][0]["auction_id"]==7
    assert result["rejected_books"]==[{
        "item":1,"quantity":2,
        "reason":(
            "grouped item result exposes only one identified auction; "
            "unresolved remainder blocked pending a fresh scan"
        ),
    }]

    # A real stack is also one atomic auction: five copper cannot fund a
    # three-unit stack at five copper each.
    payload["unresolvedGroupedItemQuantity"]=0
    payload["tiers"]["1"].update(
        qty=3,groupedResult=False,unresolvedQuantity=0
    )
    with db:
        db.execute("DELETE FROM depth")
        db.execute(
            "INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
            ("stack",9_950,9_960,111,1,"item",1,jdump(payload)),
        )
    too_little=live_execution_checklist(
        db,cfg(),{1:info()},[1],now,5,10_000,()
    )
    assert too_little["sequence"]["units"]==0
    funded=live_execution_checklist(
        db,cfg(),{1:info()},[1],now,15,10_000,()
    )
    assert funded["sequence"]["units"]==3
    assert funded["sequence"]["gross_purchase_turnover_copper"]==15


def test_vendor_collection_priority_precedes_liquid_research(tmp_path):
    db=connect(tmp_path/"research.sqlite3")
    wanted={
        10:["owned"],20:["vendor arbitrage"],30:["liquid discounted flip"],
        40:["liquid reserve research"],
    }
    assert book_refresh_universe(
        db,{"house":111,"book_refresh_universe_limit":3},wanted,1_000
    )==[10,20,30]


def test_universe_nominates_equipment_from_overview_without_sizing(monkeypatch):
    equipment=info(**{"class":4,"vendor":100})
    price={
        "min_buyout":50,"quantity":500,"auctions":500,
        "sold_per_day_7d":0,"sales_days_7d":0,"sell_rate_7d":-1,
    }
    monkeypatch.setattr("wowquant.history.saved",lambda db:{})
    monkeypatch.setattr("wowquant.history.item_map",lambda db:{1:equipment})
    monkeypatch.setattr("wowquant.history.market",lambda db,house,now:(now,{1:price}))
    monkeypatch.setattr(
        "wowquant.history.acquisition_research_panel",lambda *args:[]
    )
    result=universe(
        object(),{
            "house":111,"character":"Steve-?","faction":"Horde",
            "strategies":[],"vendor_arbitrage_enabled":True,
            "vendor_arbitrage_universe_limit":10,"max_input_market_share":.01,
            "inventory_exclusions":[],"vendor_arbitrage_exclusions":[],
        },10_000,
    )
    assert result=={1:["vendor arbitrage"]}


def test_report_labels_upper_bound_and_operational_null():
    empty={
        "units":0,"gross_purchase_turnover_copper":0,
        "vendor_proceeds_copper":0,"deterministic_gross_profit_copper":0,
        "starting_cash_copper":0,
    }
    result={"vendor_arbitrage":{
        "market_book_upper_bound":{
            "book_upper_bound":empty,"cash_constrained_sequence":empty,
            "opportunity_items":0,"minimum_starting_cash_for_full_sweep_copper":0,
            "rows":[],
        },
        "live_execution_checklist":{
            "execution_status":"BLOCKED","opportunity_items":0,"rows":[],
            "sequence":empty,"blockers":["measure the cycle"],
            "operational_throughput":{"verified":False},
        },
    }}
    rendered="\n".join(vendor_arbitrage_section(result,lambda _:"time"))
    assert "market-book upper bound" in rendered.lower()
    assert "Operational daily turnover: **unavailable**" in rendered
    assert "zero** to official deployment, turnover, modeled Sharpe" in rendered


def test_public_scan_queue_ranks_click_edge_separately_from_turnover():
    rows=[
        {
            "item":1,"name":"Large aggregate","quantity":100,
            "auction_count":10,"minimum_ask_copper":90,
            "maximum_ask_copper":100,"vendor_price_copper":110,
            "purchase_cost_copper":10_000,"vendor_proceeds_copper":11_000,
            "gross_profit_copper":1_000,"book_ts":100,"observed_at":101,
        },
        {
            "item":2,"name":"Best click","quantity":10,
            "auction_count":2,"minimum_ask_copper":90,
            "maximum_ask_copper":100,"vendor_price_copper":150,
            "purchase_cost_copper":1_000,"vendor_proceeds_copper":1_500,
            "gross_profit_copper":500,"book_ts":100,"observed_at":102,
        },
        {
            "item":3,"name":"Second click","quantity":6,
            "auction_count":1,"minimum_ask_copper":60,
            "maximum_ask_copper":60,"vendor_price_copper":100,
            "purchase_cost_copper":360,"vendor_proceeds_copper":600,
            "gross_profit_copper":240,"book_ts":100,"observed_at":103,
        },
    ]
    result={"vendor_arbitrage":{"market_book_upper_bound":{"rows":rows}}}

    queue=list(csv.DictReader(io.StringIO(
        vendor_arbitrage_public_scan_csv(result)
    )))

    assert [int(row["item"]) for row in queue]==[2,3,1]
    assert [int(row["manual_capture_rank"]) for row in queue]==[1,2,3]
    assert [int(row["aggregate_turnover_rank"]) for row in queue]==[2,3,1]
    assert float(queue[0]["profit_per_auction_copper"])==250
    assert float(queue[0]["roi"])==.5
    assert all(
        row["classification"]=="NON_EXECUTABLE_PUBLIC_SCAN"
        and row["execution_status"]=="NON_EXECUTABLE_PUBLIC_SCAN"
        and row["official_metrics_inclusion"]=="False"
        for row in queue
    )


def test_report_explains_public_scan_is_collection_only():
    empty={
        "units":1,"gross_purchase_turnover_copper":100,
        "vendor_proceeds_copper":110,"deterministic_gross_profit_copper":10,
        "starting_cash_copper":100,
    }
    row={
        "item":1,"name":"Candidate","quantity":1,"auction_count":1,
        "minimum_ask_copper":100,"maximum_ask_copper":100,
        "vendor_price_copper":110,"purchase_cost_copper":100,
        "vendor_proceeds_copper":110,"gross_profit_copper":10,
        "book_ts":100,"observed_at":101,
    }
    result={"vendor_arbitrage":{
        "market_book_upper_bound":{
            "book_upper_bound":empty,"cash_constrained_sequence":empty,
            "opportunity_items":1,"minimum_starting_cash_for_full_sweep_copper":100,
            "rows":[row],
        },
        "live_execution_checklist":{
            "execution_status":"BLOCKED","opportunity_items":0,"rows":[],
            "sequence":empty,"blockers":[],
            "operational_throughput":{"verified":False},
        },
    }}

    rendered="\n".join(vendor_arbitrage_section(result,lambda _:"time"))

    assert "NON_EXECUTABLE_PUBLIC_SCAN" in rendered
    assert "own- or same-account-auction safety" in rendered
    assert "item/variant identity" in rendered
    assert "unique auction IDs" in rendered
    assert "stack indivisibility" in rendered
    assert "daily purchase→mail→vendor service rate" in rendered
    assert "Neither rank enters the live checklist or official turnover" in rendered


def target_tier(item,price,quantity,vendor,auctions=1,**changes):
    row={
        "source":"test","item":item,"name":f"Item {item}","kind":"item",
        "vendor_price_copper":vendor,"unit_price_copper":price,
        "quantity":quantity,"auction_count":auctions,"auction_id":item,
        "book_ts":100,"observed_at":101,"ownership_verified":True,
        "buyout_verified":True,"indivisible":True,
    }
    row.update(changes)
    return row


def test_turnover_target_bridges_only_official_production_turnover():
    target=turnover_target_context(10_001,12_345,3)

    assert target["total_target_turnover_copper"]==30_003
    assert target["remaining_vendor_turnover_copper"]==17_658
    assert target["vendor_turnover_official_metrics_inclusion"] is False


def test_live_target_minimizes_actions_with_exact_cash_recycling():
    # The 120c stack is initially unaffordable. Buying and immediately
    # vendoring the 100c auction raises cash to 130c and unlocks it.
    tiers=[
        target_tier(1,60,2,100),
        target_tier(2,100,1,130),
        target_tier(3,10,1,11),
    ]
    target={"remaining_vendor_turnover_copper":220}

    plan=live_turnover_target_plan(tiers,100,target)

    assert plan["target_met_by_current_book"] is True
    assert plan["minimum_purchase_actions"]==2
    assert plan["minimum_purchase_actions_proven"] is True
    assert plan["gross_purchase_turnover_copper"]==220
    assert plan["deterministic_gross_profit_copper"]==110
    assert [row["item"] for row in plan["selected_tiers"]]==[2,1]
    assert plan["ending_cash_copper"]==210


def test_live_target_trims_divisible_commodity_without_adding_an_action():
    tiers=[target_tier(
        1,10,100,11,auctions=0,kind="commodity",auction_id=None,
        indivisible=False,
    )]

    plan=live_turnover_target_plan(
        tiers,10,{"remaining_vendor_turnover_copper":235}
    )

    assert plan["minimum_purchase_actions"]==1
    assert plan["purchase_actions"]==1
    assert plan["selected_tiers"][0]["quantity"]==24
    assert plan["gross_purchase_turnover_copper"]==240
    assert plan["ending_cash_copper"]==34


def test_public_target_minimizes_displayed_auctions_as_nonexecutable_blocks():
    tiers=[
        target_tier(1,100,100,110,auctions=10,kind="commodity",
                    auction_id=None,indivisible=False),
        target_tier(2,100,10,150,auctions=2,kind="commodity",
                    auction_id=None,indivisible=False),
        target_tier(3,60,6,100,auctions=1,kind="commodity",
                    auction_id=None,indivisible=False),
    ]

    diagnostic=public_turnover_target_diagnostic(
        tiers,100,{"remaining_vendor_turnover_copper":1_200}
    )

    assert diagnostic["classification"]==(
        "NON_EXECUTABLE_PUBLIC_TURNOVER_TARGET_DIAGNOSTIC"
    )
    assert diagnostic["execution_eligible"] is False
    assert diagnostic["official_metrics_inclusion"] is False
    assert diagnostic["target_met_by_displayed_book"] is True
    assert diagnostic["minimum_displayed_auction_count"]==3
    assert diagnostic["minimum_proven_for_whole_item_aggregate_blocks"] is True
    assert diagnostic["auction_level_minimum_unobservable"] is True
    assert diagnostic["gross_purchase_turnover_copper"]==1_360
    assert diagnostic["deterministic_gross_profit_copper"]==740
    assert {row["item"] for row in diagnostic["selected_item_blocks"]}=={2,3}


def test_public_atom_diagnostic_uses_exact_stacks_but_stays_nonexecutable(tmp_path):
    db=connect(tmp_path/"research.sqlite3")
    now=1000
    payload={
        "source":"forever_ah_current_auctions","item":1,"source_ts":990,
        "total_auctions":3,"total_quantity":6,
        "stack_partition_exact":True,"ownership_verified":False,
        "auction_ids_available":False,
        "rows":[
            {"quantity":2,"count":2,"buyout":100,"unit_buyout":50,
             "bid":None,"unit_bid":None,"time_left":"LONG"},
            {"quantity":2,"count":1,"buyout":120,"unit_buyout":60,
             "bid":None,"unit_bid":None,"time_left":"SHORT"},
        ],
    }
    db.execute(
        "INSERT INTO history_points VALUES (?,?,?,?,?,?,?,?,?)",
        ("forever-ah-auction-atoms","us",111,1,990,995,"digest",50,
         jdump(payload)),
    )

    diagnostic=public_auction_atom_diagnostic(
        db,cfg(),{1:info(vendor=100)},[1],now,100,
        {"remaining_vendor_turnover_copper":200},
    )

    assert diagnostic["feed_available"] is True
    assert diagnostic["target_met_by_anonymous_atom_book"] is True
    assert diagnostic["minimum_anonymous_auction_count"]==2
    assert diagnostic["minimum_anonymous_auction_count_proven"] is True
    assert diagnostic["gross_purchase_turnover_copper"]==220
    assert diagnostic["execution_status"]=="NON_EXECUTABLE"
    assert diagnostic["execution_eligible"] is False
    assert diagnostic["official_metrics_inclusion"] is False
    assert all(row["auction_id"] is None
               for row in diagnostic["selected_auction_atoms"])


def test_live_target_requires_book_and_observed_daily_capacity(tmp_path):
    db=connect(tmp_path/"research.sqlite3")
    now=10_000
    payload={
        "ts":9_950,"market":"faction","house":111,"item":1,
        "kind":"commodity","complete":True,"ownershipSafe":True,
        "tiers":{"1":{"price":5,"qty":100,"own":0,"unbuyable":False,
                        "ownershipSafe":True}},
    }
    with db:
        db.execute(
            "INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
            ("book",9_950,9_960,111,1,"commodity",1,jdump(payload)),
        )
    operations={
        "verified":True,"buyer_mail_p75_minutes":2,
        "ah_vendor_service_p75_minutes":5,"matched_cycles":5,
        "observed_daily_turnover_copper":500,"as_of":9_950,
    }

    result=live_execution_checklist(
        db,cfg(vendor_arbitrage_operations=operations),{1:info()},[1],now,
        5,10_000,(),{"remaining_vendor_turnover_copper":300},
    )

    plan=result["turnover_target_plan"]
    assert result["execution_status"]=="READY"
    assert plan["execution_status"]=="READY"
    assert plan["execution_eligible"] is True
    assert plan["minimum_purchase_actions"]==1
    assert plan["gross_purchase_turnover_copper"]==300
    assert plan["selected_tiers"][0]["quantity"]==60

    # A 303c bridge needs 61 indivisible copper units at 5c = 305c. Observed
    # capacity must cover the exact plan, not merely the nominal bridge.
    operations["observed_daily_turnover_copper"]=304
    overshoot=live_execution_checklist(
        db,cfg(vendor_arbitrage_operations=operations),{1:info()},[1],now,
        5,10_000,(),{"remaining_vendor_turnover_copper":303},
    )["turnover_target_plan"]
    assert overshoot["gross_purchase_turnover_copper"]==305
    assert overshoot["execution_status"]=="BLOCKED"
    assert overshoot["required_daily_operational_capacity_copper"]==305


def test_ready_live_target_uses_recycled_turnover_but_only_peak_deployment(tmp_path):
    db=connect(tmp_path/"research.sqlite3")
    now=10_000
    payload={
        "ts":9_950,"market":"faction","house":111,"item":1,
        "kind":"commodity","complete":True,"ownershipSafe":True,
        "tiers":{"1":{"price":5,"qty":100,"own":0,"unbuyable":False,
                        "ownershipSafe":True}},
    }
    db.execute(
        "INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
        ("book",9_950,9_960,111,1,"commodity",1,jdump(payload)),
    )
    operations={
        "verified":True,"buyer_mail_p75_minutes":2,
        "ah_vendor_service_p75_minutes":5,"matched_cycles":5,
        "observed_daily_turnover_copper":500,"as_of":9_950,
    }
    live=live_execution_checklist(
        db,cfg(vendor_arbitrage_operations=operations),{1:info()},[1],now,
        5,10_000,(),{"remaining_vendor_turnover_copper":300},
    )
    ordinary={
        "deployed_capital_gold":.4,"new_deployed_capital_gold":.2,
        "cash_required_gold":.2,"idle_cash_gold":.6,
        "cash_on_hand_after_deployment_gold":.6,
        "discretionary_idle_cash_gold":.5,
        "robust_expected_new_pnl_gold":.01,
        "daily_notional_turnover_gold":.5,
        "daily_capital_turnover_fraction":.5,
        "daily_capital_turnover_target":.53,
        "capital_utilization_target":.4,
        "total_book_sd_gold":.1,"total_book_cvar95_gold":.2,
        "daily_model_sharpe":.1,
    }

    combined,integration=official_portfolio_integration(
        ordinary,{"live_execution_checklist":live},10_000
    )

    assert integration["included"] is True
    assert integration["joint_reoptimization"] is False
    assert integration["official_turnover_copper"]==300
    assert integration["peak_simultaneous_cash_deployment_copper"]==5
    assert integration["deterministic_if_purchased_gross_pnl_copper"]==300
    assert combined["daily_notional_turnover_gold"]==pytest.approx(.53)
    assert combined["deployed_capital_gold"]==pytest.approx(.4005)
    assert combined["discretionary_idle_cash_gold"]==pytest.approx(.4995)
    assert combined["robust_expected_new_pnl_gold"]==pytest.approx(.04)
    assert combined["daily_model_sharpe"]==pytest.approx(.4)
    assert combined["total_book_cvar95_gold"]==pytest.approx(.17)
    assert combined["ordinary_only_metrics"]["deployed_capital_gold"]==.4


def test_blocked_vendor_target_is_identity_for_official_metrics():
    risk={"deployed_capital_gold":1.,"daily_notional_turnover_gold":2.}
    sleeve={"live_execution_checklist":{
        "execution_status":"BLOCKED","blockers":["refresh wallet"],
        "operational_throughput":{"verified":False,"matched_cycles":0},
        "turnover_target_plan":{"execution_status":"BLOCKED"},
    }}

    combined,integration=official_portfolio_integration(risk,sleeve,10_000)

    assert combined==risk
    assert integration["included"] is False
    assert integration["official_turnover_copper"]==0
    assert integration["peak_simultaneous_cash_deployment_copper"]==0


def test_turnover_target_csv_and_report_keep_public_rows_nonexecutable():
    target=turnover_target_context(1_000,1_000,3)
    public_plan=public_turnover_target_diagnostic(
        [target_tier(1,100,20,110,auctions=2,kind="commodity",
                     auction_id=None,indivisible=False)],
        100,target,
    )
    empty={
        "units":0,"gross_purchase_turnover_copper":0,
        "vendor_proceeds_copper":0,"deterministic_gross_profit_copper":0,
        "starting_cash_copper":100,
    }
    result={"vendor_arbitrage":{
        "turnover_target":target,
        "market_book_upper_bound":{
            "book_upper_bound":empty,"cash_constrained_sequence":empty,
            "opportunity_items":1,"minimum_starting_cash_for_full_sweep_copper":100,
            "rows":[],"turnover_target_diagnostic":public_plan,
        },
        "live_execution_checklist":{
            "execution_status":"BLOCKED","opportunity_items":0,"rows":[],
            "sequence":empty,"blockers":["no live book"],
            "operational_throughput":{"verified":False},
            "turnover_target_plan":{
                "classification":"LIVE_VERIFIED_MINIMUM_ACTION_TURNOVER_TARGET",
                "execution_status":"BLOCKED","selected_tiers":[],
                "minimum_purchase_actions":None,
                "gross_purchase_turnover_copper":0,
                "deterministic_gross_profit_copper":0,
            },
        },
    }}

    exported=list(csv.DictReader(io.StringIO(
        vendor_arbitrage_turnover_target_csv(result)
    )))
    rendered="\n".join(vendor_arbitrage_section(result,lambda _:"time"))

    assert len(exported)==1
    assert exported[0]["source"]=="public_aggregate_diagnostic"
    assert exported[0]["execution_status"]=="NON_EXECUTABLE"
    assert exported[0]["official_metrics_inclusion"]=="False"
    assert exported[0]["remaining_vendor_turnover_copper"]=="2000"
    assert "Daily NAV-turnover target bridge" in rendered
    assert "NON_EXECUTABLE_PUBLIC_TURNOVER_TARGET_DIAGNOSTIC" in rendered
    assert "zero to official turnover, deployment, P&L, Sharpe" in rendered


def test_minimum_action_search_budget_exhaustion_is_deterministic():
    # 25 cheap atoms (100c -> 105c, +5c edge) plus 5 expensive atoms
    # (200c -> 210c, +10c edge). Starting at 100c requires 20 cheap atoms
    # before any expensive atom becomes affordable, while lower_bound=21.
    tiers=[
        target_tier(1,100,1,105,auction_id=100+i) for i in range(25)
    ]+[
        target_tier(2,200,1,210,auction_id=200+i) for i in range(5)
    ]
    expected_capacity=_sequence(tiers,100)

    seq_node,min_node,proven_node=_live_minimum_action_subset(
        tiers,100,2_600,max_nodes=5,max_seconds=60.0,
    )
    assert min_node is None
    assert proven_node is False
    assert seq_node==expected_capacity

    seq_zero,min_zero,proven_zero=_live_minimum_action_subset(
        tiers,100,2_600,max_nodes=0,max_seconds=60.0,
    )
    assert min_zero is None
    assert proven_zero is False
    assert seq_zero==expected_capacity

    seq_time,min_time,proven_time=_live_minimum_action_subset(
        tiers,100,2_600,max_nodes=25_000,max_seconds=0.0,
    )
    assert min_time is None
    assert proven_time is False
    assert seq_time==expected_capacity


def test_minimum_action_search_handles_deep_recursion_with_exact_fallback():
    # 1,200 valid indivisible atoms (1c -> 2c) with required_turnover=1,100
    # exceeds Python's default recursion depth before node/time budgets fire.
    tiers=[
        target_tier(1,1,1,2,auction_id=10_000+i)
        for i in range(1_200)
    ]
    expected_capacity=_sequence(tiers,1)

    started=time.monotonic()
    seq,minimum_actions,proven=_live_minimum_action_subset(tiers,1,1_100)
    elapsed=time.monotonic()-started

    assert elapsed<2.0
    assert minimum_actions is None
    assert proven is False
    assert seq==expected_capacity
    assert seq["gross_purchase_turnover_copper"]==1_200
    assert seq["deterministic_gross_profit_copper"]==1_200
    assert seq["peak_simultaneous_cash_deployment_copper"]==1

    plan=live_turnover_target_plan(
        tiers,1,{"remaining_vendor_turnover_copper":1_100},
    )
    assert plan["target_met_by_current_book"] is True
    assert plan["exact_cash_recycling"] is True
    assert plan["minimum_purchase_actions"] is None
    assert plan["minimum_purchase_actions_proven"] is False
    assert plan["gross_purchase_turnover_copper"]==1_200
    assert plan["deterministic_gross_profit_copper"]==1_200
    assert plan["purchase_actions"]==1_200


def test_adversarial_production_scale_atom_book_stays_bounded(tmp_path):
    # Models the 885-atom multi-item public snapshot shape that caused
    # unbounded frozenset growth once starting cash unlocked the cheapest item.
    db=connect(tmp_path/"research.sqlite3")
    now=10_000
    specs=[
        (2865,577,570,362),
        (7285,588,580,173),
        (15269,3036,3028,81),
        (880,2692,2685,71),
        (15223,2376,2368,69),
        (15226,8755,8747,65),
        (15259,3306,3298,59),
        (5530,20000,17484,5),
    ]
    infos={}
    for item_id,vendor,price,count in specs:
        infos[item_id]=info(item=item_id,name=f"Atom {item_id}",vendor=vendor)
        payload={
            "source":"forever_ah_current_auctions","item":item_id,
            "source_ts":now-10,"total_auctions":count,"total_quantity":count,
            "stack_partition_exact":True,"ownership_verified":False,
            "auction_ids_available":False,
            "rows":[{
                "quantity":1,"count":count,"buyout":price,"unit_buyout":price,
                "bid":None,"unit_bid":None,"time_left":"LONG",
            }],
        }
        db.execute(
            "INSERT INTO history_points VALUES (?,?,?,?,?,?,?,?,?)",
            ("forever-ah-auction-atoms","us",111,item_id,now-10,now-5,
             f"digest-{item_id}",price,jdump(payload)),
        )

    started=time.monotonic()
    diagnostic=public_auction_atom_diagnostic(
        db,cfg(),infos,[item_id for item_id,_,_,_ in specs],now,600,
        {"remaining_vendor_turnover_copper":797_967},
    )
    elapsed=time.monotonic()-started

    assert elapsed<2.0
    assert diagnostic["sub_vendor_auction_atoms"]==885
    assert diagnostic["execution_status"]=="NON_EXECUTABLE"
    assert diagnostic["execution_eligible"] is False
    assert diagnostic["official_metrics_inclusion"] is False
    assert diagnostic["target_met_by_anonymous_atom_book"] is True
    assert diagnostic["exact_cash_recycling"] is True
    assert diagnostic["gross_purchase_turnover_copper"]>=797_967
    assert diagnostic["minimum_anonymous_auction_count"] is None
    assert diagnostic["minimum_anonymous_auction_count_proven"] is False
    assert all(row["auction_id"] is None
               for row in diagnostic["selected_auction_atoms"])


def test_live_target_budget_exhaustion_preserves_ready_and_accounting_gates(tmp_path):
    db=connect(tmp_path/"research.sqlite3")
    now=10_000
    cheap_tiers={
        str(i+1):{
            "price":100,"qty":1,"own":0,"unbuyable":False,
            "ownershipSafe":True,"auctionID":1_000+i,"auctionCount":1,
            "indivisible":True,"link":"|Hitem:1::::::::60:::::::|h[Cheap]|h",
        }
        for i in range(25)
    }
    expensive_tiers={
        str(i+1):{
            "price":200,"qty":1,"own":0,"unbuyable":False,
            "ownershipSafe":True,"auctionID":2_000+i,"auctionCount":1,
            "indivisible":True,"link":"|Hitem:2::::::::60:::::::|h[Exp]|h",
        }
        for i in range(5)
    }
    with db:
        for item_id,raw_tiers in ((1,cheap_tiers),(2,expensive_tiers)):
            payload={
                "ts":now-50,"market":"faction","house":111,"item":item_id,
                "kind":"item","complete":True,"ownershipSafe":True,
                "variant":False,"itemKey":{"itemID":item_id,"itemSuffix":0},
                "tiers":raw_tiers,
            }
            db.execute(
                "INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
                (f"book-{item_id}",now-50,now-40,111,item_id,"item",1,
                 jdump(payload)),
            )

    infos={1:info(item=1,vendor=105),2:info(item=2,vendor=210)}
    # 25*100 + 5*200 = 3500c exact fallback spend; profit = 25*5 + 5*10 = 175c.
    # Insufficient observed capacity must remain BLOCKED (fail closed).
    low_ops={
        "verified":True,"buyer_mail_p75_minutes":2,
        "ah_vendor_service_p75_minutes":5,"matched_cycles":5,
        "observed_daily_turnover_copper":3_499,"as_of":now-50,
    }
    blocked_live=live_execution_checklist(
        db,cfg(vendor_arbitrage_operations=low_ops),infos,[1,2],now,
        100,10_000,(),{"remaining_vendor_turnover_copper":2_600},
    )
    blocked_plan=blocked_live["turnover_target_plan"]
    assert blocked_plan["target_met_by_current_book"] is True
    assert blocked_plan["minimum_purchase_actions"] is None
    assert blocked_plan["minimum_purchase_actions_proven"] is False
    assert blocked_plan["execution_status"]=="BLOCKED"
    assert blocked_plan["execution_eligible"] is False
    ordinary={
        "deployed_capital_gold":.4,"new_deployed_capital_gold":.2,
        "cash_required_gold":.2,"idle_cash_gold":.6,
        "cash_on_hand_after_deployment_gold":.6,
        "discretionary_idle_cash_gold":.5,
        "robust_expected_new_pnl_gold":.01,
        "daily_notional_turnover_gold":.5,
        "daily_capital_turnover_fraction":.5,
        "daily_capital_turnover_target":.85,
        "capital_utilization_target":.4,
        "total_book_sd_gold":.1,"total_book_cvar95_gold":.2,
        "daily_model_sharpe":.1,
    }
    unchanged,blocked_integration=official_portfolio_integration(
        ordinary,{"live_execution_checklist":blocked_live},10_000,
    )
    assert blocked_integration["included"] is False
    assert unchanged==ordinary

    # Once observed throughput covers the exact fallback spend, READY and
    # residual-cash accounting preserve exact spend, profit, and peak cash.
    sufficient_ops={**low_ops,"observed_daily_turnover_copper":3_500}
    ready_live=live_execution_checklist(
        db,cfg(vendor_arbitrage_operations=sufficient_ops),infos,[1,2],now,
        100,10_000,(),{"remaining_vendor_turnover_copper":2_600},
    )
    ready_plan=ready_live["turnover_target_plan"]
    assert ready_live["execution_status"]=="READY"
    assert ready_plan["execution_status"]=="READY"
    assert ready_plan["execution_eligible"] is True
    assert ready_plan["target_met_by_current_book"] is True
    assert ready_plan["exact_cash_recycling"] is True
    assert ready_plan["minimum_purchase_actions"] is None
    assert ready_plan["minimum_purchase_actions_proven"] is False
    assert ready_plan["gross_purchase_turnover_copper"]==3_500
    assert ready_plan["deterministic_gross_profit_copper"]==175

    combined,integration=official_portfolio_integration(
        ordinary,{"live_execution_checklist":ready_live},10_000,
    )
    assert integration["included"] is True
    assert integration["official_turnover_copper"]==3_500
    assert integration["peak_simultaneous_cash_deployment_copper"]==200
    assert integration["deterministic_if_purchased_gross_pnl_copper"]==175
    assert combined["daily_notional_turnover_gold"]==pytest.approx(.85)
    assert combined["deployed_capital_gold"]==pytest.approx(.42)
    assert combined["robust_expected_new_pnl_gold"]==pytest.approx(.0275)


def test_report_wording_distinguishes_reached_unproven_minimum_from_not_reached():
    target=turnover_target_context(1_000,1_000,3)
    empty={
        "units":0,"gross_purchase_turnover_copper":0,
        "vendor_proceeds_copper":0,"deterministic_gross_profit_copper":0,
        "starting_cash_copper":100,
    }
    reached_result={"vendor_arbitrage":{
        "turnover_target":target,
        "market_book_upper_bound":{
            "book_upper_bound":empty,"cash_constrained_sequence":empty,
            "opportunity_items":1,"minimum_starting_cash_for_full_sweep_copper":100,
            "rows":[],
            "auction_atom_target_diagnostic":{
                "classification":"NON_EXECUTABLE_PUBLIC_ATOM_TURNOVER_TARGET_DIAGNOSTIC",
                "execution_status":"NON_EXECUTABLE",
                "official_metrics_inclusion":False,
                "feed_available":True,
                "remaining_turnover_target_copper":2_000,
                "target_met_by_anonymous_atom_book":True,
                "minimum_anonymous_auction_count":None,
                "minimum_anonymous_auction_count_proven":False,
                "gross_purchase_turnover_copper":2_500,
                "deterministic_gross_profit_copper":250,
                "selected_auction_atoms":[{
                    "item":1,"name":"Atom 1","quantity":1,"auction_count":1,
                    "purchase_cost_copper":2_500,"vendor_proceeds_copper":2_750,
                    "gross_profit_copper":250,"target_atom_rank":1,
                    "cumulative_target_turnover_copper":2_500,
                }],
            },
        },
        "live_execution_checklist":{
            "execution_status":"BLOCKED","opportunity_items":1,"rows":[],
            "sequence":empty,"blockers":["unverified operations"],
            "operational_throughput":{"verified":False},
            "turnover_target_plan":{
                "classification":"LIVE_VERIFIED_MINIMUM_ACTION_TURNOVER_TARGET",
                "execution_status":"BLOCKED","selected_tiers":[],
                "target_met_by_current_book":True,
                "minimum_purchase_actions":None,
                "minimum_purchase_actions_proven":False,
                "gross_purchase_turnover_copper":2_500,
                "deterministic_gross_profit_copper":250,
            },
        },
    }}

    rendered_reached="\n".join(vendor_arbitrage_section(reached_result,lambda _:"time"))
    exported_reached=list(csv.DictReader(io.StringIO(
        vendor_arbitrage_turnover_target_csv(reached_result)
    )))

    assert "not reached" not in rendered_reached
    assert "minimum auction count not proven within search budget" in rendered_reached
    assert "minimum exact purchase actions **not proven within search budget**" in rendered_reached
    assert len(exported_reached)==1
    assert exported_reached[0]["minimum_operational_actions"]==""
    assert exported_reached[0]["minimum_proven"]=="False"

    unreached_result=json.loads(json.dumps(reached_result))
    unreached_result["vendor_arbitrage"]["market_book_upper_bound"][
        "auction_atom_target_diagnostic"
    ]["target_met_by_anonymous_atom_book"]=False
    rendered_unreached="\n".join(vendor_arbitrage_section(unreached_result,lambda _:"time"))
    assert "does not reach the bridge (**not reached**)" in rendered_unreached
