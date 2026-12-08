import json

import pytest

from wowquant.personal_telemetry import ingest_auction_events, telemetry_summary
from wowquant.store import connect


def event(seq, kind, **fields):
    return {
        "epoch": 1700000000,
        "seq": seq,
        "at": 100 + seq,
        "kind": kind,
        "character": "Steve",
        "realm": "TestRealm",
        "house": 111,
        **fields,
    }


def test_ingestion_is_deduplicated_and_first_observation_is_causal(tmp_path):
    db=connect(tmp_path/"research.sqlite3")
    data={"auctionEvents":[event(1,"created_signal")]}
    with db:
        assert ingest_auction_events(db,data,200)==1
        assert ingest_auction_events(db,data,300)==0

    row=db.execute("SELECT * FROM personal_auction_events").fetchone()
    assert row["event_ts"]==101 and row["observed_at"]==200
    cfg={"character":"Steve-TestRealm","house":111}
    assert telemetry_summary(db,cfg,199)["events"]==0
    assert telemetry_summary(db,cfg,200)["events"]==1


def test_commodity_fill_with_zero_id_signals_preserves_the_journal(tmp_path):
    db=connect(tmp_path/"research.sqlite3")
    batch={"auctionEvents":[
        event(1,"purchase_succeeded",auctionID=0,identified=False),
        event(2,"cancelled_signal",auctionID=0),
        event(3,"commodity_purchase_succeeded",identified=False),
    ]}
    with db:
        assert ingest_auction_events(db,batch,200)==3
        assert ingest_auction_events(db,batch,201)==0
    rows=db.execute("SELECT auction_id,payload FROM personal_auction_events ORDER BY seq").fetchall()
    assert [row["auction_id"] for row in rows]==[None,None,None]
    assert json.loads(rows[0]["payload"])["auctionID"]==0
    with pytest.raises(ValueError,match="auction id"):
        ingest_auction_events(db,{"auctionEvents":[event(4,"appeared",auctionID=0)]},201)


def test_summary_reports_lifecycle_and_settlement_evidence_without_authorizing(tmp_path):
    db=connect(tmp_path/"research.sqlite3")
    rows=[
        event(1,"owned_snapshot",baseline=True,count=1,auctions=[{
            "auctionID":10,"item":1,"quantity":10,"status":0,"unitPrice":500,
        }]),
        event(2,"quantity_decrease",auctionID=10,item=1,
              beforeQuantity=10,afterQuantity=6,units=4,unitPrice=500),
        event(3,"sold_status",auctionID=10,item=1,quantity=6,
              beforeStatus=0,afterStatus=1,unitPrice=500),
        event(4,"mail_settlement",quantity=6,money=2850,buyout=3000,
              deposit=100,consignment=150),
        event(5,"appeared",auctionID=11,item=1,quantity=8,unitPrice=490),
        event(6,"purchase_succeeded",market="faction",auctionID=20,item=2,
              quantity=1,unitPrice=100,identified=True),
        event(7,"commodity_purchase_succeeded",market="faction",identified=False),
        event(8,"buyer_mail_arrival",item=2,quantity=1,buyout=100,money=0),
    ]
    with db:
        assert ingest_auction_events(db,{"auctionEvents":rows},200)==8

    result=telemetry_summary(db,{"character":"Steve-TestRealm","house":111},200)
    assert result["research_only"] is True
    assert result["production_authorized"] is False
    assert result["sequential_turns_validated"] is False
    assert result["identified_lifecycles"]==1
    assert result["quantity_decrease_units"]==4
    assert result["seller_mail_settlements"]==1
    assert result["seller_mail_units"]==6
    assert result["seller_mail_money_gold"]==pytest.approx(.285)
    assert result["candidate_repost_sequences"]==1
    assert result["buyer_purchase_success_signals"]==2
    assert result["identified_buyer_purchase_signals"]==1
    assert result["buyer_mail_arrivals"]==1


@pytest.mark.parametrize("bad",[
    event(1,"not_a_real_event"),
    {**event(1,"appeared"),"at":999},
    {**event(1,"appeared"),"seq":True},
])
def test_malformed_or_future_journal_events_are_rejected(tmp_path,bad):
    db=connect(tmp_path/"research.sqlite3")
    with pytest.raises(ValueError), db:
        ingest_auction_events(db,{"auctionEvents":[bad]},200)
    assert db.execute("SELECT count(*) FROM personal_auction_events").fetchone()[0]==0


def test_numeric_key_lua_array_shape_is_supported(tmp_path):
    db=connect(tmp_path/"research.sqlite3")
    with db:
        assert ingest_auction_events(db,{"auctionEvents":{1:event(1,"owned_snapshot")}},200)==1
    payload=db.execute("SELECT payload FROM personal_auction_events").fetchone()[0]
    assert json.loads(payload)["kind"]=="owned_snapshot"


def test_unknown_config_realm_does_not_hide_normalized_events(tmp_path):
    db=connect(tmp_path/"research.sqlite3")
    with db:
        assert ingest_auction_events(
            db,{"auctionEvents":[event(1,"owned_snapshot")]},200
        )==1

    result=telemetry_summary(db,{"character":"Steve-?","house":111},200)
    assert result["events"]==1


def test_non_faction_lifecycle_events_do_not_validate_faction_turns(tmp_path):
    db=connect(tmp_path/"research.sqlite3")
    with db:
        assert ingest_auction_events(db,{"auctionEvents":[
            event(1,"appeared",market="neutral",auctionID=10,item=1),
            event(2,"disappeared",market="unknown",auctionID=10,item=1),
        ]},200)==2

    result=telemetry_summary(db,{"character":"Steve-TestRealm","house":111},200)
    assert result["events"]==0
    assert result["identified_lifecycles"]==0
    assert result["excluded_non_faction_lifecycle_events"]==2
