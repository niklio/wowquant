"""Causal, diagnostics-only personal auction lifecycle evidence.

The passive addon records owned-auction state changes, seller mail invoices,
known purchase-success signals and first-observed buyer invoices.  Those
observations can eventually validate lifecycle latency, but do not authorize
rolling execution: a public or personal aggregate is not a substitute for
enough matched prospective cycles.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json

from .lua_data import array


EVENT_KINDS = {
    "owned_snapshot",
    "appeared",
    "quantity_decrease",
    "quantity_increase",
    "sold_status",
    "status_change",
    "price_change",
    "disappeared",
    "disappeared_after_cancel",
    "created_signal",
    "cancelled_signal",
    "mail_settlement",
    "purchase_succeeded",
    "commodity_purchase_succeeded",
    "buyer_mail_arrival",
}


def _json(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def _integer(value, name, *, nullable=False, minimum=0):
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"Invalid personal-auction {name}")
    return value


def _text(value, name, *, nullable=False, maximum=500):
    if value is None and nullable:
        return None
    if not isinstance(value, str) or not value or len(value) > maximum:
        raise ValueError(f"Invalid personal-auction {name}")
    return value


def _event_rows(data):
    raw=data.get("auctionEvents", []) if isinstance(data, dict) else []
    if isinstance(raw, dict):
        rows=array(raw)
    elif isinstance(raw, list):
        rows=raw
    else:
        raise ValueError("Invalid personal-auction event journal")
    if len(rows)>5000:
        raise ValueError("Personal-auction event journal exceeds bound")
    return rows


def ingest_auction_events(db, data, observed_at):
    """Insert each immutable addon event at its first external observation.

    ``event_ts`` is when the game client observed the state change;
    ``observed_at`` is when the saved file reached the researcher.  As-of
    analysis requires both clocks, preventing a later ``/reload`` from leaking
    an earlier in-game event into an earlier decision.
    """
    observed_at=_integer(observed_at,"collection time",minimum=1)
    inserted=0
    for raw in _event_rows(data):
        if not isinstance(raw,dict):
            raise ValueError("Invalid personal-auction event")
        epoch=_integer(raw.get("epoch"),"epoch",minimum=1)
        seq=_integer(raw.get("seq"),"sequence",minimum=1)
        event_ts=_integer(raw.get("at"),"event time",minimum=1)
        if event_ts>observed_at+120:
            raise ValueError("Personal-auction event is in the future")
        kind=_text(raw.get("kind"),"kind",maximum=80)
        if kind not in EVENT_KINDS:
            raise ValueError("Unknown personal-auction event kind")
        character=_text(raw.get("character"),"character",maximum=100)
        realm=_text(raw.get("realm"),"realm",nullable=True,maximum=100)
        house=_integer(raw.get("house"),"house",nullable=True,minimum=1)
        raw_auction_id=raw.get("auctionID")
        # A commodity fill also emits purchase/cancel signals with zero as
        # the unknown auction ID. Keep the original payload for replay.
        if (type(raw_auction_id) is int and raw_auction_id==0
                and kind in {"purchase_succeeded","cancelled_signal"}
                and raw.get("identified") is not True):
            raw_auction_id=None
        auction_id=_integer(raw_auction_id,"auction id",nullable=True,minimum=1)
        item=_integer(raw.get("item"),"item",nullable=True,minimum=1)
        quantity=_integer(
            raw.get("afterQuantity",raw.get("quantity")),
            "quantity",nullable=True,minimum=0,
        )
        unit_price=_integer(raw.get("unitPrice"),"unit price",nullable=True,minimum=0)
        for key in ("beforeQuantity","afterQuantity","units","beforeStatus",
                    "afterStatus","status","money","bid","buyout","deposit",
                    "consignment","count"):
            value=raw.get(key)
            if value is not None:
                _integer(value,key,minimum=0)
        payload=_json(raw)
        if len(payload)>2_000_000:
            raise ValueError("Personal-auction event payload exceeds bound")
        ident=hashlib.sha256(_json([
            epoch,seq,character,realm,kind,
        ]).encode()).hexdigest()
        cursor=db.execute(
            """INSERT OR IGNORE INTO personal_auction_events
               (id,event_ts,observed_at,epoch,seq,character,realm,house,kind,
                auction_id,item,quantity,unit_price,payload)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (ident,event_ts,observed_at,epoch,seq,character,realm,house,kind,
             auction_id,item,quantity,unit_price,payload),
        )
        inserted+=cursor.rowcount
    return inserted


def telemetry_summary(db, cfg, asof):
    """Return prospective evidence diagnostics without an execution signal."""
    asof=_integer(int(asof),"as-of time",minimum=1)
    identity=cfg["character"].split("-",1)
    character=identity[0]
    realm=identity[1] if len(identity)>1 else None
    if realm=="?":
        realm=None
    realm_clause=" AND realm=?" if realm else ""
    parameters=[character,cfg["house"]]
    if realm:
        parameters.append(realm)
    parameters.extend([asof,asof])
    raw_rows=list(db.execute(
        """SELECT event_ts,observed_at,kind,auction_id,item,quantity,unit_price,payload
           FROM personal_auction_events
           WHERE character=? AND house=?"""+realm_clause+"""
             AND event_ts<=? AND observed_at<=?
           ORDER BY event_ts,seq,observed_at""",
        parameters,
    ))
    rows=[]
    excluded_non_faction=0
    for row in raw_rows:
        payload=json.loads(row["payload"])
        market=payload.get("market")
        if (row["kind"] not in {"mail_settlement","buyer_mail_arrival"}
                and market not in (None,"faction")):
            excluded_non_faction+=1
            continue
        rows.append((row,payload))
    counts=Counter(row["kind"] for row,_ in rows)
    starts=set()
    terminals=set()
    terminal_by_item=defaultdict(list)
    candidate_reposts=0
    decreased_units=0
    settlement_money=0
    settlement_units=0
    snapshot_rows=0
    for row,payload in rows:
        kind=row["kind"]
        if kind=="owned_snapshot":
            snapshot_rows+=1
            auctions=payload.get("auctions") or []
            if isinstance(auctions,dict):
                auctions=array(auctions)
            for auction in auctions if isinstance(auctions,list) else []:
                if isinstance(auction,dict) and isinstance(auction.get("auctionID"),int):
                    starts.add(auction["auctionID"])
        if kind=="appeared" and row["auction_id"]:
            starts.add(row["auction_id"])
            if row["item"] and terminal_by_item[row["item"]]:
                candidate_reposts+=1
        if kind in {"sold_status","disappeared","disappeared_after_cancel"}:
            if row["auction_id"]:
                terminals.add(row["auction_id"])
            if row["item"]:
                terminal_by_item[row["item"]].append(row["event_ts"])
        if kind=="quantity_decrease":
            decreased_units+=int(payload.get("units",0) or 0)
        if kind=="mail_settlement":
            settlement_money+=int(payload.get("money",0) or 0)
            settlement_units+=int(payload.get("quantity",0) or 0)
    return {
        "research_only":True,
        "production_authorized":False,
        "sequential_turns_validated":False,
        "character":cfg["character"],
        "house":cfg["house"],
        "status":"collecting" if rows else "no_personal_auction_events",
        "events":len(rows),
        "event_counts":dict(sorted(counts.items())),
        "owned_snapshots":snapshot_rows,
        "unique_auction_ids":len({
            row["auction_id"] for row,_ in rows if row["auction_id"]
        }),
        "excluded_non_faction_lifecycle_events":excluded_non_faction,
        "identified_lifecycles":len(starts & terminals),
        "quantity_decrease_units":decreased_units,
        "seller_mail_settlements":counts.get("mail_settlement",0),
        "seller_mail_units":settlement_units,
        "seller_mail_money_gold":settlement_money/10000,
        "buyer_purchase_success_signals":(
            counts.get("purchase_succeeded",0)
            +counts.get("commodity_purchase_succeeded",0)
        ),
        "identified_buyer_purchase_signals":sum(
            row["kind"]=="purchase_succeeded" and payload.get("identified") is True
            for row,payload in rows
        ),
        "buyer_mail_arrivals":counts.get("buyer_mail_arrival",0),
        "candidate_repost_sequences":candidate_reposts,
        "first_event_at":min((row["event_ts"] for row,_ in rows),default=None),
        "last_event_at":max((row["event_ts"] for row,_ in rows),default=None),
        "last_collected_at":max((row["observed_at"] for row,_ in rows),default=None),
        "note":(
            "Passive lifecycle evidence only. Buyer purchase and mail events are "
            "not automatically paired when identity is missing; candidate sequences "
            "are not validated capital turns and cannot fund rolling modes."
        ),
    }
