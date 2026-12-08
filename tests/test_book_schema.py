import pytest

import wowquant.tape as tape_module
from wowquant.history import PROVIDER
from wowquant.store import config, connect, jdump
from wowquant.tape import (BOOK_REFRESH, FLOW, HOUR, Quote, Tape,
                           book_refresh_universe, current_levels, parse_series, refresh_tape,
                           store_response)


def _api_series(ts, *, sure=9, listings=7, sold=11, value=451,
                high=42, low=40, added=13, cancelled=2, expired=1,
                trades=None):
    result = {
        "house": {"key": "us-2-111", "house": 111, "region": "us", "ruleset": 2},
        "item": {"id": 1},
        "method": {"v": 2, "since": 0},
        "series": {
            "t": [ts * 1000],
            "ask": [40], "ask2": [41], "listed": [100], "depth5": [12],
            "listings": [listings], "sold": [sold], "value": [value],
            "hi": [high], "lo": [low], "added": [added],
            "cancelled": [cancelled], "expired": [expired], "sure": [sure],
        },
    }
    if trades is not None:
        result["trades"] = trades
    return result


def test_confirmed_price_trade_detail_requires_exact_hourly_reconciliation():
    cfg = config()
    ts = 10 * HOUR + 60
    fetched = ts + 90
    complete = _api_series(
        ts, sure=9, low=30,
        trades=[[ts * 1000, 30, 8, 4], [ts * 1000, 45, 7, 5]],
    )
    quote = parse_series(complete, cfg, 1, fetched)[0][1]

    assert quote.sure_trades == ((30, 4), (45, 5))

    # The public endpoint caps its trade-detail array.  If the visible rows do
    # not explain every aggregate confirmed unit, retain the legacy hourly
    # price-floor rule rather than treating a truncated price split as full.
    incomplete = _api_series(
        ts, sure=10, low=30,
        trades=[[ts * 1000, 30, 8, 4], [ts * 1000, 45, 7, 5]],
    )
    assert parse_series(incomplete, cfg, 1, fetched)[0][1].sure_trades is None

    zero = _api_series(ts, sure=0, trades=[])
    assert parse_series(zero, cfg, 1, fetched)[0][1].sure_trades == ()


def test_confirmed_price_trade_detail_round_trips_through_point_in_time_store(tmp_path):
    cfg = config()
    ts = 10 * HOUR + 60
    fetched = ts + 90
    source = _api_series(
        ts, sure=9, low=30,
        trades=[[ts * 1000, 30, 8, 4], [ts * 1000, 45, 7, 5]],
    )
    quote = parse_series(source, cfg, 1, fetched)[0][1]
    db = connect(tmp_path / "price-trades.sqlite")
    store_response(db, cfg, FLOW, 1, [(1, quote)], "fixture", b"fixture", fetched)

    loaded = Tape.load(db, cfg, fetched).get(1, ts // HOUR)
    assert loaded == quote
    assert loaded.sure_trades == ((30, 4), (45, 5))
    assert all(isinstance(row, tuple) for row in loaded.sure_trades)


def test_invalid_confirmed_price_trade_detail_fails_closed():
    cfg = config()
    ts = 10 * HOUR + 60
    malformed = _api_series(
        ts, sure=9, trades=[[ts * 1000, 40, 3, 4]],
    )
    with pytest.raises(ValueError, match="confirmed price-level trade"):
        parse_series(malformed, cfg, 1, ts + 90)


def test_book_refresh_uses_spare_slots_for_ranked_liquid_research(tmp_path):
    cfg=config()
    cfg["book_refresh_universe_limit"]=3
    db=connect(tmp_path/"liquid-books.sqlite")
    wanted={
        90:["known reagent"],
        20:["liquid discounted flip"],
        30:["liquid reserve research"],
        40:["liquid reserve research"],
        50:["liquid reserve research"],
    }

    assert book_refresh_universe(db,cfg,wanted,1000)==[20,30,40]


def test_full_book_and_flow_schema_survive_point_in_time_storage(tmp_path):
    cfg = config()
    ts = 10 * HOUR + 60
    first_seen = ts + 90
    quote = parse_series(_api_series(ts), cfg, 1, first_seen)[0][1]

    assert quote.listings == 7
    assert quote.sold == 11
    assert quote.trade_value == 451
    assert quote.high_trade == 42
    assert quote.low_trade == 40
    assert quote.added == 13
    assert quote.cancelled == 2
    assert quote.expired == 1
    assert quote.sure == 9

    source = {"bookT": ts * 1000, "book": [[40, 9, 2], [41, 91, 5]], "bookMore": 0}
    levels = current_levels(source, [(1, quote)])
    assert levels == (ts, [(40, 9, 2), (41, 91, 5)])
    assert current_levels(
        {"bookT": ts * 1000, "book": [[40, 9, 10]], "bookMore": 1},
        [(1, quote)],
    ) is None

    db = connect(tmp_path / "book.sqlite")
    store_response(db, cfg, FLOW, 1, [(1, quote)], "first", b"first", first_seen, levels)

    # Neither interval flow nor a book may enter a decision made before the
    # response was retrieved, even though the market timestamp is older.
    before = Tape.load(db, cfg, first_seen - 1)
    assert before.get(1, ts // HOUR) is None
    assert (1, ts) not in before.levels

    loaded = Tape.load(db, cfg, first_seen)
    assert loaded.get(1, ts // HOUR) == quote
    # The third value is essential: it separates a few block auctions from
    # many small listings at one price.  Sweep arithmetic still uses units.
    assert loaded.levels[(1, ts)] == [(first_seen, [[40, 9, 2], [41, 91, 5]])]
    assert loaded.sweep(1, quote, 10, first_seen) == 401
    assert loaded.sweep(1, quote, 10, first_seen - 1) is None

    # A later provider correction remains a new point-in-time observation; it
    # must not rewrite what an earlier replay could see.
    corrected_seen = first_seen + HOUR
    corrected = parse_series(
        _api_series(ts, sure=19, listings=4, sold=8, value=800,
                    high=44, added=20, cancelled=6, expired=3),
        cfg, 1, corrected_seen,
    )[0][1]
    corrected_levels = current_levels(
        {"bookT": ts * 1000, "book": [[40, 9, 1], [41, 91, 3]], "bookMore": 0},
        [(1, corrected)],
    )
    store_response(
        db, cfg, FLOW, 1, [(1, corrected)], "corrected", b"corrected",
        corrected_seen, corrected_levels,
    )

    frozen = Tape.load(db, cfg, first_seen)
    assert frozen.get(1, ts // HOUR) == quote
    assert frozen.levels[(1, ts)][-1][1] == [[40, 9, 2], [41, 91, 5]]
    revised = Tape.load(db, cfg, corrected_seen)
    assert revised.get(1, ts // HOUR) == corrected
    assert revised.levels[(1, ts)][-1][1] == [[40, 9, 1], [41, 91, 3]]


def test_sweep_remains_compatible_with_pre_upgrade_pair_ladders():
    quote = Quote(HOUR + 60, 40, 41, 100, 12)
    tape = Tape({1: {1: quote}}, levels={(1, quote.ts): [(quote.ts + 1, [[40, 9], [41, 91]])]})

    assert tape.sweep(1, quote, 10, quote.ts + 1) == 401


def test_interval_flow_fields_respect_the_provider_v2_boundary():
    cfg = config()
    first = 10 * HOUR + 60
    second = first + HOUR
    data = _api_series(second)
    data["method"]["since"] = second * 1000
    for key, values in data["series"].items():
        if key == "t":
            data["series"][key] = [first * 1000, second * 1000]
        else:
            data["series"][key] = [values[0], values[0]]

    older, current = [quote for _, quote in parse_series(data, cfg, 1, second + 90)]

    # `listings` is a snapshot auction count.  The remaining fields describe
    # an interval and are valid only from the API's declared v2 boundary.
    assert older.listings == current.listings == 7
    assert (
        older.sure, older.low_trade, older.sold, older.trade_value,
        older.high_trade, older.added, older.cancelled, older.expired,
    ) == (None,) * 8
    assert (
        current.sure, current.low_trade, current.sold, current.trade_value,
        current.high_trade, current.added, current.cancelled, current.expired,
    ) == (9, 40, 11, 451, 42, 13, 2, 1)


def test_hourly_book_requests_do_not_postpone_daily_flow_refresh(tmp_path, monkeypatch):
    cfg = config()
    cfg.update(book_refresh_requests_per_tick=2, book_refresh_universe_limit=8)
    db = connect(tmp_path / "cadence.sqlite")
    start = 100 * HOUR
    clock = [start]
    wanted = {1: ["known recipe"], 2: ["known reagent"]}
    report = {"plan": [{"item": 1, "inputs": {"2": 1}}]}
    db.execute("INSERT INTO reports VALUES (?,?,?)", (start - 1, "saved", jdump(report)))
    for item in wanted:
        db.execute(
            """INSERT INTO history_requests
               (provider,region,house,item,fetched_at,url,status)
               VALUES (?,?,?,?,?,?,'ok')""",
            (FLOW, "us", cfg["house"], item, start - 23 * HOUR, "old-history"),
        )
    db.commit()

    calls = []

    class FakeClient:
        def get(self, url):
            calls.append(url)
            ts = clock[0] // HOUR * HOUR - 60
            if "/item/" not in url:
                data = {
                    "house": {"key": "us-2-111", "house": 111,
                              "region": "us", "ruleset": 2},
                    "t": ts * 1000,
                    "f": ["ask", "ask2", "listed", "depth5"],
                    "items": [{"id": item, "o": [40, 41, 100, 12]}
                              for item in wanted],
                }
            else:
                item = int(url.split("/item/", 1)[1].split("?", 1)[0])
                data = _api_series(ts)
                data["item"]["id"] = item
                data.update(bookT=ts * 1000, book=[[40, 100, 5]], bookMore=0)
            return data, url.encode()

    monkeypatch.setattr(tape_module.time, "time", lambda: clock[0])
    monkeypatch.setattr(tape_module, "universe", lambda db, cfg, now: wanted)
    monkeypatch.setattr(tape_module, "Client", FakeClient)

    first = refresh_tape(db, cfg, limit=2)
    assert first["book_due"] == 2
    assert first["overview_requested"] is True
    assert first["overview_snapshot_changed"] is True
    assert first["overview_snapshot_ts"] == start // HOUR * HOUR - 60
    assert sum("hours=1" in url for url in calls) == 2
    assert {row[0] for row in db.execute(
        "SELECT provider FROM history_requests WHERE url LIKE '%hours=1'"
    )} == {BOOK_REFRESH}
    assert db.execute(
        "SELECT max(fetched_at) FROM history_requests WHERE provider=?", (FLOW,)
    ).fetchone()[0] == start - 23 * HOUR

    calls.clear()
    cached = refresh_tape(db, cfg, limit=2)
    assert cached["status"] == "cached"
    assert cached["overview_requested"] is False
    assert cached["overview_snapshot_changed"] is False
    assert calls == []

    clock[0] += 2 * HOUR
    calls.clear()
    second = refresh_tape(db, cfg, limit=2)
    assert second["due"] == 2
    assert second["overview_snapshot_changed"] is True
    assert sum("hours=720" in url for url in calls) == 2
    assert not any("hours=1" in url for url in calls)
    assert db.execute(
        "SELECT max(fetched_at) FROM history_requests WHERE provider=?", (FLOW,)
    ).fetchone()[0] == clock[0]


def test_affordable_acquisition_wins_a_scarce_flow_slot(tmp_path, monkeypatch):
    cfg = config()
    cfg.update(
        history_acquisition_universe_limit=2,
        history_flip_universe_limit=0,
        history_reserve_universe_limit=0,
        vendor_arbitrage_enabled=False,
        book_refresh_requests_per_tick=0,
    )
    db = connect(tmp_path / "acquisition-priority.sqlite")
    clock = 100 * HOUR
    snapshot = clock - 30
    db.executemany("INSERT INTO items VALUES (?,?,?,?,?,?,?,?)", [
        (10, "Unfundable high-margin armor", 1, 0, 4, 0, 1, 0),
        (11, "Affordable lower-margin armor", 1, 0, 4, 0, 1, 0),
        (20, "Expensive reagent", 1, 0, 7, 0, 20, 0),
        (21, "Affordable reagent", 1, 0, 7, 0, 20, 0),
    ])
    db.execute(
        "INSERT INTO snapshots VALUES (?,?,?,?,?)",
        (cfg["house"], snapshot, snapshot, 1, "prices"),
    )

    def quote(price, *, quantity=20, rate=50, daily=10):
        return jdump({
            "min_buyout": price, "quantity": quantity,
            "auctions": quantity, "market_value": price,
            "normal_7d": price, "normal_30d": price,
            "buy_avg_20": price, "buy_avg_100": price,
            "sold_per_day_7d": daily, "sales_days_7d": 7,
            "sell_rate_7d": rate,
        })

    db.executemany("INSERT INTO prices VALUES (?,?,?,?)", [
        (cfg["house"], snapshot, 10, quote(10_000)),
        (cfg["house"], snapshot, 11, quote(500)),
        (cfg["house"], snapshot, 20, quote(1_000, rate=0, daily=0)),
        (cfg["house"], snapshot, 21, quote(100, rate=0, daily=0)),
    ])

    def recipe(reagent):
        return {
            "known": {"Steve": False}, "qtyMin": 1,
            "prof": "Blacksmithing",
            "reagents": {"1": {"itemID": reagent, "count": 1}},
        }

    account = {"crafts": {
        "10": {"100": recipe(20)},
        "11": {"101": recipe(21)},
    }}
    db.execute(
        "INSERT INTO personal VALUES (?,?,?,?)",
        ("account", snapshot, snapshot, jdump(account)),
    )
    # One affordable lot costs 101c (input plus 24h deposit).  The displayed
    # economics of item 10 are much larger, but its one-lot funding is 1001c.
    db.execute(
        "INSERT INTO reports VALUES (?,?,?)",
        (clock - 10, "current", jdump({
            "balance_sheet": {"risk_equity": 500},
        })),
    )
    # A future capital state must not leak into today's collection priority.
    db.execute(
        "INSERT INTO reports VALUES (?,?,?)",
        (clock + 10, "future", jdump({
            "balance_sheet": {"risk_equity": 100_000},
        })),
    )
    db.execute(
        """INSERT INTO history_requests
           (provider,region,house,item,fetched_at,url,status)
           VALUES (?,?,?,?,?,?,'ok')""",
        (tape_module.BOOK, "us", cfg["house"], 0, clock, "overview"),
    )
    db.commit()

    wanted = tape_module.universe(db, cfg, clock)
    assert list(wanted) == [11, 21, 10, 20]

    calls = []

    class FakeClient:
        def get(self, url):
            calls.append(url)
            item = int(url.split("/item/", 1)[1].split("?", 1)[0])
            data = _api_series(clock - 60)
            data["item"]["id"] = item
            return data, url.encode()

    monkeypatch.setattr(tape_module.time, "time", lambda: clock)
    monkeypatch.setattr(tape_module, "Client", FakeClient)

    result = refresh_tape(db, cfg, limit=1)
    assert result["requests"] == 1
    assert calls == [
        f"{tape_module.BASE}/us-2-{cfg['house']}/item/11?hours=720"
    ]


def test_dropped_item_completes_flow_pair_without_rejoining_universe(
        tmp_path,monkeypatch):
    cfg=config()
    cfg.update(
        book_refresh_requests_per_tick=1,
        paired_feed_completion_limit=1,
        paired_feed_completion_expiry_hours=72,
    )
    db=connect(tmp_path/"paired-completion.sqlite")
    clock=100*HOUR
    wanted={2:["liquid reserve research"]}
    db.executemany(
        """INSERT INTO history_requests
           (provider,region,house,item,fetched_at,url,status)
           VALUES (?,?,?,?,?,?,'ok')""",[
            (PROVIDER,"us",cfg["house"],1,clock-HOUR,"forever-history"),
            (tape_module.BOOK,"us",cfg["house"],0,clock,"overview"),
        ],
    )
    db.commit()
    calls=[]

    class FakeClient:
        def get(self,url):
            calls.append(url)
            item=int(url.split("/item/",1)[1].split("?",1)[0])
            data=_api_series(clock-HOUR)
            data["item"]["id"]=item
            return data,url.encode()

    monkeypatch.setattr(tape_module.time,"time",lambda:clock)
    monkeypatch.setattr(tape_module,"universe",lambda db,cfg,now:wanted)
    monkeypatch.setattr(tape_module,"Client",FakeClient)

    result=refresh_tape(db,cfg,limit=1)
    assert result["universe"]==1
    assert result["paired_completion_due"]==1
    assert result["paired_completion_items"]==[1]
    assert result["paired_completion_requested"]==1
    assert calls==[
        f"{tape_module.BASE}/us-2-{cfg['house']}/item/1?hours=720"
    ]
    assert 1 not in wanted
    assert db.execute(
        """SELECT count(*) FROM history_requests
           WHERE provider=? AND item=1 AND status='ok'""",
        (FLOW,),
    ).fetchone()[0]==1

