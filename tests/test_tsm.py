from datetime import datetime, timezone

import pytest

from wowquant.store import config, connect, jdump
from wowquant.tsm import download, latest_priors, parse_csv, refresh


NOW = 2_000_000_000
STAMP = "2026-11-28T21:26:26Z"


def realm(rows=None):
    rows = rows or ["1,One,100,90,95,80," + STAMP]
    return ("itemId,name,marketValue,minBuyout,recent,historical,updatedAt\n"
            + "\n".join(rows) + "\n").encode()


def region(rows=None):
    rows = rows or ["1,One,110,85,92,0.25,3.5," + STAMP]
    return ("itemId,name,marketValue,historical,avgSalePrice,saleRate,soldPerDay,updatedAt\n"
            + "\n".join(rows) + "\n").encode()


@pytest.fixture
def db(tmp_path):
    database = connect(tmp_path / "tsm.sqlite3")
    database.execute("""CREATE TABLE IF NOT EXISTS tsm_prices(
      scope TEXT,item INTEGER,updated_at INTEGER,fetched_at INTEGER,payload TEXT,
      PRIMARY KEY(scope,item,updated_at))""")
    return database


@pytest.mark.parametrize("raw", [
    b"itemId,name,marketValue\n1,One,100\n",
    realm(["1,One,-1,90,95,80," + STAMP]),
    realm(["1,One,100,90,95,80," + STAMP, "1,Again,100,90,95,80," + STAMP]),
    realm(["1,One,100,90,95,80," + STAMP,
           "2,Two,100,90,95,80,2026-11-27T21:26:26Z"]),
])
def test_strict_schema_numbers_identity_and_single_event_time(raw):
    with pytest.raises(ValueError):
        parse_csv(raw, "realm", NOW)


def test_future_event_time_and_oversized_response_are_rejected():
    future = datetime.fromtimestamp(NOW + 121, timezone.utc).isoformat().replace("+00:00", "Z")
    with pytest.raises(ValueError, match="future"):
        parse_csv(realm([f"1,One,100,90,95,80,{future}"]), "realm", NOW)
    with pytest.raises(ValueError, match="size"):
        parse_csv(b"x" * 2_000_001, "realm", NOW)


def test_download_sends_conditional_cache_headers(monkeypatch):
    class Response:
        headers = {"ETag":"new", "Last-Modified":"new-date"}
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self, _limit): return realm()

    def open_request(request, timeout):
        assert timeout == 20
        assert request.get_header("If-none-match") == "old"
        assert request.get_header("If-modified-since") == "old-date"
        return Response()

    monkeypatch.setattr("wowquant.tsm.urllib.request.urlopen", open_request)
    result = download("realm", {"etag":"old", "last_modified":"old-date"})
    assert result["status"] == "ok" and result["etag"] == "new"


def test_refresh_is_filtered_idempotent_and_conditionally_cached(db, monkeypatch):
    cfg = config()
    cfg.update(tsm_realm_refresh_hours=3, tsm_region_refresh_hours=24)
    monkeypatch.setattr("wowquant.tsm.universe", lambda *_: {1: ["wanted"]})
    calls = []

    def first(scope, state):
        calls.append((scope, dict(state)))
        return {"status":"ok", "raw":realm(["1,One,100,90,95,80," + STAMP,
                                                "2,Two,200,180,190,160," + STAMP]) if scope == "realm" else region(),
                "etag":f'"{scope}-1"', "last_modified":"Sat, 28 Nov 2026 22:24:24 GMT"}

    monkeypatch.setattr("wowquant.tsm.download", first)
    result = refresh(db, cfg, NOW)
    assert result["added"] == 2 and result["requested"] == 2
    assert db.execute("SELECT count(*) FROM tsm_prices").fetchone()[0] == 2
    assert refresh(db, cfg, NOW + 60)["requested"] == 0

    def unchanged(scope, state):
        assert state["etag"] == f'"{scope}-1"'
        return {"status":"not_modified", "etag":state["etag"],
                "last_modified":state["last_modified"]}

    monkeypatch.setattr("wowquant.tsm.download", unchanged)
    later = refresh(db, cfg, NOW + 25 * 3600)
    assert later["added"] == 0
    assert later["scopes"] == {"realm":"not_modified", "region":"not_modified"}

    # A provider returning the identical event again is still idempotent.
    monkeypatch.setattr("wowquant.tsm.download", first)
    again = refresh(db, cfg, NOW + 50 * 3600)
    assert again["added"] == 0
    assert db.execute("SELECT count(*) FROM tsm_prices").fetchone()[0] == 2


def test_latest_priors_require_both_event_and_retrieval_time(db):
    rows = [
        ("realm", 1, 100, 200, jdump({"market_value":100})),
        ("realm", 1, 150, 300, jdump({"market_value":150})),
        ("region", 1, 90, 250, jdump({"market_value":90,"sold_per_day":7})),
        # Retrieved early, but its event time is still in the future at asof=225.
        ("region", 2, 260, 220, jdump({"market_value":260,"sold_per_day":99})),
    ]
    db.executemany("INSERT INTO tsm_prices VALUES (?,?,?,?,?)", rows)

    early = latest_priors(db, [1, 2], 225)
    assert early[1]["realm"]["market_value"] == 100
    assert "region" not in early[1] and 2 not in early

    middle = latest_priors(db, [1, 2], 275)
    assert middle[1]["realm"]["market_value"] == 100
    assert middle[1]["region"]["sold_per_day"] == 7
    assert middle[2]["region"]["market_value"] == 260
    assert "market_units_per_day" not in middle[1]

    late = latest_priors(db, [1], 350)
    assert late[1]["realm"]["market_value"] == 150
