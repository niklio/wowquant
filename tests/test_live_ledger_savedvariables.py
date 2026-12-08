import os

import pytest

from test_core import make_feed
from wowquant.live_ledger import ledger_rows, preserve_live_ledger
from wowquant.store import collect, config, connect, ingest_native_ledger, record_live_personal, saved


@pytest.mark.parametrize("keys", [[2, 1], ["2", "1"]])
def test_lua_and_json_ledger_rows_follow_numeric_positions(keys):
    tx = {keys[0]: {"t": 20}, keys[1]: {"t": 10}}
    assert ledger_rows({"ledger": {"tx": tx}}) == [{"t": 10}, {"t": 20}]


@pytest.mark.parametrize("keys", [[2], [1, 3], [1, "1"], [True]])
def test_malformed_ledger_positions_are_rejected(keys):
    with pytest.raises((KeyError, ValueError)):
        ledger_rows({"ledger": {"tx": dict.fromkeys(keys, {"t": 10})}})


def test_next_tick_commits_new_market_without_regressing_live_ledger(tmp_path):
    root = tmp_path / "game"
    cfg = {**config(), "wow_root": str(root), "account": "test"}
    feed = root / "Interface/AddOns/ForeverProfiteer_Data/Data.lua"
    native = root / "WTF/Account/test/SavedVariables/ForeverProfiteer.lua"
    native.parent.mkdir(parents=True)
    native.write_text('ForeverProfiteerDB={ledger={tx={{t=990,char="Steve-?",type="buy",itemID=1,qty=2,amount=200}}}}')
    os.utime(native, (1000, 1000))
    make_feed(feed, 1000)
    db = connect(tmp_path / "ledger.sqlite3")
    collect(db, cfg, 1010)

    account = saved(db)
    first = account["ledger"]["tx"]["1"]
    second = {**first, "t": 1020, "amount": 300}
    account["ledger"]["tx"]["2"] = second
    account["liveLedgerCheckpointAt"] = 1030
    with db:
        record_live_personal(db, "account", account, 1030)
        ingest_native_ledger(db, [first, second])
    original = list(map(tuple, db.execute("SELECT * FROM ledger ORDER BY id")))

    make_feed(feed, 1040)
    counts = collect(db, cfg, 1050)
    assert counts["new_snapshots"] == 1 and counts["ledger_added"] == 0
    assert ledger_rows(saved(db)) == [first, second]
    assert list(map(tuple, db.execute("SELECT * FROM ledger ORDER BY id"))) == original
    assert collect(db, cfg, 1060)["new_snapshots"] == 0
    db.close()


def test_stale_native_append_supersedes_live_only_with_matching_prefix():
    live = {"ledger": {"tx": {"1": {"t": 1}}}, "liveLedgerCheckpointAt": 100}
    for old, expected in (({"t": 1}, [{"t": 1}, {"t": 2}]), ({"t": 8}, [{"t": 1}])):
        disk = {"ledger": {"tx": {1: old, 2: {"t": 2}}}}
        assert ledger_rows(preserve_live_ledger(disk, live, 99)) == expected
