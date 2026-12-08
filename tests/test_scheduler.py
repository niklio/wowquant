import fcntl

import pytest

from wowquant.__main__ import acquire_collector_lock, scheduled_report_needed


@pytest.mark.parametrize(("wait", "release_after", "expected"), [
    (0, None, False), (3, 0.4, True), (3, None, False),
])
def test_collector_lock_waits_only_for_the_receipt_budget(tmp_path, wait, release_after, expected):
    path = tmp_path / "collector.lock"
    elapsed = 0
    with path.open("a") as owner, path.open("a") as contender:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def sleep(seconds):
            nonlocal elapsed
            elapsed += seconds
            if release_after is not None and elapsed >= release_after:
                fcntl.flock(owner, fcntl.LOCK_UN)

        assert acquire_collector_lock(contender, wait, clock=lambda: elapsed, sleep=sleep) is expected
    assert elapsed == pytest.approx(release_after if expected else wait)


@pytest.mark.parametrize("waits, matching, expected", [
    ([True], False, ({"new": 1}, False)),
    ([False, True], True, ({"already_done": 1}, True)),
    ([False, True], False, ({"new": 1}, False)),
    ([False, False], False, (None, False)),
])
def test_checkpoint_joins_a_matching_commit_only_after_lock_contention(tmp_path, monkeypatch, waits, matching, expected):
    from wowquant import __main__ as cli

    data = tmp_path / "data"
    data.mkdir()
    database = data / "research.sqlite3"
    database.touch()
    locker = iter(waits)
    calls = []

    def acquire(_lock, wait):
        calls.append(wait)
        return next(locker)

    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "acquire_collector_lock", acquire)
    monkeypatch.setattr(cli, "matching_collection_commit", lambda *_: {"already_done": 1} if matching else None)
    monkeypatch.setattr(cli, "connect", lambda: cli.sqlite3.connect(database))
    monkeypatch.setattr(cli, "collect", lambda *_: {"new": 1})
    assert cli.collect_checkpoint({}) == expected
    assert calls == ([0] if len(waits) == 1 else [0, cli.COLLECT_RECEIPT_LOCK_WAIT_SECONDS])


def test_scheduled_report_ignores_routine_public_backfill_counts():
    assert scheduled_report_needed({"history_added": 5000}) is False
    assert scheduled_report_needed({"market_flow_added": 5000}) is False
    assert scheduled_report_needed({}) is False


def test_scheduled_report_preserves_decision_relevant_local_changes():
    for field in (
        "new_snapshots",
        "new_prices",
        "ledger_added",
        "depth_added",
        "personal_changed",
        "auction_events_added",
    ):
        assert scheduled_report_needed({field: 1}) is True


def test_missed_overview_report_is_retried_from_persisted_evidence(tmp_path):
    from wowquant.__main__ import scheduled_market_report_needed
    from wowquant.store import connect
    from wowquant.tape import BOOK, FLOW

    cfg = {"house": 111, "region": "us"}
    with connect(tmp_path / "restart.sqlite3") as db:
        db.execute("INSERT INTO reports VALUES (?, ?, ?)", (90, "report", '{"feed_ts": 80}'))
        db.execute("INSERT INTO history_points VALUES (?,?,?,?,?,?,?,?,?)",
                   (FLOW, "us", 111, 987, 100, 105, "flow", 1, "{}"))
        assert scheduled_market_report_needed(db, cfg, 110) is False
        db.execute("INSERT INTO history_points VALUES (?,?,?,?,?,?,?,?,?)",
                   (BOOK, "us", 111, 987, 100, 105, "book", 1, "{}"))
        assert scheduled_market_report_needed(db, cfg, 104) is False
        assert scheduled_market_report_needed(db, cfg, 105) is True
        db.execute("INSERT INTO reports VALUES (?, ?, ?)", (110, "new", '{"feed_ts": 100}'))
        assert scheduled_market_report_needed(db, cfg, 110) is False


def test_forecast_uses_one_account_snapshot_across_a_collector_commit(tmp_path, monkeypatch):
    from contextlib import closing

    from wowquant import live
    from wowquant.model import research
    from wowquant.store import connect

    database = tmp_path / "forecast-read-snapshot.sqlite"
    with closing(connect(database)) as db, closing(connect(database)) as collector:
        with collector:
            collector.execute("INSERT INTO personal VALUES ('account',100,100,'{}')")

        def observed(connection):
            return connection.execute("SELECT observed_at FROM personal WHERE source='account'").fetchone()[0]

        def decision(connection, cfg, now, *, forecast_workers):
            assert observed(connection) == 100
            with collector:
                collector.execute("UPDATE personal SET observed_at=101 WHERE source='account'")
            return observed(connection)

        monkeypatch.setattr(live, "decision", decision)

        assert research(db, {}, 100) == 100
        assert observed(db) == 101
