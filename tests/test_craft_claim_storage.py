import sqlite3
from contextlib import closing

import pytest

from wowquant.store import claimed_craft_ticket_keys, connect, craft_claim_ticket_keys


def _lease(db, claim_id, primary, *, report_ts=100, released_at=None):
    db.execute(
        """INSERT INTO craft_execution_claims
           (id,character,house,report_ts,ticket_key,claimed_at,released_at)
           VALUES (?, 'Steve', 111, ?, ?, 102, ?)""",
        (claim_id, report_ts, primary, released_at),
    )


def _members(db, claim_id, *tickets):
    db.executemany(
        "INSERT INTO craft_execution_claim_members (claim_id,ticket_key) VALUES (?,?)",
        [(claim_id, ticket) for ticket in tickets],
    )


def test_batch_uses_one_lease_and_consumes_each_ticket(tmp_path):
    with closing(connect(tmp_path / "reports.sqlite3")) as db:
        with db:
            _lease(db, "batch", "c")
            _members(db, "batch", "c", "a", "b")

        assert craft_claim_ticket_keys(db, "batch") == ["c", "a", "b"]
        assert claimed_craft_ticket_keys(db, "Steve", 111, 100) == {"a", "b", "c"}
        with pytest.raises(sqlite3.IntegrityError), db:
            _lease(db, "concurrent-single", "d")

        with db:
            db.execute("UPDATE craft_execution_claims SET released_at=105 WHERE id='batch'")

        with pytest.raises(sqlite3.IntegrityError, match="craft ticket already claimed"), db:
            _lease(db, "duplicate-single", "b")
        with db:
            _lease(db, "next-report", "b", report_ts=101)
        assert claimed_craft_ticket_keys(db, "Steve", 111, 101) == {"b"}


def test_failed_batch_rolls_back_lease_and_members_when_a_single_used_a_ticket(tmp_path):
    with closing(connect(tmp_path / "reports.sqlite3")) as db:
        with db:
            _lease(db, "prior-single", "a", released_at=103)

        with pytest.raises(sqlite3.IntegrityError, match="craft ticket already claimed"), db:
            _lease(db, "failed-batch", "b")
            _members(db, "failed-batch", "b", "a")

        assert claimed_craft_ticket_keys(db, "Steve", 111, 100) == {"a"}
        assert craft_claim_ticket_keys(db, "failed-batch") == []


def test_reads_legacy_claims_before_additive_migration(tmp_path):
    path = tmp_path / "legacy.sqlite3"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            """CREATE TABLE craft_execution_claims(
               id TEXT PRIMARY KEY, character TEXT NOT NULL, house INTEGER NOT NULL,
               report_ts INTEGER NOT NULL, ticket_key TEXT NOT NULL, claimed_at INTEGER NOT NULL,
               released_at INTEGER, UNIQUE(character,house,report_ts,ticket_key))"""
        )
        _lease(db, "legacy", "a", released_at=103)

    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as read_only:
        assert craft_claim_ticket_keys(read_only, "legacy") == ["a"]
        assert claimed_craft_ticket_keys(read_only, "Steve", 111, 100) == {"a"}

    with closing(connect(path)) as db, db:
        assert craft_claim_ticket_keys(db, "legacy") == ["a"]
        _lease(db, "batch", "b")
        _members(db, "batch", "b", "c")
        assert claimed_craft_ticket_keys(db, "Steve", 111, 100) == {"a", "b", "c"}
