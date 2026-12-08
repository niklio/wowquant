import json
import sqlite3

import pytest

from wowquant import craft_execution, post_observe
from wowquant.craft_execution import _parse_wq1_faction, passive_bag_stock
from wowquant.post_observe import matching_auction, pending_creation_signal
from wowquant.store import connect


def _owned_checkpoint_packet(
    *,
    owner,
    stamp,
    raw_at,
    aid,
    item,
    quantity,
    unit_price,
    hours=24,
    total=None,
    raw_buyout=None,
    ends_at=None,
):
    lot_total = quantity * unit_price if total is None else total
    buyout = unit_price if raw_buyout is None else raw_buyout
    expiry = raw_at + hours * 3600 if ends_at is None else ends_at
    payload = {
        "owner": owner,
        "saved": {
            "at": stamp,
            "bw": False,
            "rows": [
                {"1": item, "2": quantity, "3": unit_price, "4": "lowest", "6": aid},
            ],
        },
        "raw": {
            "character": "Steve",
            "realm": "?",
            "house": 111,
            "market": "faction",
            "complete": True,
            "at": raw_at,
            "rows": [
                {
                    "1": aid,
                    "2": item,
                    "3": quantity,
                    "4": 0,
                    "5": unit_price,
                    "6": lot_total,
                    "7": buyout,
                    "8": hours * 3600,
                    "9": expiry,
                },
            ],
        },
        "confirmations": [],
    }
    return f"WQ1|Steve|?|111|owned_checkpoint_v1|{stamp}|{json.dumps(payload, separators=(',', ':'))}"


def _journal_packet(*, stamp, epoch, first, records):
    last = first + len(records) - 1
    header = f"WQ1|Steve|?|111|auction_journal_v1|{stamp}|{epoch},{first},{last}"
    lines = [header, *(json.dumps(rec, separators=(",", ":")) for rec in records)]
    return "\n".join(lines)


def _setup_alias_db(tmp_path, *, saved_wallet=None):
    db = connect(tmp_path / "review.sqlite3")
    account = {
        "inventory": {
            "Steve Hammerface-?": {
                "class": "WARRIOR",
                "at": {"bags": 1_796_566_000, "ah": 1_796_566_000},
            },
        },
        "auctionsByChar": {
            "Steve Hammerface-?": {
                "f": {"at": 1_796_566_000, "bw": False, "rows": []},
            },
        },
    }
    capture = {}
    if saved_wallet is not None:
        capture["wallets"] = {"Steve": saved_wallet}
    with db:
        db.execute(
            "INSERT OR REPLACE INTO personal VALUES (?,?,?,?)",
            ("account", 1_796_566_000, 1_796_566_000, json.dumps(account)),
        )
        db.execute(
            "INSERT OR REPLACE INTO personal VALUES (?,?,?,?)",
            ("capture", 1_796_566_000, 1_796_566_000, json.dumps(capture)),
        )
    cfg = {
        "account": "ACCT1",
        "character": "Steve-?",
        "house": 111,
        "max_depth_age_minutes": 15,
        "character_identity_aliases": {
            "Steve-?": [{
                "character": "Steve Hammerface-?",
                "verified": True,
                "account": "ACCT1",
                "realm": "?",
                "class": "WARRIOR",
            }],
        },
    }
    return db, cfg


def test_owned_checkpoint_rejects_foreign_owner_and_accepts_verified_alias(tmp_path):
    now = 1_796_566_900
    after = now - 20
    listed_at = now - 4
    before_cash = 150_000
    wallet_copper = 149_931
    db, cfg = _setup_alias_db(tmp_path)
    state_path = tmp_path / "character-state.json"

    def observe(owner):
        state_path.write_text(json.dumps({
            "bags": f"WQ1|Steve|?|111|bags|{now}|{wallet_copper}|3478,10",
            "faction": f"WQ1|Steve|?|111|faction|{after - 30}|",
            "wallet": f"WQ1|Steve|?|111|wallet|{listed_at}|4,{after - 5},{before_cash};5,{listed_at},{wallet_copper}|389665760,{listed_at}",
            "owned_checkpoint_v1": _owned_checkpoint_packet(
                owner=owner, stamp=listed_at + 1, raw_at=listed_at,
                aid=389665760, item=3478, quantity=69, unit_price=59,
            ),
        }))
        bag = passive_bag_stock(db, cfg, now, state_path=state_path, include_post_evidence=True)
        return bag, matching_auction(
            bag, item=3478, quantity=69, unit_price=59, hours=24,
            after=after, before_cash=before_cash, deposit_cap=100,
        )

    foreign_bag, foreign_obs = observe("Stranger-?")
    assert "owned_checkpoint" not in foreign_bag
    assert foreign_obs is None

    valid_bag, valid_obs = observe("Steve Hammerface-?")
    assert "owned_checkpoint" in valid_bag
    assert valid_obs is not None
    assert valid_obs["status"] == "listing_observed"
    assert valid_obs["auction_id"] == 389665760
    db.close()


@pytest.mark.parametrize("total, raw_buyout, expected_ok", [
    (4071, 59, True),
    (4071, 4071, True),
    (4130, 59, False),
    (4130, 4130, False),
    (4071, 4130, False),
])
def test_journal_only_enforces_coherent_lot_total_and_allows_unit_or_whole_raw_buyout(
    tmp_path, total, raw_buyout, expected_ok,
):
    now = 1_796_566_900
    after = now - 20
    listed_at = now - 4
    before_cash = 150_000
    wallet_copper = 149_931
    db, cfg = _setup_alias_db(tmp_path)
    state_path = tmp_path / "character-state.json"

    records = [
        {"at": listed_at, "kind": "created_signal", "currentScope": True, "market": "faction", "auctionID": 389665760},
        {
            "at": listed_at + 1, "kind": "appeared", "currentScope": True, "market": "faction",
            "auctionID": 389665760, "item": 3478, "quantity": 69, "status": 0,
            "unitPrice": 59, "total": total, "rawBuyout": raw_buyout,
            "endsAt": listed_at + 24 * 3600,
        },
    ]
    packet = _journal_packet(stamp=listed_at + 1, epoch=1_796_560_000, first=10, records=records)
    state_path.write_text(json.dumps({
        "bags": f"WQ1|Steve|?|111|bags|{now}|{wallet_copper}|3478,10",
        "faction": f"WQ1|Steve|?|111|faction|{after - 30}|",
        "wallet": f"WQ1|Steve|?|111|wallet|{listed_at}|4,{after - 5},{before_cash};5,{listed_at},{wallet_copper}|389665760,{listed_at}",
        "auction_journal_v1": packet,
        "_auction_checkpoints": [packet],
    }))

    bag = passive_bag_stock(db, cfg, now, state_path=state_path, include_post_evidence=True)
    obs = matching_auction(
        bag, item=3478, quantity=69, unit_price=59, hours=24,
        after=after, before_cash=before_cash, deposit_cap=100,
    )
    if expected_ok:
        assert obs is not None
        assert obs["status"] == "listing_observed"
        assert obs["auction_id"] == 389665760
    else:
        assert obs is None
    db.close()


def test_journal_only_enforces_chronology_epoch_order_and_typed_ends_at():
    now = 1_796_566_900
    after = now - 20
    listed_at = now - 4
    before_cash = 150_000
    wallet_copper = 149_931
    wallet = {
        "changes": [(4, after - 5, before_cash), (5, listed_at, wallet_copper)],
        "created": {389665760: listed_at},
    }

    def run(journal):
        return matching_auction(
            {
                "observed_at": now, "wallet_copper": wallet_copper,
                "posting_wallet": wallet, "auction_journal": journal,
            },
            item=3478, quantity=69, unit_price=59, hours=24,
            after=after, before_cash=before_cash, deposit_cap=100,
        )

    base_created = {
        "epoch": 77, "seq": 10, "at": listed_at, "kind": "created_signal",
        "market": "faction", "auctionID": 389665760,
    }
    base_appeared = {
        "epoch": 77, "seq": 11, "at": listed_at + 1, "kind": "appeared",
        "market": "faction", "auctionID": 389665760, "item": 3478,
        "quantity": 69, "status": 0, "unitPrice": 59, "total": 4071,
        "rawBuyout": 59, "endsAt": listed_at + 24 * 3600,
    }

    assert run({"epoch": 77, "stamp": listed_at + 1, "events": [base_created, base_appeared]})["auction_id"] == 389665760
    # Missing created_signal in journal
    assert run({"epoch": 77, "stamp": listed_at + 1, "events": [base_appeared]}) is None
    # appeared precedes created_signal in seq
    assert run({
        "epoch": 77, "stamp": listed_at + 1,
        "events": [{**base_appeared, "seq": 9, "at": listed_at}, base_created],
    }) is None
    # Epoch mismatch
    assert run({
        "epoch": 77, "stamp": listed_at + 1,
        "events": [base_created, {**base_appeared, "epoch": 78}],
    }) is None
    # Missing total
    no_total = dict(base_appeared)
    no_total.pop("total")
    assert run({"epoch": 77, "stamp": listed_at + 1, "events": [base_created, no_total]}) is None
    # Invalid / non-int endsAt
    for bad_ends in (None, True, 0, -5, "1796653200"):
        assert run({
            "epoch": 77, "stamp": listed_at + 1,
            "events": [base_created, {**base_appeared, "endsAt": bad_ends}],
        }) is None


def test_positive_debit_on_new_sources_requires_anchored_consecutive_wallet_while_preserving_legacy():
    now = 1_796_566_900
    after = now - 20
    listed_at = now - 4
    before_cash = 150_000
    wallet_copper = 149_931

    owned = {
        "at": listed_at + 1,
        "rows": [{
            "auctionID": 389665760, "item": 3478, "quantity": 69, "status": 0,
            "unit_price_copper": 59, "expires_at": listed_at + 24 * 3600,
        }],
    }
    journal = {
        "epoch": 77,
        "stamp": listed_at + 1,
        "events": [
            {"epoch": 77, "seq": 10, "at": listed_at, "kind": "created_signal", "market": "faction", "auctionID": 389665760},
            {
                "epoch": 77, "seq": 11, "at": listed_at + 1, "kind": "appeared",
                "market": "faction", "auctionID": 389665760, "item": 3478,
                "quantity": 69, "status": 0, "unitPrice": 59, "total": 4071,
                "rawBuyout": 59, "endsAt": listed_at + 24 * 3600,
            },
        ],
    }
    single_wallet = {"changes": [(5, listed_at, wallet_copper)], "created": {389665760: listed_at}}
    anchored_saved = {"revision": 4, "amount": before_cash, "at": after - 5}
    same_rev_saved = {"revision": 5, "amount": wallet_copper, "at": listed_at + 1}

    def observe(bag):
        return matching_auction(
            bag, item=3478, quantity=69, unit_price=59, hours=24,
            after=after, before_cash=before_cash, deposit_cap=100,
        )

    # Missing posting_wallet on owned_checkpoint or journal-only must NOT confirm positive debit.
    assert observe({"observed_at": now, "wallet_copper": wallet_copper, "owned_checkpoint": owned}) is None
    journal_only_no_wallet = {"observed_at": now, "wallet_copper": wallet_copper, "auction_journal": journal}
    assert observe(journal_only_no_wallet) is None
    assert pending_creation_signal(journal_only_no_wallet, after, before_cash, 100) == (389665760, listed_at)

    # Unanchored single wallet change (no saved_wallet, or saved_wallet already at same revision) must NOT confirm.
    for extra in ({}, {"saved_wallet": same_rev_saved}):
        owned_single = {
            "observed_at": now, "wallet_copper": wallet_copper,
            "owned_checkpoint": owned, "posting_wallet": single_wallet, **extra,
        }
        journal_single = {
            "observed_at": now, "wallet_copper": wallet_copper,
            "auction_journal": journal, "posting_wallet": single_wallet, **extra,
        }
        assert observe(owned_single) is None
        assert observe(journal_single) is None
        assert pending_creation_signal(journal_single, after, before_cash, 100) == (389665760, listed_at)

    # Single wallet change anchored by independently observed previous revision+amount DOES confirm.
    assert observe({
        "observed_at": now, "wallet_copper": wallet_copper,
        "owned_checkpoint": owned, "posting_wallet": single_wallet, "saved_wallet": anchored_saved,
    })["auction_id"] == 389665760
    assert observe({
        "observed_at": now, "wallet_copper": wallet_copper,
        "auction_journal": journal, "posting_wallet": single_wallet, "saved_wallet": anchored_saved,
    })["auction_id"] == 389665760

    # Legacy faction packet without posting_wallet continues to confirm as before.
    faction_packet = f"WQ1|Steve|?|111|faction|{listed_at + 1}|3478,69,0,59,4071,{listed_at + 24 * 3600},389665760"
    faction = _parse_wq1_faction(faction_packet, "Steve-?", 111, now)
    assert observe({"observed_at": now, "wallet_copper": wallet_copper, "faction": faction})["auction_id"] == 389665760


def test_passive_bag_stock_keeps_expensive_reads_opt_in(tmp_path, monkeypatch):
    now = 1_796_566_900
    listed_at = now - 4
    before_cash = 150_000
    wallet_copper = 149_931
    db, cfg = _setup_alias_db(
        tmp_path,
        saved_wallet={"realm": "?", "house": 111, "at": now - 30, "amount": before_cash, "revision": 4},
    )
    state_path = tmp_path / "character-state.json"
    journal_pkt = _journal_packet(
        stamp=listed_at + 1, epoch=1_796_560_000, first=10,
        records=[{"at": listed_at, "kind": "created_signal", "currentScope": True, "market": "faction", "auctionID": 389665760}],
    )
    state_path.write_text(json.dumps({
        "bags": f"WQ1|Steve|?|111|bags|{now}|{wallet_copper}|3478,10",
        "wallet": f"WQ1|Steve|?|111|wallet|{listed_at}|5,{listed_at},{wallet_copper}|389665760,{listed_at}",
        "owned_checkpoint_v1": _owned_checkpoint_packet(
            owner="Steve Hammerface-?", stamp=listed_at + 1, raw_at=listed_at,
            aid=389665760, item=3478, quantity=69, unit_price=59,
        ),
        "auction_journal_v1": journal_pkt,
        "_auction_checkpoints": [journal_pkt],
    }))

    capture_reads = []
    real_saved = craft_execution.saved

    def spy_saved(conn, key="account"):
        if key == "capture":
            capture_reads.append(key)
        return real_saved(conn, key)

    monkeypatch.setattr(craft_execution, "saved", spy_saved)

    default_bag = passive_bag_stock(db, cfg, now, state_path=state_path)
    assert default_bag is not None
    assert capture_reads == []
    assert "owned_checkpoint" not in default_bag
    assert "auction_journal" not in default_bag
    assert "saved_wallet" not in default_bag
    assert "posting_wallet" in default_bag

    observer_bag = passive_bag_stock(db, cfg, now, state_path=state_path, include_post_evidence=True)
    assert observer_bag is not None
    assert capture_reads == ["capture"]
    assert "owned_checkpoint" in observer_bag
    assert "auction_journal" in observer_bag
    assert observer_bag["saved_wallet"] == {"at": now - 30, "amount": before_cash, "revision": 4}
    db.close()


def test_reconcile_followup_does_not_publish_blind_wqcheckpoint_loop(tmp_path, monkeypatch, capsys):
    data = tmp_path / "data"
    data.mkdir()
    with sqlite3.connect(data / "research.sqlite3"):
        pass

    start = 1_796_588_640
    monkeypatch.setattr(post_observe, "ROOT", tmp_path)
    monkeypatch.setattr(post_observe, "config", lambda: {"character": "Steve-?", "house": 111})
    monkeypatch.setattr(post_observe, "_strategy_active", lambda _: True)
    monkeypatch.setattr(post_observe, "passive_bag_stock", lambda *_: None)
    post_observe.main([
        "--item", "279968", "--quantity", "20", "--unit-price", "73", "--hours", "24",
        "--after", str(start), "--before", str(start + 20), "--wallet-before", "166179",
        "--deposit-cap", "20", "--wait-seconds", "0",
    ])
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == "listing_not_observed"
    followup = receipt["reconcile_followup"]
    assert followup["read_only"] is True
    assert followup["duplicate_post_authorized"] is False
    assert followup["requires_idle_collection"] is True
    assert followup["collect_argv"] == ["./wowq", "collect", "--receipt", "--station", "auction_house"]
    assert "game_command" not in followup
    assert "recheck_argv" not in followup
