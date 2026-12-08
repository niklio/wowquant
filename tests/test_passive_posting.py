from copy import deepcopy

import pytest

from wowquant.craft_execution import _parse_wq1_posting_wallet
from wowquant.passive_posting import posting_window


def inputs():
    bag = {
        "source": "passive_character_feed", "observed_at": 111, "wallet_copper": 992,
        "posting_wallet": _parse_wq1_posting_wallet(
            "WQ1|Steve|?|111|wallet|108|21,104,997;22,108,992|91,104;92,108",
            "Steve-?", 111, 111, 992,
        ),
        "faction": {"at": 109, "rows": [
            {"auctionID": 8, "item": 900, "quantity": 1, "status": 0},
            {"auctionID": 91, "item": 10, "quantity": 5, "status": 1,
             "unit_price_copper": 46, "expires_at": 3704},
            {"auctionID": 91, "item": 10, "quantity": 15, "status": 0,
             "unit_price_copper": 46, "expires_at": 86504},
            {"auctionID": 92, "item": 10, "quantity": 20, "status": 1,
             "unit_price_copper": 46, "expires_at": 3708},
        ]},
    }
    capture = {
        "wallets": {"Steve": {"at": 101, "revision": 20, "amount": 1000, "house": 111, "realm": "?"}},
        "ownedAuctions": {"Steve-?@111:faction": {
            "at": 100, "character": "Steve", "realm": "?", "house": 111,
            "market": "faction", "complete": True, "rows": [{"auctionID": 8}],
        }},
    }
    cfg = {"character": "Steve-?", "house": 111}
    return bag, capture, cfg, {"claimed_at": 80}, {10: {"target_copper": 46, "listing_hours": 24}}, 1000, 900


def test_exact_consecutive_deposits_account_for_partial_and_full_sales():
    result = posting_window(*inputs())
    assert result == {"cash_copper": 992, "saved_wallet_at": 101, "postings": {10: [
        {"auction_id": 91, "units": 20, "deposit_copper": 3, "active_units": 15, "posted_at": 104},
        {"auction_id": 92, "units": 20, "deposit_copper": 5, "active_units": 0, "posted_at": 108},
    ]}}


def test_latest_complete_owned_checkpoint_reconciles_even_with_stale_legacy_faction():
    args = inputs()
    bag = args[0]
    expected = posting_window(*args)
    bag["owned_checkpoint"] = bag["faction"]
    bag["faction"] = {"at": 100, "rows": []}
    assert posting_window(*args) == expected

    # A newer complete snapshot missing an auction invalidates the older witness.
    bag["faction"] = {"at": 110, "rows": bag["owned_checkpoint"]["rows"][:-1]}
    assert posting_window(*args) is None


@pytest.mark.parametrize("status,matures,allowed", [(1, 108, True), (1, 110, False), (0, 108, False)])
def test_payout_maturity_allows_only_known_sold_lots_to_disappear(status, matures, allowed):
    args = inputs()
    bag, capture = args[:2]
    bag["faction"]["rows"].pop(0)
    capture["ownedAuctions"]["Steve-?@111:faction"]["rows"] = [
        {"auctionID": 8, "status": status, "endsAt": matures},
    ]
    result = posting_window(*args)
    assert (result is not None) is allowed
    if allowed:
        assert result["cash_copper"] == 992


@pytest.mark.parametrize("packet", [
    "WQ1|Steve|?|111|wallet|108|21,104,997;23,108,992|91,104;92,108",
    "WQ1|Steve|?|111|wallet|108|21,104,997;22,108,994|91,104;92,108",
    "WQ1|Steve|?|111|wallet|108|21,104,997;22,108,992|91,104;91,108",
    "WQ1|Steve|?|111|wallet|108|21,104,997;22,108,992|91,104;92,112",
    "WQ1|Steve|?|112|wallet|108|21,104,997;22,108,992|91,104;92,108",
])
def test_wallet_wire_rejects_broken_identity_time_conservation_or_sequence(packet):
    assert _parse_wq1_posting_wallet(packet, "Steve-?", 111, 111, 992) is None


@pytest.mark.parametrize("issue", ["ambiguous", "missing", "credit", "outside_claim", "wrong_duration", "gap"])
def test_unmatched_wallet_or_lot_evidence_keeps_the_hold(issue):
    args = deepcopy(inputs())
    bag = args[0]
    if issue == "ambiguous":
        bag["posting_wallet"]["created"][92] = 105
    elif issue == "missing":
        bag["faction"]["rows"].pop()
    elif issue == "credit":
        bag["posting_wallet"]["changes"][0] = (21, 104, 1002)
    elif issue == "outside_claim":
        bag["faction"]["rows"][-1]["item"] = 900
    elif issue == "wrong_duration":
        bag["faction"]["rows"][2]["expires_at"] = 7304
    elif issue == "gap":
        bag["posting_wallet"]["changes"][0] = (23, 104, 997)
    assert posting_window(*args) is None
