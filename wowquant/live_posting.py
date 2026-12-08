"""Confirm a listing from its native creation, owned rows, and recorded deposit."""

from .character_identity import resolve_character_identities
from .live_ledger import ledger_rows
from .live_quote import array


def live_posting_enabled(cfg):
    return all(cfg.get(flag) for flag in (
        "executor_live_bags_enabled", "executor_live_ledger_enabled",
        "executor_live_owned_enabled", "executor_live_auction_journal_enabled",
    ))


def verify_live_post(cfg, account, bag, owned, journal, expected):
    character, _, realm = cfg["character"].partition("-")
    auction = expected["auction_id"]
    item, amount, price = (expected[key] for key in ("item", "quantity", "unit_price"))
    started, listed = expected["after"], expected["listed_at"]
    if not started <= listed <= owned["raw"]["at"] <= bag["at"]:
        raise ValueError("Listing evidence falls outside the posting observation window")
    outcomes = [row for row in array(owned["raw"]["rows"]) if row["auctionID"] == auction]
    if (not outcomes or sum(row["quantity"] for row in outcomes) != amount
            or any(row["item"] != item or row.get("unitPrice") != price for row in outcomes)):
        raise ValueError("The complete live auction rows do not match the observed posting")
    created = [
        event for event in journal["events"]
        if event["kind"] == "created_signal" and event.get("auctionID") == auction
        and (event.get("character"), event.get("realm"), event.get("house"), event.get("market"))
        == (character, realm, cfg["house"], "faction")
        and started <= event["at"] <= owned["raw"]["at"] and abs(listed - event["at"]) <= 2
    ]
    if len(created) != 1:
        raise ValueError("No unique native creation event matches the observed posting")
    if bag["wallet"]["amount"] != expected["wallet_after"]:
        raise ValueError("Live wallet differs from the observed listing receipt")
    resolution = resolve_character_identities(cfg, account)
    if not resolution.valid:
        raise ValueError("Unable to verify the native ledger character for this listing")
    debit = expected["wallet_before"] - expected["wallet_after"]
    if debit < 0:
        raise ValueError("Posting evidence would credit the wallet")
    deposits = [
        row for row in ledger_rows(account)
        if row.get("type") == "deposit" and row.get("itemID") == item
        and row.get("char") in resolution.identities and row.get("ah") in ("f", None)
        and row.get("qty") == amount and row.get("amount", 0) == debit
        and started <= row["t"] <= owned["raw"]["at"] + 2 and abs(row["t"] - created[0]["at"]) <= 2
    ]
    if (debit and len(deposits) != 1) or (not debit and len(deposits) > 1):
        raise ValueError("No unique native deposit matches the observed posting debit")
    return {"auction_id": auction, "item": item, "quantity": amount, "unit_price_copper": price,
            "created_at": created[0]["at"], "owned_observed_at": owned["raw"]["at"],
            "wallet_copper": bag["wallet"]["amount"], "wallet_debit_copper": debit,
            "journal_seq": created[0]["seq"]}
