"""Match unsaved posting deposits to the current claim's newly created auctions."""

from collections import defaultdict


def posting_window(bag, capture, cfg, claim, terms_by_item, saved_cash, max_age):
    """Return claim-local debits only when the entire wallet delta is matched."""
    wallet = bag.get("posting_wallet")
    if not wallet or bag.get("source") != "passive_character_feed":
        return None
    faction = max(
        (snapshot for snapshot in (bag.get("owned_checkpoint"), bag.get("faction"))
         if snapshot and snapshot["at"] <= bag["observed_at"]),
        key=lambda snapshot: snapshot["at"], default=None,
    )
    if faction is None:
        return None

    character = cfg["character"]
    name, _, realm = character.partition("-")
    house = cfg["house"]
    saved_wallet = capture.get("wallets", {}).get(name) or {}
    saved_auctions = capture.get("ownedAuctions", {}).get(f"{character}@{house}:faction") or {}
    at = saved_wallet.get("at")
    revision = saved_wallet.get("revision")
    auction_at = saved_auctions.get("at")
    if (saved_wallet.get("realm") != realm or saved_wallet.get("house") != house
            or saved_wallet.get("amount") != saved_cash or type(saved_cash) is not int
            or not 0 <= bag["wallet_copper"] < saved_cash
            or type(at) is not int or type(auction_at) is not int or type(revision) is not int
            or not claim["claimed_at"] < auction_at <= at < faction["at"] <= bag["observed_at"]
            or bag["observed_at"] - at > max_age
            or saved_auctions.get("character") != name or saved_auctions.get("realm") != realm
            or saved_auctions.get("house") != house or saved_auctions.get("market") != "faction"
            or saved_auctions.get("complete") is not True):
        return None

    changes = [(r, t, cash) for r, t, cash in wallet["changes"] if r > revision]
    if not changes or changes[0][0] != revision + 1 or not at < changes[0][1]:
        return None
    created = {auction_id: when for auction_id, when in wallet["created"].items() if when > at}
    saved_rows = saved_auctions.get("rows")
    if isinstance(saved_rows, dict):
        saved_rows = saved_rows.values()
    elif not isinstance(saved_rows, list):
        return None
    baseline = defaultdict(list)
    for row in saved_rows:
        auction_id = row.get("auctionID")
        if type(auction_id) is not int or auction_id < 1:
            return None
        baseline[auction_id].append(row)

    lots = defaultdict(list)
    for row in faction["rows"]:
        lots[row["auctionID"]].append(row)
    new_ids = lots.keys() - baseline
    missing = baseline.keys() - lots.keys()
    if any(row.get("status") != 1 or type(row.get("endsAt")) is not int
           or not 0 < row["endsAt"] <= faction["at"]
           for aid in missing for row in baseline[aid]):
        return None
    if new_ids != created.keys() or len(new_ids) != len(changes):
        return None

    postings = defaultdict(list)
    matched = set()
    for (_, changed_at, cash) in changes:
        debit = saved_cash - cash
        saved_cash = cash
        candidates = [aid for aid, created_at in created.items() if abs(changed_at - created_at) <= 2]
        if debit <= 0 or len(candidates) != 1 or candidates[0] in matched:
            return None
        aid = candidates[0]
        matched.add(aid)
        rows = lots[aid]
        item = rows[0]["item"]
        terms = terms_by_item.get(item)
        price = rows[0]["unit_price_copper"]
        created_at = created[aid]
        if (not terms or type(price) is not int or price < terms["target_copper"]
                or created_at > faction["at"]
                or any(row["item"] != item or row["unit_price_copper"] != price or row["status"] not in (0, 1)
                       for row in rows)):
            return None
        # Sold rows can replace the original expiry with mail delivery time.
        for row in rows:
            expires = row["expires_at"]
            if row["status"] == 0 and (expires is None or abs(expires - created_at - terms["listing_hours"] * 3600) > 2):
                return None
        postings[item].append({
            "auction_id": aid, "units": sum(row["quantity"] for row in rows), "deposit_copper": debit,
            "active_units": sum(row["quantity"] for row in rows if row["status"] == 0),
            "posted_at": created_at,
        })
    if saved_cash != bag["wallet_copper"]:
        return None
    return {"cash_copper": saved_cash, "saved_wallet_at": at, "postings": dict(postings)}
