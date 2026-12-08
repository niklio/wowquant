"""Read the inventory views collected during one owner handback."""

from collections import defaultdict

from .character_identity import resolve_auctions_by_char, resolve_inventory_entry
from .store import saved, table_get


def _fresh(at, after, now):
    return type(at) is int and after < at <= now


def _counts(values):
    if not isinstance(values, dict):
        return None
    result = {}
    for item, count in values.items():
        if not str(item).isdecimal() or int(item) <= 0 or type(count) is not int or count < 0:
            return None
        key = str(int(item))
        if key != str(item):
            return None
        if count:
            result[key] = count
    return result


def _auction_stock(snapshot, at):
    rows = snapshot.get("rows")
    if not isinstance(rows, (dict, list)):
        return None
    quantities = defaultdict(int)
    seen = set()
    live_ends = []
    for row in rows.values() if isinstance(rows, dict) else rows:
        if not isinstance(row, dict):
            return None
        item, qty, status, end, auction_id = (table_get(row, key) for key in (1, 2, 4, 5, 6))
        if status in ("sold", "expired", "cancelled", "canceled"):
            continue
        if (not isinstance(status, str) or any(type(n) is not int or n <= 0 for n in (item, qty, end, auction_id))
                or end <= at or auction_id in seen):
            return None
        seen.add(auction_id)
        live_ends.append(end)
        quantities[str(item)] += qty
    return dict(quantities), live_ends


def inventory_baseline(db, cfg, after, now):
    account, capture = saved(db), saved(db, "capture")
    character = cfg["character"]
    places, missing = {}, {}
    for place in ("bags", "bank", "mail"):
        identity, source = resolve_inventory_entry(account, cfg, now, place=place)
        source = source or {}
        at = source.get("at", {}).get(place)
        counts = _counts(source.get("places", {}).get(place))
        if not _fresh(at, after, now) or counts is None:
            missing[place] = "Capture a complete post-handoff observation."
            continue
        if place == "mail":
            name, _, realm = character.partition("-")
            inbox = capture.get("mailboxes", {}).get(name, {})
            inbox_at = inbox.get("at")
            total = inbox.get("total")
            loaded = inbox.get("loaded")
            if (inbox.get("complete") is not True or inbox.get("house") != cfg["house"]
                    or inbox.get("realm") != realm or not _fresh(inbox_at, after, now)
                    or abs(inbox_at - at) > 5 or type(total) is not int or type(loaded) is not int
                    or not 0 <= total <= loaded):
                missing[place] = "Open the inbox and capture every attachment after the full inbox loads."
                continue
        places[place] = {"observed_at": at, "identity": identity, "quantities": counts}

    markets, auction_counts, auction_ends = {}, defaultdict(int), []
    for market in ("f", "bw"):
        identity, snapshot = resolve_auctions_by_char(account, cfg, now, market_key=market)
        snapshot = snapshot or {}
        at = snapshot.get("at")
        stock = _auction_stock(snapshot, at or 0)
        if market == "bw" and not _fresh(at, after, now) and (not stock or not any(e > after for e in stock[1])):
            continue
        if not _fresh(at, after, now) or stock is None:
            missing["ah" if market == "f" else "ah_neutral"] = "Refresh the full My Auctions list."
            continue
        markets[market] = {"observed_at": at, "identity": identity}
        for item, qty in stock[0].items():
            auction_counts[item] += qty
        auction_ends.extend(stock[1])
    if "f" in markets and not missing.keys() & {"ah", "ah_neutral"}:
        places["ah"] = {"observed_at": max(m["observed_at"] for m in markets.values()),
                        "markets": markets, "quantities": dict(auction_counts)}
    if "mail" in places and auction_ends and min(auction_ends) <= now:
        if any(end > places["mail"]["observed_at"] and end <= now for end in auction_ends):
            missing["mail"] = "Refresh mail after an auction expired during the inventory pass."
        missing["ah"] = "Refresh My Auctions after a listing expired during the inventory pass."
    observed = {place: row["observed_at"] for place, row in places.items()}
    if not missing and observed["bags"] < max(observed.values()):
        missing["bags"] = "Capture bags after the final bank, mailbox, or auction observation."
    if missing:
        return {"status": "capture_inventory", "observations": observed, "missing": missing}
    totals = defaultdict(int)
    for source in places.values():
        for item, qty in source["quantities"].items():
            totals[item] += qty
    return {"status": "reconciled", "character": character, "house": cfg["house"],
            "observed_at": max(observed.values()), "observations": observed,
            "places": places, "total_units_by_item": dict(totals)}
