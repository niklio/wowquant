"""Ingest complete market scans from the live CharacterFeed cache."""

import json
import re
from pathlib import Path
import time

from .store import insert_depth_book, record_live_personal, saved

MAX_PACKET_BYTES = 12_000
SCAN_FORMATS = ("commodity_scan_v1", "market_scan_v2")
AUCTION_DELTA = re.compile(r"-?[0-9a-z]{1,10}")
TIER_FLAGS = ("unbuyable", "ownershipSafe", "containsOwnerItem", "containsAccountItem")
BOOK_FIELDS = {
    "item", "kind", "ts", "market", "faction", "realm", "character", "house",
    "resultCount", "complete", "ownershipSafe", "tiers",
}
TIER_FIELDS = {"price", "qty", "own", *TIER_FLAGS}


def array(value):
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        return [value[str(i)] for i in range(1, len(value) + 1)]
    raise ValueError("Expected a Lua array")


def parse_integers(text):
    parts = text.split(",")
    if any(not part.isascii() or not part.isdecimal() or len(part) > 15 for part in parts):
        raise ValueError("Invalid numeric field")
    return tuple(int(part) for part in parts)


def decode_ownership(flags):
    if flags >= 1 << len(TIER_FLAGS):
        raise ValueError("Unrecognized ownership flags")
    return {key: bool(flags & (1 << bit)) for bit, key in enumerate(TIER_FLAGS)}


def valid_ownership(tier):
    return (
        tier["ownershipSafe"] is True and tier["qty"] > 0 and tier["price"] > 0
        and tier["own"] == (tier["qty"] if tier["unbuyable"] else 0)
        and not ((tier["containsOwnerItem"] or tier["containsAccountItem"]) and not tier["unbuyable"])
    )


def decode_item_rows(parts, count, unresolved_total):
    encoded_links, encoded_templates, encoded_rows = parts
    links = [bytes.fromhex(link).decode("utf-8") for link in encoded_links.split(":")] if encoded_links else []
    templates = []
    for template in encoded_templates.split(":") if encoded_templates else ():
        price, qty, flags, stack, unresolved, link = parse_integers(template)
        ownership = decode_ownership(flags)
        tier = {"price": price, "qty": qty, "own": qty if ownership["unbuyable"] else 0, **ownership,
                "auctionCount": 1, "indivisible": True, "groupedResult": unresolved > 0,
                "unresolvedQuantity": unresolved}
        if (not valid_ownership(tier) or link > len(links) or (link and not links[link - 1])
                or (unresolved and (qty != 1 or stack != 1))):
            raise ValueError("Invalid item result template")
        if stack:
            tier["stack"] = stack
        if link:
            tier["link"] = links[link - 1]
        templates.append(tier)
    rows = []
    seen = set()
    auction = 0
    for row in encoded_rows.split(":") if encoded_rows else ():
        delta, encoded_template = row.split(",")
        if not AUCTION_DELTA.fullmatch(delta):
            raise ValueError("Invalid auction ID delta")
        auction += int(delta, 36)
        template, = parse_integers(encoded_template)
        if not 0 < auction < 10**15 or auction in seen or not 1 <= template <= len(templates):
            raise ValueError("Missing, repeated, or unresolved auction ID")
        seen.add(auction)
        rows.append({"auctionID": auction, **templates[template - 1]})
    if count != len(rows) or unresolved_total != sum(tier["unresolvedQuantity"] for tier in rows):
        raise ValueError("Item rows do not match the complete search result")
    return rows


def validate_book(book, *, item, character, realm, house, faction, start, end):
    if (set(book) != BOOK_FIELDS or (book["item"], book["character"], book["realm"], book["house"], book["faction"])
            != (item, character, realm, house, faction)
            or book["kind"] != "commodity" or book["market"] != "faction"
            or book["complete"] is not True or book["ownershipSafe"] is not True
            or not start <= book["ts"] <= end):
        raise ValueError("Book is not a complete commodity observation from this scan")
    rows = array(book["tiers"])
    if not 0 <= len(rows) == book["resultCount"] <= 2000:
        raise ValueError("Book count differs from the captured tiers")
    for tier in rows:
        if (set(tier) != TIER_FIELDS or any(type(tier[key]) is not bool for key in TIER_FLAGS)
                or not valid_ownership(tier)):
            raise ValueError("A tier has incomplete or contradictory ownership evidence")
    return rows


def decode_scan(packet, *, character, realm, house, faction, now, maximum_age):
    if not 0 < len(packet) <= MAX_PACKET_BYTES:
        raise ValueError("Invalid packet size")
    header, *lines = packet.decode().split("\n")
    version, name, observed_realm, observed_house, kind, end, start, observed_faction, ordered_items = header.split("|")
    expected_items = parse_integers(ordered_items)
    house_id, end, start = parse_integers(",".join((observed_house, end, start)))
    if ((version, name, observed_realm, house_id, observed_faction)
            != ("WQ1", character, realm or "?", house, faction) or kind not in SCAN_FORMATS
            or not 0 < start <= end <= now or now - start > maximum_age
            or not 1 <= len(lines) == len(expected_items) <= 25):
        raise ValueError("Unknown, stale, or mismatched observation")
    result = {}
    for body in lines:
        record, *tiers = body.split(";")
        item, offset, count, has_realm, *item_meta = parse_integers(record)
        if (item in result or item <= 0 or count > 2000 or has_realm not in (0, 1) or offset > end - start):
            raise ValueError("Duplicate item or incomplete book")
        book_realm = observed_realm if has_realm else ""
        book = {"item": item, "ts": start + offset, "market": "faction", "faction": faction,
                "realm": book_realm, "character": character, "house": house, "resultCount": count,
                "complete": True, "ownershipSafe": True}
        if item_meta:
            if kind != "market_scan_v2":
                raise ValueError("Item results require the mixed scan format")
            level, unresolved = item_meta
            rows = decode_item_rows(tiers, count, unresolved)
            book.update(kind="item", variant=False, unresolvedGroupedItemQuantity=unresolved,
                        itemKey={"itemID": item, "itemLevel": level, "itemSuffix": 0, "battlePetSpeciesID": 0})
        else:
            rows = []
            for tier in tiers:
                price, qty, own, flags = parse_integers(tier)
                rows.append({"price": price, "qty": qty, "own": own, **decode_ownership(flags)})
            book["kind"] = "commodity"
        book["tiers"] = {str(i): row for i, row in enumerate(rows, 1)}
        if book["kind"] == "commodity":
            validate_book(book, item=item, character=character, realm=book_realm, house=house,
                          faction=faction, start=start, end=end)
        result[item] = book
    if tuple(result) != expected_items:
        raise ValueError("Scan differs from the declared item list")
    return {"started_at": start, "finished_at": end, "items": list(result), "books": result}


def capture_book_key(item, book):
    return f"i:{item}:0" if book["kind"] == "item" else f"c:{item}"


def import_commodity_scan(db, cfg, scan, observed_at):
    """Stage the received scan and all of its books in the same transaction."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        capture = saved(db, "capture")
        outcome = project_market_scan(db, cfg, scan, observed_at, capture)
        if outcome == "ingested":
            record_live_personal(db, "capture", capture, observed_at)
        return outcome


def project_market_scan(db, cfg, scan, observed_at, capture):
    """Apply a verified scan as part of an existing collection transaction."""
    character = cfg["character"].partition("-")[0]
    start, end, items = scan["started_at"], scan["finished_at"], scan["items"]
    snapshot = {"startedAt": start, "finishedAt": end, "character": character, "house": cfg["house"],
                "requested": len(items), "complete": len(items), "status": "finished",
                "items": items, "failed": [], "passed": items}
    prior = capture.get("depthScan") or {}
    previous_start = prior.get("startedAt", 0)
    if previous_start > start:
        return "obsolete"
    if previous_start == start:
        identity = (prior.get("character"), prior.get("house"), prior.get("finishedAt"), array(prior.get("items", [])))
        if identity != (character, cfg["house"], end, items):
            raise ValueError("A different scan already has this start time")
        current = capture.get("books") or {}
        if not all(current.get(capture_book_key(item, book)) == book for item, book in scan["books"].items()):
            raise ValueError("A different set of books already has this scan identity")
        return "duplicate"
    all_books = capture.setdefault("books", {})
    for item, book in scan["books"].items():
        key = capture_book_key(item, book)
        prior_book = all_books.get(key) or {}
        if prior_book.get("ts", 0) > book["ts"]:
            return "obsolete"
    for item, book in scan["books"].items():
        key = capture_book_key(item, book)
        all_books[key] = book
        insert_depth_book(db, book, observed_at)
    capture["depthScan"] = snapshot
    capture["liveScanBookKeys"] = [capture_book_key(item, book) for item, book in scan["books"].items()]
    capture["liveCommodityScanAt"] = observed_at
    return "ingested"



def await_commodity_scan(cfg, after, items, wait_seconds=28):
    """Wait for the exact requested scan without changing game or database state."""
    from .craft_execution import DEFAULT_PASSIVE_CHARACTER_STATE

    path = cfg.get("passive_character_state_path", DEFAULT_PASSIVE_CHARACTER_STATE)
    if not path:
        return None
    character, _, realm = cfg["character"].partition("-")
    maximum_age = int(cfg["max_depth_age_minutes"] * 60)
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            snapshot = json.loads(Path(path).read_bytes())
            for kind in reversed(SCAN_FORMATS):
                wire = snapshot.get(kind)
                if type(wire) is not str:
                    continue
                try:
                    scan = decode_scan(wire.encode(), character=character, realm=realm, house=cfg["house"],
                                       faction=cfg["faction"], now=int(time.time()), maximum_age=maximum_age)
                except (UnicodeError, ValueError, TypeError, KeyError):
                    continue
                if scan["started_at"] >= after and scan["items"] == items:
                    return scan
        except (OSError, UnicodeError, ValueError, TypeError, AttributeError):
            pass
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(0.2, remaining))


def preserve_live_scan(disk, current):
    """Carry a newer imported live scan through a later SavedVariables read."""
    if type(current.get("liveCommodityScanAt")) is not int:
        return disk
    live = current.get("depthScan") or {}
    start = live.get("startedAt")
    disk_scan = disk.get("depthScan") or {}
    disk_start = disk_scan.get("startedAt", 0)
    if type(start) is not int or (type(disk_start) is int and disk_start > start):
        return disk
    if (disk_start == start and disk_scan.get("status") == "finished"
            and disk_scan.get("complete") == disk_scan.get("requested")
            and disk_scan.get("finishedAt", 0) >= live.get("finishedAt", 0)):
        return disk
    books = dict(disk.get("books") or {})
    keys = current.get("liveScanBookKeys") or [f"c:{item}" for item in array(live.get("items") or [])]
    for key in keys:
        book = (current.get("books") or {}).get(key)
        if book and book["ts"] > (books.get(key) or {}).get("ts", 0):
            books[key] = book
    return {**disk, "depthScan": live, "books": books, "liveScanBookKeys": keys,
            "liveCommodityScanAt": current["liveCommodityScanAt"]}
