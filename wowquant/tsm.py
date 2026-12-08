"""Point-in-time TradeSkillMaster public pricing priors for WoW Forever.

TSM's realm file is a slow cross-vendor price prior, not an execution book.
The region file is nested separately because its sale rate and sold-per-day
figures are region-wide and must never be interpreted as house-111 flow.
"""
import csv
import io
import json
import math
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

from .history import universe
from .store import getmeta, jdump, setmeta


PROVIDER = "tradeskillmaster"
URLS = {
    "realm": "https://public-data.tradeskillmaster.com/forever/us/realm/normal-alliance/items.csv",
    "region": "https://public-data.tradeskillmaster.com/forever/us/region/items.csv",
}
FIELDS = {
    "realm": ("itemId", "name", "marketValue", "minBuyout", "recent", "historical", "updatedAt"),
    "region": ("itemId", "name", "marketValue", "historical", "avgSalePrice", "saleRate", "soldPerDay", "updatedAt"),
}
MAX_BYTES = 2_000_000


def _timestamp(value):
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ValueError("TSM updatedAt must be an ISO 8601 UTC timestamp")
    try:
        parsed = datetime.fromisoformat(value.removesuffix("Z") + "+00:00")
    except ValueError as exc:
        raise ValueError("Invalid TSM updatedAt") from exc
    if parsed.tzinfo != timezone.utc:
        raise ValueError("TSM updatedAt must use UTC")
    return int(parsed.timestamp())


def _integer(value, field, positive=False):
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid TSM {field}") from exc
    if str(number) != value or number < (1 if positive else 0):
        raise ValueError(f"Invalid TSM {field}")
    return number


def _decimal(value, field, maximum=None):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid TSM {field}") from exc
    if not math.isfinite(number) or number < 0 or (maximum is not None and number > maximum):
        raise ValueError(f"Invalid TSM {field}")
    return number


def parse_csv(raw, scope, observed_at, wanted=None):
    """Validate one complete CSV before returning its event-time rows."""
    if scope not in FIELDS:
        raise ValueError("Unknown TSM scope")
    if not isinstance(raw, bytes) or not raw or len(raw) > MAX_BYTES:
        raise ValueError("Invalid TSM response size")
    try:
        text = raw.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError("TSM CSV is not UTF-8") from exc
    reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
    if tuple(reader.fieldnames or ()) != FIELDS[scope]:
        raise ValueError("Unexpected TSM CSV schema")
    rows = {}
    event_time = None
    wanted = None if wanted is None else set(wanted)
    for source in reader:
        if None in source or any(value is None for value in source.values()):
            raise ValueError("Malformed TSM CSV row")
        item = _integer(source["itemId"], "itemId", positive=True)
        if item in rows:
            raise ValueError("Duplicate TSM itemId")
        stamp = _timestamp(source["updatedAt"])
        if stamp > observed_at + 120:
            raise ValueError("TSM data event time is in the future")
        if event_time is None:
            event_time = stamp
        elif event_time != stamp:
            raise ValueError("TSM file mixes multiple event times")
        name = source["name"]
        if "\x00" in name or len(name) > 500:
            raise ValueError("Invalid TSM item name")
        if scope == "realm":
            payload = {
                "name": name,
                "market_value": _integer(source["marketValue"], "marketValue"),
                "min_buyout": _integer(source["minBuyout"], "minBuyout"),
                "recent": _integer(source["recent"], "recent"),
                "historical": _integer(source["historical"], "historical"),
            }
        else:
            payload = {
                "name": name,
                "market_value": _integer(source["marketValue"], "marketValue"),
                "historical": _integer(source["historical"], "historical"),
                "avg_sale_price": _integer(source["avgSalePrice"], "avgSalePrice"),
                "sale_rate": _decimal(source["saleRate"], "saleRate", maximum=1),
                "sold_per_day": _decimal(source["soldPerDay"], "soldPerDay"),
            }
        # Validate every source row, but retain only the strategy universe.
        if wanted is None or item in wanted:
            rows[item] = payload
        else:
            # Preserve duplicate detection even for filtered-out items.
            rows[item] = None
    if event_time is None:
        raise ValueError("Empty TSM CSV")
    if wanted is not None:
        rows = {item: payload for item, payload in rows.items() if item in wanted}
    return event_time, rows


def download(scope, state):
    """Conditionally retrieve one TSM file without downloading unchanged data."""
    headers = {
        "User-Agent": "WoWQuant/0.3 (personal auction research; cached)",
        "Accept": "text/csv",
    }
    if state.get("etag"):
        headers["If-None-Match"] = state["etag"]
    if state.get("last_modified"):
        headers["If-Modified-Since"] = state["last_modified"]
    request = urllib.request.Request(URLS[scope], headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            raw = response.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES:
                raise ValueError("TSM response exceeds size limit")
            return {
                "status": "ok",
                "raw": raw,
                "etag": response.headers.get("ETag"),
                "last_modified": response.headers.get("Last-Modified"),
            }
    except urllib.error.HTTPError as exc:
        if exc.code == 304:
            return {
                "status": "not_modified",
                "etag": exc.headers.get("ETag") or state.get("etag"),
                "last_modified": exc.headers.get("Last-Modified") or state.get("last_modified"),
            }
        raise


def _state_key(scope):
    return f"tsm_public_{scope}"


def refresh(db, cfg, now=None):
    """Refresh due TSM priors, at most once per documented update cadence."""
    now = int(now or time.time())
    wanted = set(universe(db, cfg, now))
    intervals = {
        "realm": float(cfg.get("tsm_realm_refresh_hours", 3)) * 3600,
        "region": float(cfg.get("tsm_region_refresh_hours", 24)) * 3600,
    }
    result = {"provider": PROVIDER, "status": "cached", "requested": 0,
              "added": 0, "wanted": len(wanted), "scopes": {}, "errors": []}
    for scope in ("realm", "region"):
        state = getmeta(db, _state_key(scope), {})
        if now - int(state.get("checked_at", 0)) < intervals[scope]:
            result["scopes"][scope] = "cached"
            continue
        result["requested"] += 1
        try:
            response = download(scope, state)
            if response["status"] == "not_modified":
                updated = {**state, "checked_at": now,
                           "etag": response.get("etag"),
                           "last_modified": response.get("last_modified")}
                with db:
                    setmeta(db, _state_key(scope), updated)
                result["scopes"][scope] = "not_modified"
                continue
            event_time, rows = parse_csv(response["raw"], scope, now, wanted)
            records = []
            for item, payload in rows.items():
                body = jdump(payload)
                existing = db.execute(
                    "SELECT payload FROM tsm_prices WHERE scope=? AND item=? AND updated_at=?",
                    (scope, item, event_time),
                ).fetchone()
                if existing and existing["payload"] != body:
                    raise ValueError("Conflicting TSM revision at one event time")
                if not existing:
                    records.append((scope, item, event_time, now, body))
            updated = {"checked_at": now, "updated_at": event_time,
                       "etag": response.get("etag"),
                       "last_modified": response.get("last_modified")}
            with db:
                db.executemany("INSERT INTO tsm_prices VALUES (?,?,?,?,?)", records)
                setmeta(db, _state_key(scope), updated)
            result["added"] += len(records)
            result["scopes"][scope] = "ok"
        except (OSError, ValueError, csv.Error, KeyError, TypeError) as exc:
            # Back off until the next normal cadence so a contract change or
            # outage cannot turn a five-minute collector into a tight loop.
            with db:
                setmeta(db, _state_key(scope), {**state, "checked_at": now})
            result["errors"].append({"scope": scope, "error": str(exc)[:200]})
            result["scopes"][scope] = "error"
    if result["errors"]:
        result["status"] = "partial" if result["added"] else "error"
    elif result["requested"]:
        result["status"] = "ok"
    return result


def latest_priors(db, items, asof):
    """Return causal realm and region priors for the requested item IDs."""
    items = sorted({int(item) for item in items})
    if not items:
        return {}
    placeholders = ",".join("?" for _ in items)
    query = (
        "SELECT scope,item,updated_at,fetched_at,payload FROM tsm_prices "
        f"WHERE item IN ({placeholders}) AND updated_at<=? AND fetched_at<=? "
        "ORDER BY item,scope,updated_at DESC,fetched_at DESC"
    )
    selected = {}
    for row in db.execute(query, [*items, int(asof), int(asof)]):
        key = (row["item"], row["scope"])
        if key in selected:
            continue
        selected[key] = {**json.loads(row["payload"]),
                         "updated_at": row["updated_at"], "fetched_at": row["fetched_at"]}
    result = {}
    for (item, scope), payload in selected.items():
        result.setdefault(item, {"provider": PROVIDER})[scope] = payload
    return result
