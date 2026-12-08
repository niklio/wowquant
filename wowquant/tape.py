"""US/EU faction-AH hourly price, depth and trade-flow observations from Auction House."""
import fcntl
import hashlib
import http.client
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .history import (Client, PROVIDER, RateLimited,
                      paired_feed_completion_holdovers, universe)
from .store import getmeta, jdump, market_sales, setmeta

FLOW = "auctionhouse-tk-hourly"
BOOK = "auctionhouse-tk-overview"
LEVELS = "auctionhouse-tk-ask-levels"
BOOK_REFRESH = "auctionhouse-tk-book-refresh"
BASE = "https://auctionhouse.tk.gg/api/m"
HOUR = 3600


@dataclass(frozen=True, slots=True)
class Quote:
    ts: int
    ask: int
    second: int | None
    listed: int
    depth: int
    sure: int | None = None
    low_trade: int | None = None
    listings: int | None = None
    sold: int | None = None
    trade_value: int | None = None
    high_trade: int | None = None
    added: int | None = None
    cancelled: int | None = None
    expired: int | None = None
    # Complete confirmed (``sure``) units by execution price for this hour.
    # ``None`` means the provider's capped trade detail could not reconcile to
    # the hourly aggregate, so consumers must retain the legacy conservative
    # all-or-none price-floor rule.  An empty tuple is a complete zero-sure
    # interval.
    sure_trades: tuple[tuple[int, int], ...] | None = None

    def __post_init__(self):
        if self.sure_trades is None:
            return
        if self.sure == 0 and isinstance(self.sure_trades, (list, tuple)) and not self.sure_trades:
            object.__setattr__(self, "sure_trades", ())
            return
        try:
            normalized=tuple((row[0],row[1]) for row in self.sure_trades)
        except (TypeError, IndexError) as exc:
            raise ValueError("Invalid confirmed price-level trade detail") from exc
        if (any(len(row)!=2 or type(price) is not int or price<=0
                or type(units) is not int or units<=0
                for row,(price,units) in zip(self.sure_trades,normalized))
                or self.sure is None
                or sum(units for _,units in normalized)!=self.sure
                or tuple(sorted(normalized))!=normalized):
            raise ValueError("Invalid confirmed price-level trade detail")
        object.__setattr__(self,"sure_trades",normalized)


def number(value, nullable=False):
    if value is None and nullable:
        return None
    if type(value) is not int or value < 0:
        raise ValueError("Invalid public quote, time or quantity")
    return value


def market_key(cfg):
    return f"{cfg.get('region', 'us')}-2-{cfg['house']}"


def verify_house(data, cfg):
    h = data["house"]
    if (h["key"] != market_key(cfg) or h["region"] != cfg.get("region", "us")
            or h["house"] != cfg["house"] or h["ruleset"] != 2):
        raise ValueError("Public history belongs to a different market")


def quote(ts_ms, fields, fetched, flow=False):
    ts = number(ts_ms) // 1000
    if ts <= 0 or ts > fetched:
        raise ValueError("Invalid public snapshot time")
    ask = number(fields.get("ask"), True) or 0
    listed = number(fields.get("listed"), True) or 0
    depth = number(fields.get("depth5"), True) or 0
    if depth > listed:
        raise ValueError("Depth exceeds listed quantity")
    return Quote(
        ts, ask, number(fields.get("ask2"), True), listed, depth,
        number(fields.get("sure"), True) if flow else None,
        number(fields.get("lo"), True) if flow else None,
        number(fields.get("listings"), True),
        number(fields.get("sold"), True) if flow else None,
        number(fields.get("value"), True) if flow else None,
        number(fields.get("hi"), True) if flow else None,
        number(fields.get("added"), True) if flow else None,
        number(fields.get("cancelled"), True) if flow else None,
        number(fields.get("expired"), True) if flow else None,
    )


def parse_series(data, cfg, item, fetched):
    verify_house(data, cfg)
    if data["item"]["id"] != item:
        raise ValueError("Public history belongs to a different item")
    s = data["series"]
    required=("ask", "ask2", "listed", "depth5", "sure", "lo")
    optional=("listings", "sold", "value", "hi", "added", "cancelled", "expired")
    if any(k not in s or len(s[k]) != len(s["t"]) for k in required):
        raise ValueError("Missing or misaligned hourly fields")
    if any(k in s and len(s[k]) != len(s["t"]) for k in optional):
        raise ValueError("Misaligned optional hourly fields")
    method = data.get("method") or {}
    raw_trades = data.get("trades")
    price_trades = None
    if raw_trades is not None:
        if not isinstance(raw_trades, list):
            raise ValueError("Invalid price-level trade detail")
        price_trades = {}
        for row in raw_trades:
            if not isinstance(row, (list, tuple)) or len(row) != 4:
                raise ValueError("Invalid price-level trade row")
            stamp_ms = number(row[0])
            price = number(row[1])
            units = number(row[2])
            sure = number(row[3], True)
            stamp = stamp_ms // 1000
            if (stamp <= 0 or stamp > fetched or price <= 0 or units <= 0
                    or (sure is not None and sure > units)):
                raise ValueError("Invalid confirmed price-level trade")
            detail = price_trades.setdefault(
                stamp, {"complete": True, "prices": {}}
            )
            if sure is None:
                detail["complete"] = False
                continue
            if sure:
                detail["prices"][price] = (
                    detail["prices"].get(price, 0) + sure
                )
    values = []
    for i, t in enumerate(s["t"]):
        fields = {k: s[k][i] for k in (*required,*optional) if k in s}
        use_flow = method.get("v") == 2 and method.get("since") is not None and t >= method["since"]
        parsed = quote(t, fields, fetched, use_flow)
        sure_trades = None
        if use_flow and price_trades is not None and parsed.sure is not None:
            detail = price_trades.get(parsed.ts)
            if parsed.sure == 0 and detail is None:
                sure_trades = ()
            elif detail is not None and detail["complete"]:
                prices = tuple(sorted(detail["prices"].items()))
                if sum(units for _, units in prices) == parsed.sure:
                    sure_trades = prices
        if sure_trades is not None:
            parsed = Quote(
                parsed.ts, parsed.ask, parsed.second, parsed.listed,
                parsed.depth, parsed.sure, parsed.low_trade,
                parsed.listings, parsed.sold, parsed.trade_value,
                parsed.high_trade, parsed.added, parsed.cancelled,
                parsed.expired, sure_trades,
            )
        values.append((item, parsed))
    return values


def parse_overview(data, cfg, wanted, fetched):
    verify_house(data, cfg)
    fields = data["f"]
    if not {"ask", "ask2", "listed", "depth5"}.issubset(fields):
        raise ValueError("Missing overview fields")
    result = []
    for item in data["items"]:
        if item["id"] in wanted:
            result.append((item["id"], quote(data["t"], dict(zip(fields, item["o"], strict=True)), fetched)))
    return result


def current_levels(data, rows):
    stamp=data.get("bookT")
    book=data.get("book") or []
    if type(stamp) is not int or not book or len(book)>60:
        return None
    ts=stamp//1000
    quote=next((q for _,q in reversed(rows) if q.ts==ts),None)
    levels=[]
    for tier in book:
        if (not isinstance(tier,(list,tuple)) or len(tier)!=3 or any(type(n) is not int or n<1 for n in tier)
                or tier[2]>tier[1]
                or (levels and tier[0]<=levels[-1][0])):
            return None
        levels.append((tier[0],tier[1],tier[2]))
    total=sum(level[1] for level in levels)
    if not quote or levels[0][0]!=quote.ask or total>quote.listed or (data.get("bookMore")==0 and total!=quote.listed):
        return None
    return ts,levels


def store_response(db, cfg, provider, item, rows, url, raw, fetched, levels=None,
                   request_provider=None):
    """Store canonical points while independently tracking request cadence.

    A short current-book request and a long history request return the same
    hourly point schema, so both are stored under ``FLOW``. Keeping the short
    request's cadence under ``BOOK_REFRESH`` prevents it from postponing the
    once-daily 720-hour history refresh.
    """
    region, house = cfg.get("region", "us"), cfg["house"]
    request_provider = request_provider or provider
    old = {}
    if rows:
        first, last = min(q.ts for _, q in rows), max(q.ts for _, q in rows)
        query = "SELECT item,ts,digest FROM history_points WHERE provider=? AND region=? AND house=? AND ts BETWEEN ? AND ?"
        params = [provider, region, house, first, last]
        if item:
            query += " AND item=?"
            params.append(item)
        for r in db.execute(query+" ORDER BY observed_at", params):
            old[r["item"], r["ts"]] = r["digest"]
    new = []
    for asset, q in rows:
        payload = jdump(asdict(q))
        digest = hashlib.sha256(payload.encode()).hexdigest()
        if old.get((asset, q.ts)) != digest:
            new.append((provider, region, house, asset, q.ts, fetched, digest, q.ask or None, payload))
            old[asset, q.ts] = digest
    added=len(new)
    with db:
        db.executemany("INSERT INTO history_points VALUES (?,?,?,?,?,?,?,?,?)", new)
        if levels and provider==FLOW:
            ts,tiers=levels
            body=jdump(tiers)
            digest=hashlib.sha256(body.encode()).hexdigest()
            previous=db.execute("SELECT digest FROM history_points WHERE provider=? AND region=? AND house=? AND item=? AND ts=? ORDER BY observed_at DESC LIMIT 1",
                                (LEVELS,region,house,item,ts)).fetchone()
            if not previous or previous["digest"]!=digest:
                db.execute("INSERT OR REPLACE INTO history_points VALUES (?,?,?,?,?,?,?,?,?)",
                           (LEVELS,region,house,item,ts,fetched,digest,tiers[0][0],body))
                added+=1
        db.execute("INSERT INTO history_requests(provider,region,house,item,fetched_at,url,digest,points,added,status) VALUES (?,?,?,?,?,?,?,?,?,'ok')",
                   (request_provider, region, house, item, fetched, url,
                    hashlib.sha256(raw).hexdigest(), len(rows), added))
    return added


def book_refresh_universe(db, cfg, wanted, now):
    """Return ordered current items whose full public books matter to decisions.

    Funded plans and held inventory come first, followed by alternate plans,
    recently inspected live books, and positive current forecast candidates.
    Stale report rows are constrained to the current public-data universe.
    """
    limit = cfg.get("book_refresh_universe_limit", 48)
    if type(limit) is not int or limit < 0:
        raise ValueError("book_refresh_universe_limit must be a nonnegative integer")
    allowed = set(wanted)
    selected, seen = [], set()

    def add(items):
        bundle = []
        for value in items:
            try:
                item = int(value)
            except (TypeError, ValueError):
                continue
            if item in allowed and item not in seen and item not in bundle:
                bundle.append(item)
        if len(selected) + len(bundle) > limit:
            return
        selected.extend(bundle)
        seen.update(bundle)

    def trade_items(trade):
        if not isinstance(trade, dict):
            return []
        output = trade.get("item")
        if output is None and isinstance(trade.get("forecast"), dict):
            output = trade["forecast"].get("item")
        inputs = trade.get("inputs") if isinstance(trade.get("inputs"), dict) else {}
        return [output, *inputs]

    report = db.execute(
        "SELECT payload FROM reports WHERE ts<=? ORDER BY ts DESC LIMIT 1", (now,)
    ).fetchone()
    payload = {}
    if report:
        try:
            payload = json.loads(report["payload"])
        except (TypeError, ValueError):
            payload = {}

    plan = payload.get("plan")
    for trade in plan if isinstance(plan, list) else []:
        add(trade_items(trade))
    for item, reasons in wanted.items():
        if "owned" in reasons:
            add([item])

    # The overview only nominates these dislocations.  Fetch their exact full
    # ladders before spending refresh capacity on broader research sleeves.
    for item, reasons in wanted.items():
        if "vendor arbitrage" in reasons:
            add([item])

    alternates = []
    for key in ("after_mail", "shadow"):
        group = payload.get(key)
        if not isinstance(group, dict):
            continue
        for name in ("plan", "spread_plan"):
            if isinstance(group.get(name), list):
                alternates.extend(group[name])
    for trade in alternates:
        add(trade_items(trade))

    recent = db.execute(
        """SELECT item,max(observed_at) seen FROM depth
           WHERE house=? AND ts<=? AND observed_at<=? AND observed_at>=?
           GROUP BY item ORDER BY seen DESC""",
        (cfg["house"], now, now, now - 24 * HOUR),
    )
    for row in recent:
        add([row["item"]])

    candidates = payload.get("candidates")
    if isinstance(candidates, list):
        def score(row):
            if not isinstance(row, dict):
                return 0.0, 0.0
            forecast = row.get("forecast")
            forecast = forecast if isinstance(forecast, dict) else {}
            robust = forecast.get("daily_robust_pnl", row.get("robust_pnl", 0))
            batches = row.get("max_batches", 0)
            try:
                return float(robust), float(batches)
            except (TypeError, ValueError):
                return 0.0, 0.0

        positive = [row for row in candidates if score(row)[0] > 0 and score(row)[1] > 0]
        for trade in sorted(positive, key=score, reverse=True):
            add(trade_items(trade))
    # Use any remaining budget on the pre-ranked liquid research sleeve.  A
    # complete ladder is needed to discover multi-tier discount sweeps; waiting
    # for an already-positive forecast creates a circular blind spot.
    for reason in ("liquid discounted flip", "liquid reserve research"):
        for item, reasons in wanted.items():
            if reason in reasons:
                add([item])
    return selected


def refresh_tape(db, cfg, limit=None, seconds=None, progress=None):
    """Refresh overview hourly, hot full books hourly, and long history daily.

    Calls remain sequential through ``Client`` (at most one request per 1.1s).
    Short book requests have their own request-provider cadence and therefore
    cannot starve the daily long-history refresh.
    """
    started = time.time()
    now = int(started)
    retry_key = "tk_retry_"+market_key(cfg)
    if now < getmeta(db, retry_key, 0):
        return {"status":"backoff", "added":0}
    parent = Path(db.execute("PRAGMA database_list").fetchone()[2]).parent
    with (parent/"flow.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"status":"busy","added":0}
        wanted = universe(db, cfg, now)
        region = cfg.get("region", "us")
        previous_overview_snapshot=db.execute(
            """SELECT max(ts) FROM history_points
               WHERE provider=? AND region=? AND house=?""",
            (BOOK,region,cfg["house"]),
        ).fetchone()[0]
        attempted = {(r["provider"],r["item"]):r["stamp"] for r in db.execute(
            """SELECT provider,item,max(fetched_at) stamp FROM history_requests
               WHERE provider IN (?,?,?) AND region=? AND house=? GROUP BY provider,item""",
            (FLOW, BOOK, BOOK_REFRESH, region, cfg["house"]))}
        successful = {(r["provider"],r["item"]):r["stamp"] for r in db.execute(
            """SELECT provider,item,max(fetched_at) stamp FROM history_requests
               WHERE provider IN (?,?,?) AND region=? AND house=? AND status='ok'
               GROUP BY provider,item""",
            (FLOW, BOOK, BOOK_REFRESH, region, cfg["house"]))}
        endpoint = f"{BASE}/{market_key(cfg)}"
        jobs = []
        last_overview = attempted.get((BOOK, 0), 0)
        overview_due = now - last_overview >= HOUR
        if overview_due:
            jobs.append((BOOK, BOOK, 0, endpoint))

        # Sole vendor-arbitrage nominations need the current one-hour book, not
        # a daily 720-hour history backfill.  Multi-purpose items retain their
        # normal long-history cadence.
        current_due = [i for i,reasons in wanted.items()
               if reasons != ["vendor arbitrage"]
               and now-attempted.get((FLOW,i),0) >= 24*HOUR]
        current_due.sort(key=lambda i: attempted.get((FLOW,i),0))
        paired = paired_feed_completion_holdovers(
            db,cfg,now,
            source_provider=PROVIDER,
            target_provider=FLOW,
            current_items=wanted,
            target_retry_seconds=24*HOUR,
        )
        due=paired+current_due
        hot = book_refresh_universe(db, cfg, wanted, now)
        overview_epoch = successful.get((BOOK, 0), 0)
        if overview_due:
            book_due = list(hot)
        elif overview_epoch:
            book_due = [i for i in hot if max(attempted.get((FLOW,i),0),
                                                attempted.get((BOOK_REFRESH,i),0)) < overview_epoch]
        else:
            book_due = []

        item_budget = math.inf if limit is None else max(0, limit)
        per_tick = cfg.get("book_refresh_requests_per_tick", 8)
        if type(per_tick) is not int or per_tick < 0:
            raise ValueError("book_refresh_requests_per_tick must be a nonnegative integer")
        # Reserve a bounded part of the existing item budget for counterpart
        # completion before broad full-book research.  This does not raise the
        # caller's request cap, and current funded/hot books still use every
        # non-reserved slot.
        paired_budget=min(len(paired),item_budget)
        book_budget = min(
            len(book_due),per_tick,max(0,item_budget-paired_budget)
        )
        scheduled = set()
        due_set = set(due)
        for item in book_due[:book_budget]:
            if item in due_set:
                jobs.append((FLOW, FLOW, item, f"{endpoint}/item/{item}?hours=720"))
            else:
                jobs.append((FLOW, BOOK_REFRESH, item, f"{endpoint}/item/{item}?hours=1"))
            scheduled.add(item)

        remaining = item_budget - len(scheduled)
        for item in paired:
            if remaining <= 0:
                break
            jobs.append((FLOW,FLOW,item,f"{endpoint}/item/{item}?hours=720"))
            scheduled.add(item)
            remaining-=1
        for item in due:
            if item in scheduled or remaining <= 0:
                continue
            jobs.append((FLOW, FLOW, item, f"{endpoint}/item/{item}?hours=720"))
            scheduled.add(item)
            remaining -= 1
        client = Client()
        result = {"status":"cached","universe":len(wanted),"due":len(due),
                  "paired_completion_due":len(paired),
                  "paired_completion_items":paired,
                  "paired_completion_requested":0,
                  "book_universe":len(hot),"book_due":len(book_due),
                  "overview_requested":overview_due,
                  "overview_snapshot_changed":False,
                  "requests":0,"added":0,"errors":[]}
        failures = 0
        for provider, request_provider, item, url in jobs:
            if seconds is not None and time.time()-started > seconds:
                break
            try:
                data, raw = client.get(url)
                fetched = int(time.time())
                rows = parse_series(data,cfg,item,fetched) if item else parse_overview(data,cfg,wanted,fetched)
                if provider==BOOK and item==0:
                    snapshot=max((quote.ts for _,quote in rows),default=None)
                    result["overview_snapshot_ts"]=snapshot
                    result["overview_snapshot_changed"]=(
                        snapshot is not None
                        and (previous_overview_snapshot is None
                             or snapshot>previous_overview_snapshot)
                    )
                result["added"] += store_response(
                    db, cfg, provider, item, rows, url, raw, fetched,
                    current_levels(data,rows) if item else None,
                    request_provider=request_provider,
                )
                failures = 0
            except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, RateLimited) as exc:
                failures += 1
                result["errors"].append({"item":item,"error":str(exc)[:180]})
                if isinstance(exc, RateLimited) or failures >= 3:
                    delay = exc.seconds if isinstance(exc,RateLimited) else HOUR
                    with db:
                        setmeta(db,retry_key,int(time.time())+delay)
                    break
                # Avoid re-polling missing items on each tick.
                with db:
                    db.execute("INSERT INTO history_requests(provider,region,house,item,fetched_at,url,status,error) VALUES (?,?,?,?,?,?,'error',?)",
                               (request_provider,region,cfg["house"],item,int(time.time()),url,str(exc)[:250]))
            if item in paired:
                result["paired_completion_requested"]+=1
            result["requests"] += 1
            if progress and result["requests"]%40==0:
                progress(result.copy())
        if jobs:
            result["status"] = "partial" if result["errors"] or result["requests"]<len(jobs) else "ok"
        return result


class Tape:
    def __init__(self, by_item, curves=None, supplementary=None, overview_hours=None,
                 levels=None, sales=None, *, hours=None):
        self.items = by_item
        self.curves = curves or {}
        self.supplementary = supplementary or {}
        self.levels = levels or {}
        self.sales = sales or {}
        self.hours = sorted({h for rows in by_item.values() for h in rows}) if hours is None else list(hours)
        self.overview_hours = sorted(overview_hours or [])

    @property
    def portfolio_hour(self):
        available=self.overview_hours or self.hours
        return available[-1] if available else None

    @classmethod
    def load(cls, db, cfg, asof, *, quote_panel=None, auxiliary_tape=None):
        history_days=cfg.get("max_history_days",90)
        if "weekday_weekend" in cfg.get("strategies",[]):
            history_days=max(history_days,7*(cfg.get("seasonal_lookback_weeks",26)+1))
        start = asof-history_days*24*HOUR
        rows, overview_hours = (cls._auction_quotes(db,cfg,start,asof) if quote_panel is None
                                else quote_panel.update(db,cfg,start,asof))
        if auxiliary_tape is not None:
            curves,supplementary,levels,sales=auxiliary_tape.update(
                db,cfg,start,asof,rows,quote_panel.changed_keys,
            )
            return cls(rows,curves,supplementary,overview_hours,levels,sales)
        curves, sales = {}, {}
        price_rows = ()
        if rows:
            item_marks = ",".join("?" for _ in rows)
            price_rows = db.execute(f"""SELECT p.ts,p.item,p.payload,s.observed_at
                FROM prices p INDEXED BY price_item JOIN snapshots s
                ON s.house=p.house AND s.ts=p.ts
                WHERE p.house=? AND p.item IN ({item_marks}) AND p.ts BETWEEN ? AND ?
                  AND s.observed_at<=? ORDER BY p.ts,p.item""",
                (cfg["house"], *rows, start, asof, asof))
        for r in price_rows:
            h = r["ts"]//HOUR
            p = json.loads(r["payload"])
            sales[r["item"], h] = (r["ts"], r["observed_at"], market_sales(p))
            q=rows[r["item"]].get(h)
            # Providers can differ by a second on the same Blizzard snapshot.
            # Require both price and total supply to agree as well as the clock.
            if q and abs(q.ts-r["ts"])<=60:
                if q.ask==p["min_buyout"] and q.listed==p["quantity"]:
                    curves[r["item"],q.ts]=(r["observed_at"],p["min_buyout"],p["quantity"],p["buy_avg_20"],p["buy_avg_100"])
        supplementary={}
        for r in db.execute("""SELECT item,ts,price FROM history_points WHERE provider=? AND region=?
               AND house=? AND ts BETWEEN ? AND ? AND observed_at<=? ORDER BY ts,observed_at""",
               (PROVIDER,cfg.get("region","us"),cfg["house"],start,asof,asof)):
            h=r["ts"]//HOUR
            if h not in rows.get(r["item"],{}):
                supplementary[r["item"],h]=Quote(r["ts"],r["price"] or 0,None,0,0)
        levels={}
        for r in db.execute("""SELECT item,ts,observed_at,payload FROM history_points WHERE provider=? AND region=? AND house=?
                AND ts BETWEEN ? AND ? AND observed_at<=? ORDER BY observed_at""",
                (LEVELS,cfg.get("region","us"),cfg["house"],start,asof,asof)):
            levels.setdefault((r["item"],r["ts"]),[]).append((r["observed_at"],json.loads(r["payload"])))
        return cls(rows,curves,supplementary,overview_hours,levels,sales)

    @classmethod
    def load_owned_flow(cls, db, cfg, items, hour, asof):
        """Load only the causal quotes consumed by the owned-stock replay."""
        if not items:
            return cls({})
        start = (hour - 24 * cfg.get("forecast_lookback_days", 21)) * HOUR
        rows, overview_hours = cls._auction_quotes(db, cfg, start, asof, items=items)
        return cls(rows, overview_hours=overview_hours)

    @staticmethod
    def _auction_quotes(db, cfg, start, asof, *, items=()):
        # Overview supplies depth. At identical snapshot time the item
        # series is authoritative and also contains interval flow.
        rows, overview_hours = {}, set()
        params = (cfg.get("region", "us"), cfg["house"], start, asof, asof)
        item_filter = ""
        if items:
            item_filter = " AND item IN (" + ",".join("?" for _ in items) + ")"
            params += tuple(items)
        query = """SELECT item,ts,payload FROM history_points WHERE provider=?
                   AND region=? AND house=? AND ts BETWEEN ? AND ? AND observed_at<=?"""
        # Use the primary-key ordering within each provider rather than sort
        # the whole market including the large quote payloads.
        query += item_filter + " ORDER BY item,ts,observed_at"
        for provider in (BOOK, FLOW):
            for item, ts, payload in db.execute(query, (provider, *params)):
                hour = ts // HOUR
                series = rows.setdefault(item, {})
                previous = series.get(hour)
                if previous is None or ts >= previous[0]:
                    series[hour] = (ts, payload)
                if provider == BOOK:
                    overview_hours.add(hour)
        # Revisions preceding the selected version cannot affect any consumer.
        for series in rows.values():
            for hour, (_, payload) in series.items():
                series[hour] = Quote(**json.loads(payload))
        return rows, overview_hours

    def market_sales(self, item, hour, decision_time, max_age_hours):
        """Use only a faction snapshot actually received by this decision."""
        for h in range(hour, hour-math.ceil(max_age_hours)-1, -1):
            row = self.sales.get((item, h))
            if row and row[1] <= decision_time and 0 <= decision_time-row[0] <= max_age_hours*HOUR:
                return row[2]
        return None

    def sweep(self,item,quote,units,asof):
        """Total cost at visible public asks from a book already retrieved at decision time."""
        if quote is None or type(units) is not int or units<=0 or asof is None:
            return None
        for seen,levels in reversed(self.levels.get((item,quote.ts),[])):
            if seen>asof or levels[0][0]!=quote.ask:
                continue
            left,total=units,0
            for level in levels:
                # Stored ladders before the full-book upgrade contain pairs;
                # current ladders retain the provider's auction count as a
                # third value.  Sweep cost depends only on price and units.
                price,quantity=level[:2]
                take=min(left,quantity)
                total+=price*take
                left-=take
                if left==0:
                    return total
            break
        return None

    def get(self, item, hour):
        series = self.items.get(item)
        return series.get(hour) if series is not None else None

    def price(self,item,hour):
        return self.get(item,hour) or self.supplementary.get((item,hour))
