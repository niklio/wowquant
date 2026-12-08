"""Public historical quotes, versioned by retrieval time; never execution fills.

Source: Forever AH (https://forever-ah.com/api/), derived from Blizzard's
Battle.net API. Hourly min_unit is copper per unit. Their daily min_unit is
a daily LOW, so it is deliberately never substituted for a closing quote.
"""
import fcntl
import gzip
import hashlib
import http.client
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np

from .store import ROOT, getmeta, item_map, jdump, market, market_sales, saved, setmeta

PROVIDER = "forever-ah"
AUCTION_ATOMS = "forever-ah-auction-atoms"
BASE = "https://forever-ah.com"
DAY = 86400


def iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat().replace("+00:00", "Z")


def timestamp(value):
    date = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if date.tzinfo is None:
        raise ValueError("History timestamp has no timezone")
    return int(date.timestamp())


def acquisition_research_panel(
        account, infos, prices, cfg, observed_at, equity_copper=None):
    """Rank a bounded, execution-neutral panel of unknown equipment recipes.

    Unknown recipe formulas are already present in the saved account scan, but
    their outputs were absent from the history universe unless they happened
    to qualify as ordinary flips.  That made acquisition research structurally
    blind to most Blacksmithing outputs.  Select recipes using only the current
    point-in-time overview, a deterministic positive full-sale-payoff screen,
    and the provider's saved liquidity estimate.  Historical outcomes and
    p-values never enter membership.

    The output is deliberately restricted to weapon/armor item classes.  The
    production catalog excludes those classes from anonymous item-ID flips, so
    collecting their history cannot add an unknown recipe family (or a new
    output flip) to production discovery control.  Learning the recipe remains
    a separate, explicit prerequisite.  Reagents are collected only as market
    observations and do not make the unknown craft executable.
    """
    limit=cfg.get("history_acquisition_universe_limit",60)
    if type(limit) is not int or limit<0:
        raise ValueError(
            "history_acquisition_universe_limit must be a nonnegative integer"
        )
    if not limit:
        return []
    if (equity_copper is not None
            and (isinstance(equity_copper,bool)
                 or not isinstance(equity_copper,(int,float))
                 or not math.isfinite(float(equity_copper))
                 or equity_copper<0)):
        raise ValueError("acquisition research equity must be finite and nonnegative")
    # Import lazily: acquisition imports Tape for its isolated report, while
    # Tape imports this module for the shared collection universe.
    from .acquisition import unknown_recipe_specs
    from .character_identity import resolve_character_identities
    from .forecasts import unit_deposit

    res=resolve_character_identities(cfg,account)
    short_names=res.short_names if res.valid else ()
    specs,_,_=unknown_recipe_specs(account,infos,short_names,observed_at)
    rows=[]
    cut=float(cfg.get("faction_cut",.05))
    for spec in specs:
        info=infos.get(spec.item,{})
        if info.get("class") not in (2,4):
            continue
        output_quote=prices.get(spec.item,{})
        output_ask=output_quote.get("min_buyout",0)
        sales=market_sales(output_quote)
        if not isinstance(output_ask,(int,float)) or output_ask<=0 or not sales:
            continue
        rate,daily_units=sales
        input_cost=0.
        input_batches=math.inf
        valid=True
        for ingredient,required in spec.inputs.items():
            quote=prices.get(ingredient,{})
            ask=quote.get("min_buyout",0)
            quantity=quote.get("quantity",0)
            if (not isinstance(ask,(int,float)) or ask<=0
                    or type(quantity) not in (int,float) or quantity<required):
                valid=False
                break
            input_cost+=float(ask)*required
            input_batches=min(input_batches,math.floor(quantity/required))
        if not valid or not math.isfinite(input_batches) or input_batches<1:
            continue
        fee_net=math.floor(spec.output*float(output_ask)*(1-cut))
        margin=fee_net-input_cost
        demand_batches=math.floor(float(daily_units)/spec.output)
        plausible_batches=min(input_batches,demand_batches)
        if margin<=0 or plausible_batches<1 or rate<=0:
            continue
        expected_batches=float(rate)*plausible_batches
        one_lot_funding=(
            input_cost
            + spec.output*unit_deposit(info.get("vendor") or 0,24,cfg)
        )
        affordable=(
            equity_copper is None or one_lot_funding<=equity_copper
        )
        # This panel exists to buy information about incremental funding
        # turnover.  Rank the current expected funding released through the
        # recipe before its expected profit; profit-first ordering favored
        # spectacular-ROI, tiny-notional equipment and delayed much more
        # absorbent low-margin families.  The full-sale-payoff screen above
        # still requires positive point-in-time alpha before either metric can
        # affect collection priority.
        expected_funding_turnover=expected_batches*one_lot_funding
        rows.append((
            not affordable,
            expected_funding_turnover,
            expected_batches*margin,
            margin/input_cost if input_cost else math.inf,
            spec,
        ))
    rows.sort(key=lambda row:(row[0],-row[1],-row[2],-row[3],
                              row[4].item,str(row[4].key)))
    return [row[4] for row in rows[:limit]]


def recorded_equity_copper(db, cfg, observed_at):
    """Latest causal sizing equity, without recomputing the balance sheet."""
    row=(db.execute(
        "SELECT payload FROM reports WHERE ts<=? ORDER BY ts DESC LIMIT 1",
        (int(observed_at),),
    ).fetchone() if hasattr(db,"execute") else None)
    if row:
        report=json.loads(row["payload"])
        value=(report.get("balance_sheet") or {}).get("risk_equity")
        if (isinstance(value,(int,float)) and not isinstance(value,bool)
                and math.isfinite(float(value)) and value>=0):
            return float(value)
    value=cfg.get("equity_gold")
    if (isinstance(value,(int,float)) and not isinstance(value,bool)
            and math.isfinite(float(value)) and value>=0):
        return float(value)*10000
    return None


def paired_feed_completion_holdovers(
        db, cfg, now, *, source_provider, target_provider,
        current_items=(), target_retry_seconds=0):
    """Return bounded, expiring counterpart-fetch holdovers.

    The ordinary collection universe is recomputed from each point-in-time
    overview.  An item near a bounded research-sleeve cutoff can therefore
    receive one public feed, fall out on the next snapshot, and never receive
    the other feed needed to interpret the first observation.  Preserve only
    the scheduling intent: a recent successful source request can nominate a
    missing target request for a short completion window.

    Holdover status itself never changes universe membership, recipe
    capability, discovery time or FDR eligibility.  The first successful feed
    has already established the item's causal discovery clock; its counterpart
    can only add later-available evidence to that pre-existing family. Ranking
    uses only the current causal Profiteer snapshot and favors inferred funding
    throughput; no historical return, fill outcome or p-value enters selection.
    """
    limit=cfg.get("paired_feed_completion_limit",8)
    if type(limit) is not int or limit<0:
        raise ValueError(
            "paired_feed_completion_limit must be a nonnegative integer"
        )
    expiry_hours=cfg.get("paired_feed_completion_expiry_hours",72)
    if (isinstance(expiry_hours,bool)
            or not isinstance(expiry_hours,(int,float))
            or not math.isfinite(expiry_hours) or expiry_hours<=0):
        raise ValueError(
            "paired_feed_completion_expiry_hours must be finite and positive"
        )
    if (isinstance(target_retry_seconds,bool)
            or not isinstance(target_retry_seconds,(int,float))
            or not math.isfinite(target_retry_seconds)
            or target_retry_seconds<0):
        raise ValueError("target_retry_seconds must be finite and nonnegative")
    if not limit:
        return []
    now=int(now)
    cutoff=now-math.ceil(float(expiry_hours)*3600)
    region,house=cfg.get("region","us"),cfg["house"]
    sources={r["item"]:r["stamp"] for r in db.execute(
        """SELECT item,max(fetched_at) stamp FROM history_requests
           WHERE provider=? AND region=? AND house=? AND item>0
             AND status='ok' AND fetched_at>=? AND fetched_at<=?
           GROUP BY item""",
        (source_provider,region,house,cutoff,now),
    )}
    if not sources:
        return []
    completed={r["item"] for r in db.execute(
        """SELECT item FROM history_requests
           WHERE provider=? AND region=? AND house=? AND item>0
             AND status='ok' AND fetched_at>=? AND fetched_at<=?
           GROUP BY item""",
        (target_provider,region,house,cutoff,now),
    )}
    attempted={r["item"]:r["stamp"] for r in db.execute(
        """SELECT item,max(fetched_at) stamp FROM history_requests
           WHERE provider=? AND region=? AND house=? AND item>0
             AND fetched_at<=? GROUP BY item""",
        (target_provider,region,house,now),
    )}
    current={int(item) for item in current_items}
    candidates=[
        (item,stamp) for item,stamp in sources.items()
        if item not in completed and item not in current
        and now-attempted.get(item,0)>=target_retry_seconds
    ]
    if not candidates:
        return []
    _,prices=market(db,house,now)

    def funding_information(item):
        quote=prices.get(item,{})
        sales=market_sales(quote)
        ask=quote.get("min_buyout",0)
        quantity=quote.get("quantity",0)
        if (not sales or isinstance(ask,bool)
                or not isinstance(ask,(int,float)) or ask<=0
                or isinstance(quantity,bool)
                or not isinstance(quantity,(int,float)) or quantity<=0):
            return 0.
        rate,daily_units=sales
        return float(rate)*min(float(daily_units),float(quantity))*float(ask)

    candidates.sort(key=lambda row:(
        -funding_information(row[0]),row[1],row[0]
    ))
    return [item for item,_ in candidates[:limit]]


def valid_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid history {name}")
    return value


def parse_history(data, cfg, item, observed_at):
    if not isinstance(data, dict) or not isinstance(data.get('house'), dict) or not isinstance(data.get('item'), dict):
        raise ValueError('Invalid history response structure')
    h = data.get("house", {})
    if (h.get("region") != cfg.get("region", "us") or h.get("house_id") != cfg["house"]
            or h.get("ruleset_id") != 2 or h.get("house_type") != "real"
            or data.get("item", {}).get("item_id") != item):
        raise ValueError("Historical item/region/house/ruleset mismatch")
    if data.get("resolution") != "hour":
        raise ValueError("Only hourly snapshots can supply closing quotes")
    if not isinstance(data.get("points"), list):
        raise ValueError("Missing history points")
    points = {}
    for p in data["points"]:
        if not isinstance(p, dict):
            raise ValueError('Invalid history point structure')
        ts = timestamp(p["ts"])
        if ts < 0 or ts > observed_at:
            raise ValueError("History contains a future timestamp")
        for field in ("min_unit", "p10_unit", "median_unit", "mean_unit", "quantity", "listings"):
            if p.get(field) is not None:
                valid_number(p[field], field)
        if p.get("quantity", 0) and p.get("listings", 0) and p.get("min_unit", 0):
            price = p["min_unit"]
            if p.get("median_unit") and p["median_unit"] < price:
                raise ValueError("History median is below its minimum")
        else:
            price = None  # no tradable quote, not a zero price or a carried-forward one
        payload = jdump(p)
        point = (ts, price, hashlib.sha256(payload.encode()).hexdigest(), payload)
        if ts in points and point != points[ts]:
            raise ValueError("Conflicting snapshots in one history response")
        points[ts] = point
    return list(sorted(points.values()))


def parse_auction_atoms(data, cfg, item, observed_at, house_key):
    """Validate Forever AH's grouped individual-auction snapshot.

    A row is one exact stack shape repeated ``count`` times.  The endpoint has
    no auction IDs or ownership, so this feed can refine a public workload
    diagnostic but can never authorize execution.
    """
    if not isinstance(data,dict) or not isinstance(data.get("rows"),list):
        raise ValueError("Invalid current-auction response structure")
    source_ts=timestamp(data.get("as_of"))
    if source_ts<0 or source_ts>int(observed_at)+300:
        raise ValueError("Current-auction response has a future timestamp")
    total_auctions=data.get("total_auctions")
    total_quantity=data.get("total_quantity")
    if (type(total_auctions) is not int or total_auctions<0
            or type(total_quantity) is not int or total_quantity<0
            or len(data["rows"])>5000):
        raise ValueError("Invalid current-auction totals")
    normalized=[]
    counted_auctions=counted_quantity=0
    for raw in data["rows"]:
        if not isinstance(raw,dict):
            raise ValueError("Invalid current-auction row")
        quantity=raw.get("quantity")
        count=raw.get("count")
        buyout=raw.get("buyout")
        unit_buyout=raw.get("unit_buyout")
        if (raw.get("house_key")!=house_key
                or raw.get("house_id")!=cfg["house"]
                or type(quantity) is not int or quantity<1
                or type(count) is not int or count<1):
            raise ValueError("Current-auction row market or quantity mismatch")
        if (buyout is None)!=(unit_buyout is None):
            raise ValueError("Current-auction row has partial buyout fields")
        if buyout is not None:
            if (type(buyout) is not int or buyout<1
                    or type(unit_buyout) is not int or unit_buyout<1
                    or buyout!=unit_buyout*quantity):
                raise ValueError("Current-auction buyout does not match its stack")
        bid=raw.get("bid")
        unit_bid=raw.get("unit_bid")
        if (bid is None)!=(unit_bid is None):
            raise ValueError("Current-auction row has partial bid fields")
        if bid is not None and (
                type(bid) is not int or bid<0
                or type(unit_bid) is not int or unit_bid<0
                or bid!=unit_bid*quantity):
            raise ValueError("Current-auction bid does not match its stack")
        time_left=raw.get("time_left")
        if time_left not in ("SHORT","MEDIUM","LONG","VERY_LONG"):
            raise ValueError("Invalid current-auction time-left value")
        normalized.append({
            "quantity":quantity,"count":count,"buyout":buyout,
            "unit_buyout":unit_buyout,"bid":bid,"unit_bid":unit_bid,
            "time_left":time_left,
        })
        counted_auctions+=count
        counted_quantity+=quantity*count
    if counted_auctions!=total_auctions or counted_quantity!=total_quantity:
        raise ValueError("Current-auction rows do not reconcile to totals")
    normalized.sort(key=lambda row:(
        row["unit_buyout"] is None,row["unit_buyout"] or math.inf,
        row["quantity"],row["time_left"],row["count"],
    ))
    return {
        "source":"forever_ah_current_auctions",
        "item":int(item),"source_ts":source_ts,
        "total_auctions":total_auctions,"total_quantity":total_quantity,
        "rows":normalized,
        "stack_partition_exact":True,
        "ownership_verified":False,"auction_ids_available":False,
    }


def vendor_atom_targets(db, now, limit):
    """Return the previous report's bounded public 3x target item set."""
    if type(limit) is not int or limit<0:
        raise ValueError("vendor public atom limit must be a nonnegative integer")
    if not limit:
        return []
    row=db.execute(
        "SELECT payload FROM reports WHERE ts<=? ORDER BY ts DESC LIMIT 1",
        (int(now),),
    ).fetchone()
    if not row:
        return []
    try:
        report=json.loads(row["payload"])
        blocks=(report.get("vendor_arbitrage") or {}).get(
            "market_book_upper_bound",{}
        ).get("turnover_target_diagnostic",{}).get("selected_item_blocks",[])
    except (TypeError,ValueError):
        return []
    selected=[]
    for block in blocks if isinstance(blocks,list) else []:
        item=block.get("item") if isinstance(block,dict) else None
        if type(item) is int and item>0 and item not in selected:
            selected.append(item)
        if len(selected)>=limit:
            break
    return selected


def ingest_auction_atoms(db,cfg,item,data,observed_at,house_key,
                         url="fixture",raw_digest=None):
    """Store one validated, versioned public atom snapshot and request row."""
    parsed=parse_auction_atoms(data,cfg,item,observed_at,house_key)
    payload=jdump(parsed)
    digest=hashlib.sha256(payload.encode()).hexdigest()
    region,house=cfg.get("region","us"),cfg["house"]
    previous=db.execute(
        """SELECT digest FROM history_points WHERE provider=? AND region=?
           AND house=? AND item=? ORDER BY observed_at DESC LIMIT 1""",
        (AUCTION_ATOMS,region,house,item),
    ).fetchone()
    added=0
    with db:
        if not previous or previous["digest"]!=digest:
            prices=[row["unit_buyout"] for row in parsed["rows"]
                    if row["unit_buyout"] is not None]
            db.execute(
                "INSERT INTO history_points VALUES (?,?,?,?,?,?,?,?,?)",
                (AUCTION_ATOMS,region,house,item,parsed["source_ts"],
                 int(observed_at),digest,min(prices,default=None),payload),
            )
            added=1
        db.execute(
            """INSERT INTO history_requests(
                 provider,region,house,item,fetched_at,url,digest,points,added,status
               ) VALUES (?,?,?,?,?,?,?,?,?,'ok')""",
            (AUCTION_ATOMS,region,house,item,int(observed_at),url,
             raw_digest or digest,len(parsed["rows"]),added),
        )
    return added


def ingest_history(db, cfg, item, data, observed_at, url="fixture", raw_path=None, raw_digest=None):
    """Validate the entire response before any database mutation. Keep revisions."""
    points = parse_history(data, cfg, item, observed_at)
    region, house = cfg.get("region", "us"), cfg["house"]
    previous = {}
    for r in db.execute("SELECT ts,observed_at,digest FROM history_points WHERE provider=? AND region=? AND house=? AND item=? ORDER BY observed_at",
                        (PROVIDER, region, house, item)):
        previous[r["ts"]] = r
    new = []
    for ts, price, digest, payload in points:
        old = previous.get(ts)
        if old and old["digest"] == digest:
            continue
        if old and old["observed_at"] >= observed_at:
            raise ValueError("Out-of-order history revision")
        new.append((PROVIDER, region, house, item, ts, observed_at, digest, price, payload))
    with db:
        db.executemany("INSERT INTO history_points VALUES (?,?,?,?,?,?,?,?,?)", new)
        db.execute("INSERT INTO history_requests(provider,region,house,item,fetched_at,url,digest,raw_path,points,added,status) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                   (PROVIDER, region, house, item, observed_at, url,
                    raw_digest or hashlib.sha256(jdump(data).encode()).hexdigest(), raw_path, len(points), len(new), "ok"))
    return len(new)


class RateLimited(Exception):
    def __init__(self, seconds):
        self.seconds = seconds
        super().__init__(f"Provider rate limit; retry after {seconds} seconds")


class Client:
    """Sequential, <=1 request/second, bounded reads and network timeouts."""
    def __init__(self):
        self.last = 0

    def get(self, url):
        time.sleep(max(0, 1.1 - (time.monotonic() - self.last)))
        self.last = time.monotonic()
        request = urllib.request.Request(url, headers={"User-Agent": "WoWQuant/0.2 (personal auction research; cached)", "Accept": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=12) as r:
                raw = r.read(8_000_001)
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                delay = exc.headers.get("Retry-After", "3600")
                try:
                    seconds = int(delay)
                except ValueError:
                    try:
                        seconds = math.ceil(parsedate_to_datetime(delay).timestamp() - time.time())
                    except (ValueError, TypeError):
                        seconds = 3600
                raise RateLimited(max(60, seconds)) from exc
            raise
        if len(raw) > 8_000_000:
            raise ValueError("Historical response exceeds size limit")
        return json.loads(raw), raw


def universe(db, cfg, now):
    """Owned assets, every known recipe and reagent, then liquid flip prospects.

    Selection uses today's information: this is explicitly NOT a historical
    investable universe and must not support a survivorship-free backtest claim.
    """
    from .model import safe_normal
    a, infos = saved(db), item_map(db)
    _, prices = market(db, cfg["house"], now)
    reasons = defaultdict(set)
    flip_rank, reserve_rank, vendor_rank = {}, {}, {}
    acquisition_rank = {}
    if cfg.get("faction")=="Alliance" and "flip" in cfg.get("strategies",[]):
        from .capacity import SUPPLIES
        for offer in SUPPLIES:
            if offer.item in prices and offer.item in infos:
                reasons[offer.item].add("merchant resale")
    from .character_identity import is_known_recipe, resolve_character_identities, resolve_inventory_entry

    res = resolve_character_identities(cfg, a)
    _, inv = resolve_inventory_entry(a, cfg, now)
    inv = inv or {}
    for content in inv.get("places", {}).values():
        for item, qty in content.items():
            if qty > 0 and int(item) in prices:
                reasons[int(item)].add("owned")
    short_names = res.short_names if res.valid else ()
    for out, rs in a.get("crafts", {}).items():
        for recipe in rs.values():
            if res.valid and is_known_recipe(recipe, short_names):
                reasons[int(out)].add("known recipe")
                for reagent in recipe.get("reagents", {}).values():
                    reasons[int(reagent["itemID"])].add("known reagent")
    # Unknown recipes remain isolated from production.  This bounded panel
    # only makes public history available to `wowq acquisition`; request rate
    # and execution eligibility are unchanged.
    acquisition_panel=acquisition_research_panel(
        a,infos,prices,cfg,now,recorded_equity_copper(db,cfg,now)
    )
    for rank,spec in enumerate(acquisition_panel):
        reasons[spec.item].add("acquisition recipe research")
        acquisition_rank[spec.item]=min(
            (rank,0),acquisition_rank.get(spec.item,(math.inf,math.inf))
        )
        for ingredient in spec.inputs:
            reasons[ingredient].add("acquisition reagent research")
            acquisition_rank[ingredient]=min(
                (rank,1),
                acquisition_rank.get(ingredient,(math.inf,math.inf)),
            )
    flips, liquid, vendor_opportunities = [], [], []
    for item, p in prices.items():
        info = infos.get(item)
        if cfg.get("vendor_arbitrage_enabled",True):
            from .vendor_arbitrage import vendor_price
            npc=vendor_price(info,cfg)
            ask=p.get("min_buyout",0)
            if npc and ask>0 and ask<npc:
                # Overview supply is a collection-priority heuristic only.
                # Exact arbitrage quantity always comes from a fresh full book.
                visible=max(1,min(100,int(p.get("quantity",0) or 0)))
                vendor_opportunities.append(((npc-ask)*visible,npc/ask,item))
        if (not info or info.get("class") in (2, 4, 12) or info.get("bind_type") in (1, 4)
                or p["min_buyout"] <= 0 or p["quantity"] < 100 or p["sold_per_day_7d"] <= 0):
            continue
        sales = market_sales(p)
        if not sales:
            continue
        rate, daily = sales
        ask = p["min_buyout"]
        # A cheap first tier can be visible in the cost of the first 20 units
        # even where the seven-day median of daily lows barely moves.
        reference = max(safe_normal(p), min(p.get("buy_avg_20", 0), p.get("market_value", 0)))
        # Universe discovery is not execution sizing. Probe up to the observed
        # absolute daily demand; the forecast later builds the impact frontier.
        size = math.floor(min(100, p["quantity"]*cfg["max_input_market_share"],daily))
        edge = reference*(1-cfg["faction_cut"]) - ask
        stable_reference=min(x for x in (reference,p.get("market_value",0),p.get("normal_30d",0)) if x>0)
        liquid.append((rate*min(daily,p["quantity"])*stable_reference,item))
        if reference > 1.1*ask and size > 0 and rate > 0 and edge > 0:
            flips.append((rate*size*edge, item))
    for rank, (_, item) in enumerate(
            sorted(flips, reverse=True)[:cfg.get("history_flip_universe_limit", 60)]):
        reasons[item].add("liquid discounted flip")
        flip_rank[item]=rank
    for rank, (*_,item) in enumerate(sorted(
            vendor_opportunities,reverse=True
        )[:cfg.get("vendor_arbitrage_universe_limit",80)]):
        reasons[item].add("vendor arbitrage")
        vendor_rank[item]=rank
    # Maintain a broader, point-in-time research panel for a future reserve
    # sleeve. Membership alone never funds a trade; forecasts still need
    # causal flow evidence, positive robust economics and multiple-test control.
    for rank, (_, item) in enumerate(
            sorted(liquid, reverse=True)[:cfg.get("history_reserve_universe_limit",240)]):
        reasons[item].add("liquid reserve research")
        reserve_rank[item]=rank
    # Funded exposures first, then known production universe, then other flips.
    # Preserve the actual liquidity ranking inside the two research sleeves.
    # Sorting them back by item ID made full-book refreshes repeatedly spend
    # their budget on arbitrary low IDs rather than the most absorbent markets.
    ordered = sorted(reasons, key=lambda i: (
        "owned" not in reasons[i],
        "known recipe" not in reasons[i],
        vendor_rank.get(i,math.inf),
        acquisition_rank.get(i,(math.inf,math.inf)),
        flip_rank.get(i,math.inf),
        reserve_rank.get(i,math.inf),
        i,
    ))
    return {i: sorted(reasons[i]) for i in ordered}


def refresh(db, cfg, *, max_requests=None, max_seconds=None, progress=None):
    """Incremental backfill. A failing provider cannot prevent local collection."""
    if not cfg.get("history_enabled", True):
        return {"status": "disabled", "added": 0}
    started = time.time()
    now = int(started)
    if (getmeta(db, "history_retry_after") or 0) > now:
        return {"status": "backoff", "added": 0}
    lock_path = ROOT / "data/history.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"status": "already_running", "added": 0}
        region, house = cfg.get("region", "us"), cfg["house"]
        wanted = universe(db, cfg, now)
        latest = {r["item"]: r["fetched_at"] for r in db.execute(
            "SELECT item,max(fetched_at) fetched_at FROM history_requests WHERE provider=? AND region=? AND house=? AND status='ok' GROUP BY item",
            (PROVIDER, region, house))}
        last_attempt = {r["item"]: r["fetched_at"] for r in db.execute(
            "SELECT item,max(fetched_at) fetched_at FROM history_requests WHERE provider=? AND region=? AND house=? GROUP BY item",
            (PROVIDER, region, house))}
        paired=paired_feed_completion_holdovers(
            db,cfg,now,
            source_provider="auctionhouse-tk-hourly",
            target_provider=PROVIDER,
            current_items=wanted,
            target_retry_seconds=3600,
        )
        current_due = [i for i,reasons in wanted.items() if reasons != ["vendor arbitrage"]
               and now-latest.get(i, 0) >= max(3600, cfg.get("history_refresh_hours", 6)*3600)
               and now-last_attempt.get(i, 0) >= 3600]
        due=paired+current_due
        atom_limit=cfg.get("vendor_arbitrage_public_atom_limit",3)
        if type(atom_limit) is not int or atom_limit<0:
            raise ValueError(
                "vendor_arbitrage_public_atom_limit must be a nonnegative integer"
            )
        atom_refresh=cfg.get("vendor_arbitrage_public_atom_refresh_minutes",60)
        if (isinstance(atom_refresh,bool)
                or not isinstance(atom_refresh,(int,float))
                or not math.isfinite(atom_refresh) or atom_refresh<=0):
            raise ValueError(
                "vendor_arbitrage_public_atom_refresh_minutes must be finite and positive"
            )
        atom_targets=vendor_atom_targets(db,now,atom_limit)
        atom_latest={r["item"]:r["fetched_at"] for r in db.execute(
            """SELECT item,max(fetched_at) fetched_at FROM history_requests
               WHERE provider=? AND region=? AND house=? AND status='ok'
               GROUP BY item""",
            (AUCTION_ATOMS,region,house),
        )}
        atom_due=[item for item in atom_targets
                  if now-atom_latest.get(item,0)>=float(atom_refresh)*60]
        result = {"provider": PROVIDER, "market": f"{region}-{house}",
                  "universe": len(wanted), "due": len(due),
                  "paired_completion_due":len(paired),
                  "paired_completion_items":paired,
                  "paired_completion_requested":0,
                  "auction_atom_targets":atom_targets,
                  "auction_atom_due":len(atom_due),
                  "auction_atom_requested":0,"auction_atom_added":0,
                  "requested": 0, "added": 0, "errors": [],
                  "status": "cached"}
        if not due and not atom_due:
            return result
        client = Client()
        try:
            catalog = getmeta(db, "forever_ah_houses")
            if not catalog or now-catalog["fetched_at"] > DAY:
                houses, _ = client.get(BASE + "/v1/houses")
                if not isinstance(houses,list) or any(not isinstance(h,dict) for h in houses):
                    raise ValueError('Invalid house catalog')
                catalog = {"fetched_at": int(time.time()), "houses": houses}
                with db:
                    setmeta(db, "forever_ah_houses", catalog)
            matches = [h for h in catalog["houses"] if h.get("region") == region and h.get("house_id") == house
                       and h.get("ruleset_id") == 2 and h.get("house_type") == "real"]
            if len(matches) != 1 or not isinstance(matches[0].get("house_key"), int):
                raise ValueError("Cannot uniquely resolve provider's numeric house key")
            key = matches[0]["house_key"]
            failures = 0
            for item in atom_due:
                if ((max_requests is not None
                     and result["requested"]>=max_requests)
                        or (max_seconds is not None
                            and time.time()-started>=max_seconds)):
                    break
                url=BASE+f"/v1/houses/{key}/items/{item}/auctions"
                result["requested"]+=1
                result["auction_atom_requested"]+=1
                try:
                    data,raw=client.get(url)
                    fetched=int(time.time())
                    added=ingest_auction_atoms(
                        db,cfg,item,data,fetched,key,url,
                        hashlib.sha256(raw).hexdigest(),
                    )
                    result["added"]+=added
                    result["auction_atom_added"]+=added
                    failures=0
                except (OSError,http.client.HTTPException,ValueError,KeyError,
                        TypeError,RateLimited) as exc:
                    failures+=1
                    result["errors"].append({
                        "item":item,"kind":"auction_atoms",
                        "error":str(exc)[:250],
                    })
                    with db:
                        db.execute(
                            """INSERT INTO history_requests(
                                 provider,region,house,item,fetched_at,url,status,error
                               ) VALUES (?,?,?,?,?,?,'error',?)""",
                            (AUCTION_ATOMS,region,house,item,int(time.time()),
                             url,str(exc)[:500]),
                        )
                    if isinstance(exc,RateLimited):
                        raise
                    if failures>=3:
                        break
            for item in due:
                if failures>=3:
                    break
                if (max_requests is not None and result["requested"] >= max_requests) or (max_seconds is not None and time.time()-started >= max_seconds):
                    break
                last = db.execute("SELECT max(ts) FROM history_points WHERE provider=? AND region=? AND house=? AND item=?",
                                  (PROVIDER, region, house, item)).fetchone()[0]
                end = int(time.time())
                start = max(end-61*DAY, last-2*DAY) if last else end-61*DAY
                url = BASE + f"/v1/houses/{key}/items/{item}/history?" + urllib.parse.urlencode({"from": iso(start), "to": iso(end), "resolution": "hour"})
                result["requested"] += 1
                if item in paired:
                    result["paired_completion_requested"]+=1
                try:
                    data, raw = client.get(url)
                    fetched = int(time.time())
                    parse_history(data, cfg, item, fetched)
                    digest = hashlib.sha256(raw).hexdigest()
                    path = ROOT / f"data/history/{PROVIDER}/{digest}.json.gz"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if not path.exists():
                        path.write_bytes(gzip.compress(raw, mtime=0))
                    added = ingest_history(db, cfg, item, data, fetched, url, str(path.relative_to(ROOT)), digest)
                    result["added"] += added
                    failures = 0
                    if progress:
                        progress({"item": item, "points": len(data["points"]), "added": added, "completed": result["requested"], "due": len(due)})
                except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, RateLimited) as exc:
                    failures += 1
                    result["errors"].append({"item": item, "error": str(exc)[:250]})
                    with db:
                        db.execute("INSERT INTO history_requests(provider,region,house,item,fetched_at,url,status,error) VALUES (?,?,?,?,?,?,?,?)",
                                   (PROVIDER, region, house, item, int(time.time()), url, "error", str(exc)[:500]))
                    if isinstance(exc, RateLimited):
                        raise
                    if failures >= 3:
                        break
            requested_total=len(due)+len(atom_due)
            result["status"] = (
                "partial" if result["errors"]
                or result["requested"]<requested_total else "ok"
            )
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, RateLimited) as exc:
            result["status"] = "error"
            result["errors"].append({"error": str(exc)[:250]})
            with db:
                setmeta(db, "history_retry_after", int(time.time()) + (exc.seconds if isinstance(exc, RateLimited) else 3600))
        with db:
            setmeta(db, "history_refresh", {**result, "finished_at": int(time.time())})
        return result


def closing_panel(db, cfg, items, now, *, contemporaneous_only=False):
    """Latest quote within two hours of each completed UTC day's end.

    Version/as-of filtering happens before aggregation. Duplicate local/provider
    snapshots never add samples. No carry-forward and no current partial day.
    """
    cutoff = int(now) // DAY * DAY
    start = cutoff - cfg["max_history_days"] * DAY
    wanted, choices = set(items), {}
    tolerance = cfg.get("history_close_max_age_hours", 2) * 3600

    def add(item, ts, observed, price, source):
        if item not in wanted:
            return
        day = ts // DAY
        end = (day+1)*DAY
        if end-ts > tolerance or (contemporaneous_only and observed > end):
            return
        row = {"day": day, "ts": ts, "observed_at": observed, "price": price, "source": source}
        old = choices.get((item, day))
        if old is None or ts >= old["ts"]:
            choices[item, day] = row

    # Resolve source revisions before choosing a daily close. A corrected null
    # must remove the earlier price instead of silently resurrecting it.
    points = {}
    if cfg.get("history_enabled", True):
        for r in db.execute("SELECT item,ts,observed_at,price FROM history_points WHERE provider=? AND region=? AND house=? AND ts>=? AND ts<? AND observed_at<=? ORDER BY observed_at",
                            (PROVIDER, cfg.get("region", "us"), cfg["house"], start, cutoff, now)):
            if contemporaneous_only and r['observed_at']>(r['ts']//DAY+1)*DAY:
                continue
            if r["item"] in wanted:
                points[r["item"], r["ts"]] = r
    for r in points.values():
        add(r["item"], r["ts"], r["observed_at"], r["price"], PROVIDER)
    for r in db.execute("SELECT item,ts,observed_at,price FROM daily WHERE house=? AND ts>=? AND ts<? AND observed_at<=? ORDER BY ts",
                        (cfg["house"], start, cutoff, now)):
        add(r["item"], r["ts"], r["observed_at"], r["price"], "local-profiteer")
    panel = defaultdict(list)
    for (item, _), row in sorted(choices.items()):
        if row['price'] is not None and row['price']>0:
            panel[item].append(row)
    return dict(panel)


def reference_price(closes):
    """A causal, robust level, using only the contiguous history at that time."""
    if len(closes) < 7:
        return None
    return float(min(np.median(closes[-7:]), np.median(closes[-30:])))


def signal_pairs(rows):
    """x_t uses closes through t; y_t is the strictly later close at t+1."""
    pairs, past = [], []
    for i, a in enumerate(rows):
        if i and a["day"] != rows[i-1]["day"]+1:
            past = []
        past.append(a["price"])
        if i+1 == len(rows) or rows[i+1]["day"] != a["day"]+1:
            continue
        ref = reference_price(past)
        if ref:
            pairs.append((a["day"]+1, float(np.clip(ref/a["price"]-1, 0, 1)), rows[i+1]["price"]/a["price"]-1))
    return pairs


def fit_beta(pairs):
    if not pairs:
        return 0.0
    _, x, y = np.array(pairs).T
    return float(np.clip(x @ np.clip(y, -.8, 1) / (x @ x + 3), 0, .25))


def signal_diagnostics(pairs, cfg):
    predictions, outcomes = [], []
    for i in range(cfg["minimum_history_days"], len(pairs)):
        predictions.append(min(.1, pairs[i][1] * fit_beta(pairs[:i])))
        outcomes.append(pairs[i][2])
    result = {"training_pairs": len(pairs), "evaluations": len(outcomes), "validated": False}
    if outcomes:
        p, y = np.array(predictions), np.array(outcomes)
        result.update(model_mse=float(np.mean((p-y)**2)), baseline_mse=float(np.mean(y*y)))
        result["validated"] = bool(len(y) >= cfg.get("minimum_signal_evaluations", 7)
                                   and np.any(p > 0) and result["model_mse"] < result["baseline_mse"])
    return result


def summary(db, cfg, stats, items, now):
    selected = sorted(set(items))
    available = [stats[i] for i in selected if stats.get(i, {}).get("n", 0)]
    row = dict(db.execute("SELECT count(*) versions,count(distinct item) items,min(ts) first_ts,max(ts) last_ts,max(observed_at) last_retrieved FROM history_points WHERE provider=? AND region=? AND house=? AND observed_at<=?",
                          (PROVIDER, cfg.get("region", "us"), cfg["house"], now)).fetchone())
    return {"provider": "Forever AH / Blizzard Battle.net API", "source_url": BASE+"/api/",
            "market": f"{cfg.get('region', 'us')}-{cfg['house']}", "stored": row,
            "relevant_items": len(selected), "items_with_daily_returns": len(available),
            "daily_return_count_range": [min((s["n"] for s in available), default=0), max((s["n"] for s in available), default=0)],
            "signal_eligible_items": sum(stats.get(i, {}).get("signal_validated", False) for i in selected),
            "refresh": getmeta(db, "history_refresh"),
            "note": "Backfilled minimum asks inform risk today. One return per adjacent completed UTC day; prices within 2h of the boundary. They are not fills, historical strategy P&L, or data we possessed before retrieval."}
