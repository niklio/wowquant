"""Forecast fee-aware auction cycles for a continuously refreshed allocator."""
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, field
from functools import cached_property
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
from scipy.special import stdtr

from .model import Candidate, group
from .operations import load_operation_profiles
from .regret import evaluate_4h_regret_metrics, recent_confirmed_trade_median
from .service_lag import (cast_time_seconds_as_of, craft_service_lag_basis,
                          craft_service_lag_estimate)
from .store import item_map, saved
from .tape import HOUR, Quote

VERSION = "continuous-auction-market-sales-32"
DEFAULT_OPERATIONS_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "recipe_operations.json"
)
DURATIONS = (2, 8, 24)
ORDINARY_MAX_T_RESAMPLES = 9_999
ORDINARY_MAX_T_MIN_DAYS = 5


def price_frontier_targets(ask, output, cheapest_cost, cut, discounts=None):
    """Return economically feasible strict-undercut price modes.

    The first mode preserves the ordinary one-copper undercut. Deeper modes
    are relative discounts so the same policy can be replayed across very
    different historical price regimes and carried forward to a changed live
    book. A mode whose full sale cannot cover the cheapest observed input
    basis is deterministically dominated and is not tested.

    ``discounts`` are policy breakpoints, not an elasticity assumption. The
    fill replay still has to observe purchases at or above each counterfactual
    price before the lower price receives any additional capacity.
    """
    if (not isinstance(ask, (int, float)) or not math.isfinite(ask) or ask <= 0
            or type(output) is not int or output < 1
            or not isinstance(cheapest_cost, (int, float))
            or not math.isfinite(cheapest_cost) or cheapest_cost < 0):
        return []
    floor_ask=max(1, math.floor(ask))
    first=max(1, floor_ask-1)
    grid=(.01, .02, .05, .10, .15) if discounts is None else tuple(discounts)
    targets={first}
    for discount in grid:
        if (not isinstance(discount, (int, float)) or isinstance(discount, bool)
                or not math.isfinite(discount) or not 0 < discount < 1):
            continue
        targets.add(max(1, min(first, math.floor(ask*(1-float(discount))))))
    feasible=[target for target in targets
              if math.floor(output*target*(1-cut))-cheapest_cost>0]
    # Keep the one-copper point as an explicit diagnostic even when no tested
    # sale price can cover costs. Downstream economic gates will reject it.
    return sorted(feasible or [first], reverse=True)


def historical_price_limit(opening_ask, live_ask, target, one_copper_target):
    """Map a live target to a historical book without leaking price levels.

    A literal one-copper policy stays one copper below every historical ask.
    Material discounts preserve their live relative price, while the strict
    ``opening ask - 1`` ceiling guarantees first-place opening priority.
    """
    if not opening_ask or opening_ask <= 0:
        return 1
    if target == one_copper_target:
        return max(1, math.floor(opening_ask)-1)
    ratio=(target/live_ask) if live_ask and live_ask>0 else 1.
    return max(1, min(math.floor(opening_ask)-1,
                      math.floor(opening_ask*ratio)))


def craft_post_quote(tape, item, hour, commit_ts, lag_hours, horizon_hours):
    """First usable hourly book at or after completion, inside the funding window."""
    ready_ts = commit_ts + lag_hours * HOUR
    end_ts = commit_ts + horizon_hours * HOUR
    for post_hour in range(hour + math.floor(lag_hours), math.ceil(end_ts / HOUR)):
        post_book = tape.get(item, post_hour)
        if post_book and post_book.ask > 0 and ready_ts <= post_book.ts < end_ts:
            return post_hour, post_book
    return None


def craft_post_window_index(tape,item,days,commitment_offset,horizon):
    """Find lag thresholds where at least one historical first post changes."""
    commits=[tape.get(item,day).ts+commitment_offset for day in days]
    if (not commits or any(type(stamp) is not int or stamp<=0 for stamp in commits)
            or math.frexp(min(commits))[1]!=math.frexp(max(commits)+horizon*HOUR)[1]):
        return None
    thresholds=set()
    for day,commit in zip(days,commits,strict=True):
        end_ts=commit+horizon*HOUR
        for h in range(day,math.ceil(end_ts/HOUR)):
            quote=tape.get(item,h)
            if quote and quote.ask>0 and quote.ts<end_ts:
                thresholds.add(quote.ts-commit)
    return commits[0],sorted(thresholds)


def craft_post_window_key(lag_hours,index):
    if index is None:
        return lag_hours
    # Integer timestamps inside one floating-point exponent receive the same
    # rounded fractional delay at every commit in the index.
    reference_time,seconds=index
    rounded_delay=(reference_time+lag_hours*HOUR)-reference_time
    return math.floor(lag_hours),bisect_left(seconds,rounded_delay)


def craft_post_limit(competing_ask, live_ask, target, one_copper_target,
                     absolute_target_cap=False):
    """Map the frozen price rule to the first book the craft can trade."""
    if absolute_target_cap:
        return max(1, min(int(target), math.floor(competing_ask) - 1))
    return historical_price_limit(competing_ask, live_ask, target, one_copper_target)


def craft_horizon_mark_quote(tape, item, hour, commit_ts, horizon_hours):
    """Last recorded positive ask by the funding horizon for residual marks."""
    end_ts = commit_ts + horizon_hours * HOUR
    for mark_hour in range(math.floor(end_ts / HOUR), hour - 1, -1):
        quote = tape.price(item, mark_hour)
        if quote and quote.ask > 0 and quote.ts <= end_ts:
            return quote
    return None


def recent_confirmed_trade_ceiling(tape, item, hour, lookback_hours=24):
    """Highest causally observed confirmed execution price in the lookback.

    Complete price-level detail contributes only its confirmed rows. Older or
    capped intervals fall back to the aggregate low-trade price: every
    confirmed unit in that interval traded at least that high, so the fallback
    cannot invent price support. No quote after the decision hour is inspected.
    """
    lookback_hours=max(1,int(lookback_hours))
    supported=[]
    for stamp in range(int(hour)-lookback_hours+1,int(hour)+1):
        quote=tape.get(item,stamp)
        if quote is None:
            continue
        detail=getattr(quote,"sure_trades",None)
        if detail is not None:
            supported.extend(
                int(price) for price,units in detail
                if units>0 and price>0
            )
        elif (getattr(quote,"sure",0) or 0)>0:
            low=getattr(quote,"low_trade",None)
            if low and low>0:
                supported.append(int(low))
    return max(supported,default=None)


def confirmed_trade_day_max(tape, item, day, end_ts=None):
    """Conservative maximum confirmed execution price during one market day."""
    supported=[]
    end_hour = int(day) + 24 if end_ts is None else math.floor(end_ts / HOUR)
    for hour in range(int(day) + 1, end_hour + 1):
        quote=tape.get(item,hour)
        if quote is None or (end_ts is not None and quote.ts > end_ts):
            continue
        detail=getattr(quote,"sure_trades",None)
        if detail is not None:
            supported.extend(
                int(price) for price,units in detail
                if units>0 and price>0
            )
        elif (getattr(quote,"sure",0) or 0)>0:
            low=getattr(quote,"low_trade",None)
            if low and low>0:
                supported.append(int(low))
    return max(supported,default=None)


def _confirmed_path_maxima(tape, item, windows, post_windows):
    for day, _ in windows:
        if post_windows is None:
            yield confirmed_trade_day_max(tape, item, day)
        elif day in post_windows:
            post_hour, _, end_ts = post_windows[day]
            yield confirmed_trade_day_max(tape, item, post_hour, end_ts=end_ts)


def confirmed_trade_support_days(tape, item, windows, target, *, post_windows=None):
    """Independent matured days with a confirmed execution at target or above."""
    maxima = _confirmed_path_maxima(tape, item, windows, post_windows)
    observed=[value for value in maxima if value is not None]
    return sum(value>=target for value in observed),len(observed)


def confirmed_trade_anchor_target(tape, item, windows, current_ask,
                                  required_days, *, post_windows=None):
    """Highest fixed copper target supported on the required number of days."""
    maxima=sorted((
        value for value in _confirmed_path_maxima(tape, item, windows, post_windows)
        if value is not None
    ),reverse=True)
    required_days=max(1,int(required_days))
    if len(maxima)<required_days:
        return None
    return max(1,min(math.floor(current_ask)-1,maxima[required_days-1]))


def causal_price_breakpoint_targets(tape, item, windows, live_ask, base_targets,
                                    output, cheapest_cost, cut,
                                    refinement_per_side=2, tail_points=3,
                                    *, post_windows=None):
    """Refine a price grid at causal execution-regime breakpoints.

    A historical counterfactual limit is ``floor(opening * target/live)``.
    Its fill path can change only when that integer crosses an observed trade
    floor or closing best ask. Convert every already-matured threshold and its
    equality neighbours back into live-target copper, down to fee-net
    break-even. This reaches interior optima without scanning every copper
    value or using any quote from after the forecast decision.

    The expensive lot frontier may subsequently collapse targets with
    identical fill-event signatures.  Every target returned here still enters
    the recorded price/duration/lot search count.
    """
    live_ask=int(math.floor(live_ask))
    anchors=sorted({int(target) for target in base_targets
                    if 1 <= int(target) < live_ask},reverse=True)
    if live_ask < 2 or not anchors:
        return anchors, {"causal_breakpoints":0,"refined_targets":len(anchors)}
    # Retained for configuration compatibility. The exact implementation no
    # longer samples locally: it searches every economically feasible causal
    # transition and relies on exact signature dominance below.
    int(refinement_per_side); int(tail_points)
    breakpoints=set(anchors)
    for day,_ in windows:
        if post_windows is not None:
            if day not in post_windows:
                continue
            post_hour, opening, end_ts = post_windows[day]
            end_hour = math.floor(end_ts / HOUR)
        else:
            post_hour, opening, end_ts = day, tape.get(item, day), None
            end_hour = day + 24
        if not opening or opening.ask<=0:
            continue
        historical_ask=float(opening.ask)
        for hour in range(post_hour + 1, end_hour + 1):
            quote=tape.get(item,hour)
            if not quote or (end_ts is not None and quote.ts > end_ts):
                continue
            thresholds={quote.low_trade,quote.ask}
            if quote.sure_trades is not None:
                thresholds.update(
                    price for price,units in quote.sure_trades if units>0
                )
            for threshold in thresholds:
                if not threshold or threshold<=0:
                    continue
                # First/last live copper values mapping to this historical
                # integer limit.  Neighbours preserve the equality-only queue
                # branch used when later supply joins exactly at our price.
                lower=math.ceil(float(threshold)*live_ask/historical_ask)
                upper=math.ceil((float(threshold)+1)*live_ask/historical_ask)-1
                breakpoints.update((lower-1,lower,upper-1,upper,upper+1))
    breakpoints={target for target in breakpoints
                 if 1 <= target < live_ask
                 and math.floor(output*target*(1-cut))-cheapest_cost>0}
    if not breakpoints:
        return anchors, {"causal_breakpoints":0,"refined_targets":len(anchors)}

    # Search every structural endpoint/neighbor. This is still much smaller
    # than a copper scan for high-priced goods, and the next stage runs the
    # expensive lot frontier only once per exact fill-event signature.
    feasible_floor=min(breakpoints)
    result=sorted(breakpoints,reverse=True)
    return result, {
        "causal_breakpoints":len(breakpoints),
        "refined_targets":len(result),
        "fee_net_target_floor":feasible_floor,
    }


def frontier_batch_grid(limit, daily_capacity, maximum=160):
    """Bound production runtime while retaining economically distinct lots.

    Small lots are evaluated exhaustively because release quantiles change
    fastest there. Larger curves use a deterministic funding grid augmented
    with the lot sizes at which common daily-turn ceilings bind. The legacy
    single-price impact audit still evaluates every integer lot.
    """
    limit=int(limit)
    maximum=max(16,int(maximum))
    if limit<=maximum:
        return list(range(1,limit+1))
    dense=min(40,max(8,maximum//3))
    points=set(range(1,dense+1))
    remaining=max(2,maximum-len(points))
    points.update(int(round(value)) for value in
                  np.linspace(dense+1,limit,remaining))
    for turns in (1,1.25,1.5,2,3,4,6,8,12,16,24):
        pivot=int(daily_capacity/turns)
        points.update((pivot-1,pivot,pivot+1))
    return sorted(point for point in points if 1<=point<=limit)


@dataclass
class Recipe:
    item: int
    key: str | None
    inputs: dict
    output: int
    cluster: str
    first_seen: int = 0

    @property
    def strategy(self):
        return "craft" if self.key is not None else "flip"


def craft_discoveries(db, character):
    """Return the first snapshot that showed each recipe as known.

    A current known recipe that is absent from retained history is dated to the
    current account snapshot. Treating it as timeless would let a replay use
    present-day character capabilities before the collector observed them.
    """
    from .character_identity import is_known_recipe

    current = db.execute(
        "SELECT observed_at FROM personal WHERE source='account'"
    ).fetchone()
    fallback = int(current["observed_at"]) if current else 0
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='recipe_knowledge_history'").fetchone():
        aliases = (character,) if isinstance(character, str) else tuple(character)
        if not aliases:
            return {}, fallback
        placeholders = ",".join("?" for _ in aliases)
        rows = db.execute(
            f"""SELECT item,spell,min(observed_at) first_seen FROM recipe_knowledge_history
                WHERE alias IN ({placeholders}) GROUP BY item,spell""",
            aliases,
        )
        return {(str(row["item"]), str(row["spell"])): row["first_seen"] for row in rows}, fallback
    first = {}
    rows = db.execute(
        "SELECT observed_at,json_extract(payload,'$.crafts') crafts FROM personal_history "
        "WHERE source='account' ORDER BY observed_at"
    )
    for row in rows:
        crafts = json.loads(row["crafts"]) if row["crafts"] else {}
        for item, spells in crafts.items():
            for spell, data in spells.items():
                if is_known_recipe(data, character):
                    first.setdefault((str(item), str(spell)), int(row["observed_at"]))
    return first, fallback


def catalog(db, cfg):
    from .character_identity import is_known_recipe, resolve_character_identities, resolve_cooldown_recipes

    account, infos = saved(db), item_map(db)
    res = resolve_character_identities(cfg, account)
    short_names = res.short_names if res.valid else ()
    discoveries, current_seen = craft_discoveries(db, short_names)
    exclude = resolve_cooldown_recipes(account, cfg)
    structural, structural_seen, recipes = set(), {}, []
    for out, spells in account.get("crafts",{}).items():
        for spell, data in spells.items():
            if not res.valid or not is_known_recipe(data, short_names) or str(spell) in exclude:
                continue
            item = int(out)
            if item not in infos or infos[item].get("bind_type") in (1,4) or infos[item].get("class")==12:
                continue
            inputs = Counter()
            for reagent in data.get("reagents",{}).values():
                inputs[int(reagent["itemID"])] += int(reagent["count"])
            yield_count = int(data.get("qtyMin",0))
            if not inputs or min(inputs.values())<1 or yield_count<1:
                continue
            first_seen = discoveries.get((str(out), str(spell)), current_seen)
            structural.update([item,*inputs])
            for member in [item,*inputs]:
                structural_seen[member] = min(structural_seen.get(member, first_seen), first_seen)
            recipes.append(Recipe(item,str(spell),dict(inputs),yield_count,
                                  group(item,infos[item],data),first_seen))
    specs = list(recipes) if {"craft","reagent_demand","upstream_craft"}.intersection(cfg["strategies"]) else []
    if {"flip","overnight","weekday_weekend","reagent_demand"}.intersection(cfg["strategies"]):
        # Archive-only flip discoveries outside the recipe universe can first
        # enter a replay when the collector really discovered the item.
        discovery = {r["item"]:r["stamp"] for r in db.execute(
            "SELECT item,min(fetched_at) stamp FROM history_requests WHERE provider IN ('forever-ah','auctionhouse-tk-hourly') AND item>0 AND region=? AND house=? AND status='ok' GROUP BY item",
            (cfg.get("region","us"),cfg["house"]))}
        for item in sorted(structural|discovery.keys()):
            info = infos.get(item,{})
            if info and info.get("bind_type") not in (1,4) and info.get("class") not in (2,4,12):
                first_seen = min(stamp for stamp in
                                 (structural_seen.get(item), discovery.get(item))
                                 if stamp is not None)
                specs.append(Recipe(item,None,{item:1},1,group(item,info),
                                    first_seen))
    return specs


def unit_deposit(vendor, hours, cfg):
    duration = {2:"f1",8:"f2",24:"f3"}[hours]
    rate = cfg.get("learned_deposit_rates",{}).get(duration,cfg["default_deposit_rate_24h"]*hours/24)
    return max(1,math.ceil(vendor*rate))


def stock_mark(basis, ask, vendor, cfg):
    realizable = max(vendor,ask*(1-cfg["faction_cut"])*(1-cfg["sell_buffer"]))
    return min(basis,realizable)


def buy_bound(q, cfg, curve=None, decision_time=None, max_units=100):
    if not q or q.ask<=0:
        return None
    capacity = min(100,max_units,q.depth,math.floor(q.listed*cfg["max_input_market_share"]))
    if capacity < 1:
        return None
    # All depth5 units are at the floor if the second price is outside 5%.
    price = q.ask if capacity==1 or (q.second and q.second>1.05*q.ask) else q.ask*1.05
    if curve:
        observed,lowest,quantity,a20,a100=curve
        if observed<=decision_time and lowest==q.ask and quantity==q.listed:
            if q.listed>=100 and a100>=max(q.ask,a20):
                price=min(price,a100)
            if capacity<=20 and q.listed>=20 and a20>=q.ask:
                price=min(price,a20)
    return math.ceil(round(price,8)), capacity


def observed_buy_bound(tape,item,q,cfg,decision_time,max_units=100):
    if not q:
        return None
    bound=buy_bound(q,cfg,tape.curves.get((item,q.ts)),decision_time,max_units)
    if not bound:
        return None
    price,units=bound
    total=tape.sweep(item,q,units,decision_time)
    return (math.ceil(total/units) if total is not None else price),units


def observed_buy_curve(tape,item,q,decision_time):
    """Point-in-time ingredient curve without a global participation rule.

    Prefer the complete published ladder and retain every visible tier.  Older
    snapshots expose only ``depth5``; in that case its five-percent band is a
    conservative price bound rather than a quantity-share assumption.  The
    returned curve is consumed once across all modeled turns in the day.
    """
    if not q or q.ask<=0 or decision_time is None:
        return None
    for seen,levels in reversed(tape.levels.get((item,q.ts),())):
        if seen>decision_time or not levels or levels[0][0]!=q.ask:
            continue
        clean=[(float(level[0]),int(level[1])) for level in levels
               if len(level)>=2 and float(level[0])>0 and int(level[1])>0]
        if clean:
            clean.sort(key=lambda level:level[0])
            return {"method":"complete visible ask ladder","levels":clean,
                    "capacity":sum(quantity for _,quantity in clean)}
        break
    if q.depth<1:
        return None
    # When the next ask lies outside the provider's 5% band, every depth5 unit
    # is at the displayed floor.  Otherwise charge the top of the band.
    price=(q.ask if q.second and q.second>1.05*q.ask else q.ask*1.05)
    return {"method":"depth5 conservative bound","levels":[(float(price),int(q.depth))],
            "capacity":int(q.depth)}


NPC_INPUT_METHOD = "replenishable NPC vendor"
NPC_INPUT_FALLBACK_BUDGET_COPPER = 10_000_000


def craft_input_curve(tape,item,q,decision_time,cfg,strategy):
    """Return a conservative craft-input curve, including known NPC supply.

    Merchant supply is deliberately restricted to craft inputs.  A same-item
    flip is an economically different NPC-to-AH strategy and belongs in the
    separate merchant-capacity model, not in the ordinary auction flip family.

    The fixed curve charges ``Supply.cost``, which is the existing undiscounted
    copper-per-unit source cost.  Only one-unit merchant offers are admitted:
    multi-unit packs require separate leftover-inventory accounting to avoid
    understating purchase cash or overstating economic consumption.  The
    finite capacity is only a numerical modeling ceiling based on current
    equity (or a conservative 1,000g research budget when acquisition research
    has no live wallet).  Output buyer flow and portfolio cash remain the
    binding economic limits.
    """
    if strategy == "craft":
        # Local import avoids the intentional capacity -> forecasts dependency
        # at module initialization time.
        from .capacity import BY_ITEM
        offer=BY_ITEM.get(int(item))
        # ``Supply.cost`` is an undiscounted per-unit price, but some
        # merchants sell only fixed multi-unit packs.  The ordinary allocator
        # currently has one cost basis for both P&L consumption and opening
        # cash.  Treating a one-unit recipe need as one unit of cash would
        # therefore underfund the mandatory pack purchase, while charging the
        # whole pack as consumed would throw away the leftover asset.  Until
        # pack inventory is represented explicitly, fail closed to the
        # observed AH curve for multi-unit packs.  All currently selected NPC
        # craft inputs are single-unit offers.
        if offer is not None and int(offer.pack)==1:
            modeled_unit_cost=int(offer.cost)
            equity=cfg.get("equity_gold")
            budget=(float(equity)*10000
                    if isinstance(equity,(int,float))
                    and not isinstance(equity,bool)
                    and math.isfinite(float(equity)) and equity>0
                    else NPC_INPUT_FALLBACK_BUDGET_COPPER)
            capacity=max(1,int(budget//modeled_unit_cost))
            return {
                "method":NPC_INPUT_METHOD,
                "levels":[(float(modeled_unit_cost),capacity)],
                "capacity":capacity,
                "source_kind":"npc_vendor",
                "merchant":offer.merchant,
                "source":offer.source,
                "vendor_unit_cost_copper":int(offer.cost),
                "vendor_pack_units":int(offer.pack),
                "modeled_unit_cost_copper":modeled_unit_cost,
                "manual_verification_required":True,
            }
    return observed_buy_curve(tape,item,q,decision_time)


def curve_average_price(curve,units):
    """Ceiling average copper/unit for an exact quantity on a stored curve."""
    if not curve or type(units) is not int or units<1 or units>curve["capacity"]:
        return None
    left,total=units,0.
    for price,quantity in curve["levels"]:
        take=min(left,quantity)
        total+=take*price
        left-=take
        if not left:
            return math.ceil(total/units),total
    return None


def opening_queue_units(tape,item,opening,limit,queue_multiple=1.0,asof=None,
                        consumed_units=0):
    """Visible units priced ahead of a hypothetical listing at posting time.

    A strict undercut is ahead of every opening auction, regardless of the
    competition multiplier.  For same/higher-priced posts, prefer a retrieved
    full ladder; otherwise depth5/listed are conservative upper bounds.  A
    flip may remove units it just bought before relisting the remainder.
    """
    if (opening is None or opening.ask<=0 or limit<opening.ask
            or not math.isfinite(queue_multiple) or queue_multiple<=0):
        return 0
    visible=None
    decision=opening.ts if asof is None else asof
    for seen,levels in reversed(tape.levels.get((item,opening.ts),())):
        if seen>decision or not levels or levels[0][0]!=opening.ask:
            continue
        visible=sum(level[1] for level in levels if level[0]<=limit)
        break
    if visible is None:
        visible=(opening.depth if limit<=opening.ask*1.05 else opening.listed)
    remaining=max(0,visible-max(0,consumed_units))
    return math.ceil(queue_multiple*remaining)


def price_compatible_sure_units(quote, limit):
    """Confirmed units whose observed execution price reached ``limit``.

    New provider payloads can reconcile every confirmed unit in an hour to an
    execution price.  In a mixed-price interval, only confirmed units at or
    above our hypothetical ask are compatible with our listing.  Historical
    rows without complete detail preserve the stricter legacy rule: credit the
    aggregate only when the interval's cheapest observed trade reached us.
    """
    detail=getattr(quote,"sure_trades",None)
    if detail is not None:
        if type(quote) is Quote:
            if not detail or detail[-1][0]<limit:
                return 0.
            if detail[0][0]>=limit:
                return float(quote.sure)
        return float(sum(units for price,units in detail if price>=limit))
    if (not getattr(quote,"sure",None)
            or not getattr(quote,"low_trade",None)
            or quote.low_trade<limit):
        return 0.
    return float(quote.sure)


def clear_events(tape, item, hour, limit, duration, queue_multiple=1.0, post_ts=None,
                 consumed_units=0, future_competition_multiple=0.0, end_ts=None):
    """Counterfactual queue rule. Return units available to our hypothetical lot.

    A dated 'sure' market trade alone cannot identify our fill. When complete
    confirmed price detail is available, count only units whose execution
    price reached our ask. Otherwise retain the legacy requirement that the
    cheapest observed trade of the entire interval cleared our price.
    Opening units count ahead only when priced at or below our ask; a strict
    undercut starts ahead of the opening book. The optional future-competition
    stress is deliberately separate from that opening priority: it queues
    aggregate additions only when the next observed floor is exactly our ask,
    and withholds an interval whose closing floor is below us. Missing,
    disjoint or expiry-straddling intervals contribute zero volume.
    """
    opening = tape.get(item,hour)
    if not opening or opening.ask<=0:
        return []
    queue = opening_queue_units(tape,item,opening,limit,queue_multiple,
                                post_ts or opening.ts,consumed_units)
    start = max(opening.ts, post_ts or opening.ts)
    expiry = start+duration*HOUR
    if end_ts is not None:
        expiry = min(expiry, end_ts)
    events = []
    for h in range(hour+1,hour+duration+1):
        before, after = tape.get(item,h-1), tape.get(item,h)
        compatible=price_compatible_sure_units(after,limit) if after else 0.
        if (not before or not after or before.ts<start or after.ts>expiry
                or not 0<after.ts-before.ts<=1.5*HOUR or compatible<=0
                or (future_competition_multiple>0 and after.ask<limit)):
            continue
        if (future_competition_multiple>0 and after.ask==limit
                and getattr(after,"added",None)):
            # `added` has no price allocation. The matching observed floor is
            # the only support for treating it as at-price competition, and
            # the stress assumes those units arrived before the interval's
            # purchases. Higher-floor additions never enter this queue.
            queue += math.ceil(future_competition_multiple*after.added)
        ahead = min(queue,compatible)
        queue -= ahead
        if compatible>ahead:
            events.append((after.ts,compatible-ahead))
    return events


def rolling_first_ask_events(tape, item, hour, duration, live_ask, target,
                             one_copper_target, lot, deposit_per_unit=0.,
                             queue_multiple=1., post_ts=None,
                             future_competition_multiple=0.,
                             mail_latency_hours=1., horizon_hours=24.,
                             gross_posting_deposit_limit=None,
                             absolute_target_cap=False):
    """Replay a causal hourly cancel/repost policy for one output lot.

    The policy posts strictly below the observable competitor book.  It keeps
    that price while it remains first, and only after an hourly observation
    shows a competing ask at or below it does it cancel.  The returned stock
    cannot be reposted until the configured mail latency has elapsed.  Thus an
    interval's closing quote can affect only a later interval; it can never be
    used to claim a same-interval fill.

    Gross posting deposits are cash requirements.  Only deposits attached to
    units that sell are refunded; a cancel, expiry, or conservative horizon
    mark forfeits the deposit on remaining units.  The helper reports both so
    callers can keep cash reserve and P&L accounting separate. Frozen replay
    can pass ``gross_posting_deposit_limit``; once exhausted, the lot remains
    unlisted instead of borrowing cash the selected state did not reserve.
    """
    numeric=(duration,live_ask,target,one_copper_target,lot,deposit_per_unit,
             queue_multiple,future_competition_multiple,mail_latency_hours,
             horizon_hours)
    if (any(isinstance(value,bool) or not isinstance(value,(int,float))
            or not math.isfinite(value) for value in numeric)
            or duration<=0 or live_ask<=0 or target<=0 or one_copper_target<=0
            or lot<=0 or deposit_per_unit<0 or queue_multiple<0
            or future_competition_multiple<0 or mail_latency_hours<0
            or horizon_hours<=0 or type(absolute_target_cap) is not bool):
        raise ValueError("Invalid rolling first-ask policy input")
    if (gross_posting_deposit_limit is not None
            and (isinstance(gross_posting_deposit_limit,bool)
                 or not isinstance(gross_posting_deposit_limit,(int,float))
                 or not math.isfinite(gross_posting_deposit_limit)
                 or gross_posting_deposit_limit<0)):
        raise ValueError("Invalid rolling posting-deposit cash limit")
    opening=tape.get(item,hour)
    if not opening or opening.ask<=0:
        return {"events":[],"priced_events":[],
                "gross_posting_deposits":0.,"lost_deposits":0.,
                "postings":0,"cancellations":0,"expirations":0,
                "limits":[],"live_equivalent_limits":[],
                "deposit_cash_exhausted":False,
                "unavailable_hours":float(horizon_hours)}
    start=max(opening.ts,post_ts or opening.ts)
    horizon=start+float(horizon_hours)*HOUR
    latency=max(0.,float(mail_latency_hours))*HOUR
    remaining=float(lot)
    queue=0.
    events=[]
    priced_events=[]
    limits=[]
    live_limits=[]
    gross=lost=0.
    postings=cancellations=expirations=0
    unavailable=0.
    cash_exhausted=False
    active=False
    limit=None
    live_limit=None
    expiry=None
    ready=start

    def desired(competing_ask):
        if absolute_target_cap:
            # A v22+ confirmed-price anchor is a literal copper ceiling.  It
            # must never be rescaled upward with a transient opening ask.
            # Staying first still permits a lower price after an undercut.
            return max(1,min(int(target),math.floor(competing_ask)-1))
        return historical_price_limit(
            competing_ask,live_ask,target,one_copper_target
        )

    def post(competing_ask,boundary):
        nonlocal active,limit,live_limit,expiry,queue,gross,postings,cash_exhausted
        if not competing_ask or competing_ask<=0 or remaining<=0:
            return False
        required=remaining*float(deposit_per_unit)
        if (gross_posting_deposit_limit is not None
                and gross+required>float(gross_posting_deposit_limit)+1e-9):
            cash_exhausted=True
            return False
        limit=desired(competing_ask)
        live_limit=(int(limit) if absolute_target_cap else
                    int(target) if postings==0 else max(
                        1,min(int(live_ask)-1,
                              math.floor(limit*float(live_ask)/opening.ask))
                    ))
        # historical_price_limit always enforces strict opening priority.
        queue=0.
        active=True
        expiry=boundary+float(duration)*HOUR
        gross+=required
        postings+=1
        limits.append(int(limit))
        live_limits.append(int(live_limit))
        return True

    post(opening.ask,start)
    end_hour=hour+int(math.ceil(float(horizon_hours)))
    for next_hour in range(hour+1,end_hour+1):
        before,after=tape.get(item,next_hour-1),tape.get(item,next_hour)
        if not before or not after:
            continue
        boundary=max(start,before.ts)
        if boundary>=horizon or remaining<=0:
            break
        # Expiry and undercut decisions use only the quote observable at this
        # boundary.  A newly observed lower ask first causes a cancellation;
        # mail latency then leaves at least the supported interval unlisted.
        if active and expiry is not None and expiry<=boundary:
            lost+=remaining*float(deposit_per_unit)
            active=False
            ready=boundary+latency
            expirations+=1
        if active and before.ask>0 and before.ask<=limit:
            lost+=remaining*float(deposit_per_unit)
            active=False
            ready=boundary+latency
            cancellations+=1
        if not active and boundary>=ready:
            post(before.ask,boundary)
        interval_end=min(after.ts,horizon)
        if not active:
            unavailable+=max(0.,interval_end-boundary)/HOUR
            continue
        compatible=price_compatible_sure_units(after,limit)
        if (before.ts<start or after.ts>horizon
                or not 0<after.ts-before.ts<=1.5*HOUR
                or compatible<=0
                or (future_competition_multiple>0 and after.ask<limit)
                or (expiry is not None and after.ts>expiry)):
            continue
        if (future_competition_multiple>0 and after.ask==limit
                and getattr(after,"added",None)):
            queue+=math.ceil(future_competition_multiple*after.added)
        ahead=min(queue,compatible)
        queue-=ahead
        available=compatible-ahead
        if available>0:
            take=min(remaining,available)
            events.append((after.ts,take))
            priced_events.append((after.ts,take,int(limit),int(live_limit)))
            remaining-=take
            if remaining<=1e-12:
                remaining=0.
                active=False
                break
    # Treat an outstanding horizon listing as ultimately expired.  This is a
    # conservative mark convention and prevents the active deposit from being
    # mistaken for profit or immediately reusable cash.
    if remaining>0 and active:
        lost+=remaining*float(deposit_per_unit)
        expirations+=1
        active=False
    return {
        "events":events,
        "priced_events":priced_events,
        "gross_posting_deposits":float(gross),
        "lost_deposits":float(lost),
        "postings":postings,
        "cancellations":cancellations,
        "expirations":expirations,
        "limits":limits,
        "live_equivalent_limits":live_limits,
        "deposit_cash_exhausted":cash_exhausted,
        "unavailable_hours":float(unavailable),
    }


def rolling_first_ask_sequential_events(
        tape, item, hour, duration, live_ask, target, one_copper_target, lot,
        maximum_cycles, deposit_per_unit=0., queue_multiple=1., post_ts=None,
        future_competition_multiple=0., cancel_mail_latency_hours=1.,
        sale_settlement_hours=1., horizon_hours=24., absolute_target_cap=False,
        cycle_cost=None, faction_cut=None,
        per_cycle_gross_posting_deposit_limit=None,
        purchase_to_post_lag_hours=0, normalize_posting_prices=True, _volume_only=False,
        _allocation_occupancy=None):
    """Replay serial, self-funded rolling lots without reusing hourly flow.

    This is deliberately a different state machine from
    :func:`rolling_first_ask_events`.  A cancellation or expiry returns the
    *same* inventory after ``cancel_mail_latency_hours`` and is therefore not a
    capital turn.  A replacement lot can be acquired only after the preceding
    lot is completely sold and its proceeds have passed the distinct
    ``sale_settlement_hours`` delay.  Remaining compatible units in the fill
    interval are discarded; a later lot can consume only a later interval.

    When ``cycle_cost`` and ``faction_cut`` are supplied, every completed lot
    must cover its input cost and forfeited deposits before another lot may be
    funded.  This fail-closed cash test prevents the deposit reserve from being
    silently used as input capital.  Input-curve capacity is represented by
    the integer ``maximum_cycles`` supplied by the caller.

    A positive purchase-to-post lag delays the first posting of each newly
    funded lot. Reposting returned inventory requires only its mail latency.
    The original funding clock still fixes the portfolio horizon.
    """
    numeric=(duration,live_ask,target,one_copper_target,lot,maximum_cycles,
             deposit_per_unit,queue_multiple,future_competition_multiple,
             cancel_mail_latency_hours,sale_settlement_hours,horizon_hours,
             purchase_to_post_lag_hours)
    if (any(isinstance(value,bool) or not isinstance(value,(int,float))
            or not math.isfinite(value) for value in numeric)
            or duration<=0 or live_ask<=0 or target<=0 or one_copper_target<=0
            or lot<=0 or maximum_cycles<1 or int(maximum_cycles)!=maximum_cycles
            or deposit_per_unit<0 or queue_multiple<0
            or future_competition_multiple<0
            or cancel_mail_latency_hours<0 or sale_settlement_hours<0
            or purchase_to_post_lag_hours<0
            or horizon_hours<=0 or type(absolute_target_cap) is not bool):
        raise ValueError("Invalid sequential rolling policy input")
    if type(normalize_posting_prices) is not bool:
        raise ValueError("Invalid sequential rolling price frame")
    if (cycle_cost is None) != (faction_cut is None):
        raise ValueError("cycle_cost and faction_cut must be supplied together")
    if cycle_cost is not None and (
            isinstance(cycle_cost,bool)
            or not isinstance(cycle_cost,(int,float))
            or not math.isfinite(cycle_cost) or cycle_cost<0
            or isinstance(faction_cut,bool)
            or not isinstance(faction_cut,(int,float))
            or not math.isfinite(faction_cut) or not 0<=faction_cut<1):
        raise ValueError("Invalid sequential rolling cash inputs")
    if (per_cycle_gross_posting_deposit_limit is not None
            and (isinstance(per_cycle_gross_posting_deposit_limit,bool)
                 or not isinstance(per_cycle_gross_posting_deposit_limit,
                                   (int,float))
                 or not math.isfinite(per_cycle_gross_posting_deposit_limit)
                 or per_cycle_gross_posting_deposit_limit<0)):
        raise ValueError("Invalid sequential rolling deposit limit")

    if _volume_only and (cycle_cost is not None or per_cycle_gross_posting_deposit_limit is not None):
        raise ValueError("An ungated volume replay cannot enforce cash or deposit limits.")
    opening=tape.get(item,hour)
    empty={
        "events":[],"priced_events":[],"cycle_priced_events":[],
        "gross_posting_deposits":0.,"lost_deposits":0.,"postings":0,
        "cancellations":0,"expirations":0,"limits":[],
        "live_equivalent_limits":[],"deposit_cash_exhausted":False,
        "cycle_funding_exhausted":False,"unavailable_hours":float(horizon_hours),
        "cycles_started":0,"cycles_completed":0,"cycle_summaries":[],
        "total_started_units":0.,"ending_units":0.,
        "sequential_recycling_exact":True,
    }
    if not opening or opening.ask<=0:
        return {"cycles_started":0,"sold_units":0} if _volume_only else empty

    start=max(opening.ts,post_ts or opening.ts)
    horizon=start+float(horizon_hours)*HOUR
    purchase_lag = float(purchase_to_post_lag_hours) * HOUR
    cancel_latency=max(0.,float(cancel_mail_latency_hours))*HOUR
    settlement=max(0.,float(sale_settlement_hours))*HOUR
    maximum_cycles=int(maximum_cycles)
    sold_for_volume=[]
    events=[]
    priced_events=[]
    cycle_priced_events=[]
    limits=[]
    live_limits=[]
    summaries=[]
    gross=lost=0.
    postings=cancellations=expirations=0
    unavailable=0.
    active=False
    ready=start
    expiry=None
    limit=None
    live_limit=None
    posting_ts=None
    queue=0.
    current=None
    funding_exhausted=False
    deposit_exhausted=False

    def desired(competing_ask):
        if absolute_target_cap:
            return max(1,min(int(target),math.floor(competing_ask)-1))
        return historical_price_limit(
            competing_ask,live_ask,target,one_copper_target
        )

    def start_cycle(competing_ask,boundary):
        nonlocal current,ready,funding_exhausted
        if len(summaries)>=maximum_cycles:
            return False
        if summaries and cycle_cost is not None:
            prior=summaries[-1]
            # The returned deposit funds the next initial deposit.  Fee-net
            # receipts must independently replace the consumed input and every
            # deposit actually forfeited while repricing the completed lot.
            if prior["fee_net_receipts"]+1e-9 < (
                    float(cycle_cost)+prior["lost_deposits"]):
                funding_exhausted=True
                return False
        current={
            "cycle":len(summaries),"start_ts":float(boundary),
            "completion_ts":None,"settled_ts":None,"sold_units":0.,
            "fee_net_receipts":0.,"gross_posting_deposits":0.,
            "lost_deposits":0.,"postings":0,"cancellations":0,
            "expirations":0,"remaining_units":float(lot),
            "priced_events":[],
        }
        summaries.append(current)
        if purchase_lag:
            current["first_post_ts"] = None
            ready = boundary + purchase_lag
            return True
        ready=boundary
        return post(competing_ask,boundary)

    def post(competing_ask,boundary):
        nonlocal active,limit,live_limit,expiry,queue,gross,postings
        nonlocal deposit_exhausted, posting_ts
        if (current is None or not competing_ask or competing_ask<=0
                or current["remaining_units"]<=0):
            return False
        limit=desired(competing_ask)
        if _volume_only:
            live_limit = None
        elif absolute_target_cap or not normalize_posting_prices:
            live_limit = int(limit)
        elif purchase_lag:
            live_limit = max(1, math.floor(limit * float(live_ask) / opening.ask))
        elif current["postings"] == 0:
            live_limit = int(target)
        else:
            live_limit = max(1, min(int(live_ask)-1,
                                    math.floor(limit*float(live_ask)/opening.ask)))
        required=current["remaining_units"]*float(deposit_per_unit)
        if (per_cycle_gross_posting_deposit_limit is not None
                and current["gross_posting_deposits"]+required
                >float(per_cycle_gross_posting_deposit_limit)+1e-9):
            deposit_exhausted=True
            return False
        current["gross_posting_deposits"]+=required
        gross+=required
        if purchase_lag and current["first_post_ts"] is None:
            current["first_post_ts"] = float(boundary)
        current["postings"]+=1
        postings+=1
        queue=0.
        active=True
        posting_ts=boundary
        expiry=boundary+float(duration)*HOUR
        if not _volume_only:
            limits.append(int(limit))
            live_limits.append(int(live_limit))
        return True

    start_cycle(opening.ask,start)
    end_hour=(math.floor(horizon/HOUR)+1 if purchase_lag else
              hour+int(math.ceil(float(horizon_hours))))
    for next_hour in range(hour+1,end_hour+1):
        before,after=tape.get(item,next_hour-1),tape.get(item,next_hour)
        if not before or (not after and not purchase_lag):
            continue
        boundary=max(start,before.ts)
        if boundary>=horizon:
            break

        if active and expiry is not None and expiry<=boundary:
            amount=current["remaining_units"]*float(deposit_per_unit)
            current["lost_deposits"]+=amount
            lost+=amount
            current["expirations"]+=1
            expirations+=1
            active=False
            ready=boundary+cancel_latency
        if active and before.ask>0 and before.ask<=limit:
            amount=current["remaining_units"]*float(deposit_per_unit)
            current["lost_deposits"]+=amount
            lost+=amount
            current["cancellations"]+=1
            cancellations+=1
            active=False
            ready=boundary+cancel_latency
        if not active and current is not None and current["remaining_units"]>0:
            if boundary>=ready:
                post(before.ask,boundary)
        elif (not active and current is not None
              and current["remaining_units"]<=0 and boundary>=ready
              and boundary+purchase_lag<horizon):
            start_cycle(before.ask,boundary)

        if after is None:
            continue
        interval_end=min(after.ts,horizon)
        if not active:
            unavailable+=max(0.,interval_end-boundary)/HOUR
            continue
        compatible=price_compatible_sure_units(after,limit)
        if (before.ts<start or after.ts>horizon
                or not 0<after.ts-before.ts<=1.5*HOUR
                or compatible<=0
                or (future_competition_multiple>0 and after.ask<limit)
                or (expiry is not None and after.ts>expiry)):
            continue
        if (future_competition_multiple>0 and after.ask==limit
                and getattr(after,"added",None)):
            queue+=math.ceil(future_competition_multiple*after.added)
        ahead=min(queue,compatible)
        queue-=ahead
        available=compatible-ahead
        if available<=0:
            continue
        # Deliberately discard any residual compatible units after this lot
        # completes.  A replacement lot cannot exist inside the same interval.
        take=min(current["remaining_units"],available)
        if take<=0:
            continue
        if _volume_only:
            sold_for_volume.append(take)
        else:
            event=(after.ts,take,int(limit),int(live_limit))
            events.append((after.ts,take))
            priced_events.append(event)
            cycle_priced_events.append((current["cycle"],*event))
            current["priced_events"].append(event)
            current["sold_units"]+=take
        if faction_cut is not None:
            current["fee_net_receipts"]+=math.floor(
                take*float(live_limit)*(1-float(faction_cut))
            )
        current["remaining_units"]-=take
        if current["remaining_units"]<=1e-12:
            current["remaining_units"]=0.
            current["completion_ts"]=float(after.ts)
            current["settled_ts"]=float(after.ts)+settlement
            active=False
            ready=current["settled_ts"]

    if _volume_only:
        return {"cycles_started":len(summaries),"sold_units":sum(sold_for_volume)}
    if (current is not None and current["remaining_units"]>0 and active
            and (not purchase_lag or expiry<=horizon)):
        amount=current["remaining_units"]*float(deposit_per_unit)
        current["lost_deposits"]+=amount
        lost+=amount
        current["expirations"]+=1
        expirations+=1
        active=False
    if purchase_lag and active:
        current["active_listing"] = {
            "post_ts": float(posting_ts),
            "limit": int(limit),
            "expiry_ts": float(expiry),
            "locked_deposit_copper": current["remaining_units"] * float(deposit_per_unit),
        }
    for summary in summaries:
        # Without a cash gate, retain receipt diagnostics for callers.
        if faction_cut is None:
            summary["fee_net_receipts"]=sum(
                math.floor(units*live_price)
                for _,units,_,live_price in summary["priced_events"]
            )
    return {
        "events":events,"priced_events":priced_events,
        "cycle_priced_events":cycle_priced_events,
        "gross_posting_deposits":float(gross),"lost_deposits":float(lost),
        "postings":postings,"cancellations":cancellations,
        "expirations":expirations,"limits":limits,
        "live_equivalent_limits":live_limits,
        "deposit_cash_exhausted":deposit_exhausted,
        "cycle_funding_exhausted":funding_exhausted,
        "unavailable_hours":float(unavailable),
        "cycles_started":len(summaries),
        "cycles_completed":sum(row["remaining_units"]<=0 for row in summaries),
        "cycle_summaries":summaries,
        "total_started_units":float(len(summaries))*float(lot),
        "ending_units":float(summaries[-1]["remaining_units"] if summaries else 0),
        "sequential_recycling_exact":True,
    }


def comparable(tape, item, hour):
    a,b = tape.price(item,hour),tape.price(item,hour+24)
    return bool(a and b and a.ask>0 and b.ask>0 and abs(b.ts-a.ts-24*HOUR)<=HOUR)


def lot_fills(events, lot):
    for stamp, units in events:
        take = min(units, lot)
        yield stamp,take
        lot -= take
        if not lot:
            break


def lot_receipts(events, lot, limit, cut):
    sold = receipts = 0
    for _,take in lot_fills(events,lot):
        receipts += math.floor(take*limit*(1-cut))
        sold += take
    return sold, receipts


def realized_repeat_turns(events, full_day_events, lot, output, state_batches,
                          opening_ts, cfg, input_daily_batches=None):
    """Measure how many lots the observed day could actually recycle.

    This is a validation statistic, not an instruction to invent repeat fills.
    Capital attached to a sold unit is released only after its observed fill
    and the configured settlement delay.  Unsold units remain occupied for the
    full optimizer horizon.  The resulting release-speed estimate is then
    capped by the day's price-compatible 24-hour flow and by the frozen input
    quantity that the forecast priced.  One turn is the funded opening lot;
    values above one are observed support for intraday recycling.
    """
    numeric=(lot,output,state_batches,opening_ts)
    if (any(isinstance(value,bool) or not isinstance(value,(int,float))
            or not math.isfinite(value) for value in numeric)
            or lot<=0 or output<=0 or state_batches<=0 or opening_ts<=0):
        return None
    horizon=float(cfg.get("optimizer_horizon_hours",24))
    interval=max(1/60,float(cfg.get("decision_interval_minutes",5))/60)
    settlement=float(cfg.get("settlement_hours",1))
    if not all(math.isfinite(value) and value>0
               for value in (horizon,interval)) or not math.isfinite(settlement) or settlement<0:
        return None
    fills=list(lot_fills(events,int(lot)))
    sold=sum(units for _,units in fills)
    occupied=sum(
        units*max(interval,(stamp-opening_ts)/HOUR+settlement)
        for stamp,units in fills
    )+(lot-sold)*horizon
    release_hours=max(interval,occupied/lot)
    release_turns=max(1.,horizon/release_hours)
    compatible_units=max(0.,sum(units for _,units in full_day_events))
    flow_turns=max(1.,compatible_units/lot)
    caps=[release_turns,flow_turns]
    if (not isinstance(input_daily_batches,bool)
            and isinstance(input_daily_batches,(int,float))
            and math.isfinite(input_daily_batches) and input_daily_batches>=state_batches):
        caps.append(float(input_daily_batches)/state_batches)
    turns=max(1.,min(caps))
    return {
        "capital_turns_per_day":turns,
        "release_speed_turns_per_day":release_turns,
        "price_compatible_flow_turns_per_day":flow_turns,
        "input_priced_turns_per_day":(
            float(input_daily_batches)/state_batches
            if len(caps)==3 else None
        ),
        "capital_cycle_hours":horizon/turns,
        "first_listing_sold_units":float(sold),
        "full_day_price_compatible_units":compatible_units,
    }


def repeat_turns_daily_pnl(full_day_events, turns, state_batches, output,
                           target, cost, deposit, mark, cut):
    """Return the observed-flow daily P&L proxy for a recycled lot state.

    The caller supplies a turns estimate from :func:`realized_repeat_turns`.
    Sales are limited to actual 24-hour price-compatible units; every remaining
    posted batch is charged its input basis and lost deposit and receives only
    the supplied end-of-day inventory mark.
    """
    values=(turns,state_batches,output,target,cost,deposit,mark,cut)
    if (any(isinstance(value,bool) or not isinstance(value,(int,float))
            or not math.isfinite(value) for value in values)
            or turns<1 or state_batches<=0 or output<=0 or cost<0 or deposit<0):
        return None
    batch_exposures=float(state_batches)*float(turns)
    compatible_units=max(0.,sum(units for _,units in full_day_events))
    sold_units=min(compatible_units,batch_exposures*output)
    sold_batches=sold_units/output
    unsold_batches=max(0.,batch_exposures-sold_batches)
    unit_receipt=math.floor(target*(1-cut))
    total=(sold_units*unit_receipt-sold_batches*cost
           +unsold_batches*(output*mark-cost-deposit))
    return {
        "pnl_copper":float(total),
        "pnl_per_opening_batch_copper":float(total)/state_batches,
        "batch_exposures":batch_exposures,
        "sold_units":float(sold_units),
        "unsold_batch_exposures":unsold_batches,
    }


def repeat_cycle_scale(turns, correlation):
    """Standard-deviation multiplier for repeated, correlated daily cycles."""
    turns = max(1., float(turns))
    correlation = float(np.clip(correlation, 0., 1.))
    return math.sqrt(turns * (1 + (turns - 1) * correlation))


def global_capacity_index(frontier):
    """Return the smallest lot attaining the global robust-total maximum.

    Capital-release quantiles and integer daily-throughput ceilings make the
    lot curve non-concave.  A local dip therefore cannot terminate the search:
    a larger lot can recycle more slowly yet still produce a higher robust
    daily total.  Prefer the smaller lot only when totals are exactly tied.
    """
    if not frontier:
        return None
    best=max(row["robust_daily_total"] for row in frontier)
    tolerance=max(1e-9,abs(best)*1e-9)
    return next(
        index for index,row in enumerate(frontier)
        if row["robust_daily_total"]>=best-tolerance
    )


def pareto_lot_indices(frontier, maximum=12, wallet_cap=None):
    """Select a compact deployment/turnover/return/Sharpe/copper-hour frontier.

    Every returned point is nondominated on the five mandate outcomes. When
    that set is large, retain its extrema and evenly spaced funding states so
    the portfolio MILP receives materially different choices without a
    quadratic explosion in covariance dimensions.
    """
    if not frontier:
        return []
    maximum=max(1, int(maximum))
    viable=[i for i,row in enumerate(frontier)
            if row.get("robust_daily_total", 0)>0]
    if not viable:
        chosen=global_capacity_index(frontier)
        return [] if chosen is None else [chosen]

    has_regret = any(row.get("expected_4h_regret_ratio") is not None for row in frontier)

    def benefits(row):
        base = (float(row.get("funding",0)),
                float(row.get("daily_turnover",0)),
                float(row.get("robust_daily_total",0)),
                float(row.get("daily_model_sharpe_proxy",0)),
                float(row.get("robust_pnl_per_copper_hour",0)))
        if has_regret:
            ratio = row.get("expected_4h_regret_ratio")
            return base + (-float(ratio) if ratio is not None else -1.0,)
        return base

    values = np.asarray([benefits(frontier[index]) for index in viable])
    rivals = values[:, None, :]
    targets = values[None, :, :]
    dominates = np.all(rivals >= targets - 1e-9, axis=2) & np.any(rivals > targets + 1e-9, axis=2)
    efficient = [index for index, dominated in zip(viable, dominates.any(axis=0), strict=True)
                 if not dominated]
    if len(efficient)<=maximum:
        return efficient

    extrema=[
        min(efficient,key=lambda i:frontier[i]["funding"]),
        max(efficient,key=lambda i:frontier[i]["funding"]),
        max(efficient,key=lambda i:frontier[i]["daily_turnover"]),
        max(efficient,key=lambda i:frontier[i]["robust_daily_total"]),
        max(efficient,key=lambda i:frontier[i]["daily_model_sharpe_proxy"]),
        max(efficient,key=lambda i:float(frontier[i].get("robust_pnl_per_copper_hour",0))),
    ]
    if has_regret:
        extrema.append(min(
            efficient,
            key=lambda i:float(frontier[i].get("expected_4h_regret_ratio",1.0)),
        ))
        regret_safe=[
            i for i in efficient
            if frontier[i].get("expected_4h_regret_ratio") is not None
            and float(frontier[i]["expected_4h_regret_ratio"])<=0.05
        ]
        if regret_safe:
            extrema.append(max(regret_safe,key=lambda i:frontier[i]["funding"]))
        regret_mid=[
            i for i in efficient
            if frontier[i].get("expected_4h_regret_ratio") is not None
            and float(frontier[i]["expected_4h_regret_ratio"])<=0.12
        ]
        if regret_mid:
            extrema.append(max(regret_mid,key=lambda i:frontier[i]["funding"]))
    if wallet_cap is not None and wallet_cap > 0:
        wallet_ok = [i for i in efficient if frontier[i]["funding"] <= wallet_cap + 1e-9]
        if wallet_ok:
            extrema.append(max(wallet_ok, key=lambda i: frontier[i]["funding"]))
            extrema.append(max(wallet_ok, key=lambda i: frontier[i]["robust_daily_total"]))
            if has_regret:
                extrema.append(min(
                    wallet_ok,
                    key=lambda i: float(frontier[i].get("expected_4h_regret_ratio", 1.0)),
                ))
    mandatory=set()
    for idx in extrema:
        if len(mandatory)>=maximum:
            break
        mandatory.add(idx)
    ordered=sorted(efficient,key=lambda i:frontier[i]["funding"])
    slots=max(0,maximum-len(mandatory))
    if slots:
        for position in np.linspace(0,len(ordered)-1,slots+2)[1:-1]:
            mandatory.add(ordered[round(float(position))])
    # Rounding can collide; fill any remaining slots with funding-distant
    # states, which preserves the broad deployment surface deterministically.
    while len(mandatory)<maximum:
        remaining=[i for i in ordered if i not in mandatory]
        if not remaining:
            break
        scale=max(1.,max(frontier[i]["funding"] for i in ordered))
        choice=max(remaining,key=lambda i:min(
            abs(frontier[i]["funding"]-frontier[j]["funding"])/scale
            for j in mandatory
        ))
        mandatory.add(choice)
    return sorted(mandatory,key=lambda i:frontier[i]["batches"])


def pareto_price_modes(forecasts, maximum=48, wallet_cap=None):
    """Compress item-level price/duration/lot modes without losing extrema."""
    if len(forecasts)<=maximum:
        return forecasts
    maximum=max(1,int(maximum))

    def metrics(forecast):
        candidate=forecast.candidate
        detail=candidate.forecast or {}
        batches=max(1,int(detail.get("state_batches",1)))
        turns=float(detail.get("capital_turns_per_day",1))
        funding=batches*(candidate.cost+candidate.deposit)
        robust=batches*candidate.robust_pnl*turns
        sd=batches*candidate.pnl_sd*repeat_cycle_scale(
            turns,float(detail.get("repeat_cycle_correlation",1)))
        locked_ch=detail.get("state_locked_copper_hours")
        if (not isinstance(locked_ch,bool)
                and isinstance(locked_ch,(int,float))
                and math.isfinite(float(locked_ch))
                and float(locked_ch)>0):
            pnl_per_ch=robust/float(locked_ch)
        else:
            raw_rate=detail.get("robust_pnl_per_copper_hour",0)
            pnl_per_ch=(float(raw_rate)
                        if not isinstance(raw_rate,bool)
                        and isinstance(raw_rate,(int,float))
                        and math.isfinite(float(raw_rate)) else 0.)
        return funding,funding*turns,robust,robust/max(sd,1e-9),pnl_per_ch

    values=[metrics(forecast) for forecast in forecasts]
    viable=[i for i,value in enumerate(values) if value[2]>0]
    if not viable:
        return sorted(forecasts,key=lambda f:(f.candidate.target,
                                              -f.candidate.listing_hours))[-maximum:]
    viable_values=np.asarray([values[index] for index in viable],dtype=float)
    efficient=[]
    for index, value in zip(viable,viable_values,strict=True):
        dominated=np.all(viable_values>=value-1e-9,axis=1)
        dominated &= np.any(viable_values>value+1e-9,axis=1)
        if not np.any(dominated):
            efficient.append(index)
    # Preserve the strongest mode from every tested price/duration trial so
    # multiple-testing correction and the allocator see the same search set.
    chosen=set()
    trials={}
    for index in viable:
        detail=forecasts[index].candidate.forecast or {}
        trial=detail.get("ordinary_trial_id",
                         (forecasts[index].candidate.target,
                          forecasts[index].candidate.listing_hours))
        trials.setdefault(str(trial),[]).append(index)
    for indices in trials.values():
        chosen.add(max(indices,key=lambda i:values[i][2]))
    has_regret=any(
        (f.candidate.forecast or {}).get("expected_4h_regret_ratio") is not None
        for f in forecasts
    )
    for dimension in range(5):
        chosen.add(max(viable,key=lambda i:values[i][dimension]))
    if has_regret:
        chosen.add(min(
            viable,
            key=lambda i:float(
                (forecasts[i].candidate.forecast or {}).get("expected_4h_regret_ratio",1.0)
            ),
        ))
        regret_safe=[
            i for i in viable
            if (forecasts[i].candidate.forecast or {}).get("expected_4h_regret_ratio") is not None
            and float(forecasts[i].candidate.forecast["expected_4h_regret_ratio"])<=0.05
        ]
        if regret_safe:
            chosen.add(max(regret_safe,key=lambda i:values[i][0]))
            chosen.add(max(regret_safe,key=lambda i:values[i][2]))
        regret_mid=[
            i for i in viable
            if (forecasts[i].candidate.forecast or {}).get("expected_4h_regret_ratio") is not None
            and float(forecasts[i].candidate.forecast["expected_4h_regret_ratio"])<=0.12
        ]
        if regret_mid:
            chosen.add(max(regret_mid,key=lambda i:values[i][0]))
            chosen.add(max(regret_mid,key=lambda i:values[i][2]))
    if wallet_cap is not None and wallet_cap > 0:
        wallet_ok = [i for i in viable if values[i][0] <= wallet_cap + 1e-9]
        if wallet_ok:
            chosen.add(max(wallet_ok, key=lambda i: values[i][0]))
            chosen.add(max(wallet_ok, key=lambda i: values[i][2]))
            if has_regret:
                chosen.add(min(
                    wallet_ok,
                    key=lambda i: float(
                        (forecasts[i].candidate.forecast or {}).get("expected_4h_regret_ratio", 1.0)
                    ),
                ))
    pool=[i for i in efficient if i not in chosen]
    # Fill by alternating the broad funding, turnover, return, Sharpe and
    # copper-hour order statistics.
    for dimension in (0,1,2,3,4):
        for index in sorted(pool,key=lambda i:values[i][dimension],reverse=True):
            if len(chosen)>=maximum:
                break
            chosen.add(index)
        if len(chosen)>=maximum:
            break
    if len(chosen)>maximum:
        mandatory=set()
        for dimension in range(5):
            if len(mandatory)>=maximum:
                break
            mandatory.add(max(viable,key=lambda i:values[i][dimension]))
        if has_regret and len(mandatory)<maximum:
            mandatory.add(min(
                viable,
                key=lambda i:float(
                    (forecasts[i].candidate.forecast or {}).get("expected_4h_regret_ratio",1.0)
                ),
            ))
            regret_safe=[
                i for i in viable
                if (forecasts[i].candidate.forecast or {}).get("expected_4h_regret_ratio") is not None
                and float(forecasts[i].candidate.forecast["expected_4h_regret_ratio"])<=0.05
            ]
            if regret_safe and len(mandatory)<maximum:
                mandatory.add(max(regret_safe,key=lambda i:values[i][0]))
            regret_mid=[
                i for i in viable
                if (forecasts[i].candidate.forecast or {}).get("expected_4h_regret_ratio") is not None
                and float(forecasts[i].candidate.forecast["expected_4h_regret_ratio"])<=0.12
            ]
            if regret_mid and len(mandatory)<maximum:
                mandatory.add(max(regret_mid,key=lambda i:values[i][0]))
        if wallet_cap is not None and wallet_cap > 0 and len(mandatory) < maximum:
            wallet_ok = [i for i in viable if values[i][0] <= wallet_cap + 1e-9]
            if wallet_ok:
                mandatory.add(max(wallet_ok, key=lambda i: values[i][0]))
                if len(mandatory) < maximum:
                    mandatory.add(max(wallet_ok, key=lambda i: values[i][2]))
                if has_regret and len(mandatory) < maximum:
                    mandatory.add(min(
                        wallet_ok,
                        key=lambda i: float(
                            (forecasts[i].candidate.forecast or {}).get("expected_4h_regret_ratio", 1.0)
                        ),
                    ))
        # Adaptive price breakpoints can create more trials than the mode
        # budget. Alpha-only truncation discards the small-funded/high-turn
        # states needed by the mandate, so retain a broad normalized surface
        # across funding, turnover, robust return, Sharpe and copper-hour rate.
        pool=set(efficient)|chosen
        matrix=np.asarray([values[i] for i in pool],dtype=float)
        lo=np.min(matrix,axis=0)
        span=np.maximum(np.max(matrix,axis=0)-lo,1e-12)
        normalized={i:(np.asarray(values[i])-lo)/span for i in pool}
        chosen=set(mandatory)
        nearest={
            i:min(float(np.linalg.norm(normalized[i]-normalized[j])) for j in chosen)
            for i in pool-chosen
        }
        while len(chosen)<maximum:
            remaining=pool-chosen
            if not remaining:
                break
            choice=max(remaining,key=lambda i:(nearest[i],values[i][2]))
            chosen.add(choice)
            for i in remaining-{choice}:
                distance=float(np.linalg.norm(normalized[i]-normalized[choice]))
                nearest[i]=min(nearest[i],distance)
    return [forecasts[i] for i in sorted(
        chosen,key=lambda i:(-forecasts[i].candidate.target,
                             forecasts[i].candidate.listing_hours,
                             int((forecasts[i].candidate.forecast or {}).get("state_batches",1)))
    )]


def _ordered_quantile(values, fraction):
    """Linear quantile for a nonempty, sorted list of finite replay values."""
    position = (len(values) - 1) * fraction
    index = int(position)
    smaller = float(values[index])
    larger = float(values[min(index + 1, len(values) - 1)])
    weight = position - index
    change = larger - smaller
    if weight < 0.5:
        return smaller + change * weight
    return larger - change * (1 - weight)


def payoff_moments(paths, stress):
    """Stress-mixture moments with a conservative short-sample HAC error.

    The market-day paths are serial observations, not independent Monte Carlo
    draws.  A Bartlett/Newey-West estimate therefore enters the uncertainty of
    their mean.  The explicit stress component remains part of both dispersion
    and estimation error, so a handful of identical favorable days cannot
    produce a zero-width estimate merely because the adverse state was absent.
    """
    pnl = np.asarray(list(paths.values()), dtype=float)
    if not len(pnl):
        raise ValueError("At least one matured payoff path is required")
    body_mean = float(pnl.mean())
    mean = float(.96 * body_mean + .04 * stress)
    if len(pnl) > 1:
        centered = pnl - body_mean
        sample_variance = float(np.sum(centered * centered) / (len(pnl) - 1))
        lag_count = min(len(pnl) - 1, max(1, int(len(pnl) ** (1 / 3))))
        long_run_variance = sample_variance
        for lag in range(1, lag_count + 1):
            covariance = float(np.dot(centered[lag:], centered[:-lag]) / len(pnl))
            long_run_variance += 2 * (1 - lag / (lag_count + 1)) * covariance
        # Do not let a noisy negative autocovariance make the already-small
        # sample look more certain than its ordinary sample variance.
        body_variance = max(sample_variance, long_run_variance, 0.)
    else:
        body_variance = 0.
    mixture_variance = max(
        0., .96 * (body_variance + (body_mean - mean) ** 2) + .04 * (stress - mean) ** 2
    )
    se = float(math.sqrt(mixture_variance / len(pnl)))
    sd = float(math.sqrt(mixture_variance))
    return mean, se, sd


@dataclass(frozen=True)
class OrdinaryEvidenceState:
    """One production-tested payoff state used by ordinary-family maxT.

    The state lives on :class:`Forecast`, not in ``Candidate.forecast``, so
    reports retain only compact calibration diagnostics rather than thousands
    of payoff vectors.  ``days`` and ``payoffs`` are paired and are
    canonicalized again by the maxT routine before any resampling.
    """
    days: tuple
    payoffs: tuple
    stress: float
    mean: float
    se: float


def ordinary_evidence_state(paths, stress, mean, se):
    """Freeze a path mapping in deterministic day order for family testing."""
    # Ordinary paths are keyed by integer market-hour indexes. The original
    # canonical JSON order for an integer is its decimal representation.
    if all(type(day) is int for day in paths):
        pairs = sorted(paths.items(), key=lambda row: str(row[0]))
    else:
        pairs = sorted(paths.items(), key=lambda row: json.dumps(
            row[0], sort_keys=True, default=str, separators=(",", ":"),
        ))
    return OrdinaryEvidenceState(
        tuple(day for day,_ in pairs),
        tuple(float(value) for _,value in pairs),
        float(stress),float(mean),float(se),
    )


def _ordinary_one_sided_probability(mean, se, n):
    """One-sided mean-payoff p-value for one adaptively tested state."""
    mean=float(mean)
    se=float(se)
    n=int(n)
    if not math.isfinite(mean) or not math.isfinite(se) or n < 2:
        return 1.
    if mean <= 0 or se <= 0:
        return (0. if mean > 0 and se == 0 and n >= 2 else 1.)
    return float(stdtr(n - 1, -(mean / se)))


def ordinary_one_sided_probability(candidate):
    """One-sided mean-payoff p-value used by ordinary family control."""
    detail=candidate.forecast or {}
    return _ordinary_one_sided_probability(
        candidate.mean_pnl,
        detail.get("forecast_se",math.inf),
        detail.get("analog_days",candidate.history_n),
    )


def _circular_moving_block_indices(n, block_length, resamples, seed):
    """Return common circular moving-block draws for paired day paths."""
    n=int(n)
    block_length=int(block_length)
    resamples=int(resamples)
    blocks=math.ceil(n/block_length)
    rng=np.random.Generator(np.random.PCG64(int(seed)))
    starts=rng.integers(0,n,size=(resamples,blocks),endpoint=False)
    offsets=np.arange(block_length,dtype=np.int64)
    return ((starts[...,None]+offsets)%n).reshape(resamples,-1)[:,:n]


def ordinary_family_max_t_probability(
        states, raw_minimum, hypothesis_count, family_identity,
        *, resamples=ORDINARY_MAX_T_RESAMPLES,
        minimum_days=ORDINARY_MAX_T_MIN_DAYS,
        model_version=VERSION):
    """Calibrate a production family's adaptive maximum with paired maxT.

    All production-tested states must be supplied on one aligned set of
    causal market days.  A common circular moving-block draw preserves both
    serial dependence across days and cross-state dependence among nested lot
    and price policies.  Each body path is centered at the least-favorable
    mixture-null mean ``-(.04/.96) * stress``; the already conservative
    HAC/stress standard error is held fixed.  Any incomplete or malformed
    evidence fails closed to the prior arbitrary-dependence Bonferroni rule.
    """
    try:
        count=int(hypothesis_count)
    except (TypeError,ValueError,OverflowError):
        count=0
    try:
        raw=float(raw_minimum)
    except (TypeError,ValueError,OverflowError):
        raw=1.
    raw_valid=math.isfinite(raw) and 0. <= raw <= 1.
    if not raw_valid:
        raw=1.
    bonferroni=min(1.,max(0,count)*raw)
    base={
        "states_tested":max(0,count),
        "evidence_states_available":len(states),
        "effective_states":None,
        "resamples":None,
        "block_length":None,
        "aligned_days":None,
        "observed_max_t":None,
        "exceedances":None,
        "critical_value_95":None,
        "critical_value_99":None,
        "monte_carlo_p":None,
        "seed":None,
        "fallback_reason":None,
    }

    def fail(reason):
        return bonferroni,{
            **base,
            "method":"bonferroni_fail_closed",
            "fallback_reason":reason,
        }

    if not raw_valid:
        return fail("nonfinite_or_out_of_range_raw_probability")
    if count < 1:
        return fail("no_tested_hypotheses")
    if not states:
        return fail("missing_precompression_evidence")
    if len(states) != count:
        return fail("production_state_count_mismatch")
    normalized=[]
    reference_days=None
    integer_alignment={}
    for state in states:
        if not isinstance(state,OrdinaryEvidenceState):
            return fail("invalid_evidence_state")
        if len(state.days) != len(state.payoffs) or not state.days:
            return fail("invalid_day_path_shape")
        if isinstance(state.days,tuple) and all(type(day) is int for day in state.days):
            if state.days not in integer_alignment:
                order=tuple(sorted(range(len(state.days)),key=lambda i: str(state.days[i])))
                day_tokens=tuple(str(state.days[i]) for i in order)
                identity=order==tuple(range(len(state.days)))
                integer_alignment[state.days]=(order,day_tokens,identity)
            order,day_tokens,identity=integer_alignment[state.days]
            payoffs=state.payoffs if identity else [state.payoffs[i] for i in order]
        else:
            pairs=sorted(zip(state.days,state.payoffs),key=lambda row:json.dumps(
                row[0],sort_keys=True,default=str,separators=(",",":"),
            ))
            day_tokens=tuple(json.dumps(
                day,sort_keys=True,default=str,separators=(",",":"),
            ) for day,_ in pairs)
            payoffs=[value for _,value in pairs]
        if len(set(day_tokens)) != len(day_tokens):
            return fail("duplicate_day_labels")
        if reference_days is None:
            reference_days=day_tokens
        elif day_tokens != reference_days:
            return fail("misaligned_day_sets")
        try:
            values=np.asarray(payoffs,dtype=float)
            scalars=(float(state.stress),float(state.mean),float(state.se))
        except (TypeError,ValueError,OverflowError):
            return fail("nonfinite_path_or_moment")
        if (not np.all(np.isfinite(values))
                or not all(math.isfinite(value) for value in scalars)):
            return fail("nonfinite_path_or_moment")
        if scalars[2] <= 0:
            return fail("nonpositive_fixed_se")
        normalized.append((values,*scalars))
    n=len(reference_days)
    base["aligned_days"]=n
    if n < int(minimum_days):
        return fail("too_few_aligned_days")
    try:
        draws=int(resamples)
    except (TypeError,ValueError,OverflowError):
        draws=0
    if draws < 1:
        return fail("invalid_resample_count")

    block_length=int(math.ceil(n ** (1/3)))
    seed_payload=json.dumps(
        {"model":str(model_version),"family":family_identity,
         "days":list(reference_days)},
        sort_keys=True,default=str,separators=(",",":"),
    ).encode("utf-8")
    seed_digest=hashlib.sha256(seed_payload).hexdigest()
    seed=int(seed_digest[:32],16)

    # Rows that induce exactly the same observed t and null statistic are
    # retained in the tested-state count but need only one matrix row.  This
    # exact (not approximate) compression cannot change the maximum.
    effective={}
    for values,stress,mean,se in normalized:
        centered=values-float(np.mean(values))
        null_body_mean=-(.04/.96)*stress
        null_body=null_body_mean+centered
        null_row=.96*null_body/se
        null_offset=.04*stress/se
        observed=mean/se
        fingerprint=((null_row+0.).tobytes(),float(null_offset+0.),float(observed+0.))
        effective.setdefault(fingerprint,(null_row,float(null_offset),float(observed)))

    def row_order(row):
        null_row,null_offset,observed=row
        return tuple(float(value+0.).hex() for value in (*null_row,null_offset,observed))

    ordered=sorted(effective.values(),key=row_order)
    null_matrix=np.asarray([row[0] for row in ordered],dtype=float)
    null_offsets=np.asarray([row[1] for row in ordered],dtype=float)
    observed_max=float(max(row[2] for row in ordered))
    indices=_circular_moving_block_indices(
        n,block_length,draws,seed
    )
    maxima=np.empty(draws,dtype=float)
    # Cap the transient states x draws statistic matrix near 16 MiB even if a
    # future family is much wider than today's production frontier.
    chunk_size=max(16,min(
        512,(16*1024*1024)//(8*max(1,len(ordered)))
    ))
    unit=1./n
    weight_for_count=np.empty(n+1,dtype=float)
    weight_for_count[0]=0.
    for count in range(1,n+1):
        weight_for_count[count]=weight_for_count[count-1]+unit
    for start in range(0,draws,chunk_size):
        sample=indices[start:start+chunk_size]
        width=len(sample)
        columns=np.arange(width,dtype=np.int64)[:,None]
        flat_draws=(sample*width+columns).reshape(-1)
        counts=np.bincount(flat_draws,minlength=n*width).reshape(n,width)
        weights=weight_for_count[counts]
        statistics=null_matrix@weights+null_offsets[:,None]
        maxima[start:start+width]=np.max(statistics,axis=0)
    exceedances=int(np.count_nonzero(maxima>=observed_max))
    monte_carlo_p=(exceedances+1)/(draws+1)
    family_p=min(1.,max(raw,monte_carlo_p))
    diagnostics={
        **base,
        "method":"paired_circular_moving_block_max_t",
        "effective_states":len(ordered),
        "resamples":draws,
        "block_length":block_length,
        "aligned_days":n,
        "observed_max_t":observed_max,
        "exceedances":exceedances,
        "critical_value_95":float(np.quantile(
            maxima,.95,method="higher"
        )),
        "critical_value_99":float(np.quantile(
            maxima,.99,method="higher"
        )),
        "monte_carlo_p":monte_carlo_p,
        "seed":seed_digest[:24],
        "fallback_reason":None,
    }
    return family_p,diagnostics


def ordinary_discovery_control(forecasts, level):
    """Apply paired maxT within ordinary families and BY across families.

    A family whose full sale cannot cover fee-adjusted acquisition cost can
    never enter the portfolio, regardless of its historical fill evidence.
    Define that deterministic feasibility universe before multiple-testing
    correction so hundreds of impossible trades do not dilute the q-values of
    hypotheses that can actually become discoveries.  Excluded families stay
    explicit in diagnostics and can never pass.
    """
    grouped = {}
    for forecast in forecasts:
        grouped.setdefault(forecast.candidate.key, []).append(forecast)
    rows = []
    for key, variants in grouped.items():
        trial_probabilities = {}
        for forecast in variants:
            candidate = forecast.candidate
            probability=ordinary_one_sided_probability(candidate)
            candidate.forecast["ordinary_one_sided_p"] = probability
            # Retained rows expose their own raw p-values, while the frozen
            # evidence bundle below also covers every evaluated price,
            # duration and nested lot state discarded by Pareto compression.
            trial_id=candidate.forecast.get(
                "ordinary_trial_id",
                f"{candidate.target}:{candidate.listing_hours}",
            )
            trial_probabilities.setdefault(str(trial_id),[]).append(probability)
        trial_minima=[min(values) for values in trial_probabilities.values()]
        tested_count=max(
            [len(trial_minima), *[
                int((forecast.candidate.forecast or {}).get(
                    "ordinary_price_duration_trials_tested",0
                )) for forecast in variants
            ]]
        )
        tested_minimum=min(
            [*trial_minima, *[
                float((forecast.candidate.forecast or {}).get(
                    "ordinary_price_duration_min_p_tested",1.
                )) for forecast in variants
            ]],
            default=1.,
        )
        hypothesis_count=max(
            tested_count,
            *[
                int((forecast.candidate.forecast or {}).get(
                    "ordinary_price_duration_lot_hypotheses_tested",0
                )) for forecast in variants
            ],
        )
        hypothesis_minimum=min(
            tested_minimum,
            *[
                float((forecast.candidate.forecast or {}).get(
                    "ordinary_price_duration_lot_min_p_tested",1.
                )) for forecast in variants
            ],
        )
        trial_count=tested_count
        actionable=any(
            isinstance((forecast.candidate.forecast or {}).get("cash_profit_if_sold"), (int,float))
            and not isinstance((forecast.candidate.forecast or {}).get("cash_profit_if_sold"), bool)
            and math.isfinite(float(forecast.candidate.forecast["cash_profit_if_sold"]))
            and float(forecast.candidate.forecast["cash_profit_if_sold"])>0
            for forecast in variants
        )
        evidence=[]
        seen_bundles=set()
        for forecast in variants:
            bundle=forecast.ordinary_hypotheses
            if bundle:
                marker=id(bundle)
                if marker not in seen_bundles:
                    evidence.extend(bundle)
                    seen_bundles.add(marker)
            else:
                detail=forecast.candidate.forecast or {}
                try:
                    state=ordinary_evidence_state(
                        forecast.paths,forecast.downside,
                        forecast.candidate.mean_pnl,
                        detail.get("forecast_se",math.inf),
                    )
                except (TypeError,ValueError,OverflowError):
                    state=None
                evidence.append(state)
        if actionable:
            family_p,evidence_diagnostics=ordinary_family_max_t_probability(
                evidence,hypothesis_minimum,hypothesis_count,key
            )
        else:
            family_p=min(1.,hypothesis_count*hypothesis_minimum)
            evidence_diagnostics={
                "method":"not_applicable_nonactionable",
                "states_tested":hypothesis_count,
                "evidence_states_available":len(evidence),
                "effective_states":None,
                "resamples":None,
                "block_length":None,
                "aligned_days":None,
                "observed_max_t":None,
                "exceedances":None,
                "critical_value_95":None,
                "critical_value_99":None,
                "monte_carlo_p":None,
                "seed":None,
                "fallback_reason":"excluded_from_actionability_universe",
            }
        for forecast in variants:
            forecast.candidate.forecast.update(
                ordinary_duration_family_p=family_p,
                ordinary_price_duration_family_p=family_p,
                ordinary_price_duration_trials=trial_count,
                ordinary_price_duration_lot_hypotheses=hypothesis_count,
                ordinary_family_p_method=evidence_diagnostics["method"],
                ordinary_family_max_t_resamples=evidence_diagnostics["resamples"],
                ordinary_family_max_t_block_length=evidence_diagnostics["block_length"],
                ordinary_family_max_t_aligned_days=evidence_diagnostics["aligned_days"],
                ordinary_family_max_t_states_tested=evidence_diagnostics["states_tested"],
                ordinary_family_max_t_evidence_states_available=(
                    evidence_diagnostics["evidence_states_available"]
                ),
                ordinary_family_max_t_effective_states=evidence_diagnostics["effective_states"],
                ordinary_family_max_t_observed=evidence_diagnostics["observed_max_t"],
                ordinary_family_max_t_exceedances=evidence_diagnostics["exceedances"],
                ordinary_family_max_t_critical_95=evidence_diagnostics["critical_value_95"],
                ordinary_family_max_t_critical_99=evidence_diagnostics["critical_value_99"],
                ordinary_family_max_t_monte_carlo_p=evidence_diagnostics["monte_carlo_p"],
                ordinary_family_max_t_seed=evidence_diagnostics["seed"],
                ordinary_family_max_t_fallback_reason=evidence_diagnostics["fallback_reason"],
                ordinary_fdr_actionable=actionable,
                ordinary_fdr_universe_reason=(
                    "positive fee-net full-sale payoff"
                    if actionable else
                    "excluded: nonpositive or missing fee-net full-sale payoff"
                ),
            )
        if actionable:
            rows.append((key, family_p, variants))
        else:
            for forecast in variants:
                forecast.candidate.forecast.update(
                    ordinary_fdr_q=1., ordinary_fdr_level=level,
                    ordinary_fdr_pass=False,
                )
    ranked = sorted(rows, key=lambda row: row[1])
    tests = len(ranked)
    harmonic = sum(1 / i for i in range(1, tests + 1)) if tests else 1.
    adjusted = [1.] * tests
    running = 1.
    for index in range(tests - 1, -1, -1):
        rank = index + 1
        running = min(running, ranked[index][1] * tests * harmonic / rank)
        adjusted[index] = min(1., running)
    for (key, family_p, variants), q_value in zip(ranked, adjusted, strict=True):
        passed = q_value <= level
        for forecast in variants:
            forecast.candidate.forecast.update(
                ordinary_fdr_q=q_value,
                ordinary_fdr_level=level,
                ordinary_fdr_pass=passed,
            )
    return forecasts


def microstructure_profile(tape, item, days, cfg=None):
    """Causal flow/book regime diagnostics for one item.

    These are anonymous market regimes, never player classifications.  A
    complete day needs at least sixteen adjacent hourly observations with the
    v2 flow decomposition.  Only the supplied, already-matured windows and
    books present in the point-in-time Tape are examined.
    """
    cfg=cfg or {}
    minimum_days=int(cfg.get("microstructure_min_days",5))
    daily=[]
    book_shapes=[]
    full_book_shapes=[]
    for start in days:
        rows=[]
        for hour in range(start+1,start+25):
            before,q=tape.get(item,hour-1),tape.get(item,hour)
            if (before is None or q is None or not 0<q.ts-before.ts<=1.5*HOUR
                    or getattr(q,"sure",None) is None or getattr(q,"added",None) is None
                    or getattr(q,"cancelled",None) is None or getattr(q,"expired",None) is None):
                continue
            rows.append((before,q))
            versions=tape.levels.get((item,q.ts),())
            shape=None
            if versions:
                levels=versions[-1][1]
                units=sum(level[1] for level in levels if len(level)>=2)
                auctions=sum(level[2] for level in levels if len(level)>=3)
                if units>0 and auctions>0:
                    shape=(units/auctions,max(level[1] for level in levels)/units,
                           len(levels),units,auctions,"full_ladder")
                    full_book_shapes.append(shape)
            # The hourly series exposes auction count even when this collector
            # did not poll a full ladder at that timestamp. Units per auction
            # still distinguishes a few large stacks from many small listings;
            # depth5/listed is a deliberately coarser near-ask concentration.
            if shape is None and getattr(q,"listings",None) and q.listed:
                shape=(q.listed/q.listings,min(1.,q.depth/q.listed),
                       None,q.listed,q.listings,"hourly_snapshot")
            if shape is not None:
                book_shapes.append(shape)
        if len(rows)<16:
            continue
        flow=[float(q.sure) for _,q in rows]
        bought=sum(flow)
        if bought>0:
            largest=max(flow)/bought
            hhi=sum((value/bought)**2 for value in flow)
            active=sum(value>0 for value in flow)/len(flow)
        else:
            largest,hhi,active=1.,1.,0.
        added=sum(float(q.added) for _,q in rows)
        cancelled=sum(float(q.cancelled) for _,q in rows)
        expired=sum(float(q.expired) for _,q in rows)
        sold=sum(float(getattr(q,"sold",0) or 0) for _,q in rows)
        trade_value=sum(float(getattr(q,"trade_value",0) or 0) for _,q in rows)
        trade_lows=[float(q.low_trade) for _,q in rows if q.low_trade]
        trade_highs=[float(getattr(q,"high_trade",0) or 0) for _,q in rows
                     if getattr(q,"high_trade",0)]
        # `sure` is a conservative confirmed subset of sold.  Replenishment
        # and cancellation ratios use confirmed purchases as the denominator
        # so uncertain volume can never make competition appear milder.
        denominator=max(1.,bought)
        undercuts=sum(after.ask<before.ask for before,after in rows)/len(rows)
        daily.append({"bought":bought,"largest":largest,"hhi":hhi,"active":active,
                      "replenishment":added/denominator,
                      "cancellation":cancelled/max(1.,cancelled+bought),
                      "expiration":expired/max(1.,expired+bought),
                      "confirmed_share":min(1.,bought/max(1.,sold)),"undercut":undercuts,
                      "trade_vwap":trade_value/sold if sold and trade_value else None,
                      "trade_range":((max(trade_highs)-min(trade_lows))/max(1.,trade_value/sold)
                                     if sold and trade_value and trade_lows and trade_highs else None),
                      "intervals":len(rows)})

    unknown_capacity=float(cfg.get("microstructure_unknown_capacity_retention",.50))
    unknown_queue=float(cfg.get("microstructure_unknown_queue_multiple",1.0))
    if len(daily)<minimum_days:
        return {"status":"insufficient","regime":"mixed_or_unknown","complete_days":len(daily),
                "required_days":minimum_days,"capacity_retention":unknown_capacity,
                "queue_multiple_floor":unknown_queue,"book_observations":len(book_shapes),
                "note":"Anonymous aggregate flow; insufficient complete v2 days for a regime estimate."}

    def med(key):
        return float(median(row[key] for row in daily))
    def optional_med(key):
        values=[row[key] for row in daily if row[key] is not None]
        return float(median(values)) if values else None
    largest,flow_hhi,active=med("largest"),med("hhi"),med("active")
    replenishment,cancellation=med("replenishment"),med("cancellation")
    # Monotone scores avoid pretending that anonymous activity identifies a
    # player. Concentrated prints reduce repeatable capacity; rapid relisting,
    # cancellations and undercuts increase the competing-queue assumption.
    block_score=float(np.clip(max((largest-.20)/.80,(flow_hhi-.10)/.90,
                                  (.50-active)/.50),0,1))
    competitive_score=float(np.clip(max(min(replenishment/2,1),cancellation,
                                        min(med("undercut")/.25,1)),0,1))
    listing_block_score=0.
    if book_shapes:
        units_per_auction=float(median(row[0] for row in book_shapes))
        # One unit per auction has no stack concentration; larger average
        # stacks asymptotically approach one. It is a small supporting haircut,
        # not evidence about seller identity.
        listing_block_score=1-1/max(1.,units_per_auction)
    else:
        units_per_auction=None
    repeatability=float(np.clip(math.sqrt(min(1,active/.5)*max(0,1-largest)),.25,1))
    if replenishment>=1 and (cancellation>=.5 or med("undercut")>=.2):
        regime="competitive_replenishment"
        capacity=min(repeatability,.60)
        queue_floor=max(1.5,min(2.,.5+1.5*competitive_score))
    elif largest>=.5 or flow_hhi>=.4:
        regime="block_concentrated"
        capacity=min(repeatability,.50)
        queue_floor=1.
    elif active>=1/3 and largest<=.25:
        regime="diffuse_demand"
        capacity=repeatability
        queue_floor=.5
    else:
        regime="mixed_or_unknown"
        capacity=min(repeatability,.75)
        queue_floor=1.
    capacity=float(np.clip(capacity*(1-.10*listing_block_score),.25,1))
    result={"status":"complete","regime":regime,"complete_days":len(daily),
            "required_days":minimum_days,
            "observed_intervals":sum(row["intervals"] for row in daily),
            "median_confirmed_units_per_day":med("bought"),
            "median_largest_hour_share":largest,"median_flow_hhi":flow_hhi,
            "median_active_hour_fraction":active,
            "median_replenishment_ratio":replenishment,
            "median_cancellation_ratio":cancellation,
            "median_expiration_ratio":med("expiration"),
            "median_confirmed_share_of_inferred_sales":med("confirmed_share"),
            "median_trade_vwap":optional_med("trade_vwap"),
            "median_trade_price_range_fraction":optional_med("trade_range"),
            "median_undercut_rate":med("undercut"),
            "block_concentration_score":block_score,
            "competitive_replenishment_score":competitive_score,
            "listing_block_score":listing_block_score,
            "capacity_retention":capacity,"queue_multiple_floor":queue_floor,
            "book_observations":len(book_shapes),
            "full_book_observations":len(full_book_shapes),
            "median_units_per_auction":units_per_auction,
            "note":"Regime probabilities are behavioral proxies from anonymous aggregate flow and book shape, not player identities."}
    if book_shapes:
        result.update(median_near_ask_unit_share=float(median(row[1] for row in book_shapes)),
                      median_book_units=float(median(row[3] for row in book_shapes)),
                      median_book_auctions=float(median(row[4] for row in book_shapes)))
    if full_book_shapes:
        result.update(median_top_level_unit_share=float(median(row[1] for row in full_book_shapes)),
                      median_price_levels=float(median(row[2] for row in full_book_shapes)))
    return result


def annotate_ordinary_trial(predictions, ordinary_hypotheses):
    """Attach each tested payoff and the common price/duration diagnostics."""
    evidence_bundle=tuple(ordinary_hypotheses)
    evidence_minimum=min((
        _ordinary_one_sided_probability(
            state.mean,state.se,len(state.days)
        ) for state in evidence_bundle
    ),default=1.)
    for prediction in predictions:
        prediction.ordinary_hypotheses=evidence_bundle
        prediction.candidate.forecast.update(
            ordinary_price_duration_trials_tested=len({
                row.candidate.forecast.get("ordinary_trial_id")
                for row in predictions
            }),
            ordinary_price_duration_min_p_tested=evidence_minimum,
            ordinary_price_duration_lot_hypotheses_tested=len(
                evidence_bundle
            ),
            ordinary_price_duration_lot_min_p_tested=evidence_minimum,
        )


@dataclass
class Forecast:
    candidate: Candidate
    paths: dict
    downside: float
    execution_residuals: dict = field(default_factory=dict)
    fill_retention: float = 1.
    ordinary_hypotheses: tuple[OrdinaryEvidenceState,...] = field(
        default_factory=tuple,repr=False
    )


class Session:
    def __init__(self,tape,cfg,infos,specs,hour,decision_time=None,
                 spread_index=None,external_priors=None,operations=None,forecast_workers=1):
        self.tape,self.cfg,self.infos,self.specs,self.hour = tape,cfg,infos,specs,hour
        self.forecast_workers = forecast_workers
        self.native_replay=None
        if cfg.get("native_forecast_replay",False):
            try:
                from . import native_replay
                self.native_replay=native_replay
            except (ImportError,OSError,AttributeError):
                pass
        self.decision_time=decision_time
        self.spread_index=spread_index
        self.external_priors=external_priors or {}
        if operations is None:
            try:
                self.operations = load_operation_profiles(DEFAULT_OPERATIONS_PATH)
            except (OSError, ValueError):
                self.operations = {}
        else:
            self.operations = operations
        self.days = list(range(hour-24*cfg.get("forecast_lookback_days",21),hour,24))
        self._prices,self._windows,self._microstructures = {},{},{}
        self._craft_post_windows = {}
        self._craft_lag_thresholds = {}
        self._craft_service_estimates = {}
        self._craft_service_bases = {}
        self.exclusions = Counter()

    def microstructure(self,item):
        """Return the point-in-time flow/book profile used by this session."""
        if item not in self._microstructures:
            self._microstructures[item]=microstructure_profile(
                self.tape,item,self.days,self.cfg
            )
        return self._microstructures[item]

    def market_sales(self, item):
        q = self.tape.get(item, self.hour)
        if q is None:
            return None
        return self.tape.market_sales(item, self.hour, self.decision_time or q.ts,
                                      self.cfg["max_feed_age_hours"])

    def raw_reversion(self,item,h):
        q = self.tape.price(item,h)
        previous = [self.tape.price(item,h-24*k) for k in range(1,8)]
        prices = [x.ask for x in previous if x and x.ask>0]
        if not q or not q.ask or len(prices)<3:
            return None
        return float(np.clip(.5*math.log(median(prices)/q.ask),-.25,.25))

    def price_forecast(self,item):
        if item in self._prices:
            return self._prices[item]
        q = self.tape.price(item,self.hour)
        if not q or q.ask<=0:
            return None
        returns,errors,baseline = {},[],[]
        for day in self.days:
            if comparable(self.tape,item,day):
                move = math.log(self.tape.price(item,day+24).ask/self.tape.price(item,day).ask)
                returns[day] = move
                reversion = self.raw_reversion(item,day)
                if reversion is not None:
                    errors.append(abs(move-reversion))
                    baseline.append(abs(move))
        raw = self.raw_reversion(item,self.hour)
        use = raw is not None and len(errors)>=self.cfg.get("forecast_min_days",5) and sum(errors)<sum(baseline)
        change = (len(errors)/(len(errors)+7))*raw if use else 0
        values = np.array(list(returns.values()))
        simple = np.clip(np.expm1(values),-.8,1)
        weight = len(simple)/(len(simple)+self.cfg["mean_return_shrinkage_observations"])
        prior = self.cfg["cold_start_daily_volatility"]
        variance = np.var(simple,ddof=1) if len(simple)>1 else prior**2
        sigma = math.sqrt(max(self.cfg["minimum_daily_volatility"]**2,weight*variance+(1-weight)*prior**2))
        result = {"item":item,"ask":q.ask,"next_ask":q.ask*math.exp(change),"days":len(returns),"sigma":sigma,
                  "method":"shrunken reversion" if use else "persistence","selection_days":len(errors)}
        external=self.external_priors.get(item)
        if external:
            # Record the slow cross-vendor prior point-in-time, but do not let a
            # newly introduced feed alter live sizing before causal validation.
            result.update(tsm_prior=external,tsm_prior_research_only=True)
        self._prices[item] = result
        return result

    def past_windows(self,item):
        if item not in self._windows:
            windows=[]
            for d in self.days:
                opening=self.tape.get(item,d)
                if not opening or not opening.depth or not comparable(self.tape,item,d):
                    continue
                confirmed = []
                for h in range(d + 1, d + 25):
                    before, after = self.tape.get(item, h - 1), self.tape.get(item, h)
                    if (before and after and after.sure is not None
                            and 0 < after.ts - before.ts <= 1.5 * HOUR):
                        confirmed.append(after.sure)
                if len(confirmed)>=16:
                    windows.append((d,sum(confirmed)))
            self._windows[item]=windows
        return self._windows[item]

    def fit_targets(self, spec, jobs):
        return [
            self.predict(
                spec, _target_limit=target, _frontier_mode=True,
                _rolling_first_ask=rolling, _confirmed_trade_anchor=anchor,
            )
            for target, rolling, anchor in jobs
        ]

    def predict(self,spec,_target_limit=None,_frontier_mode=False,
                _rolling_first_ask=False,_confirmed_trade_anchor=False,
                _duration=None,_evidence=None):
        cfg,tape,item = self.cfg,self.tape,spec.item
        native=self.native_replay
        sequential_replay=(native.native_replay if native is not None
                           else rolling_first_ask_sequential_events)
        q = tape.get(item,self.hour)
        if not q or not q.ask or not q.depth or (self.decision_time or q.ts)<spec.first_seen:
            self.exclusions["unavailable output quote or universe membership"]+=1
            return []
        output_microstructure=self.microstructure(item)
        input_curves={}
        for ingredient in spec.inputs:
            observed=tape.get(ingredient,self.hour)
            curve=craft_input_curve(
                tape,ingredient,observed,self.decision_time or q.ts,
                cfg,spec.strategy,
            )
            if (not curve or (curve.get("source_kind")!="npc_vendor"
                              and (not observed or observed.ts!=q.ts))):
                self.exclusions["missing synchronous input depth"]+=1
                return []
            input_curves[ingredient]=curve
        windows=self.past_windows(item)
        if len(windows)<cfg.get("forecast_min_days",5):
            self.exclusions["insufficient completed market-flow days"]+=1
            return []
        continuous = cfg.get("execution_mode") == "continuous" and spec.strategy in ("craft", "flip")
        horizon = float(cfg.get("optimizer_horizon_hours", 24))
        base_craft_lag = (cfg.get("craft_purchase_to_post_lag_hours", 0)
                          if continuous and spec.strategy == "craft" else 0)
        as_of = int(self.decision_time if self.decision_time is not None else q.ts)
        def service_lag_for(batches):
            if not base_craft_lag:
                return None
            key_batches = max(1, int(batches))
            basis_key=(item,spec.key,base_craft_lag,as_of)
            if basis_key not in self._craft_service_bases:
                self._craft_service_bases[basis_key]=craft_service_lag_basis(
                    item,spec.key,base_craft_lag,self.operations,as_of)
            estimate_key=(basis_key,key_batches,horizon)
            if estimate_key not in self._craft_service_estimates:
                self._craft_service_estimates[estimate_key] = craft_service_lag_estimate(
                    item, spec.key, key_batches,
                    base_lag_hours=base_craft_lag,
                    operations=self.operations,
                    as_of=as_of,
                    horizon_hours=horizon,
                    _basis=self._craft_service_bases[basis_key],
                )
            return self._craft_service_estimates[estimate_key]

        base_service_lag = service_lag_for(1)
        craft_lag = (base_service_lag["modeled_lag_hours"]
                     if base_service_lag else 0)
        commitment_offset = max(0, (self.decision_time or q.ts) - q.ts) if craft_lag else 0

        thresholds_key=(item,horizon,commitment_offset)
        if craft_lag and thresholds_key not in self._craft_lag_thresholds:
            self._craft_lag_thresholds[thresholds_key]=craft_post_window_index(
                tape,item,[day for day,_ in windows],commitment_offset,horizon,
            )
        thresholds=self._craft_lag_thresholds.get(thresholds_key)

        def post_window_key(lag_hours):
            return craft_post_window_key(lag_hours,thresholds)

        def post_windows_for(lag_hours):
            if not lag_hours:
                return None
            cache_key = (item, post_window_key(lag_hours), horizon, commitment_offset)
            if cache_key not in self._craft_post_windows:
                available = {}
                for day, _ in windows:
                    commit_ts = tape.get(item, day).ts + commitment_offset
                    first_post = craft_post_quote(
                        tape, item, day, commit_ts, lag_hours, horizon,
                    )
                    if first_post is not None:
                        available[day] = (*first_post, commit_ts + horizon * HOUR)
                self._craft_post_windows[cache_key] = available
            return self._craft_post_windows[cache_key]

        post_windows = post_windows_for(craft_lag)
        capacities={i:curve["capacity"] for i,curve in input_curves.items()}

        input_terms_cache={}

        def input_terms(daily_batches):
            """Conservative average input prices at total modeled daily demand."""
            daily_batches=int(daily_batches)
            if daily_batches in input_terms_cache:
                return input_terms_cache[daily_batches]
            prices={}
            exact_cost=0.
            for ingredient,required in spec.inputs.items():
                units=required*daily_batches
                term=curve_average_price(input_curves[ingredient],units)
                if term is None:
                    input_terms_cache[daily_batches]=None
                    return None
                prices[ingredient],total=term
                exact_cost+=total
            # Per-batch economics use ceiling average prices so the exported
            # buy ceilings and the modeled funding basis agree to the copper.
            cost=sum(prices[i]*n for i,n in spec.inputs.items())
            result=(prices,cost,exact_cost)
            input_terms_cache[daily_batches]=result
            return result

        first_terms=input_terms(1)
        if first_terms is None:
            self.exclusions["capacity below one batch at observed depth or confirmed volume"]+=1
            return []
        _,first_cost,_=first_terms
        volume=float(median([v for _,v in windows]))
        sales=self.market_sales(item)
        input_batches=min(capacities[i]//n for i,n in spec.inputs.items())
        # The visible curve is consumed only once across repeat cycles.  No
        # assumed replenishment or global market-share percentage expands it.
        daily_input_batches=input_batches
        craft_limit=max(1,math.floor(q.ask)-1)
        support_hours=int(cfg.get("confirmed_trade_support_hours",24))
        confirmed_price_ceiling=recent_confirmed_trade_ceiling(
            tape,item,self.hour,support_hours
        )

        def price_signature_representatives(candidate_targets):
            """Collapse exact static fill signatures, preserving search size."""
            adaptive_queue=max(
                float(cfg.get("fresh_undercut_queue_multiple",0)),
                float(output_microstructure["queue_multiple_floor"]),
            )
            signatures={}
            members={}
            for target in candidate_targets:
                signature=[]
                for day,_ in windows:
                    if post_windows is not None:
                        if day not in post_windows:
                            signature.extend(() for _ in DURATIONS)
                            continue
                        post_hour, opening, end_ts = post_windows[day]
                    else:
                        post_hour, opening, end_ts = day, tape.get(item,day), None
                    historic=historical_price_limit(
                        opening.ask,q.ask,target,craft_limit
                    )
                    for duration in DURATIONS:
                        signature.append(tuple(clear_events(
                            tape,item,post_hour,historic,duration,
                            queue_multiple=adaptive_queue,
                            future_competition_multiple=1.,end_ts=end_ts,
                        )))
                key=tuple(signature)
                signatures[key]=max(target,signatures.get(key,0))
                members.setdefault(key,[]).append(target)
            representatives=sorted(signatures.values(),reverse=True)
            multiplicity={
                representative:len(members[key])
                for key,representative in signatures.items()
            }
            return representatives,multiplicity

        if (_target_limit is None and spec.strategy=="craft"
                and cfg.get("price_frontier_enabled",False)):
            base_targets=price_frontier_targets(
                q.ask,spec.output,first_cost,cfg["faction_cut"],
                cfg.get("price_discount_grid"),
            )
            if cfg.get("confirmed_trade_price_cap_enabled",False):
                confirmed_med=recent_confirmed_trade_median(
                    tape,item,self.hour,support_hours,
                )
                if confirmed_med is not None:
                    cap_price=min(max(1,math.floor(q.ask)-1),int(confirmed_med))
                    fee_floor=int(math.ceil(first_cost/(spec.output*(1-cfg["faction_cut"]))))
                    capped=[t for t in base_targets if t<=cap_price]
                    if cap_price>fee_floor and cap_price not in capped:
                        capped.append(cap_price)
                    if capped:
                        base_targets=sorted(set(capped),reverse=True)
            adaptive_meta={"causal_breakpoints":0,
                           "refined_targets":len(base_targets)}
            targets=base_targets
            searched_targets=list(targets)
            target_search_multiplicity={target:1 for target in targets}
            if cfg.get("price_frontier_adaptive_breakpoints",False):
                targets,adaptive_meta=causal_price_breakpoint_targets(
                    tape,item,windows,q.ask,base_targets,spec.output,first_cost,
                    cfg["faction_cut"],
                    cfg.get("price_frontier_refinement_per_side",2),
                    cfg.get("price_frontier_adaptive_tail_points",3),
                    post_windows=post_windows,
                )
                searched_targets=list(targets)
                targets,target_search_multiplicity=(
                    price_signature_representatives(targets)
                )
                adaptive_meta["signature_representatives"]=len(targets)
            anchor_target=confirmed_trade_anchor_target(
                tape,item,windows,q.ask,
                cfg.get("forecast_min_days",5),
                post_windows=post_windows,
            )
            usable_anchor = (anchor_target is not None and math.floor(
                spec.output * anchor_target * (1-cfg["faction_cut"])
            )-first_cost > 0)
            use_rolling = (usable_anchor and cfg.get("rolling_first_ask_enabled",False)
                           and cfg.get("execution_mode")=="continuous")
            jobs = [(target,False,False) for target in targets]
            if usable_anchor:
                jobs.append((anchor_target,False,True))
            if use_rolling:
                jobs.append((anchor_target,True,True))
            results = self.fit_targets(spec,jobs)
            rolling_modes = results.pop() if use_rolling else []
            modes = [forecast for rows in results for forecast in rows]
            adaptive_research_modes=[]
            adaptive_research_targets=[]
            adaptive_research_representatives=[]
            adaptive_research_multiplicity={}
            adaptive_research_screen_pass=any(
                mode.candidate.robust_pnl
                *mode.candidate.forecast.get("capital_turns_per_day",1)
                *mode.candidate.forecast.get("state_batches",1)>0
                for mode in modes
            )
            if (cfg.get("price_frontier_adaptive_research_enabled",False)
                    and not cfg.get("price_frontier_adaptive_breakpoints",False)
                    and adaptive_research_screen_pass):
                adaptive_research_targets,adaptive_research_meta=(
                    causal_price_breakpoint_targets(
                        tape,item,windows,q.ask,base_targets,spec.output,
                        first_cost,cfg["faction_cut"],
                        post_windows=post_windows,
                    )
                )
                (adaptive_research_representatives,
                 adaptive_research_multiplicity)=(
                    price_signature_representatives(
                        adaptive_research_targets
                    )
                )
                reusable = {
                    target:[mode for mode in modes if mode.candidate.target==target]
                    for target in adaptive_research_representatives
                }
                missing = [target for target in adaptive_research_representatives
                           if not reusable[target]]
                reusable.update(zip(
                    missing,self.fit_targets(spec,[(target,False,False) for target in missing]),
                    strict=True,
                ))
                adaptive_research_modes = [
                    mode for target in adaptive_research_representatives for mode in reusable[target]
                ]
            rolling_production_enabled=bool(cfg.get(
                "rolling_first_ask_production_enabled",True
            ))
            # A disabled rolling policy is a research diagnostic, not a
            # selectable production hypothesis.  Letting it share the Pareto
            # compression or ordinary-family multiplicity with static modes
            # can make a superior research-only state remove every executable
            # state, then be rejected later by the strategy gate.  Keep the
            # generated rolling rows for the separate one-cycle witness below,
            # but only production-eligible modes may compete for retention or
            # enter production discovery control.
            production_modes=(modes+rolling_modes
                              if rolling_production_enabled else modes)
            # Each recursive price call carries every duration x lot state
            # evaluated before its lot Pareto compression.  Aggregate those
            # bundles once here, before price Pareto compression.  Adaptive
            # research and production-disabled rolling rows are deliberately
            # absent from ``production_modes`` and therefore cannot affect
            # production family evidence.
            production_hypotheses=[]
            seen_hypothesis_bundles=set()
            for mode in production_modes:
                bundle=mode.ordinary_hypotheses
                marker=id(bundle)
                if bundle and marker not in seen_hypothesis_bundles:
                    production_hypotheses.extend(bundle)
                    seen_hypothesis_bundles.add(marker)
            production_hypotheses=tuple(production_hypotheses)
            raw_wallet = cfg.get("liquid_gold") or cfg.get("equity_gold")
            wallet_cap = (
                float(raw_wallet) * 10000.0
                if isinstance(raw_wallet, (int, float))
                and not isinstance(raw_wallet, bool)
                and math.isfinite(raw_wallet)
                and raw_wallet > 0 else None
            )
            retained=pareto_price_modes(
                production_modes,
                int(cfg.get("price_frontier_max_states_per_item",48)),
                wallet_cap=wallet_cap,
            )
            rolling_positive=[row for row in rolling_modes
                              if (row.candidate.robust_pnl
                                  *row.candidate.forecast.get(
                                      "capital_turns_per_day",1
                                  )
                                  *row.candidate.forecast.get(
                                      "state_batches",1
                                  ))>0]
            rolling_turnover_witness=(max(
                rolling_positive,
                key=lambda row:row.candidate.forecast.get(
                    "state_daily_turnover",0
                ),
            ) if rolling_positive else None)
            adaptive_positive=[row for row in adaptive_research_modes
                               if (row.candidate.robust_pnl
                                   *row.candidate.forecast.get(
                                       "capital_turns_per_day",1
                                   )
                                   *row.candidate.forecast.get(
                                       "state_batches",1
                                   ))>0]
            adaptive_turnover_witness=(max(
                adaptive_positive,
                key=lambda row:row.candidate.forecast.get(
                    "state_daily_turnover",0
                ),
            ) if adaptive_positive else None)
            equity_setting=cfg.get("equity_gold")
            research_equity=(float(equity_setting)*10000
                             if isinstance(equity_setting,(int,float))
                             and not isinstance(equity_setting,bool)
                             and math.isfinite(equity_setting)
                             and equity_setting>0 else math.inf)
            adaptive_equity_feasible=[
                row for row in adaptive_positive
                if (row.candidate.forecast.get("state_total_funding",math.inf)
                    +float(cfg.get("relist_reserve_cycles",1))
                     *row.candidate.forecast.get("state_batches",1)
                     *row.candidate.deposit)<=research_equity+1e-9
            ]
            adaptive_equity_turnover_witness=(max(
                adaptive_equity_feasible,
                key=lambda row:row.candidate.forecast.get(
                    "state_daily_turnover",0
                ),
            ) if adaptive_equity_feasible else None)
            # Lot size is selected on the same payoff paths as price and
            # duration. Correlation among nested lots does not make their
            # minimum p-value valid by itself. Preserve the count and minimum
            # from every evaluated price x duration x lot state before Pareto
            # compression. The paired maxT uses the corresponding frozen path
            # bundle; this count also makes any incomplete bundle fail closed.
            trial_search={}
            for mode in production_modes:
                detail=mode.candidate.forecast
                trial=str(detail["ordinary_trial_id"])
                count=int(detail.get("ordinary_lot_states_tested",1))
                minimum=float(detail.get(
                    "ordinary_lot_state_min_p_tested",
                    ordinary_one_sided_probability(mode.candidate),
                ))
                prior=trial_search.get(trial)
                if prior is None:
                    trial_search[trial]=(count,minimum)
                else:
                    trial_search[trial]=(max(prior[0],count),min(prior[1],minimum))
            tested_hypotheses=0
            tested_trial_count=0
            for trial,(count,_) in trial_search.items():
                matching=next(
                    mode for mode in production_modes
                    if str(mode.candidate.forecast["ordinary_trial_id"])==trial
                )
                detail=matching.candidate.forecast
                multiplicity=(
                    1 if ":confirmed" in trial else
                    target_search_multiplicity.get(
                        matching.candidate.target,1
                    )
                )
                tested_trial_count+=multiplicity
                tested_hypotheses+=count*multiplicity
            tested_minimum=min((minimum for _,minimum in trial_search.values()),default=1.)
            rolling_trial_search={}
            for mode in rolling_modes:
                detail=mode.candidate.forecast
                trial=str(detail["ordinary_trial_id"])
                count=int(detail.get("ordinary_lot_states_tested",1))
                minimum=float(detail.get(
                    "ordinary_lot_state_min_p_tested",
                    ordinary_one_sided_probability(mode.candidate),
                ))
                prior=rolling_trial_search.get(trial)
                rolling_trial_search[trial]=(
                    count if prior is None else max(prior[0],count),
                    minimum if prior is None else min(prior[1],minimum),
                )
            rolling_hypotheses=sum(
                count for count,_ in rolling_trial_search.values()
            )
            rolling_minimum=min(
                (minimum for _,minimum in rolling_trial_search.values()),
                default=1.,
            )
            adaptive_trial_search={}
            for mode in adaptive_research_modes:
                detail=mode.candidate.forecast
                trial=str(detail["ordinary_trial_id"])
                count=int(detail.get("ordinary_lot_states_tested",1))
                minimum=float(detail.get(
                    "ordinary_lot_state_min_p_tested",
                    ordinary_one_sided_probability(mode.candidate),
                ))
                prior=adaptive_trial_search.get(trial)
                adaptive_trial_search[trial]=(
                    count if prior is None else max(prior[0],count),
                    minimum if prior is None else min(prior[1],minimum),
                )
            adaptive_research_trials=0
            adaptive_research_hypotheses=0
            for trial,(count,_) in adaptive_trial_search.items():
                matching=next(
                    mode for mode in adaptive_research_modes
                    if str(mode.candidate.forecast["ordinary_trial_id"])==trial
                )
                multiplicity=adaptive_research_multiplicity.get(
                    matching.candidate.target,1
                )
                adaptive_research_trials+=multiplicity
                adaptive_research_hypotheses+=count*multiplicity
            adaptive_research_minimum=min(
                (minimum for _,minimum in adaptive_trial_search.values()),
                default=1.,
            )
            for row in retained:
                row.ordinary_hypotheses=production_hypotheses
                row.candidate.forecast.update(
                    ordinary_price_duration_trials_tested=tested_trial_count,
                    ordinary_price_duration_min_p_tested=tested_minimum,
                    ordinary_price_duration_lot_hypotheses_tested=tested_hypotheses,
                    ordinary_price_duration_lot_min_p_tested=tested_minimum,
                    price_frontier_targets_tested=searched_targets,
                    price_frontier_signature_targets=targets,
                    price_frontier_anchor_targets=base_targets,
                    price_frontier_causal_breakpoints=adaptive_meta.get(
                        "causal_breakpoints",0
                    ),
                    price_frontier_refined_targets=adaptive_meta.get(
                        "refined_targets",len(targets)
                    ),
                    price_frontier_signature_representatives=adaptive_meta.get(
                        "signature_representatives",len(targets)
                    ),
                    price_frontier_pre_signature_target_count=len(
                        searched_targets
                    ),
                    price_frontier_fee_net_target_floor=adaptive_meta.get(
                        "fee_net_target_floor"
                    ),
                    rolling_first_ask_modes_tested=len(rolling_modes),
                    rolling_first_ask_research_trials_tested=len(
                        rolling_trial_search
                    ),
                    rolling_first_ask_research_lot_hypotheses_tested=(
                        rolling_hypotheses
                    ),
                    rolling_first_ask_research_min_p_tested=rolling_minimum,
                    adaptive_price_research_only=bool(
                        adaptive_research_modes
                    ),
                    adaptive_price_research_screen=(
                        "coarse predeclared frontier has robust-positive state"
                    ),
                    adaptive_price_research_screen_pass=(
                        adaptive_research_screen_pass
                    ),
                    adaptive_price_research_pre_signature_target_count=len(
                        adaptive_research_targets
                    ),
                    adaptive_price_research_signature_representatives=len(
                        adaptive_research_representatives
                    ),
                    adaptive_price_research_trials_tested=(
                        adaptive_research_trials
                    ),
                    adaptive_price_research_lot_hypotheses_tested=(
                        adaptive_research_hypotheses
                    ),
                    adaptive_price_research_min_p_tested=(
                        adaptive_research_minimum
                    ),
                    adaptive_price_research_family_p=(
                        min(1.,adaptive_research_hypotheses
                            *adaptive_research_minimum)
                        if adaptive_research_modes else None
                    ),
                    adaptive_price_research_max_positive_turnover=(
                        None if adaptive_turnover_witness is None else {
                            "mode_id":adaptive_turnover_witness.candidate.forecast[
                                "mode_id"
                            ],
                            "target":adaptive_turnover_witness.candidate.target,
                            "listing_hours":adaptive_turnover_witness.candidate.listing_hours,
                            "state_batches":adaptive_turnover_witness.candidate.forecast[
                                "state_batches"
                            ],
                            "capital_turns_per_day":adaptive_turnover_witness.candidate.forecast[
                                "capital_turns_per_day"
                            ],
                            "funding_copper":adaptive_turnover_witness.candidate.forecast[
                                "state_total_funding"
                            ],
                            "daily_turnover_copper":adaptive_turnover_witness.candidate.forecast[
                                "state_daily_turnover"
                            ],
                            "robust_daily_pnl_copper":(
                                adaptive_turnover_witness.candidate.robust_pnl
                                *adaptive_turnover_witness.candidate.forecast[
                                    "capital_turns_per_day"
                                ]
                                *adaptive_turnover_witness.candidate.forecast[
                                    "state_batches"
                                ]
                            ),
                        }
                    ),
                    adaptive_price_research_equity_feasible_turnover_witness=(
                        None if adaptive_equity_turnover_witness is None else {
                            "mode_id":adaptive_equity_turnover_witness.candidate.forecast[
                                "mode_id"
                            ],
                            "target":adaptive_equity_turnover_witness.candidate.target,
                            "listing_hours":adaptive_equity_turnover_witness.candidate.listing_hours,
                            "state_batches":adaptive_equity_turnover_witness.candidate.forecast[
                                "state_batches"
                            ],
                            "capital_turns_per_day":adaptive_equity_turnover_witness.candidate.forecast[
                                "capital_turns_per_day"
                            ],
                            "funding_copper":adaptive_equity_turnover_witness.candidate.forecast[
                                "state_total_funding"
                            ],
                            "daily_turnover_copper":adaptive_equity_turnover_witness.candidate.forecast[
                                "state_daily_turnover"
                            ],
                            "robust_daily_pnl_copper":(
                                adaptive_equity_turnover_witness.candidate.robust_pnl
                                *adaptive_equity_turnover_witness.candidate.forecast[
                                    "capital_turns_per_day"
                                ]
                                *adaptive_equity_turnover_witness.candidate.forecast[
                                    "state_batches"
                                ]
                            ),
                            "equity_ceiling_copper":(
                                None if math.isinf(research_equity)
                                else research_equity
                            ),
                        }
                    ),
                    rolling_first_ask_research_only=(
                        not rolling_production_enabled
                    ),
                    rolling_first_ask_one_cycle_enabled=bool(rolling_modes),
                    rolling_first_ask_sequential_enabled=bool(
                        rolling_modes and any(
                            mode.candidate.forecast.get(
                                "rolling_sequential_recycling_exact"
                            ) is True for mode in rolling_modes
                        )
                    ),
                    rolling_first_ask_research_reason=(
                        ("causal serial rolling lots are production-eligible; "
                         "each replacement waits for settled sale proceeds, "
                         "consumes the cumulative input ladder once and must "
                         "self-fund")
                        if rolling_production_enabled
                        else
                        ("causal serial rolling states are research-only under "
                         "the current production configuration")
                    ),
                    rolling_first_ask_research_opening_cycle_witness=(
                        None if rolling_turnover_witness is None else {
                            "mode_id":rolling_turnover_witness.candidate.forecast[
                                "mode_id"
                            ],
                            "listing_hours":rolling_turnover_witness.candidate.listing_hours,
                            "state_batches":rolling_turnover_witness.candidate.forecast[
                                "state_batches"
                            ],
                            "capital_turns_per_day":rolling_turnover_witness.candidate.forecast[
                                "capital_turns_per_day"
                            ],
                            "daily_turnover_copper":rolling_turnover_witness.candidate.forecast[
                                "state_daily_turnover"
                            ],
                            "robust_daily_pnl_copper":(
                                rolling_turnover_witness.candidate.robust_pnl
                                *rolling_turnover_witness.candidate.forecast[
                                    "capital_turns_per_day"
                                ]
                                *rolling_turnover_witness.candidate.forecast[
                                    "state_batches"
                                ]
                            ),
                            "state_additional_reprice_deposit_cash":(
                                rolling_turnover_witness.candidate.forecast[
                                    "state_additional_reprice_deposit_cash"
                                ]
                            ),
                        }
                    ),
                    price_frontier_modes_before_compression=len(
                        production_modes
                    ),
                    price_frontier_all_generated_modes_before_compression=(
                        len(modes)+len(rolling_modes)
                    ),
                    price_frontier_static_modes_before_compression=len(modes),
                    price_frontier_modes_retained=len(retained),
                )
            return retained
        price=self.price_forecast(item)
        limit=(int(_target_limit) if _target_limit is not None
               else craft_limit if spec.strategy=="craft"
               else max(1,math.floor(max(q.ask,price["next_ask"]))-1))
        confirmed_support_required=int(cfg.get("forecast_min_days",5))
        confirmed_support_days,confirmed_support_observed=(
            confirmed_trade_support_days(
                tape,item,windows,limit,post_windows=post_windows,
            )
        )
        raw_craft_profit=(
            math.floor(spec.output*limit*(1-cfg["faction_cut"]))-first_cost
        )
        output=spec.output
        vendor=self.infos[item]["vendor"] or 0
        interval=max(1/60,float(cfg.get("decision_interval_minutes",5))/60)
        base_queue=float(cfg.get("fresh_undercut_queue_multiple",0)) if continuous else 1.0
        queue_multiple=max(base_queue,output_microstructure["queue_multiple_floor"])
        undercut_gap=q.ask-limit if continuous and limit<q.ask else None

        def counterfactual_limit(day):
            start=tape.get(item,day)
            if _confirmed_trade_anchor:
                return limit
            if (_frontier_mode and spec.strategy=="craft"
                    and limit!=craft_limit):
                return historical_price_limit(start.ask,q.ask,limit,craft_limit)
            return (max(1,start.ask-undercut_gap) if undercut_gap is not None
                    else max(1,round(start.ask*limit/q.ask)))

        craft_openings_cache = {}
        delayed_clears_cache = {}

        def craft_openings_for(lag_hours):
            if not lag_hours:
                return {}, [], []
            topology=post_window_key(lag_hours)
            if topology not in craft_openings_cache:
                lag_windows = post_windows_for(lag_hours) or {}
                openings = {}
                drift = []
                effective = []
                for day, (post_hour, post_book, end_ts) in lag_windows.items():
                    commitment = tape.get(item, day)
                    drift.append(float(post_book.ask / commitment.ask - 1.))
                    effective.append(float((post_book.ts - commitment.ts - commitment_offset) / HOUR))
                    post_limit = craft_post_limit(
                        post_book.ask, q.ask, limit, craft_limit, _confirmed_trade_anchor,
                    )
                    path_price = (post_limit if _confirmed_trade_anchor else
                                  max(1, math.floor(post_limit * q.ask / commitment.ask)))
                    openings[day] = (
                        post_hour, post_book, post_limit, path_price,
                        end_ts,
                    )
                craft_openings_cache[topology] = (openings, drift, effective)
            return craft_openings_cache[topology]

        def delayed_craft_clears(day, duration, lag_hours=None):
            use_lag = craft_lag if lag_hours is None else lag_hours
            openings = craft_openings_for(use_lag)[0]
            if day not in openings:
                return []
            post_hour, post_book, post_limit, _, end_ts = openings[day]
            clear_key = (post_hour, post_book.ts, post_limit, duration, end_ts)
            if clear_key not in delayed_clears_cache:
                delayed_clears_cache[clear_key] = clear_events(
                    tape, item, post_hour, post_limit, duration,
                    queue_multiple=queue_multiple, post_ts=post_book.ts,
                    future_competition_multiple=1., end_ts=end_ts,
                )
            return delayed_clears_cache[clear_key]

        craft_openings, craft_delivery_drift, craft_effective_lags = (
            craft_openings_for(craft_lag)
        )

        # Replace a fixed participation percentage with the actual causal
        # capacity observed at our counterfactual price.  The stress assigns
        # every aggregate addition to our queue only when the next observed
        # floor is exactly our ask, and withholds intervals closing below us.
        # Confirmed flow, a fresh Profiteer estimate, and the anonymous-flow
        # retention haircut remain absolute ceilings rather than percentages.
        external_units=float(sales[1]) if sales else volume
        retained_units=min(volume,external_units)*output_microstructure["capacity_retention"]
        static_daily_clear_units=[]
        static_daily_clear_units_by_day={}
        if not _rolling_first_ask:
            for day,_ in windows:
                if craft_lag:
                    clears = delayed_craft_clears(day, 24)
                else:
                    historic_limit = counterfactual_limit(day)
                    clears = (clear_events(
                        tape, item, day, historic_limit, 24,
                        queue_multiple=queue_multiple, future_competition_multiple=1.,
                    ) if historic_limit is not None else [])
                clear_units=sum(units for _,units in clears)
                static_daily_clear_units.append(clear_units)
                static_daily_clear_units_by_day[day]=clear_units
        predictions=[]
        ordinary_hypotheses=[]
        for duration in (DURATIONS if _duration is None else (_duration,)):
            deposit=unit_deposit(vendor,duration,cfg)*output
            if _rolling_first_ask:
                daily_clear_units=[]
                daily_clear_units_by_day={}
                for day,_ in windows:
                    # An effectively unbounded lot exposes every fill interval
                    # supported by this rolling policy. Deposit fields are not
                    # used for this absolute flow ceiling.
                    available=sum(
                        max(0,(tape.get(item,h).sure or 0))
                        for h in range(day+1,day+25)
                        if tape.get(item,h)
                    )+1
                    if craft_lag:
                        rolling = sequential_replay(
                            tape, item, day, duration, q.ask, limit, craft_limit,
                            max(1, available), 1, queue_multiple=queue_multiple,
                            future_competition_multiple=1.,
                            cancel_mail_latency_hours=max(1., float(cfg.get(
                                "rolling_cancel_mail_latency_hours",
                                cfg.get("settlement_hours", 1),
                            ))),
                            horizon_hours=horizon,
                            absolute_target_cap=bool(_confirmed_trade_anchor),
                            purchase_to_post_lag_hours=craft_lag,
                            post_ts=tape.get(item, day).ts + commitment_offset,
                            _volume_only=True,
                        )
                    else:
                        rolling = rolling_first_ask_events(
                            tape,item,day,duration,q.ask,limit,craft_limit,
                            max(1,available),deposit_per_unit=0.,
                            queue_multiple=queue_multiple,
                            future_competition_multiple=1.,
                            mail_latency_hours=max(
                                1.,float(cfg.get(
                                    "rolling_cancel_mail_latency_hours",
                                    cfg.get("settlement_hours",1),
                                )),
                            ),
                            horizon_hours=horizon,
                            absolute_target_cap=bool(_confirmed_trade_anchor),
                        )
                    clear_units=(rolling["sold_units"] if craft_lag else
                                 sum(units for _,units in rolling["events"]))
                    daily_clear_units.append(clear_units)
                    daily_clear_units_by_day[day]=clear_units
            else:
                daily_clear_units=static_daily_clear_units
                daily_clear_units_by_day=static_daily_clear_units_by_day
            compatible_units=(float(median(daily_clear_units))
                              if daily_clear_units else 0.)
            capacity_units=max(0.,min(retained_units,compatible_units))
            standard_output_daily_batches=math.floor(capacity_units/output)

            # A one-lot exception is allowed only when at least half of the
            # matured price-compatible days actually clear that whole recipe
            # lot. It cannot be manufactured by widening a market-share knob.
            empirically_supported_one_lot=(
                bool(daily_clear_units)
                and sum(units>=output for units in daily_clear_units)*2
                    >=len(daily_clear_units)
            )
            thin_lot_capacity_exception=bool(
                standard_output_daily_batches<1
                and spec.strategy=="craft"
                and input_batches>=1
                and raw_craft_profit>0
                and volume>=output
                and sales
                and sales[0]>=cfg.get("thin_lot_min_sell_rate",.40)
                and sales[1]>=output
                and empirically_supported_one_lot
            )
            output_daily_batches=max(
                standard_output_daily_batches,
                1 if thin_lot_capacity_exception else 0,
            )
            daily_batches=min(output_daily_batches,daily_input_batches)
            if daily_batches<1 or input_batches<1:
                continue

            # Craft clear events do not depend on our lot size, so calculate
            # each historical day once.  A flip can consume its own opening
            # queue before relisting and therefore retains the exact per-lot
            # calculation below.
            cycle_days=[]
            for day,_ in windows:
                start,end=tape.get(item,day),tape.price(item,day+24)
                if craft_lag:
                    end = craft_horizon_mark_quote(
                        tape, item, day, start.ts + commitment_offset, horizon,
                    )
                historic_limit=counterfactual_limit(day)
                fixed_clears = None
                if not _rolling_first_ask and spec.strategy != "flip":
                    if craft_lag:
                        fixed_clears = delayed_craft_clears(day, duration)
                    elif historic_limit is not None:
                        fixed_clears = clear_events(
                            tape, item, day, historic_limit, duration,
                            queue_multiple=queue_multiple, future_competition_multiple=1.,
                        )
                    else:
                        fixed_clears = []
                cycle_days.append((day,start,end,historic_limit,fixed_clears))

            marks_by_cost_and_basis={}
            packed_static_paths={}
            packed_static_risk={}

            def packed_static_replay(batch_lag,batch_openings):
                topology=post_window_key(batch_lag)
                if topology not in packed_static_paths:
                    inputs=[]
                    for day,start,_,_,fixed_clears in cycle_days:
                        clears=(delayed_craft_clears(day,duration,batch_lag)
                                if batch_lag else fixed_clears)
                        sale_price=(batch_openings[day][3]
                                    if batch_lag and day in batch_openings else limit)
                        inputs.append((start.ts,sale_price,clears))
                    packed_static_paths[topology]=native.StaticReplay(inputs)
                return packed_static_paths[topology]

            def simulate_cycle(batches):
                lot=batches*output
                batch_service=service_lag_for(batches)
                batch_lag=batch_service["modeled_lag_hours"] if batch_service else 0
                batch_weighted_post=(float(batch_service["weighted_post_lag_hours"])
                                     if batch_service else 0.)
                batch_openings=(craft_openings_for(batch_lag)[0] if batch_lag else {})
                settlement=max(0.,float(cfg.get("settlement_hours",1)))
                settlement_after_post=batch_weighted_post+settlement
                net_sale_fraction=1-cfg["faction_cut"]
                cancel_latency=max(
                    1.,float(cfg.get(
                        "rolling_cancel_mail_latency_hours",
                        cfg.get("settlement_hours",1),
                    )),
                )
                release_quantile=float(cfg.get("capital_release_quantile",.75))
                unsold_carry_extra=(cancel_latency+settlement
                                    +min(float(duration),horizon/2.))
                if native is not None and not _rolling_first_ask and spec.strategy=="craft":
                    terms=input_terms(batches)
                    if terms is None:
                        return None
                    batch_prices,cost,exact_daily_cost=terms
                    kernel=packed_static_replay(batch_lag,batch_openings)
                    fills=kernel(lot,net_sale_fraction,interval,commitment_offset,
                                 settlement,settlement_after_post,continuous)
                    risk_key=(cost,post_window_key(batch_lag))
                    if risk_key not in packed_static_risk:
                        inputs=[]
                        for day,start,end,_,_ in cycle_days:
                            mark_ask=(end.ask if batch_lag and _confirmed_trade_anchor
                                      else q.ask*end.ask/start.ask)
                            mark=stock_mark(cost/output,mark_ask,vendor,cfg)
                            post=batch_openings.get(day)
                            expired=post is not None and post[1].ts+duration*HOUR<=post[4]
                            inputs.append((mark,daily_clear_units_by_day[day],expired))
                        packed_static_risk[risk_key]=native.static_risk_array(inputs)
                    raw=native.static_payoffs(
                        fills,packed_static_risk[risk_key],lot,batches,output,cost,deposit,
                        math.floor(limit*net_sale_fraction),interval,duration,settlement,horizon,
                        unsold_carry_extra,continuous,bool(batch_lag),
                    )
                    paths={day:row.pnl for (day,*_),row in zip(cycle_days,raw,strict=True)}
                    sold={day:row.sold for (day,*_),row in zip(cycle_days,raw,strict=True)}
                    fractions=[row.fraction for row in raw]
                    releases=[row.release for row in raw]
                    ordered=sorted(releases)
                    mean=float(np.mean(releases)) if releases else horizon
                    median_release=_ordered_quantile(ordered,.5) if ordered else horizon
                    tail=_ordered_quantile(ordered,release_quantile) if ordered else horizon
                    release={
                        "expected":max(mean,tail),"mean":mean,"p50":median_release,"p75":tail,
                        "expected_occupancy":max(mean,tail),"mean_occupancy":mean,"p75_occupancy":tail,
                        "unsold_carry_extra":unsold_carry_extra,
                        "mean_receipts":float(np.mean([row.receipts for row in raw])) if raw else 0.,
                    }
                    uncapped=({day:row.sold for (day,*_),row in zip(cycle_days,fills,strict=True)}
                              if continuous else sold)
                    return (paths,fractions,1.,batch_prices,cost,batches,exact_daily_cost,
                            sold,uncapped,None,batch_service,release)
                observations, fractions = {}, []
                cash_release_days, capital_occupancy_days = [], []
                uncapped_rolling_sold={}
                if _rolling_first_ask:
                    maximum_cycles=max(1,int(daily_batches//batches))

                    def replay_rolling(cycles,cycle_cost=None):
                        rows={}
                        for (day,start,end,historic_limit,
                             fixed_clears) in cycle_days:
                            rows[day]=sequential_replay(
                                tape,item,day,duration,q.ask,limit,craft_limit,
                                lot,cycles,deposit_per_unit=deposit/output,
                                queue_multiple=queue_multiple,
                                future_competition_multiple=1.,
                                cancel_mail_latency_hours=cancel_latency,
                                sale_settlement_hours=settlement,
                                horizon_hours=horizon,
                                purchase_to_post_lag_hours=batch_lag,
                                post_ts=start.ts + commitment_offset if batch_lag else None,
                                absolute_target_cap=bool(
                                    _confirmed_trade_anchor
                                ),
                                _volume_only=cycle_cost is None,
                                _allocation_occupancy=(interval,settlement,settlement_after_post,
                                                       horizon,unsold_carry_extra),
                                **({
                                    "cycle_cost":cycle_cost,
                                    "faction_cut":cfg["faction_cut"],
                                } if cycle_cost is not None else {}),
                            )
                        return rows

                    # Measure strictly serial lots first. The lower-tail count
                    # is the funded turns policy; a fast day cannot manufacture
                    # throughput on a slow day. Reprice that cumulative input
                    # throughput once, then rerun with a self-funding gate.
                    supported_quantile=max(0.,min(1.,1-release_quantile))
                    preliminary=None
                    turns=1
                    if maximum_cycles>1:
                        preliminary=replay_rolling(maximum_cycles)
                        preliminary_counts=[
                            row["cycles_started"] for row in preliminary.values()
                        ]
                        turns=max(1,int(math.floor(_ordered_quantile(
                            sorted(preliminary_counts),supported_quantile
                        )+1e-12)))
                        turns=min(turns,maximum_cycles)
                    while True:
                        modeled_daily_batches=batches*turns
                        terms=input_terms(modeled_daily_batches)
                        if terms is None:
                            return None
                        batch_prices,cost,exact_daily_cost=terms
                        cumulative_costs=[]
                        for cycle_number in range(1,turns):
                            cycle_terms=input_terms(cycle_number*batches)
                            if cycle_terms is None:
                                return None
                            cumulative_costs.append(float(cycle_terms[2]))
                        cumulative_costs.append(float(exact_daily_cost))
                        marginal_cycle_costs=[
                            total-(cumulative_costs[index-1]
                                   if index else 0.)
                            for index,total in enumerate(cumulative_costs)
                        ]
                        # The state machine uses the worst exact marginal
                        # basket for the self-funding test. This is conservative
                        # at every earlier cheap prefix and cannot recycle that
                        # prefix for a later cycle.
                        cash_cycle_cost=max(marginal_cycle_costs)
                        exact=replay_rolling(turns,cash_cycle_cost)
                        exact_counts=[
                            row["cycles_started"] for row in exact.values()
                        ]
                        cash_supported=max(1,int(math.floor(_ordered_quantile(
                            sorted(exact_counts),supported_quantile
                        )+1e-12)))
                        cash_supported=min(turns,cash_supported)
                        if cash_supported==turns:
                            break
                        turns=cash_supported
                    for day,start,end,_,_ in cycle_days:
                        rolling_diag=exact[day]
                        compact=getattr(rolling_diag,"stats",None)
                        if compact is not None:
                            sold=compact.sold
                            receipts=int(compact.receipts)
                            capital_occupancy_days.append(compact.occupancy)
                            cash_release_days.append(compact.release)
                        else:
                            sold=sum(
                                units for _,units in rolling_diag["events"]
                            )
                            receipts=sum(
                                math.floor(
                                    units*live_price*net_sale_fraction
                                )
                                for _,units,_,live_price in rolling_diag[
                                    "priced_events"
                                ]
                            )
                            summaries=rolling_diag.get("cycle_summaries") or ()
                            if summaries:
                                day_horizon_ts=float(summaries[0]["start_ts"])+horizon*HOUR
                                occupied=0.
                                for cycle in summaries:
                                    c_start=float(cycle["start_ts"])
                                    for fill_ts,units,_,_ in cycle.get("priced_events",()):
                                        occupied+=float(units)*max(
                                            interval,
                                            (float(fill_ts)-c_start)/HOUR+settlement,
                                            settlement_after_post,
                                        )
                                    rem=max(0.,float(cycle.get("remaining_units",0.)))
                                    if rem>0:
                                        occupied+=rem*(
                                            max(0.,(day_horizon_ts-c_start)/HOUR)
                                            +unsold_carry_extra
                                        )
                                capital_occupancy_days.append(max(interval,occupied/lot))
                                cash_release_days.append(
                                    max(interval,occupied/(lot*len(summaries)))
                                )
                            else:
                                missing_release=horizon+unsold_carry_extra
                                capital_occupancy_days.append(missing_release)
                                cash_release_days.append(missing_release)
                        started=max(1,rolling_diag["cycles_started"])
                        fraction=sold/(lot*started)
                        observations[day]=(receipts,sold,fraction,start,end,
                                           daily_clear_units_by_day[day],
                                           rolling_diag)
                        fractions.append(fraction)
                        # A funded one-cycle replay has the same fills as
                        # its ungated counterpart: the cash gate can act
                        # only when trying to fund a second lot.
                        uncapped_rolling_sold[day]=(sold if preliminary is None
                                                     else preliminary[day]["sold_units"])
                else:
                    for day,start,end,historic_limit,fixed_clears in cycle_days:
                        consumed=lot if spec.strategy=="flip" else 0
                        if batch_lag:
                            clears=delayed_craft_clears(day,duration,batch_lag)
                        elif fixed_clears is not None:
                            clears=fixed_clears
                        else:
                            clears=clear_events(
                                tape,item,day,historic_limit,duration,
                                queue_multiple=queue_multiple,
                                consumed_units=consumed,
                                future_competition_multiple=1.,
                            )
                        sale_price=(batch_openings[day][3]
                                    if batch_lag and day in batch_openings else limit)
                        receipts=0
                        sold_units=[]
                        occupied_terms=[]
                        for stamp,units in lot_fills(clears,lot):
                            sold_units.append(units)
                            receipts+=math.floor(units*sale_price*net_sale_fraction)
                            if continuous:
                                occupied_terms.append(units*max(
                                    interval,
                                    (stamp-start.ts-commitment_offset)/HOUR+settlement,
                                    settlement_after_post,
                                ))
                        sold=sum(sold_units)
                        occupied=sum(occupied_terms)
                        fraction=sold/lot
                        if continuous:
                            # Unsold units still occupy funding after listing expiry.
                            spendable=occupied+(lot-sold)*(horizon+unsold_carry_extra)
                            per_lot_release=max(interval,spendable/lot)
                            cash_release_days.append(per_lot_release)
                            capital_occupancy_days.append(per_lot_release)
                        else:
                            per_lot_release=max(
                                interval,
                                float(duration)+settlement+(1.-fraction)*unsold_carry_extra,
                            )
                            cash_release_days.append(per_lot_release)
                            capital_occupancy_days.append(per_lot_release)
                        if spec.strategy=="flip":
                            full_day_clears=(clear_events(
                                tape,item,day,historic_limit,24,
                                queue_multiple=queue_multiple,
                                consumed_units=consumed,
                                future_competition_multiple=1.,
                            ) if historic_limit is not None else [])
                            full_day_clear_units=sum(
                                units for _,units in full_day_clears
                            )
                        else:
                            full_day_clear_units=daily_clear_units_by_day[day]
                        observations[day]=(receipts,sold,fraction,start,end,
                                           full_day_clear_units,None)
                        fractions.append(fraction)
                    # Static quotes support a single observed opening cycle.
                    # Repeated turnover requires the rolling serial replay.
                    turns=1.
                    modeled_daily_batches=batches
                    terms=input_terms(modeled_daily_batches)
                    if terms is None:
                        return None
                    batch_prices,cost,exact_daily_cost=terms
                absolute_mark=bool(batch_lag and _confirmed_trade_anchor)
                mark_key=cost,absolute_mark
                if mark_key not in marks_by_cost_and_basis:
                    marks_by_cost_and_basis[mark_key]={
                        day:stock_mark(
                            cost/output,
                            end.ask if absolute_mark else q.ask*end.ask/start.ask,
                            vendor,cfg,
                        )
                        for day,(_,_,_,start,end,_,_) in observations.items()
                    }
                day_marks=marks_by_cost_and_basis[mark_key]
                paths={}
                daily_sold_units={}
                uncapped_repeated_sold_units={}
                rolling_path_diagnostics={}
                for day,(receipts,sold,fraction,start,end,
                         full_day_clear_units,rolling_diag) in observations.items():
                    if continuous:
                        # Static repeat states use a finite daily flow cap.
                        # Rolling states instead arrive here from the exact
                        # serial state machine: every interval was consumed at
                        # most once and every newly acquired lot was counted.
                        batch_exposures=(
                            batches*rolling_diag["cycles_started"]
                            if rolling_diag is not None else batches*turns
                        )
                        sold_units=(float(sold)
                                    if rolling_diag is not None else min(
                                        float(full_day_clear_units),
                                        float(sold)*turns,
                                        batch_exposures*output,
                                    ))
                        sold_batches=sold_units/output
                        unsold_batches=batch_exposures-sold_batches
                        mark=day_marks[day]
                        if rolling_diag is not None:
                            # Exact identity: fee-net receipts less every input
                            # basket actually started, plus only the final
                            # unsold inventory mark, less every forfeited
                            # deposit. Sold-unit deposits are refunds, not P&L.
                            daily_total=(receipts-sold_batches*cost
                                         +unsold_batches*(output*mark-cost)
                                         -rolling_diag["lost_deposits"])
                            rolling_path_diagnostics[day]=rolling_diag
                        elif batch_lag:
                            post = batch_openings.get(day)
                            expired = post is not None and post[1].ts + duration * HOUR <= post[4]
                            daily_total = (receipts - sold_batches * cost
                                           + unsold_batches * (output * mark - cost)
                                           - (unsold_batches * deposit if expired else 0.))
                        else:
                            unit_receipt=math.floor(
                                limit*(1-cfg["faction_cut"])
                            )
                            daily_total=(sold_units*unit_receipt
                                         -sold_batches*cost
                                         +unsold_batches*(output*mark-cost-deposit))
                        scale=max(1e-12,batches*turns)
                        paths[day]=daily_total/scale
                        daily_sold_units[day]=sold_units
                        uncapped_repeated_sold_units[day]=(
                            uncapped_rolling_sold[day]
                            if rolling_diag is not None else float(sold)*turns
                        )
                    else:
                        mark=day_marks[day]
                        paths[day]=receipts/batches+(1-fraction)*(output*mark-deposit)-cost
                        daily_sold_units[day]=sold
                        uncapped_repeated_sold_units[day]=sold
                ordered_release = sorted(cash_release_days)
                mean_release = float(np.mean(cash_release_days)) if cash_release_days else horizon
                p50_release = _ordered_quantile(ordered_release, .5) if ordered_release else horizon
                p75_release = _ordered_quantile(ordered_release, release_quantile) if ordered_release else horizon
                expected_release = max(mean_release, p75_release)
                if _rolling_first_ask and capital_occupancy_days:
                    mean_occupancy = float(np.mean(capital_occupancy_days))
                    p75_occupancy = _ordered_quantile(sorted(capital_occupancy_days), release_quantile)
                else:
                    mean_occupancy, p75_occupancy = mean_release, p75_release
                expected_occupancy=max(mean_occupancy,p75_occupancy)
                mean_receipts=(float(np.mean([row[0] for row in observations.values()]))
                               if observations else 0.)
                release_summary={
                    "expected":expected_release,
                    "mean":mean_release,
                    "p50":p50_release,
                    "p75":p75_release,
                    "expected_occupancy":expected_occupancy,
                    "mean_occupancy":mean_occupancy,
                    "p75_occupancy":p75_occupancy,
                    "unsold_carry_extra":unsold_carry_extra,
                    "mean_receipts":mean_receipts,
                }
                if rolling_path_diagnostics:
                    gross=[row["gross_posting_deposits"]
                           for row in rolling_path_diagnostics.values()]
                    lost=[row["lost_deposits"]
                          for row in rolling_path_diagnostics.values()]
                    per_cycle_gross=[]
                    for row in rolling_path_diagnostics.values():
                        compact=getattr(row,"stats",None)
                        if compact is not None:
                            if row["cycles_started"]:
                                per_cycle_gross.append(compact.maximum_cycle_gross)
                        else:
                            per_cycle_gross.extend(cycle["gross_posting_deposits"]
                                                   for cycle in row["cycle_summaries"])

                    initial=batches*deposit
                    held_relist=(float(cfg.get("relist_reserve_cycles",1))
                                 *initial)
                    rolling_summary={
                        "path_diagnostics":rolling_path_diagnostics,
                        "max_gross_posting_deposits":max(gross,default=initial),
                        "mean_gross_posting_deposits":float(np.mean(gross)),
                        "max_cycle_gross_posting_deposits":max(
                            per_cycle_gross,default=initial
                        ),
                        "max_lost_deposits":max(lost,default=0.),
                        "mean_lost_deposits":float(np.mean(lost)),
                        "max_postings":max(
                            (row["postings"] for row in rolling_path_diagnostics.values()),
                            default=1,
                        ),
                        "max_cancellations":max(
                            (row["cancellations"] for row in rolling_path_diagnostics.values()),
                            default=0,
                        ),
                        "max_expirations":max(
                            (row["expirations"] for row in rolling_path_diagnostics.values()),
                            default=0,
                        ),
                        "max_cycles_started":max(
                            (row["cycles_started"]
                             for row in rolling_path_diagnostics.values()),
                            default=1,
                        ),
                        "min_cycles_started":min(
                            (row["cycles_started"]
                             for row in rolling_path_diagnostics.values()),
                            default=1,
                        ),
                        "cycle_funding_exhausted_paths":sum(
                            row["cycle_funding_exhausted"]
                            for row in rolling_path_diagnostics.values()
                        ),
                        "maximum_marginal_cycle_input_cost":float(
                            cash_cycle_cost
                        ),
                        # Exact field contract: cash only, excluding both the
                        # initial active deposit and the relist reserve already
                        # held by the allocator. It is neither P&L, deployed
                        # basis nor turnover.
                        "additional_reprice_deposit_cash":max(
                            0.,max(per_cycle_gross,default=initial)
                            -initial-held_relist
                        ),
                    }
                else:
                    rolling_summary=None
                return (paths,fractions,turns,batch_prices,cost,
                        modeled_daily_batches,exact_daily_cost,daily_sold_units,
                        uncapped_repeated_sold_units,rolling_summary,
                        batch_service,release_summary)

            # The legacy one-price audit evaluates the complete feasible
            # integer curve. Joint price optimization uses a bounded strategic
            # grid (dense small lots, funding points and turn breakpoints) so
            # the covariance/MILP dimensions remain operational. Release
            # quantiles and turn ceilings make totals non-concave, so a
            # negative increment never terminates either search.
            frontier=[]
            states=[]
            previous_total=0.
            previous_copper_hours=0.
            first_nonpositive=None
            full_sale_at_best=(
                math.floor(output*limit*(1-cfg["faction_cut"]))-first_cost
            )
            frontier_limit=min(input_batches,daily_batches)
            # If even a full sale at the cheapest possible input basis loses
            # money, larger lots cannot create positive economics.  Preserve
            # the one-lot diagnostic without evaluating thousands of dominated
            # negative points.
            if full_sale_at_best<=0:
                frontier_limit=1
            evaluation_batches=(frontier_batch_grid(
                frontier_limit,daily_batches,
                int(cfg.get("price_frontier_max_evaluated_lots",160)),
            ) if _frontier_mode else range(1,frontier_limit+1))
            for batches in evaluation_batches:
                simulation=simulate_cycle(batches)
                if simulation is None:
                    break
                (batch_paths,batch_fractions,batch_turns,batch_prices,
                 batch_cost,modeled_daily_batches,exact_daily_cost,
                 batch_daily_sold_units,
                 batch_uncapped_repeated_sold_units,
                 batch_rolling_summary,
                 batch_service,batch_release)=simulation
                # The common stress is one no-fill funded lot. Historical
                # sequential cancellation losses already live in the paired
                # paths; importing their multi-cycle maximum here would count
                # them again and make the stress depend on realized fast days.
                rolling_stress_deposit=deposit
                batch_stress=(output*stock_mark(batch_cost/output,q.ask*.60,vendor,cfg)
                              -rolling_stress_deposit-batch_cost)
                batch_mean,batch_se,batch_spread=payoff_moments(batch_paths,batch_stress)
                robust_total=batches*(batch_mean-batch_se)*batch_turns
                # In joint-frontier mode this is the increment since the prior
                # evaluated strategic lot, not necessarily a one-batch step.
                marginal=robust_total-previous_total
                batch_cycle_scale=repeat_cycle_scale(
                    batch_turns,float(cfg.get("repeat_cycle_correlation",1.))
                )
                daily_sd_total=batches*batch_spread*batch_cycle_scale
                funding=batches*(batch_cost+deposit)
                locked_copper_hours=funding*batch_release["expected_occupancy"]
                pnl_per_ch=robust_total/max(locked_copper_hours,1e-9)
                marginal_copper_hours=locked_copper_hours-previous_copper_hours
                marginal_pnl_per_ch=(
                    marginal/marginal_copper_hours
                    if marginal_copper_hours>1e-9 else None
                )
                regret_entry = None
                if cfg.get("four_hour_regret_enabled", False) and robust_total > 0:
                    first_lag_h = (
                        float(batch_service["first_post_lag_hours"])
                        if batch_service and batch_service.get("first_post_lag_hours") is not None
                        else (0.75 if spec.strategy == "craft" else 0.35)
                    )
                    cast_sec = (
                        float(batch_service["cast_time_seconds"]) * batches
                        if batch_service and batch_service.get("cast_time_seconds") is not None
                        else (0.0 if spec.strategy != "craft" else 8.0 * batches)
                    )
                    regret_entry = evaluate_4h_regret_metrics(
                        tape,
                        item,
                        self.hour,
                        q.ask,
                        limit,
                        batch_cost / output,
                        batches * output,
                        cast_sec,
                        deposit / output,
                        horizon_hours=float(cfg.get("regret_horizon_hours", 4.0)),
                        first_post_lag_hours=first_lag_h,
                        staged=bool(cfg.get("four_hour_regret_staged_posting", True)),
                        rolling_reprice=bool(
                            _rolling_first_ask or cfg.get("four_hour_regret_rolling_reprice", True)
                        ),
                        faction_cut=float(cfg["faction_cut"]),
                        lookback_days=int(cfg.get("four_hour_regret_lookback_days", 14)),
                        unsold_salvage_copper=float(
                            vendor if cfg.get("four_hour_regret_unsold_vendor_salvage", False) else 0.0
                        ),
                    )
                frontier.append({
                    "batches":batches,
                    "lot_units":batches*output,
                    "fill_probability":float(np.mean(batch_fractions)),
                    "capital_turns_per_day":batch_turns,
                    "input_cost_per_batch":batch_cost,
                    "input_daily_batches_priced":modeled_daily_batches,
                    "funding":funding,
                    "daily_turnover":funding*batch_turns,
                    "expected_cash_release_hours":batch_release["expected"],
                    "mean_cash_release_hours":batch_release["mean"],
                    "cash_release_hours_p50":batch_release["p50"],
                    "cash_release_hours_p75":batch_release["p75"],
                    "locked_copper_hours":locked_copper_hours,
                    "robust_pnl_per_copper_hour":pnl_per_ch,
                    "marginal_copper_hours":marginal_copper_hours,
                    "marginal_robust_pnl_per_copper_hour":marginal_pnl_per_ch,
                    "robust_daily_total":robust_total,
                    "daily_sd_total":daily_sd_total,
                    "daily_model_sharpe_proxy":robust_total/max(daily_sd_total,1e-9),
                    "marginal_robust_daily_total":marginal,
                    "state_additional_reprice_deposit_cash":float(
                        batch_rolling_summary["additional_reprice_deposit_cash"]
                        if batch_rolling_summary else 0.
                    ),
                    **({
                        "craft_modeled_lag_hours":batch_service["modeled_lag_hours"],
                        "craft_weighted_post_lag_hours":batch_service["weighted_post_lag_hours"],
                    } if batch_service else {}),
                    **(regret_entry or {}),
                })
                current=(batches,batch_paths,batch_fractions,batch_turns,
                         batch_mean,batch_se,batch_spread,batch_prices,batch_cost,
                         modeled_daily_batches,exact_daily_cost,batch_stress,
                         batch_daily_sold_units,
                         batch_uncapped_repeated_sold_units,
                         batch_rolling_summary,
                         batch_service,batch_release,
                         locked_copper_hours,pnl_per_ch,marginal_pnl_per_ch)
                states.append(current)
                ordinary_hypotheses.append(ordinary_evidence_state(
                    batch_paths,batch_stress,batch_mean,batch_se
                ))
                if marginal<=0 and first_nonpositive is None:
                    first_nonpositive=batches
                previous_total=robust_total
                previous_copper_hours=locked_copper_hours
            global_index=global_capacity_index(frontier)
            if global_index is None:
                continue
            lot_state_minimum=min(
                (_ordinary_one_sided_probability(
                    state[4],state[5],len(state[1])
                ) for state in states),
                default=1.,
            )
            if _frontier_mode:
                raw_wallet = cfg.get("liquid_gold") or cfg.get("equity_gold")
                wallet_cap = (
                    float(raw_wallet) * 10000.0
                    if isinstance(raw_wallet, (int, float))
                    and not isinstance(raw_wallet, bool)
                    and math.isfinite(raw_wallet)
                    and raw_wallet > 0 else None
                )
                selected_indices=pareto_lot_indices(
                    frontier,
                    int(cfg.get("price_frontier_max_lot_states",12)),
                    wallet_cap=wallet_cap,
                )
            else:
                selected_indices=[global_index]
            compact_frontier=([frontier[index] for index in selected_indices]
                              if _frontier_mode else frontier)
            # Expose the common market budget, not a candidate's selected
            # demand. The allocator pools these caps across every recipe that
            # consumes the same ingredient.
            capacities={i:int(input_curves[i]["capacity"]) for i in spec.inputs}
            daily_input_caps=dict(capacities)
            repeat_correlation=float(cfg.get("repeat_cycle_correlation",1.))
            for selected_index in selected_indices:
                selected=states[selected_index]
                (state_batches,paths,fractions,turns,mean,se,spread,prices,cost,
                 priced_daily_batches,exact_daily_input_cost,stress,
                 selected_daily_sold_units,
                 selected_uncapped_repeated_sold_units,
                 selected_rolling_summary,
                 state_service,state_release,
                 state_locked_copper_hours,state_pnl_per_ch,
                 state_marginal_pnl_per_ch)=selected
                state_lag=(state_service["modeled_lag_hours"]
                           if state_service else 0)
                cutoff=(frontier[selected_index+1]["batches"]
                        if selected_index+1<len(frontier) else None)
                lot=state_batches*output
                cycle_scale=repeat_cycle_scale(turns,repeat_correlation)
                ratio=float(limit/q.ask)
                pricing_rule=(
                    "rolling_hourly_first_ask"
                    if _rolling_first_ask else
                    "confirmed_trade_anchor"
                    if _confirmed_trade_anchor else
                    "one_copper_undercut"
                    if limit==craft_limit else "relative_discount"
                )
                policy_suffix=(
                    ":roll1h" if _rolling_first_ask else
                    ":confirmed" if _confirmed_trade_anchor else ""
                )
                if state_lag:
                    lag_label=(f"{round(float(state_lag),2):g}"
                               if isinstance(state_lag,float)
                               else str(state_lag))
                    policy_suffix += f":lag{lag_label}h"
                mode_id=(f"{spec.strategy}:{item}:{spec.key or 0}:"
                         f"p{limit}:d{duration}:n{state_batches}{policy_suffix}")
                trial_id=(
                    f"p{limit}:d{duration}:roll1h:confirmed"
                    if _rolling_first_ask else
                    f"p{limit}:d{duration}:confirmed"
                    if _confirmed_trade_anchor else
                    f"p{limit}:d{duration}"
                )
                expected_sold_units=(
                    float(np.mean(list(selected_daily_sold_units.values())))
                    if selected_daily_sold_units else 0.
                )
                forecast={
                    **price,
                    "analog_days":len(paths),
                    "evaluated_lot_units":lot,
                    "forecast_se":se,
                    "median_confirmed_units_per_day":float(volume),
                    "cash_profit_if_sold":math.floor(
                        output*limit*(1-cfg["faction_cut"])
                    )-cost,
                    "entry_cost":cost,
                    "price_target":limit,
                    "listing_hours":duration,
                    "model":VERSION,
                    "mode_id":mode_id,
                    "ordinary_trial_id":trial_id,
                    "ordinary_lot_states_tested":len(states),
                    "ordinary_lot_state_min_p_tested":lot_state_minimum,
                    "indivisible_lot":bool(_frontier_mode),
                    "state_batches":state_batches,
                    "state_output_units":lot,
                    "state_total_funding":state_batches*(cost+deposit),
                    "state_daily_turnover":state_batches*(cost+deposit)*turns,
                    "pricing_rule":pricing_rule,
                    "confirmed_trade_anchor_target":(
                        limit if _confirmed_trade_anchor else None
                    ),
                    "confirmed_trade_support_hours":support_hours,
                    "recent_confirmed_trade_price_ceiling":confirmed_price_ceiling,
                    "absolute_confirmed_price_support_days":confirmed_support_days,
                    "absolute_confirmed_price_observed_days":confirmed_support_observed,
                    "absolute_confirmed_price_support_required_days":(
                        confirmed_support_required
                    ),
                    "current_target_has_confirmed_trade_support":bool(
                        confirmed_support_days>=confirmed_support_required
                    ),
                    "modeled_competing_ask":q.ask,
                    "price_ratio_to_competing_ask":ratio,
                    "price_discount_fraction":max(0.,1-ratio),
                    "undercut_gap_copper":q.ask-limit,
                    "execution_mode":(("continuous_hourly_rolling_first_ask"
                                       if _rolling_first_ask else "continuous")
                                      if continuous else "scheduled"),
                    "queue_multiple":queue_multiple,
                    "opening_queue_units":opening_queue_units(
                        tape,item,q,limit,queue_multiple,self.decision_time or q.ts,
                        lot if spec.strategy=="flip" else 0),
                    "opening_consumed_units":lot if spec.strategy=="flip" else 0,
                    "microstructure":output_microstructure,
                    "capital_turns_per_day":turns,
                    "capital_cycle_hours":horizon/turns,
                    "capital_release_quantile":float(
                        cfg.get("capital_release_quantile",.75)
                    ),
                    "expected_cash_release_hours":float(state_release["expected"]),
                    "mean_cash_release_hours":float(state_release["mean"]),
                    "cash_release_hours_p50":float(state_release["p50"]),
                    "cash_release_hours_p75":float(state_release["p75"]),
                    "unsold_carry_extra_hours":float(state_release["unsold_carry_extra"]),
                    "state_locked_copper_hours":float(state_locked_copper_hours),
                    "robust_pnl_per_copper_hour":float(state_pnl_per_ch),
                    "marginal_robust_pnl_per_copper_hour":(
                        float(state_marginal_pnl_per_ch)
                        if state_marginal_pnl_per_ch is not None else None
                    ),
                    "repeat_cycle_correlation":repeat_correlation,
                    "standard_output_daily_batch_capacity":standard_output_daily_batches,
                    "thin_lot_capacity_exception":thin_lot_capacity_exception,
                    "output_capacity_retained_units_per_day":float(retained_units),
                    "output_price_compatible_units_per_day":compatible_units,
                    "output_price_compatible_units_quantiles":{
                        "p25":float(np.quantile(daily_clear_units,.25)),
                        "p50":compatible_units,
                        "p75":float(np.quantile(daily_clear_units,.75)),
                    },
                    "output_capacity_ceiling_units_per_day":capacity_units,
                    "output_capacity_method":"causal marginal price-compatible flow frontier",
                    "output_market_sell_rate":float(sales[0]) if sales else None,
                    "output_market_units_per_day":float(sales[1]) if sales else None,
                    "output_daily_batch_capacity":output_daily_batches,
                    "input_daily_batch_capacity":input_batches,
                    "input_daily_batches_priced":priced_daily_batches,
                    "input_visible_batch_capacity":input_batches,
                    "input_capacity_method":(
                        "source-aware exact input-cost frontier"
                        if any(curve.get("source_kind")=="npc_vendor"
                               for curve in input_curves.values()) else
                        "visible ask-curve marginal-cost frontier"
                    ),
                    "input_curve_methods":{
                        i:input_curves[i]["method"] for i in spec.inputs
                    },
                    "vendor_input_sources":{
                        i:{
                            key:input_curves[i][key]
                            for key in (
                                "merchant","source","vendor_unit_cost_copper",
                                "vendor_pack_units","modeled_unit_cost_copper",
                                "manual_verification_required",
                            )
                        }
                        for i in spec.inputs
                        if input_curves[i].get("source_kind")=="npc_vendor"
                    },
                    # The portfolio allocator must pool every selected
                    # recipe on the same current ladder.  Per-recipe average
                    # prices alone let several outputs reuse its cheap prefix.
                    "input_curves":{
                        i:{
                            "method":input_curves[i]["method"],
                            "capacity":int(input_curves[i]["capacity"]),
                            "levels":[
                                [float(price),int(quantity)]
                                for price,quantity in input_curves[i]["levels"]
                            ],
                        }
                        for i in spec.inputs
                    },
                    "input_exact_daily_cost":exact_daily_input_cost,
                    "daily_sold_units_by_path":{
                        str(day):float(units)
                        for day,units in selected_daily_sold_units.items()
                    },
                    "uncapped_repeated_sold_units_by_path":{
                        str(day):float(units)
                        for day,units in selected_uncapped_repeated_sold_units.items()
                    },
                    "daily_compatible_clear_units_by_path":{
                        str(day):float(daily_clear_units_by_day[day])
                        for day,_ in windows
                    },
                    "daily_input_caps":daily_input_caps,
                    "daily_batch_capacity":min(output_daily_batches,priced_daily_batches),
                    "per_cycle_batch_capacity":state_batches,
                    "lot_size_frontier":compact_frontier,
                    "pareto_lot_state_count":len(selected_indices),
                    "marginal_capacity_cutoff_batches":cutoff,
                    "marginal_capacity_cutoff_method":(
                        "next evaluated strategic lot"
                        if _frontier_mode else "next integer lot"
                    ),
                    "first_nonpositive_marginal_batches":first_nonpositive,
                    "global_capacity_optimum_batches":frontier[global_index]["batches"],
                    "frontier_evaluated_batches":len(frontier),
                    "frontier_feasible_batch_ceiling":frontier_limit,
                    "lot_frontier_evaluation_method":(
                        "bounded strategic grid"
                        if _frontier_mode else "complete integer curve"
                    ),
                    "daily_mean_pnl":mean*turns,
                    "daily_robust_pnl":(mean-se)*turns,
                    "daily_pnl_sd":spread*cycle_scale,
                    "ex_ante_estimates":{
                        "mode_id":mode_id,
                        "pricing_rule":pricing_rule,
                        "listing_hours":duration,
                        "modeled_target_copper":int(limit),
                        "modeled_competing_ask_copper":float(q.ask),
                        "modeled_batches":int(state_batches),
                        "modeled_output_units":int(lot),
                        "modeled_entry_cost_copper":float(state_batches*cost),
                        "modeled_deposit_copper":float(state_batches*deposit),
                        "modeled_funding_copper":float(state_batches*(cost+deposit)),
                        "expected_fill_fraction":float(np.mean(fractions)),
                        "expected_sold_units":float(expected_sold_units),
                        "expected_fee_net_proceeds_copper":float(
                            state_release["mean_receipts"]
                        ),
                        "expected_mean_pnl_copper":float(state_batches*mean*turns),
                        "expected_robust_pnl_copper":float(
                            state_batches*(mean-se)*turns
                        ),
                        "craft_purchase_to_post_lag_hours":(
                            state_lag if state_lag else 0
                        ),
                        "craft_first_post_lag_hours":(
                            state_service["first_post_lag_hours"]
                            if state_service else 0.0
                        ),
                        "craft_weighted_post_lag_hours":(
                            state_service["weighted_post_lag_hours"]
                            if state_service else 0.0
                        ),
                        "craft_final_post_lag_hours":(
                            state_service["final_post_lag_hours"]
                            if state_service else 0.0
                        ),
                        "craft_cast_time_seconds":(
                            state_service["cast_time_seconds"]
                            if state_service else None
                        ),
                        "expected_cash_release_hours":float(
                            state_release["expected"]
                        ),
                        "mean_cash_release_hours":float(state_release["mean"]),
                        "expected_locked_copper_hours":float(
                            state_locked_copper_hours
                        ),
                        "robust_pnl_per_copper_hour":float(state_pnl_per_ch),
                        "capital_turns_per_day":float(turns),
                    },
                }
                if state_lag:
                    lag_openings,lag_drift,lag_effective=craft_openings_for(state_lag)
                    forecast.update(
                        craft_purchase_to_post_lag_hours=state_lag,
                        craft_first_post_lag_hours=state_service["first_post_lag_hours"],
                        craft_weighted_post_lag_hours=state_service["weighted_post_lag_hours"],
                        craft_final_post_lag_hours=state_service["final_post_lag_hours"],
                        craft_duration_hours=state_service["craft_duration_hours"],
                        craft_cast_time_seconds=state_service["cast_time_seconds"],
                        craft_cast_time_source=state_service["cast_time_source"],
                        craft_service_overhead_hours=state_service["overhead_hours"],
                        craft_service_overhead_source=state_service["overhead_source"],
                        craft_service_uncertainty_hours=state_service["uncertainty_hours"],
                        craft_list_while_crafting_assumed=state_service["list_while_crafting_assumed"],
                        craft_service_recipe_samples=state_service["recipe_sample_count"],
                        craft_service_global_samples=state_service["global_sample_count"],
                        craft_service_as_of=state_service["as_of"],
                        craft_funding_horizon_hours=horizon,
                        craft_purchase_to_post_lag_source="quantity-aware causal service lag",
                        craft_first_post_observed_days=len(lag_openings),
                        craft_first_post_missing_days=len(windows)-len(lag_openings),
                        craft_decision_quote_age_seconds=commitment_offset,
                        craft_effective_purchase_to_post_lag_hours_median=(
                            float(median(lag_effective)) if lag_effective else None
                        ),
                        craft_first_post_ask_change_p10=(
                            float(np.quantile(lag_drift, .10))
                            if lag_drift else None
                        ),
                        craft_first_post_ask_change_median=(
                            float(median(lag_drift)) if lag_drift else None
                        ),
                    )
                if cfg.get("four_hour_regret_enabled", False):
                    precomputed = frontier[selected_index]
                    if precomputed.get("expected_4h_regret_ratio") is not None:
                        for key in (
                            "regret_horizon_hours",
                            "expected_4h_regret_copper",
                            "expected_4h_regret_ratio",
                            "expected_4h_pnl_copper",
                            "expected_4h_fill_rate",
                            "regret_observations",
                        ):
                            if key in precomputed:
                                forecast[key] = precomputed[key]
                    else:
                        first_lag_h = (
                            float(state_service["first_post_lag_hours"])
                            if state_service and state_service.get("first_post_lag_hours") is not None
                            else (0.75 if spec.strategy == "craft" else 0.35)
                        )
                        cast_sec = (
                            float(state_service["cast_time_seconds"]) * state_batches
                            if state_service and state_service.get("cast_time_seconds") is not None
                            else (0.0 if spec.strategy != "craft" else 8.0 * state_batches)
                        )
                        regret_metrics = evaluate_4h_regret_metrics(
                            tape,
                            item,
                            self.hour,
                            q.ask,
                            limit,
                            cost / output,
                            lot,
                            cast_sec,
                            deposit / output,
                            horizon_hours=float(cfg.get("regret_horizon_hours", 4.0)),
                            first_post_lag_hours=first_lag_h,
                            staged=bool(cfg.get("four_hour_regret_staged_posting", True)),
                            rolling_reprice=bool(
                                _rolling_first_ask or cfg.get("four_hour_regret_rolling_reprice", True)
                            ),
                            faction_cut=float(cfg["faction_cut"]),
                            lookback_days=int(cfg.get("four_hour_regret_lookback_days", 14)),
                            unsold_salvage_copper=float(
                                vendor if cfg.get("four_hour_regret_unsold_vendor_salvage", False) else 0.0
                            ),
                        )
                        if regret_metrics is not None:
                            forecast.update(regret_metrics)
                if selected_rolling_summary:
                    paths_by_day=selected_rolling_summary["path_diagnostics"]
                    for day,diagnostics in paths_by_day.items():
                        if hasattr(diagnostics,"materialize"):
                            paths_by_day[day]=diagnostics.materialize()
                    sequential_exact=bool(
                        selected_rolling_summary["path_diagnostics"]
                        and all(
                            row.get("sequential_recycling_exact") is True
                            for row in selected_rolling_summary[
                                "path_diagnostics"
                            ].values()
                        )
                    )
                    forecast.update(
                        rolling_first_ask=True,
                        rolling_one_cycle_exact=bool(turns==1),
                        rolling_opening_cycle_exact=True,
                        rolling_production_eligible=bool(cfg.get(
                            "rolling_first_ask_production_enabled",True
                        )) and sequential_exact,
                        rolling_absolute_target_cap=bool(
                            _confirmed_trade_anchor
                        ),
                        rolling_sequential_recycling_exact=sequential_exact,
                        rolling_reprice_interval_hours=1,
                        rolling_repeat_cycles_modeled=bool(turns>1),
                        rolling_cancel_mail_latency_hours=max(
                            1.,float(cfg.get(
                                "rolling_cancel_mail_latency_hours",
                                cfg.get("settlement_hours",1),
                            )),
                        ),
                        rolling_sale_settlement_hours=max(
                            0.,float(cfg.get("settlement_hours",1))
                        ),
                        rolling_max_cycles_started=int(
                            selected_rolling_summary["max_cycles_started"]
                        ),
                        rolling_min_cycles_started=int(
                            selected_rolling_summary["min_cycles_started"]
                        ),
                        rolling_cycle_funding_exhausted_paths=int(
                            selected_rolling_summary[
                                "cycle_funding_exhausted_paths"
                            ]
                        ),
                        rolling_maximum_marginal_cycle_input_cost_copper=float(
                            selected_rolling_summary[
                                "maximum_marginal_cycle_input_cost"
                            ]
                        ),
                        rolling_input_capacity_binding=bool(
                            priced_daily_batches>=daily_input_batches
                        ),
                        rolling_reprice_causality=(
                            "prior observable hourly competitor ask; no "
                            "same-interval quote or trade lookahead"
                        ),
                        state_additional_reprice_deposit_cash=float(
                            selected_rolling_summary[
                                "additional_reprice_deposit_cash"
                            ]
                        ),
                        rolling_max_gross_posting_deposits_copper=float(
                            selected_rolling_summary[
                                "max_gross_posting_deposits"
                            ]
                        ),
                        rolling_mean_gross_posting_deposits_copper=float(
                            selected_rolling_summary[
                                "mean_gross_posting_deposits"
                            ]
                        ),
                        rolling_max_lost_deposits_copper=float(
                            selected_rolling_summary["max_lost_deposits"]
                        ),
                        rolling_mean_lost_deposits_copper=float(
                            selected_rolling_summary["mean_lost_deposits"]
                        ),
                        rolling_max_postings=int(
                            selected_rolling_summary["max_postings"]
                        ),
                        rolling_max_cancel_reposts=int(
                            selected_rolling_summary["max_cancellations"]
                        ),
                        rolling_max_expirations=int(
                            selected_rolling_summary["max_expirations"]
                        ),
                        rolling_lost_deposits_by_path={
                            str(day):float(row["lost_deposits"])
                            for day,row in selected_rolling_summary[
                                "path_diagnostics"
                            ].items()
                        },
                        rolling_gross_posting_deposits_by_path={
                            str(day):float(row["gross_posting_deposits"])
                            for day,row in selected_rolling_summary[
                                "path_diagnostics"
                            ].items()
                        },
                        rolling_native_compatibility_limits_by_path={
                            str(day):[int(value) for value in row["limits"]]
                            for day,row in selected_rolling_summary[
                                "path_diagnostics"
                            ].items()
                        },
                        rolling_live_equivalent_targets_by_path={
                            str(day):[
                                int(value) for value in
                                row["live_equivalent_limits"]
                            ]
                            for day,row in selected_rolling_summary[
                                "path_diagnostics"
                            ].items()
                        },
                        # Compact research trace for the post-allocation JIT
                        # input sidecar.  These fields are descriptive only:
                        # allocation and production P&L never read them.  The
                        # sidecar needs the exact serial timestamps and prior
                        # settled receipts, but exporting the full rolling
                        # state would needlessly bloat every candidate.
                        rolling_cycle_summaries_by_path={
                            str(day):[
                                {
                                    "cycle_index":int(cycle["cycle"]),
                                    "start_ts":float(cycle["start_ts"]),
                                    **({"first_post_ts":cycle.get("first_post_ts")}
                                       if craft_lag else {}),
                                    "completion_ts":(
                                        float(cycle["completion_ts"])
                                        if cycle["completion_ts"] is not None
                                        else None
                                    ),
                                    "settled_ts":(
                                        float(cycle["settled_ts"])
                                        if cycle["settled_ts"] is not None
                                        else None
                                    ),
                                    "sold_units":float(cycle["sold_units"]),
                                    "fee_net_receipts":float(
                                        cycle["fee_net_receipts"]
                                    ),
                                    "lost_deposits":float(
                                        cycle["lost_deposits"]
                                    ),
                                    "remaining_units":float(
                                        cycle["remaining_units"]
                                    ),
                                }
                                for cycle in row["cycle_summaries"]
                            ]
                            for day,row in selected_rolling_summary[
                                "path_diagnostics"
                            ].items()
                        },
                    )
                candidate_max_batches=1 if _frontier_mode else state_batches
                craft_minutes=.01
                if spec.strategy=="craft":
                    cast_seconds=(state_service["cast_time_seconds"] if state_service else
                                  cast_time_seconds_as_of(item,spec.key,self.operations,as_of)[0])
                    craft_minutes=cast_seconds/60
                c=Candidate(
                    f"{spec.strategy}:{item}:{spec.key or 0}",spec.strategy,
                    item,self.infos[item]["name"],spec.cluster,spec.key,output,
                    dict(spec.inputs),prices,capacities,cost,deposit,limit,
                    float(np.mean(fractions)),price["sigma"],len(paths),
                    candidate_max_batches,craft_minutes,False,[],
                    mean,mean-se,spread,stress,listing_hours=duration,
                    forecast=forecast,
                )
                predictions.append(Forecast(c,paths,stress))
        if _evidence is not None:
            _evidence.extend(ordinary_hypotheses)
        annotate_ordinary_trial(predictions, ordinary_hypotheses)
        if not predictions:
            self.exclusions[
                "capacity below one batch at observed depth or confirmed volume"
            ]+=1
        return predictions

    @cached_property
    def calendar(self):
        from .seasonality import fit_calendar
        return fit_calendar(self)

    @cached_property
    def spreads(self):
        from .crowding import SpreadIndex
        if self.spread_index is None:
            self.spread_index=SpreadIndex(self.tape,self.specs,self.cfg,self.infos)
        return self.spread_index

    @cached_property
    def crowding(self):
        from .crowding import CROWD, CrowdingFit, fit_crowding
        return fit_crowding(self,self.spreads) if CROWD in self.cfg["strategies"] else CrowdingFit()

    @cached_property
    def upstream(self):
        from .upstream import UPSTREAM, UpstreamFit
        return self.spreads.upstream.fit(self) if UPSTREAM in self.cfg["strategies"] else UpstreamFit()

    @cached_property
    def forecasts(self):
        from .forecast_workers import fit_ordinary
        specs = [spec for spec in self.specs if spec.strategy in self.cfg["strategies"]]
        ordinary = fit_ordinary(self, specs, self.forecast_workers)
        ordinary_discovery_control(ordinary,float(self.cfg.get("ordinary_forecast_fdr",.10)))
        combined=ordinary+self.calendar.forecasts+self.crowding.forecasts+self.upstream.forecasts
        for f in combined:
            if f.candidate.recipe is not None and f.candidate.strategy!="craft":
                cast_seconds,_=cast_time_seconds_as_of(
                    f.candidate.item,f.candidate.recipe,self.operations,
                    int(self.decision_time or self.hour*HOUR),
                )
                f.candidate.minutes=cast_seconds/60
            f.candidate.forecast.setdefault("microstructure",self.microstructure(f.candidate.item))
            sales=self.market_sales(f.candidate.item)
            if sales:
                f.candidate.forecast.update(market_sell_rate_7d=sales[0],market_units_per_day_7d=sales[1])
        return combined
