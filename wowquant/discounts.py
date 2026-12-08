"""Buy a complete cheap book prefix and relist below the next visible ask."""
import math
from statistics import mean, median

from .forecasts import (DURATIONS, VERSION, Forecast, clear_events, lot_receipts,
                        opening_queue_units, payoff_moments, stock_mark,
                        unit_deposit)
from .model import Candidate
from .tape import HOUR


# Kept as a compatibility export for older report consumers.  Production no
# longer requires a fixed gap: fees, the exact cumulative entry cost and the
# replayed exit distribution decide whether a prefix is actionable.
MIN_TIER_RATIO = 1.0


def _visible_levels(tape, item, opening, asof):
    """Return a point-in-time price ladder, or the conservative depth5 pair."""
    for seen, levels in reversed(tape.levels.get((item, opening.ts), ())):
        if seen > asof or not levels or levels[0][0] != opening.ask:
            continue
        clean = [(int(level[0]), int(level[1])) for level in levels
                 if len(level) >= 2 and int(level[0]) > 0 and int(level[1]) > 0]
        if len(clean) >= 2 and all(a[0] < b[0] for a, b in zip(clean, clean[1:])):
            return clean, "complete visible ask ladder"
        break
    if (opening.second and opening.second > opening.ask*1.05
            and opening.depth > 0):
        # The provider's second ask and depth5 aggregate are enough to price a
        # complete cheapest prefix only when the second price lies outside the
        # five-percent band. Otherwise depth5 mixes unknown prices and cannot
        # support an exact entry cost. The second quantity is only a sentinel;
        # it is never bought without a third observed tier.
        return [(opening.ask, opening.depth),
                (opening.second, max(1, opening.listed-opening.depth))], "depth5 floor tier"
    return [], None


def tier_frontier_terms(tape, item, hour, cfg, asof=None):
    """Enumerate fee-positive complete prefixes of the observed ask ladder.

    Every prefix consumes all visible units through its last included price.
    Its exit sits one copper below the next remaining ask, bounded by the lower
    quartile of recent observed trade prices.  This replaces the old 12% gap,
    100-unit and one-percent-of-listings rules with exact marginal economics.
    """
    opening = tape.get(item, hour)
    if not opening or not opening.ask:
        return []
    decision_time = opening.ts if asof is None else asof
    levels, method = _visible_levels(tape, item, opening, decision_time)
    if len(levels) < 2:
        return []
    paid = []
    for h in range(hour-23, hour+1):
        q, previous = tape.get(item, h), tape.get(item, h-1)
        if q and previous and 0 < q.ts-previous.ts <= 1.5*HOUR and q.sure and q.low_trade:
            paid.append(q.low_trade)
    if len(paid) < 8:
        return []
    price_support = sorted(paid)[(len(paid)-1)//4]
    units = cost = 0
    frontier = []
    for index, (entry_price, quantity) in enumerate(levels[:-1]):
        units += quantity
        cost += entry_price*quantity
        next_ask = levels[index+1][0]
        target = min(next_ask, price_support)-1
        full_receipt = math.floor(units*target*(1-cfg["faction_cut"]))
        if target > 0 and full_receipt > cost:
            frontier.append({"opening":opening, "lot":units, "cost":cost,
                             "entry_ceiling":entry_price, "target":target,
                             "next_ask":next_ask, "full_receipt":full_receipt,
                             "price_support":price_support, "paid_hours":len(paid),
                             "entry_curve_method":method,
                             "included_price_levels":index+1})
    return frontier


def tier_terms(tape, item, hour, cfg):
    """Backward-compatible best-prefix summary used by diagnostics/tests."""
    frontier = tier_frontier_terms(tape, item, hour, cfg)
    if not frontier:
        return None
    row = max(frontier, key=lambda term:term["full_receipt"]-term["cost"])
    return (row["opening"], row["target"], row["full_receipt"],
            row["price_support"], row["paid_hours"])


def discounted_tier(session, spec):
    item, tape, cfg, hour = spec.item, session.tape, session.cfg, session.hour
    sales = session.market_sales(item)
    if not sales:
        return []
    opportunities = tier_frontier_terms(
        tape,item,hour,cfg,session.decision_time or tape.get(item,hour).ts
    )
    if not opportunities:
        return []
    opening = opportunities[0]["opening"]
    microstructure = session.microstructure(item)
    capacity_retention = microstructure["capacity_retention"]
    queue_multiple = max(1., microstructure["queue_multiple_floor"])
    if (session.decision_time or opening.ts) < spec.first_seen:
        return []
    days = session.past_windows(item)
    if len(days) < cfg.get("forecast_min_days", 5):
        return []
    volume = median(n for _, n in days)
    absolute_capacity = min(volume, sales[1])*capacity_retention
    info = session.infos[item]
    vendor = info.get("vendor") or 0
    price = session.price_forecast(item)
    prior = []
    for day, _ in days:
        earlier = tier_frontier_terms(tape,item,day,cfg)
        if earlier:
            prior.append((day,max(earlier,key=lambda row:row["full_receipt"]-row["cost"])))
    variants = []
    for opportunity in opportunities:
        lot, cost = opportunity["lot"], opportunity["cost"]
        target, full_receipt = opportunity["target"], opportunity["full_receipt"]
        if lot > absolute_capacity:
            continue
        for duration in DURATIONS:
            deposit = unit_deposit(vendor, duration, cfg)
            stress = (lot*stock_mark(cost/lot,opening.ask*.60,vendor,cfg)
                      -lot*deposit-cost)
            paths, fractions, no_fill_paths = {}, [], []
            for day, _ in days:
                start, ending = tape.get(item,day), tape.price(item,day+24)
                events = clear_events(tape, item, day, target, duration,
                                      queue_multiple=queue_multiple,
                                      consumed_units=lot,
                                      future_competition_multiple=1.)
                sold, receipt = lot_receipts(events, lot, target, cfg["faction_cut"])
                mark=stock_mark(cost/lot,opening.ask*ending.ask/start.ask,vendor,cfg)
                paths[day] = receipt+(lot-sold)*(mark-deposit)-cost
                no_fill_paths.append(lot*(mark-deposit)-cost)
                fractions.append(sold/lot)
            no_fill=mean(no_fill_paths)
            # The seven-day resolved-listing rate supplies a conservative
            # independent mixture weight, not a fixed eligibility threshold.
            market_pnl = sales[0]*(full_receipt-cost)+(1-sales[0])*no_fill
            if market_pnl <= 0:
                continue
            expected, se, sd = payoff_moments(paths, stress)
            price_fill = mean(fractions)
            retention = min(1., sales[0]/price_fill) if price_fill else 1.
            retention = min(retention, capacity_retention)
            # Mix the empirical distribution with an all-unsold outcome. This
            # preserves the whole prefix's downside when demand is intermittent.
            sd = math.sqrt(retention*sd**2 + retention*(1-retention)*(expected-no_fill)**2)
            expected = no_fill + retention*(expected-no_fill)
            prior_pnl = []
            for day, earlier in prior:
                quote, then_target = earlier["opening"], earlier["target"]
                then_lot, then_cost = earlier["lot"], earlier["cost"]
                events = clear_events(tape, item, day, then_target, duration,
                                      queue_multiple=queue_multiple,
                                      consumed_units=then_lot,
                                      future_competition_multiple=1.)
                sold, receipt = lot_receipts(events, then_lot, then_target, cfg["faction_cut"])
                ending=tape.price(item,day+24)
                mark=stock_mark(then_cost/then_lot,ending.ask,vendor,cfg)
                prior_pnl.append(receipt+(then_lot-sold)*(mark-deposit)-then_cost)
            forecast = {**price, "signal":"discounted book prefix",
                        "second_ask":opportunity["next_ask"],
                        "trade_price_quartile":opportunity["price_support"],
                        "trade_price_hours":opportunity["paid_hours"],
                        "price_supported_sale_fraction":price_fill,
                        "prior_price_signals":len(prior_pnl), "prior_price_signal_wins":sum(p>0 for p in prior_pnl),
                        "prior_price_signal_net":sum(prior_pnl),
                        "evaluated_lot_units":lot, "analog_days":len(days), "entry_cost":cost,
                        "entry_average_price":cost/lot,
                        "entry_price_ceiling":opportunity["entry_ceiling"],
                        "entry_curve_method":opportunity["entry_curve_method"],
                        "included_price_levels":opportunity["included_price_levels"],
                        "discount_prefix_frontier_points":len(opportunities),
                        "capacity_method":"exact discounted book-prefix replay",
                        "absolute_capacity_units":absolute_capacity,
                        "price_target":target, "listing_hours":duration, "market_rate_pnl":market_pnl,
                        "cash_profit_if_sold":full_receipt-cost,
                        "mean_no_fill_mark_pnl":no_fill,
                        "vendor_exit_on_expiry":False,
                        "median_confirmed_units_per_day":volume, "forecast_se":se, "model":VERSION,
                        "microstructure":microstructure, "queue_multiple":queue_multiple,
                        "capacity_retention":capacity_retention,
                        "opening_consumed_units":lot,
                        "opening_queue_units":opening_queue_units(
                            tape,item,opening,target,queue_multiple,
                            session.decision_time or opening.ts,lot)}
            key=(f"flip:{item}:undercut:{lot}:"
                 f"{opportunity['entry_ceiling']}")
            candidate = Candidate(key, "flip", item, info["name"], spec.cluster,
                                  None, lot, {item:lot},
                                  {item:opportunity["entry_ceiling"]}, {item:lot}, cost,
                                  lot*deposit, target, retention*price_fill, price["sigma"], len(days),
                                  1, lot*.01, False, [], expected, expected-se, sd, stress, duration, forecast)
            variants.append(Forecast(candidate, paths, stress, fill_retention=retention))
    return variants
