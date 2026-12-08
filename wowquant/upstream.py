"""Manufacture a direct input when a downstream recipe's quoted return crosses a threshold."""
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field, replace
from datetime import timedelta
from math import floor, log, sqrt
from statistics import mean, median, stdev

from .crowding import END, HOLD, LIST
from .forecasts import (Forecast, VERSION, observed_buy_bound, clear_events, comparable, lot_fills,
                        payoff_moments, stock_mark, unit_deposit)
from .model import Candidate
from .seasonality import local_hour, wall_hour

UPSTREAM = "upstream_craft"
DELAYS = (0, HOLD)
BENCHMARKS = {"upstream_post_now": 0, "upstream_post_tomorrow": HOLD,
              "upstream_margin_now": 0, "upstream_margin_tomorrow": HOLD}
MARGIN_BENCHMARKS = {"upstream_margin_now", "upstream_margin_tomorrow"}
WIDE = "already wide at visit"


@dataclass(frozen=True)
class Opening:
    hour: int
    spell: str          # downstream recipe that opened
    producer: str       # recipe used to manufacture its input
    roi: float
    kind: str = "fresh crossing"


@dataclass
class Basket:
    batches: int
    prices: dict
    capacities: dict
    cost: int           # per upstream recipe batch
    ask: int            # per manufactured unit


@dataclass
class Outcome:
    entry_ask: int
    post_ask: int
    end_ask: int
    fills: tuple
    fraction: float
    roi: float
    easy_execution_roi: float


@dataclass
class UpstreamFit:
    signals: list = field(default_factory=list)
    mechanical: list = field(default_factory=list)
    forecasts: list = field(default_factory=list)


def payoff(batches, output, cost, limit, end_ask, fills, vendor, deposit, cfg):
    """Economic copper per batch, including marked leftovers and forfeited deposits."""
    units = batches * output
    receipts = sum(floor(n * limit * (1 - cfg["faction_cut"])) for n in fills)
    unsold = units - sum(fills)
    exit_mark = stock_mark(cost / output, end_ask, vendor, cfg) - deposit
    return (receipts + unsold * exit_mark) / batches - cost


class UpstreamIndex:
    def __init__(self, spreads):
        self.spreads = spreads
        self.cfg, self.tape, self.infos = spreads.cfg, spreads.tape, spreads.infos
        self.recipes = spreads.recipes
        self.threshold = self.cfg.get("crowding_roi", .5)
        producers = defaultdict(list)
        for recipe in self.recipes.values():
            if recipe.item not in spreads.excluded_vendors and recipe.item not in recipe.inputs:
                producers[recipe.item].append(recipe)
        self.links = {
            parent.key: [recipe.key for i in parent.inputs for recipe in producers[i]
                         if parent.item != recipe.item and parent.item not in recipe.inputs]
            for parent in self.recipes.values()
        }
        self.openings = []
        self.by_route = defaultdict(list)
        self.crossing_hours = defaultdict(list)
        self.accepted_hours = defaultdict(list)
        self.pooled = set()
        last_parent, last_item = {}, {}
        for hour, spell, spread in spreads.crossings(self.threshold):
            self.crossing_hours[spell].append(hour)
            if hour - last_parent.get(spell, -10**9) < END:
                continue
            last_parent[spell] = hour
            self.accepted_hours[spell].append(hour)
            for key in sorted(self.links[spell]):
                event = Opening(hour, spell, key, spread.roi)
                self.openings.append(event)
                self.by_route[spell, key].append(event)
                item = self.recipes[key].item
                # Pool each manufactured item's exposure once per 32 hours.
                # Simultaneous parent signals arrive in descending spread order.
                if hour - last_item.get(item, -10**9) >= END:
                    self.pooled.add(event)
                    last_item[item] = hour
        self._baskets, self._outcomes, self._controls = {}, {}, {}
        self.episodes = {}
        for spell, children in self.links.items():
            if not children:
                continue
            previous = None
            for hour, point in sorted(spreads.panels[spell].items()):
                if point.roi < self.threshold:
                    continue
                if previous != hour - 1:
                    start = hour
                self.episodes[spell, hour] = start
                previous = hour

    def parent_signal(self, spell, hour):
        """Identify what a daily visitor could see even if the crossing was missed."""
        start = self.episodes.get((spell, hour))
        if start is None:
            return None
        accepted = self.accepted_hours[spell]
        pos = bisect_right(accepted, hour)
        if pos and accepted[pos-1] == start and hour-start < HOLD:
            return start, "fresh crossing"
        return hour, WIDE

    def basket(self, key, hour, batches=None, asof=None):
        cache_key = key, hour, batches, asof
        if cache_key not in self._baskets:
            self._baskets[cache_key] = self._price_basket(key, hour, batches, asof)
        return self._baskets[cache_key]

    def _price_basket(self, key, hour, requested, asof):
        recipe = self.recipes[key]
        # The upstream product and every one of its own inputs must be quoted together.
        if hour not in self.spreads.panels[key]:
            return None
        quote = self.tape.get(recipe.item, hour)
        if not quote.depth:
            return None
        stamp = quote.ts if asof is None else asof
        sales = self.spreads.prior_sale_volume(recipe.item, hour)
        # The matched-event replay evaluates this exact integer lot. Historical
        # sold units are an absolute ceiling, not a fixed participation share.
        allowance = floor(sales / recipe.output)
        batches = min(10, allowance)
        capacities, books = {}, {}
        for item, required in recipe.inputs.items():
            raw = self.tape.get(item, hour)
            bound = observed_buy_bound(self.tape, item, raw, self.cfg, stamp)
            if not bound:
                return None
            capacities[item] = bound[1]
            books[item] = raw, bound[0]
            batches = min(batches, bound[1] // required)
        if batches < 1 or (requested is not None and not 1 <= requested <= batches):
            return None
        batches = requested or batches
        prices = {}
        for item, (raw, full_price) in books.items():
            required = batches * recipe.inputs[item]
            prices[item] = observed_buy_bound(self.tape, item, raw, self.cfg, stamp, max_units=required)[0]
            if prices[item] < full_price:
                capacities[item] = required
        return Basket(batches, prices, capacities, sum(prices[i] * n for i, n in recipe.inputs.items()), quote.ask)

    def outcome(self, key, hour, batches, delay, queue_multiple=1.):
        cache_key = key, hour, batches, delay, queue_multiple
        if cache_key not in self._outcomes:
            self._outcomes[cache_key] = self._measure(
                key, hour, batches, delay, queue_multiple
            )
        return self._outcomes[cache_key]

    def _measure(self, key, hour, batches, delay, queue_multiple=1.):
        recipe = self.recipes[key]
        basket = self.basket(key, hour, batches)
        post_hour = hour + delay
        post = self.tape.get(recipe.item, post_hour)
        end = self.tape.get(recipe.item, post_hour + LIST)
        if not basket or not post or not post.ask or not post.depth or not end or not end.ask:
            return None
        intervals = [self.tape.get(recipe.item, h) for h in range(post_hour + 1, post_hour + LIST + 1)]
        if sum(q is not None and q.sure is not None for q in intervals) < 6:
            return None
        limit = max(1, post.ask - 1)
        units = batches * recipe.output
        fills = tuple(n for _, n in lot_fills(
            clear_events(self.tape, recipe.item, post_hour, limit, LIST,
                         queue_multiple=queue_multiple), units))
        vendor = self.infos[recipe.item].get("vendor") or 0
        deposit = unit_deposit(vendor, LIST, self.cfg)
        net = payoff(batches, recipe.output, basket.cost, limit, end.ask, fills, vendor, deposit, self.cfg)
        best_cost = self.spreads.panels[key][hour].basket
        first = clear_events(self.tape, recipe.item, post_hour, limit, LIST, queue_multiple=0)
        easy_fills = tuple(n for _, n in lot_fills(first, units))
        easy = payoff(batches, recipe.output, best_cost, limit, end.ask, easy_fills, vendor, deposit, self.cfg)
        return Outcome(basket.ask, post.ask, end.ask, fills, sum(fills) / units, net / basket.cost, easy / best_cost)

    def control(self, event, entry, batches, delay, queue_multiple=1.):
        key = event.spell, event.producer, entry, batches, delay, queue_multiple
        if key not in self._controls:
            self._controls[key] = self._match(
                event, entry, batches, delay, queue_multiple
            )
        return self._controls[key]

    def _match(self, event, entry, batches, delay, queue_multiple=1.):
        basket = self.basket(event.producer, entry, batches)
        if not basket:
            return None
        # Match on the product-to-materials price ratio at the actual lot size.
        # The fee and recipe yield cancel in the ratio between the two dates.
        local = local_hour(entry, self.spreads.zone)
        candidates = []
        crossings = self.crossing_hours[event.spell]
        for days in range(1, 15):
            quiet = wall_hour(local.date() - timedelta(days=days), local.hour, self.spreads.zone)
            if quiet is None or quiet + delay + LIST > entry:
                continue
            parent = self.spreads.panels[event.spell].get(quiet)
            prior = bisect_right(crossings, quiet)
            if not parent or parent.roi > self.threshold / 2 or (prior and quiet - crossings[prior - 1] < HOLD):
                continue
            other = self.basket(event.producer, quiet, batches)
            if other:
                distance = abs(log((other.ask / other.cost) / (basket.ask / basket.cost)))
                if distance <= log(1.15):
                    candidates.append((distance, days, quiet))
        for _, _, quiet in sorted(candidates):
            measured = self.outcome(
                event.producer, quiet, batches, delay, queue_multiple
            )
            if measured:
                return quiet, measured
        return None

    def examples_for_fit(self, event, entry, batches, delay, queue_multiple=1.):
        if event.kind == WIDE:
            # One earlier daily observation per uninterrupted high-spread episode.
            # Exclude the current episode, even when it lasted several days.
            local = local_hour(entry, self.spreads.zone)
            seen = {self.episodes[event.spell, entry]}
            previous = None
            for days in range(1, self.cfg.get("forecast_lookback_days", 21)+1):
                when = wall_hour(local.date()-timedelta(days=days), local.hour, self.spreads.zone)
                if when is None or when+delay+LIST>entry or (previous is not None and previous-when<END):
                    continue
                signal = self.parent_signal(event.spell, when)
                episode = self.episodes.get((event.spell, when))
                if not signal or signal[1] != WIDE or episode in seen:
                    continue
                measured = self.outcome(
                    event.producer, when, batches, delay, queue_multiple
                )
                quiet = self.control(
                    event, when, batches, delay, queue_multiple
                ) if measured else None
                if quiet:
                    seen.add(episode)
                    previous = when
                    yield when, measured, quiet[1]
            return
        age = entry - event.hour
        driver = self.spreads.opening_driver(event)
        for past in self.by_route[event.spell, event.producer]:
            when = past.hour + age
            if when + delay + LIST > entry:
                break
            if self.spreads.opening_driver(past) != driver or not self.spreads.open_at(past, when, self.threshold):
                continue
            measured = self.outcome(
                past.producer, when, batches, delay, queue_multiple
            )
            quiet = self.control(
                past, when, batches, delay, queue_multiple
            ) if measured else None
            if quiet:
                yield when, measured, quiet[1]

    def at_visit(self, hour):
        for spell, children in self.links.items():
            signal = self.parent_signal(spell, hour)
            if not signal:
                continue
            stamp, kind = signal
            for child in children:
                yield Opening(stamp, spell, child, self.spreads.panels[spell][stamp].roi, kind)

    def fit(self, session):
        result = UpstreamFit()
        for event in self.at_visit(session.hour):
            parent, recipe = self.recipes[event.spell], self.recipes[event.producer]
            basket = self.basket(recipe.key, session.hour, asof=session.decision_time)
            row = {"parent": parent.item, "parent_name": self.infos[parent.item]["name"],
                   "item": recipe.item, "name": self.infos[recipe.item]["name"], "trigger_hour": event.hour, "kind": event.kind,
                   "trigger_roi": self.spreads.panels[parent.key][session.hour].roi, "timings": {}}
            result.signals.append(row)
            if not basket:
                row["status"] = "insufficient ingredient depth or recorded sales of the intermediate"
                continue
            microstructure=session.microstructure(recipe.item)
            queue_multiple=max(1.,microstructure["queue_multiple_floor"])
            retained_batches=floor(
                basket.batches*microstructure["capacity_retention"]
            )
            if retained_batches<1:
                row["status"] = "capacity below one batch after flow-regime haircut"
                continue
            basket=self.basket(recipe.key,session.hour,retained_batches,
                               asof=session.decision_time)
            if not basket:
                row["status"] = "retained batch could not be repriced from observed ingredient depth"
                continue
            for delay in DELAYS:
                candidate = self.candidate(session, event, basket, delay)
                result.mechanical.append(candidate)
                matches = list(self.examples_for_fit(
                    event, session.hour, basket.batches, delay, queue_multiple
                ))
                evidence = {"matched": len(matches), "status": "too few completed matched openings"}
                row["timings"][str(delay)] = evidence
                if len(matches) < self.cfg.get("crowding_min_events", 5):
                    continue
                diffs = [trade.roi - quiet.roi for _, trade, quiet in matches]
                edge = mean(diffs) - stdev(diffs) / sqrt(len(diffs))
                evidence["paired_advantage_less_se"] = edge
                if edge <= 0:
                    evidence["status"] = "no net advantage over routine crafting after uncertainty"
                    continue
                forecast = self.forecast(session, candidate, matches, delay)
                result.forecasts.append(forecast)
                evidence.update(status="forecast available", daily_net_copper=forecast.candidate.robust_pnl)
        return result

    def candidate(self, session, event, basket, delay):
        parent, recipe = self.recipes[event.spell], self.recipes[event.producer]
        price = session.price_forecast(recipe.item)
        microstructure=session.microstructure(recipe.item)
        queue_multiple=max(1.,microstructure["queue_multiple_floor"])
        target = max(1, basket.ask - 1)
        deposit = unit_deposit(self.infos[recipe.item].get("vendor") or 0, LIST, self.cfg)
        forecast = {**price, "model": VERSION, "trigger_spell": parent.key, "trigger_output": parent.item,
                    "trigger_name": self.infos[parent.item]["name"], "trigger_inputs": dict(parent.inputs),
                    "trigger_yield": parent.output, "trigger_hour": event.hour, "trigger_kind": event.kind,
                    "trigger_roi": self.spreads.panels[parent.key][session.hour].roi,
                    "entry_hour": session.hour, "post_delay_hours": delay, "listing_hours": LIST,
                    "holding_days": max(1, (delay + LIST) / 24), "entry_cost": basket.cost,
                    "evaluated_lot_units": basket.batches * recipe.output, "analog_days": 0,
                    "exit_rule": "next_ask" if delay else "fixed", "price_target": target,
                    "cash_profit_if_sold": floor(target * recipe.output * (1-self.cfg["faction_cut"])) - basket.cost,
                    "microstructure":microstructure,"queue_multiple":queue_multiple}
        if delay:
            forecast["scheduled_post_hour"] = session.hour + delay
        return Candidate(f"{UPSTREAM}:{parent.key}:{recipe.key}", UPSTREAM, recipe.item,
                         self.infos[recipe.item]["name"], recipe.cluster, recipe.key, recipe.output,
                         dict(recipe.inputs), basket.prices, basket.capacities, basket.cost, deposit * recipe.output,
                         target, 0, price["sigma"], 0, basket.batches, .05, False, [], listing_hours=LIST, forecast=forecast)

    def forecast(self, session, candidate, matches, delay):
        c = candidate
        ask, batches = c.forecast["ask"], c.max_batches
        vendor = self.infos[c.item].get("vendor") or 0
        deposit = c.deposit / c.output
        days = c.forecast["holding_days"]
        paths, residuals = {}, {}
        fill = mean(trade.fraction for _, trade, _ in matches)
        moves = []
        for when, trade, _ in matches:
            move = trade.post_ask / trade.entry_ask
            moves.append(move)
            limit = max(1, floor(ask * move) - 1)
            end_ask = ask * trade.end_ask / trade.entry_ask
            paths[when] = payoff(batches, c.output, c.cost, limit, end_ask, trade.fills, vendor, deposit, self.cfg)
            unsold = stock_mark(c.cost / c.output, end_ask, vendor, self.cfg) - deposit
            residuals[when] = c.output * (trade.fraction - fill) * (limit * (1-self.cfg["faction_cut"]) - unsold) / sqrt(days)
        stress = c.output * stock_mark(c.cost / c.output, ask * .6, vendor, self.cfg) - c.deposit - c.cost
        average, se, sd = payoff_moments(paths, stress)
        target = max(1, floor(ask * median(moves)) - 1)
        info = {**c.forecast, "price_target": target, "trade_robust_pnl": average - se, "forecast_se": se / days,
                "analog_days": len(matches), "cash_profit_if_sold": floor(c.output * target * (1-self.cfg["faction_cut"])) - c.cost}
        if delay:
            info["next_ask"] = ask * median(moves)
        fitted = replace(c, forecast=info, target=target, fill_probability=fill, history_n=len(matches),
                         mean_pnl=average / days, robust_pnl=(average - se) / days,
                         pnl_sd=max(sd / days, ask * c.output * c.sigma), stress_pnl=stress)
        # Co-movement with other holdings is dated to the same historical day.
        prices = {d: c.output * ask * max(-.8, min(1, self.tape.price(c.item, d+24).ask / self.tape.price(c.item, d).ask - 1))
                  for d in session.days if comparable(self.tape, c.item, d)}
        center = mean(residuals.values())
        return Forecast(fitted, prices, stress, {d: v - center for d, v in residuals.items()})

    def study_row(self, event, at):
        parent, recipe = self.recipes[event.spell], self.recipes[event.producer]
        row = {"hour": event.hour, "parent": parent.item, "parent_spell": parent.key,
               "intermediate": recipe.item, "recipe": recipe.key, "parent_units": parent.inputs[recipe.item],
               "spread": event.roi, "driver": self.spreads.opening_driver(event), "pooled": event in self.pooled,
               "timings": {}}
        basket = self.basket(recipe.key, event.hour)
        if not basket:
            return row
        row.update(batches=basket.batches, units=basket.batches * recipe.output, batch_cost=basket.cost,
                   entry_ask=basket.ask, ingredient_prices=basket.prices,
                   spot_profit=floor(max(1, basket.ask-1)*recipe.output*(1-self.cfg["faction_cut"]))-basket.cost)
        for delay in DELAYS:
            if event.hour + delay + LIST > at:
                continue
            actual = self.outcome(recipe.key, event.hour, basket.batches, delay)
            if not actual:
                continue
            detail = {"roi": actual.roi, "easy_execution_roi": actual.easy_execution_roi,
                      "sold": sum(actual.fills), "fill_fraction": actual.fraction,
                      "sale_limit": max(1, actual.post_ask - 1), "end_ask": actual.end_ask}
            quiet = self.control(event, event.hour, basket.batches, delay)
            if quiet:
                detail.update(control_hour=quiet[0], control_roi=quiet[1].roi, excess=actual.roi - quiet[1].roi,
                              control_fill=quiet[1].fraction)
            row["timings"][str(delay)] = detail
        return row

    def case_quote(self, parent, recipe, hour, asof, decision_time=None):
        panel = self.spreads.panels[parent.key].get(hour)
        upstream = self.spreads.panels[recipe.key].get(hour)
        if not panel or not upstream:
            return None
        ask = self.tape.get(recipe.item, hour).ask
        price = max(1, ask - 1)
        state = self.parent_signal(parent.key, hour)
        quote = {"hour": hour, "snapshot_ts": self.tape.get(recipe.item,hour).ts, "downstream_return": panel.roi,
                 "trigger_kind": state[1] if state else "below threshold", "intermediate_ask": ask,
                 "limit": price, "inputs": {i: self.tape.get(i, hour).ask for i in recipe.inputs},
                 "quoted_cost": upstream.basket,
                 "quoted_net_if_sold": floor(price * recipe.output * (1 - self.cfg["faction_cut"])) - upstream.basket,
                 "timings": {}}
        basket = self.basket(recipe.key, hour, asof=decision_time)
        if basket:
            quote.update(batches=basket.batches, batch_cost=basket.cost)
            costs = [self.tape.sweep(i, self.tape.get(i,hour), n*basket.batches, decision_time) for i,n in recipe.inputs.items()]
            if all(v is not None for v in costs):
                quote["visible_lot_cost"] = sum(costs)
                quote["visible_lot_net_if_sold"] = floor(price*recipe.output*basket.batches*(1-self.cfg["faction_cut"]))-sum(costs)
            for delay in DELAYS:
                actual = self.outcome(recipe.key, hour, basket.batches, delay) if hour + delay + LIST <= asof else None
                if actual:
                    quote["timings"][str(delay)] = {"roi": actual.roi, "sold": sum(actual.fills)}
        return quote

    def report_data(self, at, decision_time=None):
        rows = [self.study_row(e, at) for e in self.openings if e.hour <= at]
        pooled = [r for r in rows if r["pooled"]]
        cases = []
        yesterday = local_hour(at, self.spreads.zone).date() - timedelta(days=1)
        for key, children in self.links.items():
            parent = self.recipes[key]
            if parent.item != 3484:
                continue
            hours = [h for h in self.spreads.panels[key] if h <= at and local_hour(h, self.spreads.zone).date() == yesterday]
            peak = max(hours, key=lambda h: (self.spreads.panels[key][h].roi, -h)) if hours else None
            for child in children:
                recipe = self.recipes[child]
                cases.append({"parent": self.infos[parent.item]["name"], "name": self.infos[recipe.item]["name"],
                              "parent_units": parent.inputs[recipe.item], "yield": recipe.output, "item": recipe.item,
                              "materials": [{"item": i, "name": self.infos.get(i, {}).get("name", str(i)), "units": n}
                                            for i, n in recipe.inputs.items()],
                              "latest": self.case_quote(parent, recipe, at, at, decision_time),
                              "previous_peak": self.case_quote(parent, recipe, peak, at) if peak is not None else None,
                              "summary": summarize([r for r in rows if r["parent_spell"] == key and r["recipe"] == child])})
        return {"hour": at, "timezone": self.cfg["timezone"], "model": VERSION, "house": self.cfg.get("house"),
                "threshold": self.threshold, "known_links": sum(map(len, self.links.values())),
                "intermediates": len({self.recipes[k].item for keys in self.links.values() for k in keys}),
                "route_openings": len(rows), "first_hour": min((r["hour"] for r in rows), default=None),
                "pooled": summarize(pooled),
                "positive_conversion": summarize([r for r in pooled if r.get("spot_profit",0)>0]),
                "cases": sorted(cases, key=lambda r: (r["item"] != 3575, r["item"])),
                "events": rows}


def summarize(rows):
    result = {"openings": len(rows), "timings": {}}
    for delay in DELAYS:
        trades = [r["timings"][str(delay)] for r in rows if str(delay) in r["timings"]]
        pairs = [t for t in trades if "excess" in t]
        stats = {"trades": len(trades), "pairs": len(pairs)}
        if trades:
            stats.update(mean_roi=mean(t["roi"] for t in trades), median_roi=median(t["roi"] for t in trades),
                         easy_execution_median=median(t["easy_execution_roi"] for t in trades),
                         profitable=mean(t["roi"] > 0 for t in trades), mean_fill=mean(t["fill_fraction"] for t in trades))
        if pairs:
            stats.update(mean_excess=mean(t["excess"] for t in pairs), median_excess=median(t["excess"] for t in pairs),
                         median_paired_roi=median(t["roi"] for t in pairs), median_quiet_roi=median(t["control_roi"] for t in pairs),
                         mean_fill_difference=mean(t["fill_fraction"] - t["control_fill"] for t in pairs))
        result["timings"][str(delay)] = stats
    both = [r["timings"]["24"]["roi"] - r["timings"]["0"]["roi"] for r in rows if len(r["timings"]) == 2]
    result["both_timings"] = len(both)
    if both:
        result["median_delay_advantage"] = median(both)
    return result
