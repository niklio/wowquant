"""Conservative daily-horizon model. All money is copper internally.

The scenario model is a prior, not an execution backtest. Cold-start fill and
volatility assumptions are deliberately explicit. No historical performance is
inferred from the feed's overlapping 7/14/30-day summary statistics.
"""
import json
import math
import time
from itertools import product
from datetime import datetime
from zoneinfo import ZoneInfo
from dataclasses import dataclass, asdict
from collections import defaultdict
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp, minimize
from .regret import portfolio_regret_summary
from .store import market, item_map, saved, table_get

def vals(t):
    return list((t or {}).values())

def safe_normal(p):
    v = [p.get(k, 0) for k in ("normal_7d", "normal_30d") if p.get(k, 0) > 0]
    return min(v) if v else p.get("min_buyout", 0)

def group(item, info, recipe=None):
    name = info.get("name", "").lower()
    if recipe and recipe.get("prof") == "Blacksmithing":
        return "metals-and-blacksmithing"
    if recipe and recipe.get("prof") == "Cooking":
        return "food-and-cooking"
    if recipe and recipe.get("prof") == "First Aid":
        return "cloth-and-bandages"
    if recipe and recipe.get("prof") == "Alchemy":
        return "herbs-and-alchemy"
    if info.get("class") == 7:
        sub = info.get("subclass")
        return {5: "cloth-and-bandages", 6: "leather", 7: "metals-and-blacksmithing",
                8: "food-and-cooking", 9: "herbs-and-alchemy", 12: "enchanting"}.get(sub, "other-materials")
    if any(s in name for s in ("sharpening stone", "weightstone", "grinding stone")):
        return "metals-and-blacksmithing"
    if info.get("class") == 0:
        return {1: "herbs-and-alchemy", 2: "herbs-and-alchemy", 3: "herbs-and-alchemy",
                5: "food-and-cooking", 7: "cloth-and-bandages"}.get(info.get("subclass"), "other-consumables")
    return {2: "equipment", 4: "equipment", 9: "recipes"}.get(info.get("class"), "other")

def depth_book(db, cfg, item, now):
    rows = db.execute("SELECT * FROM depth WHERE house=? AND item=? AND ts<=? AND observed_at<=? ORDER BY ts DESC LIMIT 5",
                      (cfg["house"], item, now, now))
    for r in rows:
        b = json.loads(r["payload"])
        if r["complete"] and not b.get("variant") and now - r["ts"] <= cfg["max_depth_age_minutes"] * 60:
            return b
    return None

def book_cost(book, qty):
    """Exact visible ask sweep, excluding own quantities; missing depth is failure."""
    remain, cost, worst = qty, 0.0, 0.0
    tiers = sorted(vals(book.get("tiers")), key=lambda t: t.get("price", math.inf))
    for t in tiers:
        if t.get("price", 0) <= 0 or t.get("bidOnly"):
            continue
        available = max(0, t.get("qty", 0) - t.get("own", 0))
        take = min(remain, available)
        if take > 0:
            cost += take * t["price"]
            worst = t["price"]
            remain -= take
        if remain <= 0:
            return cost, worst
    return None

def price_bound(p, cfg):
    """A100 bounds average cost at quantities <=100 on a sorted ask curve.

    This is only a stale-snapshot bound, never a fresh execution quote. Missing
    A100 permits <=20 at A20, otherwise only 1 at the displayed minimum.
    """
    low, supply = p.get("min_buyout", 0), p.get("quantity", 0)
    if low <= 0 or supply < 1:
        return None
    a20, a100 = p.get("buy_avg_20", 0), p.get("buy_avg_100", 0)
    if (a20 > 0 and a20 < low * .995) or (a100 > 0 and a100 < max(low, a20) * .995):
        return None
    size, price = (100, a100) if a100 > 0 and supply >= 100 else ((20, a20) if a20 > 0 and supply >= 20 else (1, low))
    cap = min(size, math.floor(supply * cfg["max_input_market_share"]))
    if cap < 1:
        return None
    return price * (1 + cfg["buy_buffer"]), cap

def historical(db, cfg, items, now):
    from .history import closing_panel, signal_pairs, signal_diagnostics, fit_beta
    wanted = set(items)
    series = closing_panel(db, cfg, wanted, now)
    returns, stats = {}, {}
    for item in wanted:
        rows = series.get(item, [])
        ret = {}
        for a, b in zip(rows, rows[1:]):
            if b['day'] - a['day'] != 1:
                continue
            ret[b['day']] = b['price'] / a['price'] - 1
        r = np.array(list(ret.values()))
        n = len(r)
        # Tail risk is additionally covered by an explicit common-crash scenario.
        sample_var = float(np.var(np.clip(r, -.8, 1), ddof=1)) if n >= 2 else cfg["cold_start_daily_volatility"] ** 2
        w = n / (n + cfg["mean_return_shrinkage_observations"])
        sigma = math.sqrt(max(cfg["minimum_daily_volatility"] ** 2,
                              w * sample_var + (1 - w) * cfg["cold_start_daily_volatility"] ** 2))
        pairs = signal_pairs(rows)
        diag = signal_diagnostics(pairs, cfg)
        # Validation is a causal quoted-price diagnostic, not proof of trade alpha.
        beta = fit_beta(pairs) if diag['validated'] else 0.0
        trailing = []
        for i, row in enumerate(rows):
            if i and row['day'] != rows[i-1]['day']+1:
                trailing = []
            trailing.append(row['price'])
        stats[item] = {"n": n, "sigma": sigma, "sample_sigma": math.sqrt(sample_var) if n>=2 else None,
                       "data_weight": w, "reversion_beta": beta,
                       "signal_validated": diag['validated'], "signal_diagnostics": diag,
                       "first_day": rows[0]['day'] if rows else None,
                       "latest_day": rows[-1]['day'] if rows else None,
                       "reference_closes": trailing[-29:],
                       "sources": sorted({r['source'] for r in rows})}
        returns[item] = ret
    return returns, stats

def correlation(ids, clusters, returns):
    n = len(ids)
    corr = np.eye(n)
    for i in range(n):
        for j in range(i):
            prior = .65 if clusters[i] == clusters[j] else .25
            if ids[i] == ids[j]:
                corr[i, j] = corr[j, i] = 1
                continue
            shared = sorted(set(returns.get(ids[i], {})) & set(returns.get(ids[j], {})))
            weight, sample = 0., prior
            if len(shared) >= 10:
                a = [returns[ids[i]][d] for d in shared]
                b = [returns[ids[j]][d] for d in shared]
                if np.std(a) > 1e-9 and np.std(b) > 1e-9:
                    sample = np.corrcoef(np.clip(a, -.8, 1), np.clip(b, -.8, 1))[0, 1]
                    weight = len(shared) / (len(shared) + 60)
            corr[i, j] = corr[j, i] = weight * sample + (1 - weight) * prior
    # Pairwise missingness can make a correlation matrix indefinite.
    eig, vectors = np.linalg.eigh(corr)
    corr = (vectors * np.maximum(eig, 1e-8)) @ vectors.T
    scale = np.sqrt(np.diag(corr))
    return corr / np.outer(scale, scale)

def inventory(db, cfg, prices, infos, now):
    from .character_identity import is_known_recipe, resolve_character_identities, resolve_inventory_entry
    from .quest_items import protected_items

    a = saved(db)
    protected = protected_items(db, cfg)
    holdings = defaultdict(lambda: {"qty": 0, "places": {}, "oldest": now})
    warnings = []
    res = resolve_character_identities(cfg, a)
    _, inv = resolve_inventory_entry(a, cfg, now)
    if inv is not None:
        for place, content in inv.get("places", {}).items():
            ts = inv.get("at", {}).get(place, 0)
            for key, qty in content.items():
                item = int(key)
                info = infos.get(item, {})
                if item in protected or info.get("bind_type") in (1, 4) or info.get("class") == 12:
                    continue
                if not info or item not in prices:
                    continue
                h = holdings[item]
                h["qty"] += qty
                h["places"][place] = h["places"].get(place, 0) + qty
                h["oldest"] = min(h["oldest"], ts)
    out = []
    short_names = res.short_names if res.valid else ()
    for item, h in holdings.items():
        p, info = prices[item], infos[item]
        # Indicative exit mark; vendor liquidation is an accessible floor for tradable items.
        mark = max(info.get("vendor", 0), min(p["min_buyout"], safe_normal(p)) * (1 - cfg["faction_cut"]) * .8)
        known_recipe = next((r for r in a.get("crafts",{}).get(str(item),{}).values()
                             if is_known_recipe(r, short_names)), None)
        out.append(dict(h, item=item, name=info["name"], cluster=group(item, info, known_recipe), mark=mark,
                        value=mark * h["qty"], stale=now-h["oldest"] > cfg["max_personal_age_hours"] * 3600))
    if any(h["stale"] for h in out):
        warnings.append("Some inventory observations are stale. Refresh bags, mailbox, and My Auctions.")
    warnings.append("Bag/bank binding and off-snapshot movements may be incomplete; inventory marks are estimates, not a reconciled NAV.")
    return out, warnings

@dataclass
class Candidate:
    key: str
    strategy: str
    item: int
    name: str
    cluster: str
    recipe: str | None
    output: int
    inputs: dict
    input_prices: dict
    input_caps: dict
    cost: float
    deposit: float
    target: float
    fill_probability: float
    sigma: float
    history_n: int
    max_batches: int
    minutes: float
    live_depth: bool
    blockers: list
    mean_pnl: float = 0
    robust_pnl: float = 0
    pnl_sd: float = 0
    stress_pnl: float = 0
    listing_hours: int = 24
    forecast: dict | None = None


def additional_reprice_deposit_cash(candidate):
    """Return a state's extra intraday posting-deposit liquidity in copper.

    Forecast P&L paths already charge deposits actually lost while repricing.
    This field is therefore a cash reserve only.  It is defined as one total
    for an indivisible replay state; accepting it on a divisible legacy mode
    would silently make its quantity scaling ambiguous, so fail closed.
    """
    forecast=candidate.forecast or {}
    value=forecast.get("state_additional_reprice_deposit_cash",0)
    if (isinstance(value,bool) or not isinstance(value,(int,float))
            or not math.isfinite(value) or value<0):
        raise ValueError(
            "state_additional_reprice_deposit_cash must be finite nonnegative copper"
        )
    if value and not forecast.get("indivisible_lot",False):
        raise ValueError(
            "state_additional_reprice_deposit_cash requires an indivisible lot"
        )
    return float(value)


def _input_curve_levels(candidate, ingredient):
    """Return one forecast's normalized point-in-time ladder, if exported."""
    curves=(candidate.forecast or {}).get("input_curves",{})
    curve=curves.get(ingredient,curves.get(str(ingredient)))
    if not isinstance(curve,dict):
        return None
    merged=[]
    try:
        levels=sorted((float(price),int(quantity))
                      for price,quantity in curve.get("levels",[])
                      if float(price)>0 and int(quantity)>0)
    except (TypeError,ValueError):
        return None
    for price,quantity in levels:
        if merged and abs(merged[-1][0]-price)<=1e-9:
            merged[-1]=(price,merged[-1][1]+quantity)
        else:
            merged.append((price,quantity))
    return merged or None


def _ladder_spend(levels, units):
    """Exact spend and marginal ceiling for an integer ladder quantity."""
    raw=float(units)
    if not math.isfinite(raw) or abs(raw-round(raw))>1e-8:
        return None
    units=int(round(raw))
    if units<0 or units>sum(quantity for _,quantity in levels):
        return None
    left,total,worst=units,0.,0.
    for price,quantity in levels:
        take=min(left,quantity)
        if take:
            total+=price*take
            worst=price
            left-=take
        if not left:
            return total,worst
    return (0.,0.) if units==0 else None

def candidates(db, cfg, prices, infos, stats, now, feed_ts):
    from .character_identity import is_known_recipe, resolve_character_identities, resolve_cooldown_recipes

    a = saved(db)
    recipes = []
    res = resolve_character_identities(cfg, a)
    short_names = res.short_names if res.valid else ()
    if "craft" in cfg["strategies"] and res.valid:
        for out, rs in a.get("crafts", {}).items():
            for recipe_id, r in rs.items():
                if is_known_recipe(r, short_names) and r.get("qtyMin", 0) > 0:
                    recipes.append(("craft", int(out), recipe_id, r))
    if "flip" in cfg["strategies"]:
        recipes += [("flip", item, None, {}) for item, p in prices.items()
                    if p["min_buyout"] > 0 and safe_normal(p) > p["min_buyout"] * 1.1]
    rows, rejects = [], defaultdict(int)
    cooldown_recipes = resolve_cooldown_recipes(a, cfg)
    for strategy, item, recipe_id, r in recipes:
        if strategy=='craft' and str(recipe_id) in cooldown_recipes:
            rejects['recorded cooldown recipe excluded in v1']+=1;continue
        p, info = prices.get(item), infos.get(item)
        if not p or not info or info.get("bind_type") in (1, 4) or info.get("class") == 12:
            rejects["missing/unsellable item"] += 1; continue
        if strategy == "flip" and info.get("class") in (2, 4):
            rejects["equipment variants not modeled for flips"] += 1; continue
        if p["min_buyout"] <= 0 or p["sales_days_7d"] < .5 or p["sold_per_day_7d"] <= 0:
            rejects["no supported price/demand estimate"] += 1; continue
        if p["sweep_at"] > now - 86400 and p["sweep_from"] > 0 and p["min_buyout"] > p["sweep_from"] * 1.3:
            rejects["recent floor sweep"] += 1; continue
        inputs = {int(x["itemID"]): int(x["count"]) for x in vals(r.get("reagents"))} if strategy == "craft" else {item: 1}
        if not inputs or any(n <= 0 for n in inputs.values()):
            continue
        output = int(r.get("qtyMin", 1))
        bounds = {i: price_bound(prices.get(i, {}), cfg) for i in inputs}
        if any(v is None for v in bounds.values()):
            rejects["missing/inconsistent ingredient price curve"] += 1; continue
        in_prices = {i: v[0] for i, v in bounds.items()}
        caps = {i: v[1] for i, v in bounds.items()}
        cost = sum(inputs[i] * in_prices[i] for i in inputs)
        st = stats.get(item, {"n": 0, "sigma": .2, "reversion_beta": 0})
        from .history import reference_price
        history_ref = reference_price(st.get('reference_closes', []) + [p['min_buyout']]) if st.get('latest_day')==now//86400-1 else None
        growth = min(.10, max(0, history_ref / p["min_buyout"] - 1) * st["reversion_beta"]) if history_ref else 0
        target = min(p["min_buyout"] * (1 + (growth if strategy == "flip" else 0)), safe_normal(p) * 1.10) * (1 - cfg["sell_buffer"])
        # Demand is inferred from disappearing auctions, not confirmed sales. Halve it.
        conservative_demand = p["sold_per_day_7d"] * .5
        turnover = conservative_demand / max(p["quantity"], 1)
        sell_rate = np.clip(p["sell_rate_7d"] / 100, 0, 1) if p["sell_rate_7d"] >= 0 else .3
        fill = float(np.clip((1 - math.exp(-.5 * turnover)) * (.5 + .5 * sell_rate), .01, .80))
        # Legacy candidates use the conservative absolute demand bound; the
        # continuous production model performs a price-aware integer frontier.
        cap = min(*(caps[i] // inputs[i] for i in inputs),
                  math.floor(conservative_demand / output))
        cap = min(cap, 100)
        if cap < 1:
            rejects["daily participation or ingredient capacity below one batch"] += 1; continue
        deposit_rate = a.get("depositRates", {}).get("f3", cfg["default_deposit_rate_24h"])
        deposit = max(1, math.ceil(info.get("vendor", 0) * output * deposit_rate))
        blockers = []
        if now - feed_ts > cfg["max_feed_age_hours"] * 3600:
            blockers.append("stale market feed")
        if strategy == "flip" and (not st.get('signal_validated') or not history_ref):
            blockers.append("unvalidated mean-reversion signal")
        live = all(depth_book(db, cfg, i, now) for i in set(inputs) | {item})
        if not live:
            blockers.append("fresh complete buy/sell depth required")
        if st["n"] < cfg["minimum_history_days"]:
            # Early craft pilots: <=1% equity per output, with fresh depth and conservative stresses.
            cap = min(cap, max(0, math.floor(cfg["equity_gold"] * 10000 * .01 / (cost + deposit))))
        if cap < 1:
            rejects["cold-start 1% position limit below one batch"] += 1; continue
        rows.append(Candidate(f"{strategy}:{item}:{recipe_id or 0}", strategy, item, info["name"], group(item, info, r),
                    recipe_id, output, inputs, in_prices, caps, cost, deposit, target, fill,
                    st["sigma"], st["n"], cap, .05 if strategy == "craft" else .01, bool(live), blockers))
    return rows, dict(rejects)

def simulate(cands, holdings, stats, returns, cfg):
    """Common market and industry risk plus correlated fill failure.

    Unsold stock is marked at a discounted exit value; it is NEVER booked as
    cash or a completed sale. The expected expired deposit is an expense;
    the initial deposit is separately a funding requirement, not an extra fee.
    """
    n = cfg["scenarios"]
    rng = np.random.default_rng(cfg["seed"])
    ids = sorted(set(c.item for c in cands) | {h["item"] for h in holdings})
    if not ids:
        return np.zeros((n,len(cands))),np.zeros(n)
    cmap = {h["item"]: h["cluster"] for h in holdings}
    cmap.update({c.item: c.cluster for c in cands})
    corr = correlation(ids, [cmap[i] for i in ids], returns)
    z = rng.multivariate_normal(np.zeros(len(ids)), corr, size=n)
    common_crash = rng.random(n) < .04
    shocks = {}
    for j, item in enumerate(ids):
        sigma = stats.get(item, {}).get("sigma", cfg["cold_start_daily_volatility"])
        # sigma estimates simple-return SD. Convert it to log-return SD so
        # observed high-volatility items are not accidentally inflated twice.
        log_sigma = math.sqrt(math.log1p(sigma ** 2))
        shocks[item] = np.maximum(.05, np.exp(log_sigma * z[:, j] - .5 * log_sigma ** 2) * np.where(common_crash, .60, 1.0))
    base = np.zeros(n)
    for h in holdings:
        base += h["value"] * (shocks[h["item"]] - 1)
    # No forecast alpha for pre-existing stock. Preserve skew and variance while
    # centering its P&L prior; new-trade means remain pessimistically uncentered.
    base -= base.mean()
    matrix = np.zeros((n, len(cands)))
    uniforms = {i: rng.random(n) for i in ids}
    for j, c in enumerate(cands):
        shock = shocks[c.item]
        # Perfectly correlated batch fills are a conservative bound for small manual lots.
        p = c.fill_probability * np.clip(shock, .20, 1.0)
        sold = uniforms[c.item] < p
        sale_net = c.output * c.target * np.minimum(shock, 1.0) * (1 - cfg["faction_cut"])
        unsold_mark = c.output * c.target * .75 * shock * (1 - cfg["faction_cut"])
        net = np.where(sold, sale_net, unsold_mark - c.deposit) - c.cost
        matrix[:, j] = net
        c.mean_pnl = float(np.mean(net))
        c.robust_pnl = c.mean_pnl - cfg["model_uncertainty_haircut"] * c.cost
        c.pnl_sd = float(np.std(net, ddof=1))
        c.stress_pnl = c.output * c.target * .60 * .75 * (1 - cfg["faction_cut"]) - c.deposit - c.cost
    return matrix, base

def allocate(cands, scenarios, base, holdings, cfg):
    """Constrained efficient frontier, maximizing risk-adjusted net daily run-rate.

    Existing exposure enters variance; new purchases cannot consume held cash.
    Shared reagent depth and one craft queue constrain all selected recipes.
    Integer rounding is followed by complete constraint revalidation.
    """
    equity = cfg["equity_gold"] * 10000
    craft_queue_budget=cfg.get("craft_queue_minutes")
    if craft_queue_budget is None and cfg.get("execution_mode")=="continuous":
        craft_queue_budget=60*float(cfg.get("optimizer_horizon_hours",24))
    raw_cash = cfg["liquid_gold"] * 10000
    existing_relist_reserve = max(0.,float(cfg.get("existing_relist_reserve_gold",0))*10000)
    cash = max(0.,raw_cash-existing_relist_reserve) * (1-cfg["cash_reserve_fraction"])
    target_role=cfg.get("portfolio_target_role","mandate")
    if target_role not in ("mandate","diagnostic"):
        raise ValueError(
            "portfolio_target_role must be mandate or diagnostic"
        )
    diagnostic_targets=(target_role=="diagnostic")
    diagnostic_target_fields=({
        "portfolio_target_role":"diagnostic",
        "portfolio_targets_are_diagnostic":True,
        "mandate_selectors_skipped":True,
        "deployment_floor_is_selection_gate":False,
        "turnover_floor_is_selection_gate":False,
        "capital_utilization_effective_goal":0.,
        "capital_utilization_effective_floor":0.,
        "daily_capital_turnover_effective_goal":0.,
        "daily_capital_turnover_effective_floor":0.,
    } if diagnostic_targets else {})
    target_utilization = cfg.get("minimum_deployed_equity_fraction", 0)
    if (not isinstance(target_utilization, (int, float)) or not math.isfinite(target_utilization)
            or not 0 <= target_utilization <= 1):
        raise ValueError("minimum_deployed_equity_fraction must be between zero and one")
    held_value = sum(float(h.get("value", 0)) for h in holdings)
    # Equity not currently liquid is already committed to inventory, auctions,
    # receivables or deposits. Use holdings as a floor without double-counting
    # them on top of that balance-sheet residual.
    existing_deployed = min(equity, max(held_value, equity-raw_cash))
    existing_deployed_fraction = existing_deployed/equity if equity else 0
    empty_relist_status={
        "idle_cash_gold":max(0,raw_cash)/10000,
        "cash_on_hand_after_deployment_gold":max(0,raw_cash)/10000,
        "existing_relist_reserve_gold":existing_relist_reserve/10000,
        "planned_relist_reserve_gold":0,
        "total_relist_reserve_gold":existing_relist_reserve/10000,
        "planned_additional_reprice_deposit_cash_gold":0,
        "planned_operational_reserve_gold":0,
        "total_operational_reserve_gold":existing_relist_reserve/10000,
        "cash_required_with_relist_reserve_gold":0,
        "cash_required_with_operational_reserve_gold":0,
        "funded_relist_reserve_gold":min(max(0,raw_cash),existing_relist_reserve)/10000,
        "relist_reserve_shortfall_gold":max(0,existing_relist_reserve-max(0,raw_cash))/10000,
        "funded_operational_reserve_gold":min(max(0,raw_cash),existing_relist_reserve)/10000,
        "operational_reserve_shortfall_gold":max(0,existing_relist_reserve-max(0,raw_cash))/10000,
        "discretionary_idle_cash_gold":max(0,raw_cash-existing_relist_reserve)/10000,
    }
    if not cands or (cfg.get("max_trades") is not None and cfg["max_trades"] <= 0):
        return [], {"reason": "No candidates pass conservative expected-value filters",
                    "cash_required_gold": 0, "robust_expected_new_pnl_gold": 0,
                    "daily_notional_turnover_gold": 0,
                    "daily_capital_turnover_fraction": 0,
                    "daily_capital_turnover_target":cfg.get("minimum_daily_equity_turnover",0),
                    "daily_capital_turnover_capacity":0,
                    "funding_weighted_capital_turns_per_day": 0,
                    "craft_queue_minutes_budget":craft_queue_budget,
                    "craft_queue_minutes_used":0.,
                    "existing_deployed_capital_gold":existing_deployed/10000,
                    "deployed_capital_gold":existing_deployed/10000,
                    "capital_utilization_fraction":existing_deployed_fraction,
                    "capital_utilization_target":target_utilization,
                    "capital_utilization_capacity":existing_deployed_fraction,
                    "capital_utilization_target_met":existing_deployed_fraction+1e-9>=target_utilization,
                    "capital_utilization_shortfall_gold":max(0,target_utilization*equity-existing_deployed)/10000,
                    **diagnostic_target_fields,
                    "idle_cash_gold":max(0,raw_cash)/10000,
                    "cash_on_hand_after_deployment_gold":max(0,raw_cash)/10000,
                    "existing_relist_reserve_gold":existing_relist_reserve/10000,
                    "planned_relist_reserve_gold":0,
                    "total_relist_reserve_gold":existing_relist_reserve/10000,
                    "planned_additional_reprice_deposit_cash_gold":0,
                    "planned_operational_reserve_gold":0,
                    "total_operational_reserve_gold":existing_relist_reserve/10000,
                    "cash_required_with_relist_reserve_gold":0,
                    "cash_required_with_operational_reserve_gold":0,
                    "funded_relist_reserve_gold":min(max(0,raw_cash),existing_relist_reserve)/10000,
                    "relist_reserve_shortfall_gold":max(0,existing_relist_reserve-max(0,raw_cash))/10000,
                    "funded_operational_reserve_gold":min(max(0,raw_cash),existing_relist_reserve)/10000,
                    "operational_reserve_shortfall_gold":max(0,existing_relist_reserve-max(0,raw_cash))/10000,
                    "discretionary_idle_cash_gold":max(0,raw_cash-existing_relist_reserve)/10000,
                    "existing_inventory_sd_gold": float(np.std(base,ddof=1))/10000,
                    "total_book_sd_gold": float(np.std(base,ddof=1))/10000,
                    "total_book_cvar95_gold": max(0,-float(np.sort(base)[:max(1,int(len(base)*.05))].mean()))/10000}
    held_item = defaultdict(float); held_group = defaultdict(float)
    for h in holdings:
        held_item[h["item"]] += h["value"]
        held_group[h["cluster"]] += h["value"]
    n = len(cands)

    # A price/duration/lot frontier state is a single executable ticket, not a
    # divisible copy of the old per-batch candidate.  Keep Candidate economics
    # and risk paths in their natural per-physical-batch units, then scale every
    # optimizer coefficient by the state's batch count.  This preserves report
    # and live-execution semantics while preventing a continuous/integer solver
    # from selecting half of a replayed lot and inheriting that lot's faster
    # release time.
    state_batches=[]
    decision_upper=[]
    state_reprice_deposit_cash=[]
    for candidate in cands:
        forecast=candidate.forecast or {}
        indivisible=bool(forecast.get("indivisible_lot",False))
        raw_batches=forecast.get("state_batches",1) if indivisible else 1
        if (isinstance(raw_batches,bool) or not isinstance(raw_batches,(int,float))
                or not math.isfinite(raw_batches) or raw_batches<1
                or int(raw_batches)!=raw_batches):
            raise ValueError("indivisible state_batches must be a positive integer")
        state_batches.append(int(raw_batches))
        decision_upper.append(1 if indivisible else int(candidate.max_batches))
        state_reprice_deposit_cash.append(
            additional_reprice_deposit_cash(candidate)
        )
    state_batches=np.asarray(state_batches,dtype=float)
    decision_upper=np.asarray(decision_upper,dtype=float)
    state_reprice_deposit_cash=(
        np.asarray(state_reprice_deposit_cash,dtype=float)/equity
    )

    cost = np.array([
        (c.cost + c.deposit)*state_batches[index]
        for index,c in enumerate(cands)
    ]) / equity
    relist_reserve_cycles=float(cfg.get("relist_reserve_cycles",1))
    if not math.isfinite(relist_reserve_cycles) or relist_reserve_cycles < 0:
        raise ValueError("relist_reserve_cycles must be finite and nonnegative")
    relist_reserve=np.array([
        c.deposit*relist_reserve_cycles*state_batches[index]
        for index,c in enumerate(cands)
    ])/equity
    # Repricing deposits are a liquidity requirement only. Forecast paths
    # already charge deposits that are economically lost, so this reserve
    # constrains cash without entering deployed basis, turnover, alpha, pooled
    # input costs or variance.
    cash_use=cost+relist_reserve+state_reprice_deposit_cash
    turns = np.array([float((c.forecast or {}).get("capital_turns_per_day", 1)) for c in cands])
    horizon_hours = max(1., float(cfg.get("optimizer_horizon_hours", 24)))
    locked_equity_hours = np.zeros(n)
    decision_release_hours = np.zeros(n)
    decision_occupancy_hours = np.zeros(n)
    for index, candidate in enumerate(cands):
        forecast = candidate.forecast or {}
        indivisible = bool(forecast.get("indivisible_lot", False))
        funding_copper = (candidate.cost + candidate.deposit) * state_batches[index]
        raw_ch = forecast.get("state_locked_copper_hours") if indivisible else None
        raw_release = forecast.get("expected_cash_release_hours")
        if (isinstance(raw_release, bool) or not isinstance(raw_release, (int, float))
                or not math.isfinite(raw_release) or raw_release <= 0):
            raw_cycle = forecast.get("capital_cycle_hours")
            raw_release = (raw_cycle if not isinstance(raw_cycle, bool)
                           and isinstance(raw_cycle, (int, float)) and math.isfinite(raw_cycle)
                           and raw_cycle > 0 else horizon_hours)
        release_h = float(raw_release)
        if (raw_ch is not None and not isinstance(raw_ch, bool)
                and isinstance(raw_ch, (int, float))
                and math.isfinite(raw_ch) and raw_ch > 0 and funding_copper > 1e-12):
            occupancy_h = float(raw_ch) / funding_copper
        else:
            occupancy_h = release_h
        decision_release_hours[index] = release_h
        decision_occupancy_hours[index] = occupancy_h
        locked_equity_hours[index] = funding_copper * occupancy_h / equity
    daily_priced_batches=[]
    for index,candidate in enumerate(cands):
        forecast=candidate.forecast or {}
        priced=forecast.get("input_daily_batches_priced")
        if forecast.get("indivisible_lot",False) and priced is not None:
            if (isinstance(priced,bool) or not isinstance(priced,(int,float))
                    or not math.isfinite(priced) or priced<1
                    or int(priced)!=priced):
                raise ValueError("input_daily_batches_priced must be a positive integer")
            daily_priced_batches.append(float(priced))
        else:
            daily_priced_batches.append(state_batches[index]*turns[index])
    daily_priced_batches=np.asarray(daily_priced_batches,dtype=float)
    # All modeled repeat openings consume cast time on the same character.
    # Posting overlap affects sale arrival, while the casts still run in series.
    daily_craft_minutes=np.array([
        c.minutes*daily_priced_batches[index] if c.recipe is not None or c.strategy=="craft" else 0.
        for index,c in enumerate(cands)
    ])
    pooled_inputs=[]
    pooled_exclusive_inputs={}
    pooled_exclusive_diagnostics=[]
    for ingredient in sorted({int(i) for c in cands for i in c.inputs}):
        consumer_indices=[index for index,c in enumerate(cands)
                          if ingredient in c.inputs]
        consumers=[cands[index] for index in consumer_indices]
        # Variants of one output are mutually exclusive and cannot reuse a
        # prefix simultaneously.  Pool only genuinely distinct output
        # families, which are represented by indivisible integer frontier
        # states in the live model.
        if len({c.item for c in consumers})<2:
            continue
        exported=[_input_curve_levels(c,ingredient) for c in consumers]
        available=[levels for levels in exported if levels]
        if not available:
            # No exact graph is possible, but silently keeping every output
            # would let each one reuse the same unknown cheap prefix.  Fail
            # closed to one output family and disclose the fallback.
            pooled_exclusive_inputs[ingredient]=consumer_indices
            pooled_exclusive_diagnostics.append({
                "item":ingredient,
                "reason":"missing shared ladder export",
                "outputs":sorted({c.item for c in consumers}),
            })
            continue
        if (any(not (c.forecast or {}).get("indivisible_lot",False)
                for c in consumers) or len(available)!=len(exported)):
            # Preserve a safe report for legacy/non-frontier modes without
            # pretending their fractional throughput has an exact ladder
            # graph.  Only one output family may own that prefix.
            pooled_exclusive_inputs[ingredient]=consumer_indices
            pooled_exclusive_diagnostics.append({
                "item":ingredient,
                "reason":("non-indivisible shared mode"
                          if any(not (c.forecast or {}).get("indivisible_lot",False)
                                 for c in consumers)
                          else "incomplete shared ladder export"),
                "outputs":sorted({c.item for c in consumers}),
            })
            continue
        levels=available[0]
        if any(other!=levels for other in available[1:]):
            pooled_exclusive_inputs[ingredient]=consumer_indices
            pooled_exclusive_diagnostics.append({
                "item":ingredient,
                "reason":"inconsistent shared ladder exports",
                "outputs":sorted({c.item for c in consumers}),
            })
            continue
        opening_units=np.asarray([
            float(c.inputs.get(ingredient,0))*state_batches[index]
            for index,c in enumerate(cands)
        ])
        daily_units=np.asarray([
            float(c.inputs.get(ingredient,0))*daily_priced_batches[index]
            for index,c in enumerate(cands)
        ])
        opening_charged=np.asarray([
            float(c.input_prices.get(ingredient,0))*float(c.inputs.get(ingredient,0))
            *state_batches[index]
            for index,c in enumerate(cands)
        ])/equity
        # Forecast paths charge one per-cycle basket and are scaled by the
        # modeled (possibly fractional) turns.  This, rather than the rounded
        # input_exact_daily_cost diagnostic, is the spend already present in
        # robust alpha and every scenario path.
        daily_charged=np.asarray([
            float(c.input_prices.get(ingredient,0))*float(c.inputs.get(ingredient,0))
            *state_batches[index]*turns[index]
            for index,c in enumerate(cands)
        ])/equity
        pooled_inputs.append({
            "item":ingredient,
            "levels":levels,
            "capacity":sum(quantity for _,quantity in levels),
            "opening_units":opening_units,
            "daily_units":daily_units,
            "opening_charged":opening_charged,
            "daily_charged":daily_charged,
        })

    def pooled_adjustments(x):
        """Exact conservative shared-curve corrections for one portfolio."""
        opening=daily=0.
        details=[]
        x=np.asarray(x,dtype=float)
        for spec in pooled_inputs:
            opening_units=float(spec["opening_units"]@x)
            daily_units=float(spec["daily_units"]@x)
            opening_term=_ladder_spend(spec["levels"],opening_units)
            daily_term=_ladder_spend(spec["levels"],daily_units)
            if opening_term is None or daily_term is None:
                return math.inf,math.inf,[]
            opening_spend,opening_ceiling=opening_term
            daily_spend,daily_ceiling=daily_term
            opening_baseline=float(spec["opening_charged"]@x)*equity
            daily_baseline=float(spec["daily_charged"]@x)*equity
            opening_delta=max(0.,opening_spend-opening_baseline)
            daily_delta=max(0.,daily_spend-daily_baseline)
            opening+=opening_delta/equity
            daily+=daily_delta/equity
            details.append({
                "item":spec["item"],
                "opening_units":int(round(opening_units)),
                "daily_units":int(round(daily_units)),
                "opening_spend_copper":opening_spend,
                "daily_spend_copper":daily_spend,
                "opening_already_charged_copper":opening_baseline,
                "daily_already_charged_copper":daily_baseline,
                "opening_adjustment_copper":opening_delta,
                "daily_adjustment_copper":daily_delta,
                "opening_unit_ceiling":opening_ceiling,
                "daily_unit_ceiling":daily_ceiling,
            })
        return opening,daily,details

    mu = np.array([
        c.robust_pnl*state_batches[index]
        for index,c in enumerate(cands)
    ]) * turns / equity
    daily_turnover = cost * turns

    def exact_portfolio_metrics(x):
        opening_adjustment,daily_adjustment,details=pooled_adjustments(x)
        base_funding=float(cost@x)
        base_locked_eh=float(locked_equity_hours@x)
        if base_funding>1e-12:
            weighted_occupancy_h=base_locked_eh/base_funding
            weighted_release_h=float((cost*decision_release_hours)@x)/base_funding
        else:
            weighted_occupancy_h=weighted_release_h=horizon_hours
        locked_eh=base_locked_eh+opening_adjustment*weighted_occupancy_h
        robust_return=float(mu@x)-daily_adjustment
        return {
            "funding":base_funding+opening_adjustment,
            "turnover":float(daily_turnover@x)+daily_adjustment,
            "robust_return":robust_return,
            "locked_equity_hours":locked_eh,
            "weighted_cash_release_hours":weighted_release_h,
            "pnl_per_copper_hour":(robust_return/locked_eh
                                   if locked_eh>1e-12 else 0.),
            "opening_adjustment":opening_adjustment,
            "daily_adjustment":daily_adjustment,
            "details":details,
        }
    objective = cfg.get("portfolio_objective", "net_pnl")
    if objective not in ("net_pnl", "net_sharpe"):
        raise ValueError("portfolio_objective must be net_pnl or net_sharpe")
    minimum_turnover = cfg.get("minimum_daily_equity_turnover", 0)
    if (not isinstance(minimum_turnover, (int, float)) or
            not math.isfinite(minimum_turnover) or minimum_turnover < 0):
        raise ValueError("minimum_daily_equity_turnover must be finite and nonnegative")
    scenario_per_decision=np.asarray(scenarios,dtype=float)*state_batches[np.newaxis,:]
    risk = scenario_per_decision / equity
    base = base / equity
    centered = risk - risk.mean(axis=0)
    base_centered = base - base.mean()
    cov = centered.T @ centered / (len(risk)-1)
    cross = centered.T @ base_centered / (len(risk)-1)
    basevar = float(np.var(base, ddof=1))
    def variance(x):
        return max(1e-12, float(x @ cov @ x + 2*cross @ x + basevar))
    def jac(x):
        return 2*(cov @ x + cross)
    # Never force liquidation of existing holdings to claim compliance with a
    # risk target. If already over target, do not add variance.
    risk_cap = (max(cfg["daily_volatility_target"]**2, basevar)
                if cfg["daily_volatility_target"] is not None else math.inf)
    minutes = np.array([
        c.minutes*state_batches[index]
        for index,c in enumerate(cands)
    ])
    overhead = cfg.get("ticket_overhead_minutes",0)
    session_minutes=cfg.get("session_minutes")
    item_variants=defaultdict(list)
    for index,candidate in enumerate(cands):
        item_variants[candidate.item].append(index)
    variant_groups=list(item_variants.values())
    def fits_session(x):
        return (session_minutes is None
                or minutes@x + overhead*np.count_nonzero(x) <= session_minutes+1e-8)
    def one_variant_per_item(x):
        return all(sum(x[index]>1e-8 for index in group)<=1
                   for group in variant_groups)
    def one_output_per_unpooled_input(x):
        return all(len({cands[index].item for index in indices
                        if x[index]>1e-8})<=1
                   for indices in pooled_exclusive_inputs.values())
    def fits_trade_cap(x):
        trade_cap=cfg.get("max_trades")
        return trade_cap is None or np.count_nonzero(x)<=trade_cap
    def feasible_integer(x,constraint_a,constraint_b,
                         opening_terms=None,daily_terms=None,metrics=None):
        if metrics is None:
            opening_adjustment,daily_adjustment,_=pooled_adjustments(x)
        else:
            opening_adjustment=metrics["opening_adjustment"]
            daily_adjustment=metrics["daily_adjustment"]
        if not math.isfinite(opening_adjustment+daily_adjustment):
            return False
        opening_terms=(np.zeros(len(constraint_a)) if opening_terms is None
                       else np.asarray(opening_terms,dtype=float))
        daily_terms=(np.zeros(len(constraint_a)) if daily_terms is None
                     else np.asarray(daily_terms,dtype=float))
        lhs=(constraint_a@x + opening_terms*opening_adjustment
             + daily_terms*daily_adjustment)
        return (np.all(lhs<=constraint_b+1e-7)
                and fits_session(x) and fits_trade_cap(x)
                and one_variant_per_item(x)
                and one_output_per_unpooled_input(x))
    # The relaxation pays for the first ticket. The integer decision pays
    # overhead for exactly the number of trades that the player will execute.
    A, b = [cash_use], [cash/equity]
    if session_minutes is not None:
        A.append(minutes)
        b.append(max(0,session_minutes-overhead))
    if craft_queue_budget is not None and np.any(daily_craft_minutes):
        A.append(daily_craft_minutes)
        b.append(float(craft_queue_budget))
    for item in {c.item for c in cands}:
        A.append(np.array([cost[i] if c.item == item else 0 for i, c in enumerate(cands)]))
        b.append(max(0, cfg["max_item_equity_fraction"] - held_item[item]/equity))
        # Each duration has its own empirically replayed lot bound. Exact
        # integer solves below select at most one duration/strategy per item,
        # so a shared minimum lot bound would incorrectly throttle every
        # variant to the smallest duration's capacity.
    for cluster in {c.cluster for c in cands}:
        A.append(np.array([cost[i] if c.cluster == cluster else 0 for i, c in enumerate(cands)]))
        b.append(max(0, cfg["max_cluster_equity_fraction"] - held_group[cluster]/equity))
    daily_ingredient_caps = {}
    for ingredient in {i for c in cands for i in c.inputs}:
        A.append(np.array([
            c.inputs.get(ingredient, 0)*state_batches[index]
            for index,c in enumerate(cands)
        ]))
        b.append(min(c.input_caps[ingredient] for c in cands if ingredient in c.inputs))
        capacities = []
        for c in cands:
            if ingredient not in c.inputs:
                continue
            forecast_caps = (c.forecast or {}).get("daily_input_caps", {})
            capacities.append(forecast_caps.get(
                ingredient, forecast_caps.get(str(ingredient), c.input_caps[ingredient])
            ))
        daily_ingredient_caps[ingredient] = min(capacities)
        # The opening depth can fund one cycle; historical replenishment must
        # support the exact integer daily throughput already priced by each
        # indivisible forecast state. Fractional turns are rounded inside the
        # forecast's input curve and must not reclaim those charged units here.
        A.append(np.array([
            c.inputs.get(ingredient, 0) * daily_priced_batches[index]
            for index, c in enumerate(cands)
        ]))
        b.append(daily_ingredient_caps[ingredient])
    A, b = np.array(A), np.array(b)
    pooled_opening_terms=np.zeros(len(A))
    pooled_daily_terms=np.zeros(len(A))
    # The first row is cash.  Standalone candidate funding has already paid
    # its own cheap prefix; reserve only the exact positive aggregate delta.
    pooled_opening_terms[0]=1.
    # Every portfolio called a capacity or target witness must retain
    # nonnegative exact robust alpha after the pooled daily acquisition-cost
    # correction.  Individual standalone-positive rows can become jointly
    # loss-making when they cross an expensive shared tier.
    A=np.vstack((A,-mu))
    b=np.append(b,0.)
    pooled_opening_terms=np.append(pooled_opening_terms,0.)
    pooled_daily_terms=np.append(pooled_daily_terms,1.)
    base_A=A.copy()
    base_b=b.copy()
    base_opening_terms=pooled_opening_terms.copy()
    base_daily_terms=pooled_daily_terms.copy()
    max_portfolio_4h_regret = cfg.get("max_portfolio_4h_regret_ratio")
    if max_portfolio_4h_regret is not None:
        if (isinstance(max_portfolio_4h_regret, bool)
                or not isinstance(max_portfolio_4h_regret, (int, float))
                or not math.isfinite(max_portfolio_4h_regret)
                or max_portfolio_4h_regret < 0):
            raise ValueError("max_portfolio_4h_regret_ratio must be finite and nonnegative")
        regret_row = np.zeros(n)
        has_regret_data = False
        for index, candidate in enumerate(cands):
            forecast = candidate.forecast or {}
            reg = forecast.get("expected_4h_regret_copper")
            basis = float(candidate.cost) * float(state_batches[index])
            if reg is not None and not isinstance(reg, bool) and math.isfinite(float(reg)):
                indivisible = bool(forecast.get("indivisible_lot", False))
                reg_per_decision = float(reg) if indivisible else float(reg) * float(state_batches[index])
                regret_row[index] = (reg_per_decision - float(max_portfolio_4h_regret) * basis) / equity
                has_regret_data = True
        if has_regret_data:
            A = np.vstack((A, regret_row))
            b = np.append(b, 0.)
            pooled_opening_terms = np.append(pooled_opening_terms, 0.)
            pooled_daily_terms = np.append(pooled_daily_terms, 0.)
    max_candidate_4h_regret = cfg.get("max_candidate_4h_regret_ratio")
    if max_candidate_4h_regret is not None:
        if (isinstance(max_candidate_4h_regret, bool)
                or not isinstance(max_candidate_4h_regret, (int, float))
                or not math.isfinite(max_candidate_4h_regret)
                or max_candidate_4h_regret < 0):
            raise ValueError("max_candidate_4h_regret_ratio must be finite and nonnegative")
        for index, candidate in enumerate(cands):
            ratio = (candidate.forecast or {}).get("expected_4h_regret_ratio")
            if (ratio is not None and not isinstance(ratio, bool)
                    and math.isfinite(float(ratio))
                    and float(ratio) > float(max_candidate_4h_regret) + 1e-12):
                decision_upper[index] = 0.
    bounds = [(0, decision_upper[index]) for index,_ in enumerate(cands)]

    def add_pooled_ladders(base_columns,rows,lower,upper,integrality,
                           lower_bounds,upper_bounds,objective,
                           row_opening=None,row_daily=None,
                           objective_opening=0.,objective_daily=0.):
        """Append exact ordered ladder graphs and positive-part corrections.

        Segment activations force cheap tiers to fill before expensive tiers.
        A sign binary then makes each correction exactly max(0, spend already
        charged), including in deployment/turnover lower bounds where a plain
        epigraph could otherwise be inflated by the optimizer.
        """
        if not pooled_inputs:
            return (np.asarray(rows),np.asarray(lower),np.asarray(upper),
                    np.asarray(integrality),np.asarray(lower_bounds),
                    np.asarray(upper_bounds),np.asarray(objective),[])
        layouts=[]
        columns=base_columns
        for spec in pooled_inputs:
            count=len(spec["levels"])
            layout={"spec":spec}
            for name,size in (("opening_segments",count),
                              ("opening_activations",max(0,count-1)),
                              ("daily_segments",count),
                              ("daily_activations",max(0,count-1))):
                layout[name]=np.arange(columns,columns+size,dtype=int)
                columns+=size
            layout["opening_adjustment"]=columns; columns+=1
            layout["opening_sign"]=columns; columns+=1
            layout["daily_adjustment"]=columns; columns+=1
            layout["daily_sign"]=columns; columns+=1
            layouts.append(layout)
        padded=[]
        row_opening=(np.zeros(len(rows)) if row_opening is None
                     else np.asarray(row_opening,dtype=float))
        row_daily=(np.zeros(len(rows)) if row_daily is None
                   else np.asarray(row_daily,dtype=float))
        for index,source in enumerate(rows):
            row=np.zeros(columns)
            row[:base_columns]=source
            for layout in layouts:
                row[layout["opening_adjustment"]]=row_opening[index]
                row[layout["daily_adjustment"]]=row_daily[index]
            padded.append(row)
        integ=np.zeros(columns)
        integ[:base_columns]=integrality
        lo=np.zeros(columns)
        hi=np.full(columns,np.inf)
        lo[:base_columns]=lower_bounds
        hi[:base_columns]=upper_bounds
        obj=np.zeros(columns)
        obj[:base_columns]=objective

        def graph(layout,side):
            spec=layout["spec"]
            segments=layout[f"{side}_segments"]
            activations=layout[f"{side}_activations"]
            adjustment=layout[f"{side}_adjustment"]
            sign=layout[f"{side}_sign"]
            demand=spec[f"{side}_units"]
            charged=spec[f"{side}_charged"]
            for tier,(price,quantity) in enumerate(spec["levels"]):
                hi[segments[tier]]=float(quantity)
                if tier<len(activations):
                    integ[activations[tier]]=1
                    hi[activations[tier]]=1.
            integ[sign]=1
            hi[sign]=1.
            maximum=(sum(price*quantity for price,quantity in spec["levels"])/equity
                     +float(charged@decision_upper)+1/equity)
            hi[adjustment]=maximum
            obj[adjustment]-=(objective_opening if side=="opening"
                              else objective_daily)
            # Aggregate selected demand equals the sum of ordered tier fills.
            row=np.zeros(columns)
            row[:n]=-demand
            row[segments]=1.
            padded.append(row); lower.append(0.); upper.append(0.)
            for tier,activation in enumerate(activations):
                # Activating the next tier requires this tier to be full.
                row=np.zeros(columns)
                row[segments[tier]]=1.
                row[activation]=-float(spec["levels"][tier][1])
                padded.append(row); lower.append(0.); upper.append(np.inf)
                row=np.zeros(columns)
                row[segments[tier+1]]=1.
                row[activation]=-float(spec["levels"][tier+1][1])
                padded.append(row); lower.append(-np.inf); upper.append(0.)
            # difference = exact ladder spend - spend already present in the
            # candidate paths/funding.  Encode adjustment=max(0,difference).
            difference=np.zeros(columns)
            difference[:n]=-charged
            difference[segments]=[
                price/equity for price,_ in spec["levels"]
            ]
            row=difference.copy(); row[adjustment]-=1.
            padded.append(row); lower.append(-np.inf); upper.append(0.)
            row=-difference; row[adjustment]+=1.; row[sign]+=maximum
            padded.append(row); lower.append(-np.inf); upper.append(maximum)
            row=np.zeros(columns); row[adjustment]=1.; row[sign]=-maximum
            padded.append(row); lower.append(-np.inf); upper.append(0.)

        for layout in layouts:
            graph(layout,"opening")
            graph(layout,"daily")
        return (np.asarray(padded),np.asarray(lower),np.asarray(upper),integ,
                lo,hi,obj,layouts)

    def grouped_milp(weights,constraint_a,constraint_b,
                     opening_terms=None,daily_terms=None,
                     objective_opening=0.,objective_daily=0.):
        """Solve integer lots with exact one-variant-per-output semantics."""
        # y_i activates candidate i. x_i <= max_i*y_i and one active y per
        # output prevent several durations from reusing the same sale flow.
        upper=decision_upper.copy()
        rows=[]
        limits=[]
        if len(constraint_a):
            rows.extend(np.hstack((constraint_a,np.zeros((len(constraint_a),n)))))
            limits.extend(constraint_b)
        for index,maximum in enumerate(upper):
            row=np.zeros(2*n)
            row[index]=1
            row[n+index]=-maximum
            rows.append(row)
            limits.append(0.)
            # Do not let an unused activation consume a trade/session slot,
            # and encode the per-ticket profit minimum inside the MILP. Doing
            # this after solving could zero a selected mode and silently break
            # a binding deployment or turnover lower bound.
            threshold=float(cfg["min_profit_gold"])*10000
            if threshold>0:
                per_decision_pnl=cands[index].robust_pnl*state_batches[index]
                minimum=(math.ceil(threshold/per_decision_pnl)
                         if per_decision_pnl>0 else int(maximum)+1)
            else:
                minimum=1
            row=np.zeros(2*n)
            row[index]=-1
            row[n+index]=minimum
            rows.append(row)
            limits.append(0.)
        for group in variant_groups:
            row=np.zeros(2*n)
            row[[n+index for index in group]]=1
            rows.append(row)
            limits.append(1.)
        for indices in pooled_exclusive_inputs.values():
            row=np.zeros(2*n)
            row[[n+index for index in indices]]=1
            rows.append(row)
            limits.append(1.)
        trade_cap=cfg.get("max_trades")
        if trade_cap is not None:
            row=np.zeros(2*n)
            row[n:]=1
            rows.append(row)
            limits.append(float(trade_cap))
        if session_minutes is not None:
            rows.append(np.concatenate((minutes,np.full(n,overhead))))
            limits.append(float(session_minutes))
        opening_rows=np.zeros(len(rows))
        daily_rows=np.zeros(len(rows))
        if opening_terms is not None:
            opening_rows[:len(constraint_a)]=opening_terms
        if daily_terms is not None:
            daily_rows[:len(constraint_a)]=daily_terms
        lower=[-np.inf]*len(rows)
        objective=-np.concatenate((np.asarray(weights,dtype=float),np.zeros(n)))
        (rows,lower,limits,integrality,variable_lower,variable_upper,
         objective,_)=add_pooled_ladders(
            2*n,rows,lower,limits,np.ones(2*n),np.zeros(2*n),
            np.concatenate((upper,np.ones(n))),objective,
            row_opening=opening_rows,row_daily=daily_rows,
            objective_opening=objective_opening,
            objective_daily=objective_daily,
        )
        result=milp(
            objective,
            integrality=integrality,
            bounds=Bounds(variable_lower,variable_upper),
            constraints=LinearConstraint(rows,lower,limits),
            options={"time_limit":5},
        )
        if not result.success or result.x is None:
            return np.zeros(n)
        return np.rint(result.x[:n])

    # A selected coordinate is one activated execution ticket/sleeve.  Live
    # frontier states are indivisible (and therefore normally have x_i=1),
    # while legacy modes may contain several batches behind one activation.
    # Leave-one-ticket-out therefore removes the whole coordinate, preserving
    # the legacy activation, overhead and one-mode-per-output semantics.
    marginal_alpha_tolerance=max(1e-12,1e-6/equity)

    def leave_one_ticket_out_margins(x,metrics=None):
        """Return exact pooled robust alpha contributed by every active sleeve."""
        x=np.rint(np.asarray(x,dtype=float))
        metrics=(exact_portfolio_metrics(x) if metrics is None else metrics)
        current=metrics["robust_return"]
        margins={}
        for index in np.flatnonzero(x>0):
            without=x.copy()
            without[index]=0
            margins[int(index)]=(current
                                 -exact_portfolio_metrics(without)["robust_return"])
        return margins

    same_policy_smaller=[() for _ in range(n)]
    policy_buckets=defaultdict(list)
    for index,candidate in enumerate(cands):
        detail=candidate.forecast or {}
        if not detail.get("indivisible_lot",False):
            continue
        policy_key=(
            candidate.item,candidate.recipe,candidate.strategy,candidate.target,
            candidate.listing_hours,detail.get("pricing_rule"),
        )
        policy_buckets[policy_key].append(index)
    for bucket in policy_buckets.values():
        if len(bucket)<2:
            continue
        ordered=sorted(bucket,key=lambda idx:state_batches[idx])
        for pos,index in enumerate(ordered):
            same_policy_smaller[index]=tuple(
                j for j in ordered[:pos]
                if state_batches[j]<state_batches[index]
            )

    def improves_on_larger_lot(stepped, stepped_metrics, current, current_metrics):
        if (stepped_metrics["robust_return"] <= current_metrics["robust_return"] + marginal_alpha_tolerance
                or stepped_metrics["pnl_per_copper_hour"] < current_metrics["pnl_per_copper_hour"] - 1e-12
                or not feasible_integer(stepped, A, b, pooled_opening_terms, pooled_daily_terms,
                                        metrics=stepped_metrics)):
            return False
        current_sharpe=portfolio_sharpe(current,current_metrics)
        stepped_sharpe=portfolio_sharpe(stepped,stepped_metrics)
        return stepped_sharpe is not None and (current_sharpe is None or stepped_sharpe>=current_sharpe-1e-12)

    def alpha_efficient(x,metrics=None):
        """Reject churn whose exact pooled leave-one-ticket-out alpha is negative
        or where a feasible smaller lot improves pooled alpha and preserves Sharpe and copper-hour efficiency."""
        x=np.rint(np.asarray(x,dtype=float))
        metrics=(exact_portfolio_metrics(x) if metrics is None else metrics)
        if not all(value>=-marginal_alpha_tolerance
                   for value in leave_one_ticket_out_margins(x,metrics).values()):
            return False
        for index in np.flatnonzero(x>0):
            for smaller in same_policy_smaller[int(index)]:
                stepped=x.copy()
                stepped[int(index)]=0
                stepped[smaller]=1
                stepped_metrics=exact_portfolio_metrics(stepped)
                if improves_on_larger_lot(stepped,stepped_metrics,x,metrics):
                    return False
        return True

    def prune_negative_alpha_sleeves(x):
        """Conservative large-universe repair; never claim a pruned global maximum."""
        x=np.rint(np.asarray(x,dtype=float)).copy()
        while x.sum():
            metrics=exact_portfolio_metrics(x)
            stepped_down=False
            for index in np.flatnonzero(x>0):
                best_smaller=None
                best_return=metrics["robust_return"]+marginal_alpha_tolerance
                for smaller in same_policy_smaller[int(index)]:
                    candidate=x.copy()
                    candidate[int(index)]=0
                    candidate[smaller]=1
                    cand_metrics=exact_portfolio_metrics(candidate)
                    if (cand_metrics["robust_return"]>best_return
                            and improves_on_larger_lot(candidate,cand_metrics,x,metrics)):
                        best_return=cand_metrics["robust_return"]
                        best_smaller=smaller
                if best_smaller is not None:
                    x[int(index)]=0
                    x[best_smaller]=1
                    stepped_down=True
                    break
            if stepped_down:
                continue
            margins=leave_one_ticket_out_margins(x,metrics)
            negative=[(value,index) for index,value in margins.items()
                      if value < -marginal_alpha_tolerance]
            if not negative:
                break
            # Removing the most harmful whole sleeve raises exact portfolio
            # alpha the most. Recompute all pooled marginals after every cut.
            _,index=min(negative)
            x[index]=0
        return x

    def ticket_minimum(index):
        threshold=float(cfg["min_profit_gold"])*10000
        per_decision=cands[index].robust_pnl*state_batches[index]
        if per_decision<=0:
            return int(decision_upper[index])+1
        return max(1,math.ceil(threshold/per_decision))

    exact_grouped_state_limit=cfg.get("exact_grouped_state_limit",1_000_000)
    if (type(exact_grouped_state_limit) is not int
            or exact_grouped_state_limit<1):
        raise ValueError("exact_grouped_state_limit must be a positive integer")

    def grouped_choices(maximum_states=exact_grouped_state_limit):
        """Build exact grouped integer choices without materializing large universes."""
        specifications=[]
        state_count=1
        for group in variant_groups:
            entries=[]
            option_count=1 # the inactive output choice
            for index in group:
                lower=ticket_minimum(index)
                upper=int(decision_upper[index])
                entries.append((index,lower,upper))
                option_count+=max(0,upper-lower+1)
            specifications.append(entries)
            state_count*=option_count
        if state_count>maximum_states:
            return None,state_count
        choices=[]
        for entries in specifications:
            options=[None]
            for index,lower,upper in entries:
                options.extend((index,quantity)
                               for quantity in range(lower,upper+1))
            choices.append(options)
        return choices,state_count

    grouped_options,grouped_state_count=grouped_choices()

    def grouped_portfolios():
        if grouped_options is None:
            return
        for selection in product(*grouped_options):
            candidate=np.zeros(n)
            for choice in selection:
                if choice is not None:
                    candidate[choice[0]]=choice[1]
            yield candidate

    def effective_history_days(*portfolios):
        """Conservative independent-day count behind a portfolio comparison.

        Scenario rows are repeated, paired draws from a finite market-day
        history. Treating all of them as independent would make the Sharpe
        uncertainty band spuriously tight, so use the smallest active
        candidate history count instead.
        """
        active=set()
        for portfolio in portfolios:
            active.update(int(index) for index in np.flatnonzero(
                np.asarray(portfolio,dtype=float)>0
            ))
        days=[int(cands[index].history_n) for index in active
              if type(cands[index].history_n) is int
              and cands[index].history_n>1]
        fallback=max(2,int(cfg.get("forecast_min_days",5)))
        return min(days) if days else fallback

    def sharpe_standard_error(score,days):
        """Analytic one-standard-error band for a daily mean/SD ratio."""
        days=max(2,int(days))
        return math.sqrt((1.+.5*float(score)**2)/(days-1))

    def portfolio_sharpe(candidate,metrics=None):
        metrics=(exact_portfolio_metrics(candidate)
                 if metrics is None else metrics)
        if metrics["robust_return"]<=0:
            return None
        var=variance(candidate)
        if var>risk_cap+1e-8:
            return None
        return float(metrics["robust_return"]/math.sqrt(var))

    def positive_lcb_profile(candidate,constraint_a,constraint_b,
                             deployment_goal,turnover_goal,
                             opening_terms=None,daily_terms=None):
        """Validate one exact integer book and compute its own Sharpe LCB.

        Large-universe heuristics are allowed to propose portfolios, but this
        gate is authoritative: it rechecks integer ticket minima, all exact
        pooled constraints, whole-ticket marginal alpha, the risk cap, and the
        selected book's own analytic one-standard-error Sharpe lower bound.
        """
        candidate=np.rint(np.asarray(candidate,dtype=float))
        if candidate.sum()<=0:
            return None
        if any(candidate[index]>0
               and candidate[index]+1e-9<ticket_minimum(index)
               for index in range(n)):
            return None
        metrics=exact_portfolio_metrics(candidate)
        if not feasible_integer(
                candidate,constraint_a,constraint_b,
                opening_terms,daily_terms,metrics=metrics):
            return None
        if not alpha_efficient(candidate,metrics):
            return None
        score=portfolio_sharpe(candidate,metrics)
        if score is None:
            return None
        own_effective_days=effective_history_days(candidate)
        own_standard_error=sharpe_standard_error(score,own_effective_days)
        own_lower_bound=score-own_standard_error
        if own_lower_bound<=1e-12:
            return None
        deployment_ratio=(
            (existing_deployed_fraction+metrics["funding"])/deployment_goal
            if deployment_goal>0 else 1.
        )
        turnover_ratio=(metrics["turnover"]/turnover_goal
                        if turnover_goal>0 else 1.)
        return {
            "selected_integer":candidate.copy(),
            "selected_metrics":metrics,
            "selected_score":float(score),
            "selected_pnl_per_copper_hour":float(metrics["pnl_per_copper_hour"]),
            "selected_effective_days":int(own_effective_days),
            "selected_standard_error":float(own_standard_error),
            "selected_lower_bound":float(own_lower_bound),
            "selected_deployment_ratio":float(deployment_ratio),
            "selected_turnover_ratio":float(turnover_ratio),
            "selected_joint":float(max(
                0.,min(1.,deployment_ratio,turnover_ratio)
            )),
            "selected_combined":float(
                min(1.,deployment_ratio)+min(1.,turnover_ratio)
            ),
        }

    def prefer_positive_lcb_profile(candidate,selected):
        """Capacity-first deterministic ordering for validated LCB books."""
        if selected is None:
            return True
        tolerance=1e-12
        for key in ("selected_joint","selected_combined",
                    "selected_lower_bound","selected_score",
                    "selected_pnl_per_copper_hour"):
            value=candidate[key]
            incumbent=selected[key]
            if value>incumbent+tolerance:
                return True
            if value<incumbent-tolerance:
                return False
        robust=candidate["selected_metrics"]["robust_return"]
        incumbent_robust=selected["selected_metrics"]["robust_return"]
        if robust>incumbent_robust+tolerance:
            return True
        if robust<incumbent_robust-tolerance:
            return False
        integer=candidate["selected_integer"]
        incumbent=selected["selected_integer"]
        active=np.count_nonzero(integer)
        incumbent_active=np.count_nonzero(incumbent)
        if active!=incumbent_active:
            return active<incumbent_active
        return (tuple(int(value) for value in integer)
                <tuple(int(value) for value in incumbent))

    def prefer_exact(value,candidate,metrics,best_value,best,best_metrics):
        """Deterministic capacity tie-break: alpha, sparsity, then signature."""
        tolerance=1e-12
        if value>best_value+tolerance:
            return True
        if value<best_value-tolerance:
            return False
        robust=metrics["robust_return"]
        best_robust=best_metrics["robust_return"]
        if robust>best_robust+tolerance:
            return True
        if robust<best_robust-tolerance:
            return False
        active=np.count_nonzero(candidate)
        best_active=np.count_nonzero(best)
        if active!=best_active:
            return active<best_active
        return tuple(int(v) for v in candidate)<tuple(int(v) for v in best)

    def enumerate_alpha_efficient(constraint_a,constraint_b,
                                  opening_terms=None,daily_terms=None,
                                  deployment_goal=0.,turnover_goal=0.):
        """Stream the exact alpha-efficient grouped frontier when compact."""
        if grouped_options is None:
            return None
        zero=np.zeros(n)
        zero_metrics=exact_portfolio_metrics(zero)
        result={
            "deployment_integer":zero.copy(),
            "deployment_metrics":zero_metrics,
            "deployment_value":zero_metrics["funding"],
            "turnover_integer":zero.copy(),
            "turnover_metrics":zero_metrics,
            "turnover_value":zero_metrics["turnover"],
            "joint_integer":zero.copy(),
            "joint_metrics":zero_metrics,
            "joint_value":0.,
            "return_integer":zero.copy(),
            "return_metrics":zero_metrics,
            "return_value":zero_metrics["robust_return"],
            "sharpe_integer":zero.copy(),
            "sharpe_metrics":zero_metrics,
            "sharpe_value":0.,
            "positive_lcb_selection":None,
            "feasible_portfolios":0,
        }
        for candidate in grouped_portfolios():
            metrics=exact_portfolio_metrics(candidate)
            if not feasible_integer(
                    candidate,constraint_a,constraint_b,
                    opening_terms,daily_terms,metrics=metrics):
                continue
            if not alpha_efficient(candidate,metrics):
                continue
            result["feasible_portfolios"]+=1
            score=portfolio_sharpe(candidate,metrics)
            if score is not None:
                best_score=result["sharpe_value"]
                best_candidate=result["sharpe_integer"]
                best_metrics=result["sharpe_metrics"]
                tolerance=1e-12
                if (score>best_score+tolerance
                        or (abs(score-best_score)<=tolerance
                            and prefer_exact(
                                metrics["robust_return"],candidate,metrics,
                                best_metrics["robust_return"],best_candidate,
                                best_metrics,
                            ))):
                    result["sharpe_integer"]=candidate.copy()
                    result["sharpe_metrics"]=metrics
                    result["sharpe_value"]=score
                if deployment_goal>0 or turnover_goal>0:
                    own_effective_days=effective_history_days(candidate)
                    own_standard_error=sharpe_standard_error(
                        score,own_effective_days
                    )
                    own_lower_bound=score-own_standard_error
                    if own_lower_bound>1e-12:
                        deployment_ratio=(
                            (existing_deployed_fraction+metrics["funding"])
                            /deployment_goal
                            if deployment_goal>0 else 1.
                        )
                        turnover_ratio=(metrics["turnover"]/turnover_goal
                                        if turnover_goal>0 else 1.)
                        profile={
                            "selected_integer":candidate.copy(),
                            "selected_metrics":metrics,
                            "selected_score":float(score),
                            "selected_pnl_per_copper_hour":float(
                                metrics["pnl_per_copper_hour"]
                            ),
                            "selected_effective_days":int(own_effective_days),
                            "selected_standard_error":float(own_standard_error),
                            "selected_lower_bound":float(own_lower_bound),
                            "selected_deployment_ratio":float(deployment_ratio),
                            "selected_turnover_ratio":float(turnover_ratio),
                            "selected_joint":float(max(
                                0.,min(1.,deployment_ratio,turnover_ratio)
                            )),
                            "selected_combined":float(
                                min(1.,deployment_ratio)+min(1.,turnover_ratio)
                            ),
                        }
                        if prefer_positive_lcb_profile(
                                profile,result["positive_lcb_selection"]):
                            result["positive_lcb_selection"]=profile
            for name,value in (("deployment",metrics["funding"]),
                               ("turnover",metrics["turnover"]),
                               ("return",metrics["robust_return"])):
                if prefer_exact(
                        value,candidate,metrics,result[f"{name}_value"],
                        result[f"{name}_integer"],result[f"{name}_metrics"]):
                    result[f"{name}_integer"]=candidate.copy()
                    result[f"{name}_metrics"]=metrics
                    result[f"{name}_value"]=value
            if deployment_goal>0 or turnover_goal>0:
                deployment_ratio=(
                    (existing_deployed_fraction+metrics["funding"])/deployment_goal
                    if deployment_goal>0 else 1.
                )
                turnover_ratio=(metrics["turnover"]/turnover_goal
                                if turnover_goal>0 else 1.)
                joint_value=max(0.,min(1.,deployment_ratio,turnover_ratio))
                if prefer_exact(
                        joint_value,candidate,metrics,result["joint_value"],
                        result["joint_integer"],result["joint_metrics"]):
                    result["joint_integer"]=candidate.copy()
                    result["joint_metrics"]=metrics
                    result["joint_value"]=joint_value
        return result

    def exact_positive_lcb_selection(frontier,constraint_a,constraint_b,
                                     deployment_goal,turnover_goal,
                                     opening_terms=None,daily_terms=None):
        """Maximize mandate attainment among portfolios with positive own LCB.

        The simulated rows preserve paired market days but resample a much
        smaller finite history.  They therefore do not create thousands of
        independent Sharpe observations.  For every feasible alpha-efficient
        portfolio, use the conventional analytic standard error of its own
        unannualized mean/SD ratio,
        sqrt((1 + Sharpe^2 / 2) / (n - 1)), with n equal to the smallest real
        daily history count among that portfolio's active sleeves.  A portfolio
        is eligible only when its own one-standard-error lower confidence bound
        is positive.  This avoids letting a tiny maximum-Sharpe book impose a
        benchmark-relative concentration constraint on every broader book.
        """
        if frontier is None or frontier["sharpe_value"]<=0:
            return None
        maximum=frontier["sharpe_integer"].copy()
        maximum_metrics=frontier["sharpe_metrics"]
        maximum_score=float(frontier["sharpe_value"])
        effective_days=effective_history_days(maximum)
        standard_error=sharpe_standard_error(maximum_score,effective_days)
        score_floor=maximum_score-standard_error
        selected_profile=frontier.get("positive_lcb_selection")
        if selected_profile is None:
            selected=np.zeros(n)
            selected_metrics=exact_portfolio_metrics(selected)
            selected_score=0.
            selected_effective_days=None
            selected_standard_error=None
            selected_lower_bound=None
            selected_deployment_ratio=0.
            selected_turnover_ratio=0.
            selected_joint=0.
            selected_combined=0.
        else:
            selected=selected_profile["selected_integer"].copy()
            selected_metrics=selected_profile["selected_metrics"]
            selected_score=selected_profile["selected_score"]
            selected_effective_days=selected_profile["selected_effective_days"]
            selected_standard_error=selected_profile["selected_standard_error"]
            selected_lower_bound=selected_profile["selected_lower_bound"]
            selected_deployment_ratio=(
                selected_profile["selected_deployment_ratio"]
            )
            selected_turnover_ratio=selected_profile["selected_turnover_ratio"]
            selected_joint=selected_profile["selected_joint"]
            selected_combined=selected_profile["selected_combined"]
        maximum_deployment_ratio=(
            (existing_deployed_fraction+maximum_metrics["funding"])/deployment_goal
            if deployment_goal>0 else 1.
        )
        maximum_turnover_ratio=(maximum_metrics["turnover"]/turnover_goal
                                if turnover_goal>0 else 1.)
        return {
            "maximum_integer":maximum,
            "maximum_metrics":maximum_metrics,
            "maximum_score":maximum_score,
            "effective_days":effective_days,
            "standard_error":standard_error,
            "score_floor":score_floor,
            "maximum_deployment_ratio":maximum_deployment_ratio,
            "maximum_turnover_ratio":maximum_turnover_ratio,
            "selected_integer":selected,
            "selected_metrics":selected_metrics,
            "selected_score":selected_score,
            "selected_effective_days":selected_effective_days,
            "selected_standard_error":selected_standard_error,
            "selected_lower_bound":selected_lower_bound,
            "selected_deployment_ratio":selected_deployment_ratio,
            "selected_turnover_ratio":selected_turnover_ratio,
            "selected_joint":selected_joint,
            "selected_combined":selected_combined,
        }

    def integer_capacity(weights, constraint_a, constraint_b,
                         opening_terms=None,daily_terms=None,
                         objective_opening=0.,objective_daily=0.,safe_fallback=None):
        """Return a safe heuristic witness when exact enumeration is too large."""
        maximum_integer=grouped_milp(
            weights,constraint_a,constraint_b,opening_terms,daily_terms,
            objective_opening,objective_daily,
        )
        maximum_integer=prune_negative_alpha_sleeves(maximum_integer)
        if feasible_integer(maximum_integer,constraint_a,constraint_b,
                            opening_terms,daily_terms):
            return maximum_integer
        if safe_fallback is not None:
            safe_fallback=np.rint(np.asarray(safe_fallback,dtype=float))
            if (alpha_efficient(safe_fallback)
                    and feasible_integer(safe_fallback,constraint_a,constraint_b,
                                         opening_terms,daily_terms)):
                return safe_fallback
        return np.zeros(n)

    def joint_attainment_integer(constraint_a,constraint_b,deployment_goal,turnover_goal,
                                 opening_terms=None,daily_terms=None):
        """Maximize the common fraction of deployment and turnover targets.

        Deployment and daily turnover compete for the same cash, ingredient
        depth and output flow. Maximizing either first can choose an extreme
        portfolio that makes the other target needlessly impossible. The
        continuous attainment variable is bounded by both normalized targets,
        while x/y retain exact integer-ticket and one-mode-per-output rules.
        """
        columns=2*n+1
        attainment_col=2*n
        rows=[]
        limits=[]
        if len(constraint_a):
            rows.extend(np.hstack((constraint_a,np.zeros((len(constraint_a),n+1)))))
            limits.extend(constraint_b)
        threshold=float(cfg["min_profit_gold"])*10000
        for index,maximum in enumerate(decision_upper):
            row=np.zeros(columns)
            row[index]=1
            row[n+index]=-maximum
            rows.append(row)
            limits.append(0.)
            per_decision_pnl=cands[index].robust_pnl*state_batches[index]
            if threshold>0:
                minimum=(math.ceil(threshold/per_decision_pnl)
                         if per_decision_pnl>0 else int(maximum)+1)
            else:
                minimum=1
            row=np.zeros(columns)
            row[index]=-1
            row[n+index]=minimum
            rows.append(row)
            limits.append(0.)
        for group in variant_groups:
            row=np.zeros(columns)
            row[[n+index for index in group]]=1
            rows.append(row)
            limits.append(1.)
        for indices in pooled_exclusive_inputs.values():
            row=np.zeros(columns)
            row[[n+index for index in indices]]=1
            rows.append(row)
            limits.append(1.)
        trade_cap=cfg.get("max_trades")
        if trade_cap is not None:
            row=np.zeros(columns)
            row[n:2*n]=1
            rows.append(row)
            limits.append(float(trade_cap))
        if session_minutes is not None:
            row=np.zeros(columns)
            row[:n]=minutes
            row[n:2*n]=overhead
            rows.append(row)
            limits.append(float(session_minutes))
        # existing + new deployment >= target * attainment
        deployment_row=len(rows)
        row=np.zeros(columns)
        row[:n]=-cost
        row[attainment_col]=deployment_goal
        rows.append(row)
        limits.append(existing_deployed_fraction)
        # daily funding throughput >= target * attainment
        turnover_row=len(rows)
        row=np.zeros(columns)
        row[:n]=-daily_turnover
        row[attainment_col]=turnover_goal
        rows.append(row)
        limits.append(0.)
        objective=np.zeros(columns)
        objective[attainment_col]=-1
        opening_rows=np.zeros(len(rows))
        daily_rows=np.zeros(len(rows))
        if opening_terms is not None:
            opening_rows[:len(constraint_a)]=opening_terms
        if daily_terms is not None:
            daily_rows[:len(constraint_a)]=daily_terms
        opening_rows[deployment_row]=-1.
        daily_rows[turnover_row]=-1.
        (rows,lower,limits,integrality,variable_lower,variable_upper,
         objective,_)=add_pooled_ladders(
            columns,rows,[-np.inf]*len(rows),limits,
            np.concatenate((np.ones(2*n),np.zeros(1))),
            np.zeros(columns),
            np.concatenate((decision_upper,np.ones(n),np.ones(1))),
            objective,row_opening=opening_rows,row_daily=daily_rows,
        )
        result=milp(
            objective,
            integrality=integrality,
            bounds=Bounds(variable_lower,variable_upper),
            constraints=LinearConstraint(rows,lower,limits),
            options={"time_limit":5},
        )
        if not result.success or result.x is None:
            return np.zeros(n),0.
        integer=prune_negative_alpha_sleeves(np.rint(result.x[:n]))
        if not feasible_integer(integer,constraint_a,constraint_b,
                                opening_terms,daily_terms):
            return np.zeros(n),0.
        metrics=exact_portfolio_metrics(integer)
        deployment_ratio=(existing_deployed_fraction+metrics["funding"])/deployment_goal
        turnover_ratio=metrics["turnover"]/turnover_goal
        return integer,max(0.,min(1.,deployment_ratio,turnover_ratio))

    def heuristic_positive_lcb_selection(
            joint_seed,joint_attainment,constraint_a,constraint_b,
            deployment_goal,turnover_goal,opening_terms=None,daily_terms=None):
        """Find a scalable positive-LCB capacity book above the exact-state cap.

        The exact-feasible max-min MILP witness is always tested first.  If it
        has a positive own analytic Sharpe LCB, probe the same attainment floor
        so an arbitrary point on the max-min MILP's optimal face cannot bypass
        the documented capacity-first tie-break.  Otherwise search deterministic
        descending common-attainment floors.  At each floor, exact integer
        MILPs propose capacity, max-robust-return, standalone-Sharpe-proxy and
        mean/variance-tangent books.  Every proposal is then revalidated by
        :func:`positive_lcb_profile`; consequently this is a feasible lower
        bound, never a claim of global capacity or maximum Sharpe.
        """
        direct=positive_lcb_profile(
            joint_seed,constraint_a,constraint_b,deployment_goal,turnover_goal,
            opening_terms,daily_terms,
        )
        best=None
        if direct is not None:
            direct.update(
                selection_source="joint_attainment_milp_seed",
                attainment_floor=float(joint_attainment),
                attainment_floor_evaluations=0,
            )
            best=direct

        opening_terms=(np.zeros(len(constraint_a)) if opening_terms is None
                       else np.asarray(opening_terms,dtype=float))
        daily_terms=(np.zeros(len(constraint_a)) if daily_terms is None
                     else np.asarray(daily_terms,dtype=float))
        mean_scale=max(1e-12,float(np.max(np.abs(mu))))
        standalone=np.zeros(n)
        for index in range(n):
            unit=np.zeros(n)
            unit[index]=max(1.,float(ticket_minimum(index)))
            standalone[index]=(mu[index]/math.sqrt(variance(unit)))
        proxy_scale=max(1e-12,float(np.max(np.abs(standalone))))
        standalone=standalone*(mean_scale/proxy_scale)
        anchor=np.rint(np.asarray(joint_seed,dtype=float))
        if not anchor.sum():
            anchor=np.ones(n)
        risk_gradient=jac(anchor)
        risk_scale=max(1e-12,float(np.max(np.abs(risk_gradient))))
        # The first joint-attainment MILP has only one objective and may return
        # an arbitrary book on a broad optimal face.  Exact enumeration breaks
        # that tie with capped deployment+turnover attainment before Sharpe.
        # Probe the same floor with the corresponding linear proxy, each
        # individual mandate, robust alpha, standalone ratio and risk
        # tangents.  Every proposal still passes the exact pooled-cost,
        # alpha-efficiency, risk and own-LCB validator below, so these are safe
        # feasible improvements rather than optimality claims.
        combined=(cost/max(deployment_goal,1e-12)
                  +daily_turnover/max(turnover_goal,1e-12))
        pnl_per_ch_vec=np.array([
            mu[index]/max(locked_equity_hours[index],1e-12)
            for index in range(n)
        ])
        ch_scale=max(1e-12,float(np.max(np.abs(pnl_per_ch_vec))))
        pnl_per_ch_scaled=pnl_per_ch_vec*(mean_scale/ch_scale)
        objective_specs=[
            (combined,1./max(deployment_goal,1e-12),
             1./max(turnover_goal,1e-12)),
            (cost,1.,0.),
            (daily_turnover,0.,1.),
            (mu,0.,-1.),
            (standalone,0.,0.),
            (pnl_per_ch_scaled,0.,0.),
        ]
        for penalty in (.5,2.,8.):
            objective_specs.append((
                mu-penalty*mean_scale*risk_gradient/risk_scale,0.,-1.
            ))
        evaluated_floors=[]
        validated={}

        def evaluate_floor(floor):
            nonlocal best
            floor=float(max(0.,min(1.,floor)))
            evaluated_floors.append(floor)
            floor_a=np.asarray(constraint_a,dtype=float).copy()
            floor_b=np.asarray(constraint_b,dtype=float).copy()
            floor_opening=opening_terms.copy()
            floor_daily=daily_terms.copy()
            required_deployment=max(
                0.,deployment_goal*floor-existing_deployed_fraction
            )
            if required_deployment>0:
                floor_a=np.vstack((floor_a,-cost))
                floor_b=np.append(floor_b,-required_deployment)
                floor_opening=np.append(floor_opening,-1.)
                floor_daily=np.append(floor_daily,0.)
            required_turnover=turnover_goal*floor
            if required_turnover>0:
                floor_a=np.vstack((floor_a,-daily_turnover))
                floor_b=np.append(floor_b,-required_turnover)
                floor_opening=np.append(floor_opening,0.)
                floor_daily=np.append(floor_daily,-1.)
            found=False
            for (weights,objective_opening,
                 objective_daily) in objective_specs:
                proposed=grouped_milp(
                    weights,floor_a,floor_b,floor_opening,floor_daily,
                    objective_opening=objective_opening,
                    objective_daily=objective_daily,
                )
                proposed=prune_negative_alpha_sleeves(proposed)
                signature=tuple(int(value) for value in proposed)
                if not proposed.sum():
                    continue
                if signature not in validated:
                    validated[signature]=positive_lcb_profile(
                        proposed,constraint_a,constraint_b,
                        deployment_goal,turnover_goal,opening_terms,daily_terms,
                    )
                cached=validated[signature]
                profile=(dict(cached) if cached is not None else None)
                if (profile is None
                        or profile["selected_joint"]+1e-7<floor):
                    continue
                found=True
                profile.update(
                    selection_source=(
                        "joint_attainment_floor_milp"
                        if abs(floor-joint_attainment)<=1e-12 else
                        "descending_attainment_floor_milp"
                    ),
                    attainment_floor=floor,
                )
                if prefer_positive_lcb_profile(profile,best):
                    best=profile
            return found

        # Descend geometrically until at least one positive-LCB exact-feasible
        # witness appears. Then bisect upward to improve the certified common
        # floor without enumerating the oversized Cartesian product.
        upper=float(max(0.,joint_attainment))
        if direct is not None:
            evaluate_floor(upper)
            if best is None:
                return None
            best["attainment_floor_evaluations"]=len(evaluated_floors)
            best["attainment_floor_search_points"]=[
                float(value) for value in evaluated_floors
            ]
            return best
        lower=(upper if evaluate_floor(upper) else None)
        probe=upper/2.
        for _ in range(7 if upper>1e-12 else 0):
            if lower is not None:
                break
            if evaluate_floor(probe):
                lower=probe
                break
            upper=probe
            probe/=2.
        if lower is None:
            if ((evaluated_floors and evaluated_floors[-1]==0.)
                    or evaluate_floor(0.)):
                lower=0.
            else:
                return None
        for _ in range(6):
            if upper-lower<=1e-4:
                break
            midpoint=(lower+upper)/2.
            if evaluate_floor(midpoint):
                lower=midpoint
            else:
                upper=midpoint
        if best is None:
            return None
        best["attainment_floor_evaluations"]=len(evaluated_floors)
        best["attainment_floor_search_points"]=[
            float(value) for value in evaluated_floors
        ]
        return best

    balanced_targets=bool(cfg.get("joint_target_attainment",False))
    # Balance the mandates the user actually requested.  Clipping each target
    # to its independently attainable capacity before taking their common
    # ratio makes the reported attainment look much larger than the share of
    # the real 100%-deployment / 3x-turnover objective.  The attainment MILP
    # is well defined when either mandate is infeasible: its continuous score
    # simply settles below one.
    deployment_goal=target_utilization
    turnover_goal=minimum_turnover
    base_exact_frontier=enumerate_alpha_efficient(
        A,b,pooled_opening_terms,pooled_daily_terms,
        deployment_goal=deployment_goal,turnover_goal=turnover_goal,
    )
    capacity_exact=base_exact_frontier is not None
    if capacity_exact:
        maximum_deployment_integer=base_exact_frontier["deployment_integer"]
        maximum_turnover_integer=base_exact_frontier["turnover_integer"]
        capacity_method=(
            "exact grouped integer enumeration with exact pooled costs and "
            "nonnegative whole-ticket leave-one-out robust alpha"
        )
    else:
        maximum_deployment_integer=integer_capacity(
            cost,A,b,pooled_opening_terms,pooled_daily_terms,
            objective_opening=1.,
        )
        maximum_turnover_integer=integer_capacity(
            daily_turnover,A,b,pooled_opening_terms,pooled_daily_terms,
            objective_daily=1.,
        )
        capacity_method=(
            "conservative grouped-MILP witness with iterative exact negative-"
            "marginal-sleeve pruning; feasible lower bound, not a global capacity maximum"
        )
    maximum_deployment_metrics=exact_portfolio_metrics(maximum_deployment_integer)
    maximum_new_deployment=maximum_deployment_metrics["funding"]
    utilization_capacity=min(1.,existing_deployed_fraction+maximum_new_deployment)
    required_new_deployment=max(0.,target_utilization-existing_deployed_fraction)
    utilization_target_feasible=(required_new_deployment
                                  <=maximum_new_deployment+1e-9)
    maximum_turnover_metrics=exact_portfolio_metrics(maximum_turnover_integer)
    maximum_turnover=maximum_turnover_metrics["turnover"]
    turnover_floor_feasible=minimum_turnover<=maximum_turnover+1e-9
    joint_attainment=None
    joint_target_feasible=None
    joint_seed_deployment=None
    joint_seed_turnover=None
    authoritative_integer_seed=np.zeros(n)
    sharpe_indifference_active=False
    sharpe_indifference_exact=False
    sharpe_indifference=None
    sharpe_indifference_method=(
        "exact alpha-efficient grouped enumeration maximizing max-min "
        "deployment/turnover target attainment among portfolios whose own "
        "unannualized robust mean/SD ratio has a positive analytic one-standard-"
        "error lower bound, using each portfolio's smallest active-sleeve real "
        "daily history count; maximum-Sharpe retained as a diagnostic"
    )
    balanced_active=(not diagnostic_targets and balanced_targets
                     and deployment_goal>0 and turnover_goal>0)
    if diagnostic_targets:
        # Diagnostic targets remain visible as context, but are not
        # constraints or selection preferences.  In particular, turnover is
        # never a gate in this mode.  Seed the exact maximum-ratio point when
        # compact grouped enumeration proves one; the normal Sharpe frontier
        # below still validates every integer and all ordinary risk limits.
        enforced_deployment=0.
        enforced_turnover=0.
        if (objective=="net_sharpe" and capacity_exact
                and base_exact_frontier["sharpe_value"]>0):
            authoritative_integer_seed=(
                base_exact_frontier["sharpe_integer"].copy()
            )
    elif balanced_active:
        if capacity_exact:
            joint_seed=base_exact_frontier["joint_integer"]
            joint_attainment=base_exact_frontier["joint_value"]
        else:
            joint_seed,joint_attainment=joint_attainment_integer(
                A,b,deployment_goal,turnover_goal,
                pooled_opening_terms,pooled_daily_terms,
            )
        joint_metrics=exact_portfolio_metrics(joint_seed)
        joint_seed_deployment=(existing_deployed_fraction+joint_metrics["funding"])
        joint_seed_turnover=joint_metrics["turnover"]
        joint_target_feasible=(utilization_target_feasible and turnover_floor_feasible
                               and joint_attainment>=1-1e-7)
        sharpe_indifference_active=(objective=="net_sharpe"
                                    and not joint_target_feasible)
        if sharpe_indifference_active:
            # Capacity is useful as a diagnostic, not as an equality
            # constraint. Forcing the exact max-attainment point can compel
            # the optimizer to buy the worst positive-alpha marginal lots.
            enforced_deployment=0.
            enforced_turnover=0.
            if capacity_exact:
                sharpe_indifference=exact_positive_lcb_selection(
                    base_exact_frontier,A,b,deployment_goal,turnover_goal,
                    pooled_opening_terms,pooled_daily_terms,
                )
                if sharpe_indifference is not None:
                    sharpe_indifference_exact=True
                    sharpe_indifference["selection_source"]=(
                        "exact_grouped_enumeration"
                    )
                    authoritative_integer_seed=(
                        sharpe_indifference["selected_integer"].copy()
                    )
            else:
                sharpe_indifference=heuristic_positive_lcb_selection(
                    joint_seed,joint_attainment,A,b,
                    deployment_goal,turnover_goal,
                    pooled_opening_terms,pooled_daily_terms,
                )
                if sharpe_indifference is not None:
                    authoritative_integer_seed=(
                        sharpe_indifference["selected_integer"].copy()
                    )
                    if (sharpe_indifference["selection_source"]
                            =="joint_attainment_milp_seed"):
                        sharpe_indifference_method=(
                            "exact-feasible joint-attainment MILP seed selected "
                            "after same-attainment-floor tie-break probes found "
                            "no better exact-validated book under the alpha, "
                            "risk and positive own analytic one-standard-error "
                            "Sharpe-LCB checks; scalable feasible lower bound "
                            "because the grouped universe exceeds the exact "
                            "enumeration limit; maximum-Sharpe is diagnostic only"
                        )
                    elif (sharpe_indifference["selection_source"]
                          =="joint_attainment_floor_milp"):
                        sharpe_indifference_method=(
                            "same-floor grouped-MILP tie-break probes improved "
                            "the exact-feasible joint-attainment seed under the "
                            "deployment/turnover, robust-alpha, risk and positive "
                            "own one-standard-error Sharpe-LCB checks; scalable "
                            "feasible lower-bound heuristic, not a global optimum"
                        )
                    else:
                        sharpe_indifference_method=(
                            "deterministic descending and bisection common-"
                            "attainment-floor grouped-MILP search selected an "
                            "exact-feasible, alpha-efficient portfolio with a "
                            "positive own analytic one-standard-error Sharpe "
                            "lower bound; scalable feasible lower-bound heuristic, "
                            "not a global capacity or maximum-Sharpe claim"
                        )
                else:
                    zero=np.zeros(n)
                    sharpe_indifference={
                        "selected_integer":zero,
                        "selected_metrics":exact_portfolio_metrics(zero),
                        "selected_score":0.,
                        "selected_effective_days":None,
                        "selected_standard_error":None,
                        "selected_lower_bound":None,
                        "selected_deployment_ratio":0.,
                        "selected_turnover_ratio":0.,
                        "selected_joint":0.,
                        "selected_combined":0.,
                        "selection_source":"no_validated_positive_lcb_witness",
                        "attainment_floor_evaluations":None,
                        "attainment_floor_search_points":None,
                    }
                    sharpe_indifference_method=(
                        "no exact-feasible positive-own-LCB witness was found by "
                        "the joint seed or deterministic descending attainment-"
                        "floor search; maximum-Sharpe remains diagnostic only and "
                        "no oversized-universe trade is selected"
                    )
        else:
            enforced_total_deployment=deployment_goal*joint_attainment
            enforced_deployment=max(
                0.,enforced_total_deployment-existing_deployed_fraction
            )
            enforced_turnover=turnover_goal*joint_attainment
            authoritative_integer_seed=joint_seed.copy()
    else:
        # Backward-compatible sequential policy for research configurations
        # that have not opted into balanced target attainment.
        enforced_deployment=(required_new_deployment if utilization_target_feasible
                             else maximum_new_deployment)
        if enforced_deployment>0:
            A=np.vstack((A,-cost))
            b=np.append(b,-max(0.,enforced_deployment-1e-10))
            pooled_opening_terms=np.append(pooled_opening_terms,-1.)
            pooled_daily_terms=np.append(pooled_daily_terms,0.)
        if capacity_exact:
            conditional_frontier=enumerate_alpha_efficient(
                A,b,pooled_opening_terms,pooled_daily_terms,
            )
            conditional_turnover_integer=conditional_frontier["turnover_integer"]
        else:
            conditional_turnover_integer=integer_capacity(
                daily_turnover,A,b,pooled_opening_terms,pooled_daily_terms,
                objective_daily=1.,safe_fallback=maximum_deployment_integer,
            )
        maximum_turnover_integer=conditional_turnover_integer
        maximum_turnover_metrics=exact_portfolio_metrics(maximum_turnover_integer)
        maximum_turnover=maximum_turnover_metrics["turnover"]
        turnover_floor_feasible=minimum_turnover<=maximum_turnover+1e-9
        turnover_goal=min(minimum_turnover,maximum_turnover)
        enforced_turnover=turnover_goal
        authoritative_integer_seed=conditional_turnover_integer.copy()

    def turnover_witness_rows(decision_vector,margins):
        rows=[]
        for index,decisions in enumerate(decision_vector):
            if decisions<=0:
                continue
            candidate=cands[index]
            physical_batches=int(round(decisions*state_batches[index]))
            rows.append({
                "item":candidate.item,
                "name":candidate.name,
                "mode_id":(candidate.forecast or {}).get("mode_id"),
                "target":candidate.target,
                "listing_hours":candidate.listing_hours,
                "batches":physical_batches,
                "capital_turns_per_day":turns[index],
                "standalone_funding_gold":float(
                    cost[index]*decisions*equity/10000
                ),
                "standalone_daily_turnover_gold":float(
                    daily_turnover[index]*decisions*equity/10000
                ),
                "leave_one_ticket_out_robust_pnl_gold":float(
                    margins[index]*equity/10000
                ),
            })
        return rows

    maximum_turnover_margins=leave_one_ticket_out_margins(
        maximum_turnover_integer,maximum_turnover_metrics
    )
    maximum_turnover_witness=turnover_witness_rows(
        maximum_turnover_integer,maximum_turnover_margins
    )

    if balanced_active and enforced_deployment > 0:
        A = np.vstack((A, -cost))
        b = np.append(b, -max(0., enforced_deployment-1e-10))
        pooled_opening_terms=np.append(pooled_opening_terms,-1.)
        pooled_daily_terms=np.append(pooled_daily_terms,0.)
    if enforced_turnover > 0:
        # Gross daily funding throughput is the capital required for one lot,
        # multiplied by its modeled reinvestment cycles, divided by equity.
        # The negative row expresses a lower bound in A @ x <= b form.
        A = np.vstack((A, -daily_turnover))
        b = np.append(b, -enforced_turnover)
        pooled_opening_terms=np.append(pooled_opening_terms,0.)
        pooled_daily_terms=np.append(pooled_daily_terms,-1.)
    lp = linprog(-mu, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    lp_x=(lp.x if lp.success and lp.x is not None else None)
    exact_integer_seed=None
    if (authoritative_integer_seed.sum()
            and feasible_integer(authoritative_integer_seed,A,b,
                                 pooled_opening_terms,pooled_daily_terms)
            and alpha_efficient(authoritative_integer_seed)
            and exact_portfolio_metrics(
                authoritative_integer_seed
            )["robust_return"]>0):
        exact_integer_seed=authoritative_integer_seed.astype(float)
    if pooled_inputs:
        # The x-only LP cannot represent exact tier spend in funding/turnover
        # lower bounds.  Never let that relaxation veto a feasible integer
        # pooled portfolio; the augmented MILP is authoritative.
        pooled_seed=grouped_milp(
            mu,A,b,pooled_opening_terms,pooled_daily_terms,
            objective_daily=-1.,
        )
        pooled_seed=prune_negative_alpha_sleeves(pooled_seed)
        if (pooled_seed.sum()
                and feasible_integer(pooled_seed,A,b,
                                     pooled_opening_terms,pooled_daily_terms)
                and alpha_efficient(pooled_seed)
                and exact_portfolio_metrics(pooled_seed)["robust_return"]>0):
            exact_integer_seed=pooled_seed.astype(float)
    if lp_x is None or mu@lp_x<=0:
        lp_x=exact_integer_seed
    if lp_x is None or mu@lp_x<=0:
        reason = "Cash, inventory, depth or concentration limits leave no allocation"
        return [], {"reason": reason, "daily_notional_turnover_gold": 0,
                    "daily_capital_turnover_fraction": 0,
                    "funding_weighted_capital_turns_per_day": 0,
                    **diagnostic_target_fields,
                    **empty_relist_status}
    best, best_score = np.zeros(n), 0.
    frontier = []
    continuous_profit=(objective == "net_pnl" and cfg.get("execution_mode")=="continuous" and math.isinf(risk_cap)
                       and cfg.get("max_trades") is None)
    if sharpe_indifference_active and sharpe_indifference is not None:
        best=sharpe_indifference["selected_integer"].copy()
        best_score=float(sharpe_indifference["selected_score"])
        maximum=sharpe_indifference.get("maximum_integer")
        maximum_metrics=sharpe_indifference.get("maximum_metrics")
        selected_metrics=sharpe_indifference["selected_metrics"]
        maximum_row=None
        if maximum is not None and maximum_metrics is not None:
            maximum_row={
                "role":"maximum_modeled_sharpe_diagnostic",
                "expected_gold":float(
                    maximum_metrics["robust_return"]*equity/10000
                ),
                "sd_gold":math.sqrt(variance(maximum))*equity/10000,
                "daily_model_sharpe":float(
                    sharpe_indifference["maximum_score"]
                ),
                "daily_notional_turnover_gold":float(
                    maximum_metrics["turnover"]*equity/10000
                ),
                "daily_capital_turnover_fraction":float(
                    maximum_metrics["turnover"]
                ),
                "capital_utilization_fraction":float(min(
                    1.,existing_deployed_fraction+maximum_metrics["funding"]
                )),
            }
            frontier.append(maximum_row)
        if best.sum() and (maximum is None or not np.array_equal(best,maximum)):
            source=sharpe_indifference.get("selection_source")
            role=(
                "positive_own_lcb_joint_attainment_milp_lower_bound_selection"
                if source=="joint_attainment_milp_seed" else
                "positive_own_lcb_joint_attainment_floor_lower_bound_selection"
                if source=="joint_attainment_floor_milp" else
                "positive_own_lcb_attainment_floor_lower_bound_selection"
                if source=="descending_attainment_floor_milp" else
                "positive_own_lcb_joint_attainment_selection"
            )
            frontier.append({
                "role":role,
                "expected_gold":float(
                    selected_metrics["robust_return"]*equity/10000
                ),
                "sd_gold":math.sqrt(variance(best))*equity/10000,
                "daily_model_sharpe":best_score,
                "daily_notional_turnover_gold":float(
                    selected_metrics["turnover"]*equity/10000
                ),
                "daily_capital_turnover_fraction":float(
                    selected_metrics["turnover"]
                ),
                "capital_utilization_fraction":float(min(
                    1.,existing_deployed_fraction+selected_metrics["funding"]
                )),
            })
        elif best.sum() and maximum_row is not None:
            maximum_row["role"]=(
                "maximum_sharpe_diagnostic_and_positive_own_lcb_selection"
            )
    elif continuous_profit:
        # Candidate means already include fees, lost deposits, the stress
        # mixture and one standard error. Maximize that risk-adjusted net
        # run-rate directly; a pure maximum-Sharpe portfolio otherwise leaves
        # profitable capital idle simply because a smaller book has a higher ratio.
        if capacity_exact:
            final_profit_frontier=enumerate_alpha_efficient(
                A,b,pooled_opening_terms,pooled_daily_terms,
            )
            result=final_profit_frontier["return_integer"]
        else:
            result=prune_negative_alpha_sleeves(grouped_milp(
                mu,A,b,pooled_opening_terms,pooled_daily_terms,
                objective_daily=-1.,
            ))
        if (not feasible_integer(result,A,b,
                                 pooled_opening_terms,pooled_daily_terms)
                or not alpha_efficient(result)):
            result=(np.asarray(exact_integer_seed,dtype=float)
                    if exact_integer_seed is not None else np.zeros(n))
        if result.sum():
            best=result
            if best.sum() and feasible_integer(
                    best,A,b,pooled_opening_terms,pooled_daily_terms
            ) and alpha_efficient(best):
                metrics=exact_portfolio_metrics(best)
                best_score=float(metrics["robust_return"]/math.sqrt(variance(best)))
                frontier.append({"expected_gold":float(metrics["robust_return"]*equity/10000),
                                 "sd_gold":math.sqrt(variance(best))*equity/10000,
                                 "daily_model_sharpe":best_score,
                                 "daily_notional_turnover_gold":float(metrics["turnover"]*equity/10000),
                                 "daily_capital_turnover_fraction":float(metrics["turnover"])})
    else:
        def consider_integer(candidate,record=True):
            """Compare one exact feasible integer portfolio on modeled Sharpe."""
            nonlocal best,best_score
            candidate=np.rint(np.asarray(candidate,dtype=float))
            metrics=exact_portfolio_metrics(candidate)
            if candidate.sum()==0 or not feasible_integer(
                    candidate,A,b,pooled_opening_terms,pooled_daily_terms,
                    metrics=metrics):
                return False
            for index,row in enumerate(cands):
                if (row.robust_pnl*state_batches[index]*candidate[index]
                        < cfg["min_profit_gold"]*10000 and candidate[index]>0):
                    return False
            if not alpha_efficient(candidate,metrics):
                return False
            var=variance(candidate)
            if var>risk_cap+1e-8:
                return False
            exact_return=metrics["robust_return"]
            if exact_return<=0:
                return False
            score=float(exact_return/math.sqrt(var))
            improves=(score>best_score+1e-6
                      or (abs(score-best_score)<=1e-6
                          and exact_return>exact_portfolio_metrics(best)["robust_return"]))
            if record or improves:
                frontier.append({"expected_gold":float(exact_return*equity/10000),
                                 "sd_gold":math.sqrt(var)*equity/10000,
                                 "daily_model_sharpe":score,
                                 "daily_notional_turnover_gold":float(metrics["turnover"]*equity/10000),
                                 "daily_capital_turnover_fraction":float(metrics["turnover"])})
            if improves:
                best,best_score=candidate,score
            return True

        def exact_small_frontier(maximum_states=exact_grouped_state_limit):
            """Enumerate small grouped integer universes exactly.

            Price/duration/lot modes are mutually exclusive within an output,
            so each item contributes a zero choice plus its feasible integer
            mode quantities.  This proves the Sharpe optimum for compact test
            and live universes while declining before allocation when the
            Cartesian product would be large.
            """
            if grouped_options is None or grouped_state_count>maximum_states:
                return False
            for candidate in grouped_portfolios():
                consider_integer(candidate,record=False)
            return True

        # Preserve a feasible integer max-return point. It is especially
        # important when flooring a continuous frontier would fall just below
        # a minimum-turnover lower bound.
        if exact_integer_seed is not None:
            consider_integer(exact_integer_seed)
        integer_result=grouped_milp(
            mu,A,b,pooled_opening_terms,pooled_daily_terms,
            objective_daily=-1.,
        )
        if integer_result.sum():
            seed=integer_result
            for i, c in enumerate(cands):
                if (c.robust_pnl*state_batches[i]*seed[i]
                        < cfg["min_profit_gold"]*10000):
                    seed[i] = 0
            if (seed.sum() and feasible_integer(
                    seed,A,b,pooled_opening_terms,pooled_daily_terms)
                    and variance(seed) <= risk_cap+1e-8):
                consider_integer(seed)
        maximum_exact_return=(exact_portfolio_metrics(integer_result)["robust_return"]
                              if integer_result.sum() else 0.)
        for target in np.linspace(maximum_exact_return*.08,maximum_exact_return,14):
            cons = [{"type": "ineq", "fun": lambda x: b-A@x, "jac": lambda x: -A},
                    {"type": "ineq", "fun": lambda x, t=target: mu@x-t, "jac": lambda x: mu}]
            x0 = lp_x * target/(mu@lp_x)
            if enforced_turnover > 0 and daily_turnover@x0 < enforced_turnover:
                x0 = lp_x
            result = minimize(variance, x0, jac=jac, bounds=bounds,
                              constraints=cons, method="SLSQP", options={"maxiter": 250, "ftol": 1e-12})
            x = result.x
            if not result.success or np.any(A@x > b+1e-7) or variance(x) > risk_cap+1e-8:
                continue
            # Project the continuous minimum-variance point back into the
            # grouped integer universe. Flooring binary lot states discards
            # every fractional state and can leave only the max-return seed.
            # For a convex variance objective, minimizing its tangent subject
            # to the same return floor is a principled mixed-integer candidate.
            # Re-linearize a few times to expose multi-ticket combinations.
            target_a=np.vstack((A,-mu))
            target_b=np.append(b,-target)
            target_opening=np.append(pooled_opening_terms,0.)
            target_daily=np.append(pooled_daily_terms,1.)
            anchor=x
            seen_projections=set()
            for _ in range(4):
                gradient=jac(anchor)
                scale=max(1e-12,float(np.max(np.abs(gradient))))
                weights=-gradient/scale+1e-7*x/np.maximum(1,decision_upper)
                projected=grouped_milp(
                    weights,target_a,target_b,target_opening,target_daily,
                )
                signature=tuple(int(value) for value in projected)
                if not projected.sum() or signature in seen_projections:
                    break
                seen_projections.add(signature)
                consider_integer(projected)
                anchor=projected
            order=np.argsort(-(x*mu))
            keep=order if cfg.get("max_trades") is None else order[:cfg["max_trades"]]
            rounded = np.zeros(n)
            rounded[keep] = np.floor(x[keep]+1e-6)
            # The continuous relaxation may mix mutually exclusive duration
            # variants. Collapse it before integer validation. Exact grouped
            # MILP seeds above remain the authoritative feasible solutions for
            # binding deployment/turnover floors.
            priority=(daily_turnover if enforced_turnover>0 else
                      cost if enforced_deployment>0 else mu)
            for group in variant_groups:
                active=[index for index in group if rounded[index]>0]
                if len(active)>1:
                    winner=max(active,key=lambda index:rounded[index]*priority[index])
                    for index in active:
                        if index!=winner:
                            rounded[index]=0
            for i,c in enumerate(cands):
                if (c.robust_pnl*state_batches[i]*rounded[i]
                        < cfg["min_profit_gold"]*10000):
                    rounded[i] = 0
            if (rounded.sum()==0 or not feasible_integer(
                    rounded,A,b,pooled_opening_terms,pooled_daily_terms)
                    or variance(rounded)>risk_cap+1e-8):
                continue
            consider_integer(rounded)
        # A positive, feasible integer lot can disappear when every continuous
        # frontier point rounds below the minimum ticket. Compare single tickets too.
        for i,c in enumerate(cands):
            step=A[:,i]>0
            upper=min(int(decision_upper[i]),math.floor(min(b[step]/A[step,i])+1e-7))
            per_decision_pnl=c.robust_pnl*state_batches[i]
            lower=(max(1,math.ceil(cfg["min_profit_gold"]*10000/per_decision_pnl))
                   if per_decision_pnl>0 else upper+1)
            for lots in range(lower,upper+1):
                x=np.zeros(n)
                x[i]=lots
                consider_integer(x)
        # Small grouped universes are cheap enough to solve exactly and serve
        # as a correctness backstop for the projection heuristic above.
        exact_small_frontier()
    integer = best.copy()
    if (not feasible_integer(integer,A,b,pooled_opening_terms,pooled_daily_terms)
            or variance(integer) > risk_cap+1e-8
            or not alpha_efficient(integer)):
        return [], {"reason": "Rounded allocation violated a risk, utilization or turnover constraint",
                    "daily_notional_turnover_gold": 0,
                    "daily_capital_turnover_fraction": 0,
                    "funding_weighted_capital_turns_per_day": 0,
                    **diagnostic_target_fields,
                    **empty_relist_status}
    for i,c in enumerate(cands):
        if (integer[i] and c.robust_pnl*state_batches[i]*integer[i]
                < cfg["min_profit_gold"]*10000):
            integer[i]=0
    metrics=exact_portfolio_metrics(integer)
    dp_regret_status = "disabled"
    if (cfg.get("deployment_preserving_4h_regret_enabled", False)
            and metrics["funding"] > 1e-12):
        min_retain = float(cfg.get("min_deployment_retention_fraction", 0.95))
        target_regret = float(cfg.get("target_portfolio_4h_regret_ratio", 0.05))
        base_regret_info = portfolio_regret_summary(cands, integer, state_batches)
        if base_regret_info["portfolio_4h_regret_covered_positions"] <= 0:
            dp_regret_status = "no_regret_coverage"
        elif base_regret_info["portfolio_expected_4h_regret_ratio"] <= target_regret + 1e-6:
            dp_regret_status = "already_below_target"
        else:
            regret_cost = np.zeros(n)
            for idx, cand in enumerate(cands):
                fc = cand.forecast or {}
                reg = fc.get("expected_4h_regret_copper")
                if reg is not None and not isinstance(reg, bool) and math.isfinite(float(reg)):
                    indivisible = bool(fc.get("indivisible_lot", False))
                    reg_per_dec = float(reg) if indivisible else float(reg) * float(state_batches[idx])
                    regret_cost[idx] = reg_per_dec / equity
                else:
                    regret_cost[idx] = base_regret_info["portfolio_expected_4h_regret_ratio"] * cost[idx]
            required_funding = min_retain * metrics["funding"]
            reg_A = np.vstack((base_A, -cost))
            reg_b = np.append(base_b, -max(0., required_funding - 1e-9))
            reg_open = np.append(base_opening_terms, 0.)
            reg_daily = np.append(base_daily_terms, 0.)
            obj_weights = -regret_cost + 0.08 * mu
            candidate_x = None
            dp_deadline = time.monotonic() + 2.5
            for _ in range(15):
                if time.monotonic() > dp_deadline:
                    break
                candidate_x = grouped_milp(
                    obj_weights, reg_A, reg_b,
                    opening_terms=reg_open, daily_terms=reg_daily,
                    objective_daily=-0.08,
                )
                if candidate_x is None or not np.any(candidate_x > 0):
                    break
                for idx, cand in enumerate(cands):
                    if (candidate_x[idx]
                            and cand.robust_pnl * state_batches[idx] * candidate_x[idx]
                            < cfg["min_profit_gold"] * 10000):
                        candidate_x[idx] = 0
                if not np.any(candidate_x > 0):
                    break
                cand_m = exact_portfolio_metrics(candidate_x)
                margins_m = leave_one_ticket_out_margins(candidate_x, cand_m)
                neg_indices = [
                    idx for idx, val in margins_m.items()
                    if val < -marginal_alpha_tolerance
                ]
                if not neg_indices:
                    break
                # Ban all negative-marginal-alpha sleeves in this solution at once
                # and re-solve so the MILP preserves >= required_funding with positive-alpha sleeves.
                for bad_i in neg_indices:
                    cut = np.zeros(n)
                    cut[bad_i] = 1.0
                    reg_A = np.vstack((reg_A, cut))
                    reg_b = np.append(reg_b, 0.0)
                    reg_open = np.append(reg_open, 0.0)
                    reg_daily = np.append(reg_daily, 0.0)
            if candidate_x is None or not np.any(candidate_x > 0):
                dp_regret_status = "milp_empty"
            else:
                cand_metrics = exact_portfolio_metrics(candidate_x)
                cand_regret_info = portfolio_regret_summary(cands, candidate_x, state_batches)
                margins_final = leave_one_ticket_out_margins(candidate_x, cand_metrics)
                if not np.any(candidate_x > 0):
                    dp_regret_status = "pruned_empty"
                elif not all(v >= -marginal_alpha_tolerance for v in margins_final.values()):
                    dp_regret_status = "negative_marginal_alpha"
                elif not feasible_integer(candidate_x, base_A, base_b, base_opening_terms, base_daily_terms, metrics=cand_metrics):
                    dp_regret_status = "infeasible_after_prune"
                elif variance(candidate_x) > risk_cap + 1e-8:
                    dp_regret_status = "risk_cap_exceeded"
                elif cand_metrics["funding"] < required_funding - 1e-7:
                    dp_regret_status = f"funding_below_floor:{cand_metrics['funding']:.4f}<{required_funding:.4f}"
                elif cand_metrics["robust_return"] <= 1e-12:
                    dp_regret_status = "nonpositive_return"
                elif cand_regret_info["portfolio_expected_4h_regret_ratio"] >= base_regret_info["portfolio_expected_4h_regret_ratio"] - 1e-6:
                    dp_regret_status = f"no_improvement:{cand_regret_info['portfolio_expected_4h_regret_ratio']:.4f}>={base_regret_info['portfolio_expected_4h_regret_ratio']:.4f}"
                else:
                    integer = candidate_x
                    metrics = cand_metrics
                    dp_regret_status = f"applied:{base_regret_info['portfolio_expected_4h_regret_ratio']:.4f}->{cand_regret_info['portfolio_expected_4h_regret_ratio']:.4f}"
    selected_margins=leave_one_ticket_out_margins(integer,metrics)
    detail_by_item={row["item"]:row for row in metrics["details"]}
    opening_share=np.zeros(n)
    daily_share=np.zeros(n)
    for spec in pooled_inputs:
        detail=detail_by_item[spec["item"]]
        opening_total=float(spec["opening_units"]@integer)
        daily_total=float(spec["daily_units"]@integer)
        for index in range(n):
            if not integer[index]:
                continue
            if opening_total:
                opening_share[index]+=detail["opening_adjustment_copper"]*(
                    spec["opening_units"][index]*integer[index]/opening_total
                )
            if daily_total:
                daily_share[index]+=detail["daily_adjustment_copper"]*(
                    spec["daily_units"][index]*integer[index]/daily_total
                )

    aggregate_cost_ceilings={
        row["item"]:row["opening_spend_copper"] for row in metrics["details"]
        if row["opening_units"]
    }
    plan = []
    for i, c in enumerate(cands):
        decisions = int(integer[i])
        physical_batches=int(decisions*state_batches[i])
        if (decisions and c.robust_pnl*physical_batches
                >= cfg["min_profit_gold"]*10000):
            turns_i=float((c.forecast or {}).get("capital_turns_per_day",1))
            ticket_relist_reserve=(
                physical_batches*c.deposit*relist_reserve_cycles
            )
            ticket_reprice_deposit_cash=(
                state_reprice_deposit_cash[i]*equity*decisions
            )
            ticket_operational_reserve=(
                ticket_relist_reserve+ticket_reprice_deposit_cash
            )
            per_cycle_delta=(daily_share[i]/max(physical_batches*turns_i,1e-12))
            per_opening_delta=opening_share[i]/physical_batches
            forecast=dict(c.forecast or {})
            forecast.update(
                shared_input_pooling="exact ordered aggregate ladder",
                shared_input_total_cost_ceilings=aggregate_cost_ceilings,
                pooled_opening_input_surcharge=float(opening_share[i]),
                pooled_daily_input_surcharge=float(daily_share[i]),
                pooled_input_cost_delta_per_batch=float(per_cycle_delta),
                standalone_entry_cost=float(c.cost),
                entry_cost=float(c.cost+per_cycle_delta),
                cash_profit_if_sold=(float(forecast.get("cash_profit_if_sold",0))
                                     -per_cycle_delta),
            )
            for field in ("unweighted_mean_pnl","unweighted_robust_pnl"):
                if field in forecast:
                    forecast[field]=float(forecast[field])-per_cycle_delta
            for field in ("daily_mean_pnl","daily_robust_pnl",
                          "unweighted_daily_mean_pnl","unweighted_daily_robust_pnl"):
                if field in forecast:
                    forecast[field]=float(forecast[field])-per_cycle_delta*turns_i
            input_prices=dict(c.input_prices)
            for ingredient in c.inputs:
                pooled=detail_by_item.get(int(ingredient))
                if pooled and pooled["opening_units"]:
                    input_prices[ingredient]=pooled["opening_unit_ceiling"]
            ticket_cash_required=physical_batches*(c.cost+c.deposit)+opening_share[i]
            ticket_expected_daily_pnl=physical_batches*c.robust_pnl*turns_i-daily_share[i]
            ticket_release_hours=float(decision_release_hours[i])
            ticket_locked_copper_hours=float(ticket_cash_required*decision_occupancy_hours[i])
            ticket_pnl_per_ch=(float(ticket_expected_daily_pnl/ticket_locked_copper_hours)
                               if ticket_locked_copper_hours>1e-9 else 0.)
            forecast.update(
                expected_cash_release_hours=ticket_release_hours,
                state_locked_copper_hours=ticket_locked_copper_hours,
                robust_pnl_per_copper_hour=ticket_pnl_per_ch,
            )
            if isinstance(forecast.get("ex_ante_estimates"), dict):
                ea=dict(forecast["ex_ante_estimates"])
                ea.update(
                    modeled_batches=physical_batches,
                    modeled_output_units=physical_batches*c.output,
                    modeled_entry_cost_copper=float(physical_batches*c.cost+opening_share[i]),
                    modeled_deposit_copper=float(physical_batches*c.deposit),
                    modeled_funding_copper=float(ticket_cash_required),
                    expected_mean_pnl_copper=float(
                        physical_batches*c.mean_pnl*turns_i-daily_share[i]
                    ),
                    expected_robust_pnl_copper=float(ticket_expected_daily_pnl),
                    expected_cash_release_hours=ticket_release_hours,
                    expected_locked_copper_hours=ticket_locked_copper_hours,
                    robust_pnl_per_copper_hour=ticket_pnl_per_ch,
                )
                forecast["ex_ante_estimates"]=ea
            row={**asdict(c),
                         "input_prices":input_prices,
                         "cost":c.cost+per_cycle_delta,
                         "mean_pnl":c.mean_pnl-per_cycle_delta,
                         "robust_pnl":c.robust_pnl-per_cycle_delta,
                         "stress_pnl":c.stress_pnl-per_cycle_delta,
                         "forecast":forecast,
                         "batches": physical_batches,
                         "craft_queue_minutes":float(daily_craft_minutes[i]*integer[i]),
                         "allocation_decisions":decisions,
                         "quantity": physical_batches*c.output,
                         "cash_required": ticket_cash_required,
                         "expected_pnl": physical_batches*(c.robust_pnl-per_cycle_delta),
                         "expected_daily_pnl":ticket_expected_daily_pnl,
                         "expected_cash_release_hours":ticket_release_hours,
                         "locked_copper_hours":ticket_locked_copper_hours,
                         "robust_pnl_per_copper_hour":ticket_pnl_per_ch,
                         "marginal_robust_pnl_per_copper_hour":forecast.get(
                             "marginal_robust_pnl_per_copper_hour"
                         ),
                         "leave_one_ticket_out_robust_pnl":(
                             selected_margins[i]*equity
                         ),
                         "relist_reserve":ticket_relist_reserve,
                         "additional_reprice_deposit_cash":ticket_reprice_deposit_cash,
                         "operational_reserve":ticket_operational_reserve,
                         "cash_required_with_relist_reserve":(
                             ticket_cash_required+ticket_operational_reserve
                         ),
                         "capital_turns_per_day":turns_i}
            plan.append(row)
        else:
            integer[i] = 0
    # Shared acquisition slippage is deterministic conditional on the current
    # ladder.  Subtract it from every path in full after evidence weighting;
    # covariance is unchanged, while alpha, CVaR and Sharpe all use exact cost.
    pnl = scenario_per_decision@integer-metrics["daily_adjustment"]*equity
    total = pnl + base*equity
    ordered = np.sort(total)
    cvar = -float(ordered[:max(1,int(len(total)*.05))].mean())
    modeled_sd = math.sqrt(variance(integer))*equity
    funding = metrics["funding"]
    turnover = metrics["turnover"]
    utilization = min(1.,existing_deployed_fraction+funding)
    selected_mandate_attainment=(
        min(
            utilization/target_utilization if target_utilization else 1.,
            turnover/minimum_turnover if minimum_turnover else 1.,
        )
        if target_utilization or minimum_turnover else None
    )
    joint_attainment_seed_score=joint_attainment

    # In an oversized grouped universe, the independently optimized capacity
    # searches are conservative feasible witnesses rather than global maxima.
    # The ultimately selected portfolio is itself another exact-feasible
    # witness, so a reported capacity lower bound can never sit below it.
    if utilization>utilization_capacity+1e-12:
        utilization_capacity=utilization
        maximum_deployment_integer=integer.copy()
        maximum_deployment_metrics=metrics
        maximum_new_deployment=funding
    if turnover>maximum_turnover+1e-12:
        maximum_turnover=turnover
        maximum_turnover_integer=integer.copy()
        maximum_turnover_metrics=metrics
        maximum_turnover_margins=selected_margins
        maximum_turnover_witness=turnover_witness_rows(
            integer,selected_margins
        )
    utilization_target_feasible=(
        utilization_target_feasible
        or utilization+1e-9>=target_utilization
    )
    turnover_floor_feasible=(
        turnover_floor_feasible
        or turnover+1e-9>=minimum_turnover
    )
    assert utilization_capacity+1e-9>=utilization
    assert maximum_turnover+1e-9>=turnover
    deployed_gold = utilization*equity/10000
    cash_on_hand = max(0.,raw_cash-funding*equity)
    planned_relist_cash=float(relist_reserve@integer*equity)
    planned_reprice_deposit_cash=float(
        state_reprice_deposit_cash@integer*equity
    )
    planned_operational_reserve=(
        planned_relist_cash+planned_reprice_deposit_cash
    )
    total_relist_cash=existing_relist_reserve+planned_relist_cash
    total_operational_reserve=(
        existing_relist_reserve+planned_operational_reserve
    )
    new_operating_cash=funding*equity+planned_operational_reserve
    discretionary_idle_cash=max(0.,cash_on_hand-total_operational_reserve)
    daily_input_demand = []
    for ingredient, capacity in sorted(daily_ingredient_caps.items()):
        units = float(sum(
            c.inputs.get(ingredient, 0) * daily_priced_batches[index] * integer[index]
            for index, c in enumerate(cands)
        ))
        if units:
            demand_row={
                "item":ingredient,"units":units,"capacity":float(capacity),
                "utilization":units/capacity if capacity else None,
            }
            pooled=detail_by_item.get(int(ingredient))
            if pooled:
                demand_row.update(
                    pooled_exact_spend_gold=pooled["daily_spend_copper"]/10000,
                    standalone_spend_already_charged_gold=(
                        pooled["daily_already_charged_copper"]/10000
                    ),
                    shared_input_cost_adjustment_gold=(
                        pooled["daily_adjustment_copper"]/10000
                    ),
                )
            daily_input_demand.append(demand_row)
    exact_robust_return=metrics["robust_return"]
    maximum_sharpe_score=None
    maximum_sharpe_standard_error=None
    maximum_sharpe_effective_days=None
    maximum_sharpe_floor=None
    maximum_sharpe_upper=None
    maximum_sharpe_metrics=None
    maximum_sharpe_integer=None
    if (objective=="net_sharpe" and capacity_exact
            and base_exact_frontier["sharpe_value"]>0):
        maximum_sharpe_score=float(base_exact_frontier["sharpe_value"])
        maximum_sharpe_integer=base_exact_frontier["sharpe_integer"]
        maximum_sharpe_metrics=base_exact_frontier["sharpe_metrics"]
        maximum_sharpe_effective_days=effective_history_days(
            maximum_sharpe_integer
        )
        maximum_sharpe_standard_error=sharpe_standard_error(
            maximum_sharpe_score,maximum_sharpe_effective_days
        )
        maximum_sharpe_floor=max(
            0.,maximum_sharpe_score-maximum_sharpe_standard_error
        )
        maximum_sharpe_upper=(maximum_sharpe_score
                              +maximum_sharpe_standard_error)
    selected_sharpe=(float(exact_robust_return*equity/modeled_sd)
                     if integer.sum() and modeled_sd else None)
    selected_sharpe_effective_days=(
        effective_history_days(integer) if selected_sharpe is not None else None
    )
    selected_sharpe_standard_error=(
        sharpe_standard_error(selected_sharpe,selected_sharpe_effective_days)
        if selected_sharpe is not None else None
    )
    selected_sharpe_lower_bound=(
        selected_sharpe-selected_sharpe_standard_error
        if selected_sharpe is not None else None
    )
    selected_sharpe_upper_bound=(
        selected_sharpe+selected_sharpe_standard_error
        if selected_sharpe is not None else None
    )
    regret_summary = portfolio_regret_summary(cands, integer, state_batches)
    regret_summary["deployment_preserving_4h_regret_status"] = dp_regret_status
    cvar_lambda = float(cfg.get("cvar_velocity_penalty_lambda", 0.25))
    locked_ch_total = float(metrics["locked_equity_hours"] * equity)
    cvar_adj_velocity = (
        (exact_robust_return * equity - cvar_lambda * cvar) / locked_ch_total
        if locked_ch_total > 1e-9 else 0.0
    )
    regret_summary["portfolio_cvar95_gold"] = float(cvar) / 10000.0
    regret_summary["portfolio_cvar95_adjusted_pnl_per_copper_hour"] = float(cvar_adj_velocity)
    regret_summary["cvar_velocity_penalty_lambda"] = cvar_lambda
    return plan, {"cash_budget_gold": cash/10000,
                  "craft_queue_minutes_budget":craft_queue_budget,
                  "craft_queue_minutes_used":float(daily_craft_minutes@integer),
                  "cash_required_gold": funding*equity/10000,
                  "robust_expected_new_pnl_gold": exact_robust_return*equity/10000,
                  **regret_summary,
                  "pooled_opening_input_cost_gold":sum(
                      row["opening_spend_copper"] for row in metrics["details"]
                  )/10000,
                  "pooled_daily_input_cost_gold":sum(
                      row["daily_spend_copper"] for row in metrics["details"]
                  )/10000,
                  "standalone_daily_input_cost_charged_gold":sum(
                      row["daily_already_charged_copper"] for row in metrics["details"]
                  )/10000,
                  "shared_opening_input_cost_adjustment_gold":(
                      metrics["opening_adjustment"]*equity/10000
                  ),
                  "shared_daily_input_cost_adjustment_gold":(
                      metrics["daily_adjustment"]*equity/10000
                  ),
                  "shared_input_cost_method":(
                      "exact ordered aggregate ladder for compatible frontier modes; "
                      "positive acquisition-cost correction over standalone charged basis; "
                      "conservative one-output-family exclusivity fallback otherwise"
                  ),
                  "shared_input_exclusivity_fallback":pooled_exclusive_diagnostics,
                  "existing_deployed_capital_gold":existing_deployed/10000,
                  "new_deployed_capital_gold":funding*equity/10000,
                  "deployed_capital_gold":deployed_gold,
                  "capital_utilization_fraction":utilization,
                  "capital_utilization_target":target_utilization,
                  "capital_utilization_capacity":utilization_capacity,
                  "capital_utilization_capacity_is_lower_bound":not capacity_exact,
                  "capital_utilization_effective_goal":(
                      0. if diagnostic_targets else deployment_goal
                  ),
                  "capital_utilization_effective_floor":(
                      0. if diagnostic_targets else
                      existing_deployed_fraction+enforced_deployment
                  ),
                  "capital_utilization_target_met":utilization+1e-9>=target_utilization,
                  "capital_utilization_target_feasible":utilization_target_feasible,
                  "capital_utilization_shortfall_gold":max(0.,target_utilization*equity-utilization*equity)/10000,
                  "idle_cash_gold":cash_on_hand/10000,
                  "cash_on_hand_after_deployment_gold":cash_on_hand/10000,
                  "existing_relist_reserve_gold":existing_relist_reserve/10000,
                  "planned_relist_reserve_gold":planned_relist_cash/10000,
                  "total_relist_reserve_gold":total_relist_cash/10000,
                  "planned_additional_reprice_deposit_cash_gold":(
                      planned_reprice_deposit_cash/10000
                  ),
                  "planned_operational_reserve_gold":(
                      planned_operational_reserve/10000
                  ),
                  "total_operational_reserve_gold":(
                      total_operational_reserve/10000
                  ),
                  "new_book_deployment_ratio":(funding*equity/new_operating_cash
                                                if new_operating_cash else None),
                  "new_operating_funding_gold":new_operating_cash/10000,
                  "cash_required_with_relist_reserve_gold":new_operating_cash/10000,
                  "cash_required_with_operational_reserve_gold":new_operating_cash/10000,
                  "total_book_operating_deployment_ratio":(
                      deployed_gold/(deployed_gold+total_operational_reserve/10000)
                      if deployed_gold+total_operational_reserve/10000 else None),
                  "funded_relist_reserve_gold":min(cash_on_hand,total_relist_cash)/10000,
                  "relist_reserve_shortfall_gold":max(0,total_relist_cash-cash_on_hand)/10000,
                  "funded_operational_reserve_gold":(
                      min(cash_on_hand,total_operational_reserve)/10000
                  ),
                  "operational_reserve_shortfall_gold":(
                      max(0,total_operational_reserve-cash_on_hand)/10000
                  ),
                  "discretionary_idle_cash_gold":discretionary_idle_cash/10000,
                  "relist_reserve_cycles":relist_reserve_cycles,
                  "daily_notional_turnover_gold": turnover*equity/10000,
                  "daily_capital_turnover_fraction": turnover,
                  "daily_capital_turnover_target":minimum_turnover,
                  "daily_capital_turnover_capacity":maximum_turnover,
                  "daily_capital_turnover_capacity_is_lower_bound":not capacity_exact,
                  "daily_turnover_capacity_deployment_fraction":min(
                      1.,existing_deployed_fraction+maximum_turnover_metrics["funding"]
                  ),
                  "daily_turnover_capacity_robust_pnl_gold":(
                      maximum_turnover_metrics["robust_return"]*equity/10000
                  ),
                  "daily_turnover_capacity_witness":maximum_turnover_witness,
                  "alpha_efficient_capacity_method":capacity_method,
                  "alpha_efficient_capacity_exact":capacity_exact,
                  "alpha_efficient_grouped_state_count":grouped_state_count,
                  "exact_grouped_state_limit":exact_grouped_state_limit,
                  "minimum_selected_leave_one_ticket_out_robust_pnl_gold":(
                      min(selected_margins.values())*equity/10000
                      if selected_margins else None
                  ),
                  "minimum_turnover_capacity_leave_one_ticket_out_robust_pnl_gold":(
                      min(maximum_turnover_margins.values())*equity/10000
                      if maximum_turnover_margins else None
                  ),
                  "daily_capital_turnover_effective_goal":(
                      0. if diagnostic_targets else turnover_goal
                  ),
                  "daily_capital_turnover_effective_floor":(
                      0. if diagnostic_targets else enforced_turnover
                  ),
                  "daily_capital_turnover_target_met":turnover+1e-9 >= minimum_turnover,
                  "daily_capital_turnover_target_feasible":turnover_floor_feasible,
                  "funding_weighted_capital_turns_per_day": turnover/funding if funding else 0,
                  "joint_target_attainment_enabled":balanced_targets,
                  "joint_target_attainment":selected_mandate_attainment,
                  "joint_attainment_seed_score":joint_attainment_seed_score,
                  "mandate_target_attainment":selected_mandate_attainment,
                  "capacity_normalized_deployment_fraction":(
                      utilization/utilization_capacity if utilization_capacity else None
                  ),
                  "capacity_normalized_turnover_fraction":(
                      turnover/maximum_turnover if maximum_turnover else None
                  ),
                  "joint_target_feasible":joint_target_feasible,
                  "joint_attainment_seed_deployment_fraction":joint_seed_deployment,
                  "joint_attainment_seed_turnover_fraction":joint_seed_turnover,
                  "daily_input_demand":daily_input_demand,
                  "existing_inventory_sd_gold": math.sqrt(basevar)*equity/10000,
                  "total_book_sd_gold": modeled_sd/10000,
                  "total_book_cvar95_gold": max(0,cvar)/10000,
                  "daily_model_sharpe":selected_sharpe,
                  "selected_modeled_sharpe_effective_days":(
                      selected_sharpe_effective_days
                  ),
                  "selected_modeled_sharpe_standard_error":(
                      selected_sharpe_standard_error
                  ),
                  "selected_modeled_sharpe_one_se_lower_bound":(
                      selected_sharpe_lower_bound
                  ),
                  "selected_modeled_sharpe_one_se_upper_bound":(
                      selected_sharpe_upper_bound
                  ),
                  "selected_modeled_sharpe_one_se_lower_bound_positive":(
                      selected_sharpe_lower_bound is not None
                      and selected_sharpe_lower_bound>0
                  ),
                  "selected_in_sample_analytic_ratio_standard_error":(
                      selected_sharpe_standard_error
                  ),
                  "selected_in_sample_analytic_ratio_one_se_lower_bound":(
                      selected_sharpe_lower_bound
                  ),
                  "selected_in_sample_analytic_ratio_one_se_upper_bound":(
                      selected_sharpe_upper_bound
                  ),
                  "modeled_ratio_band_selection_adjusted":False,
                  "prospective_validated":False,
                  **diagnostic_target_fields,
                  "sharpe_indifference_fallback_active":(
                      sharpe_indifference_active
                  ),
                  "sharpe_indifference_exact":sharpe_indifference_exact,
                  "sharpe_indifference_selection_source":(
                      sharpe_indifference.get("selection_source")
                      if sharpe_indifference is not None else None
                  ),
                  "sharpe_indifference_attainment_floor":(
                      sharpe_indifference.get("attainment_floor")
                      if sharpe_indifference is not None else None
                  ),
                  "sharpe_indifference_attainment_floor_evaluations":(
                      sharpe_indifference.get("attainment_floor_evaluations")
                      if sharpe_indifference is not None else None
                  ),
                  "sharpe_indifference_attainment_floor_search_points":(
                      sharpe_indifference.get("attainment_floor_search_points")
                      if sharpe_indifference is not None else None
                  ),
                  "sharpe_indifference_method":(
                      sharpe_indifference_method
                      if sharpe_indifference_active else None
                  ),
                  "maximum_modeled_sharpe":maximum_sharpe_score,
                  "maximum_modeled_sharpe_standard_error":(
                      maximum_sharpe_standard_error
                  ),
                  "maximum_modeled_sharpe_effective_days":(
                      maximum_sharpe_effective_days
                  ),
                  "maximum_modeled_sharpe_one_se_lower_bound":(
                      maximum_sharpe_floor
                  ),
                  "maximum_modeled_sharpe_one_se_upper_bound":(
                      maximum_sharpe_upper
                  ),
                  "maximum_sharpe_capital_utilization_fraction":(
                      min(1.,existing_deployed_fraction
                          +maximum_sharpe_metrics["funding"])
                      if maximum_sharpe_metrics is not None else None
                  ),
                  "maximum_sharpe_daily_capital_turnover_fraction":(
                      maximum_sharpe_metrics["turnover"]
                      if maximum_sharpe_metrics is not None else None
                  ),
                  "maximum_sharpe_robust_expected_pnl_gold":(
                      maximum_sharpe_metrics["robust_return"]*equity/10000
                      if maximum_sharpe_metrics is not None else None
                  ),
                  "selected_sharpe_difference_from_maximum":(
                      maximum_sharpe_score-selected_sharpe
                      if maximum_sharpe_score is not None
                      and selected_sharpe is not None else None
                  ),
                  "selected_sharpe_within_one_standard_error":(
                      selected_sharpe is not None
                      and maximum_sharpe_floor is not None
                      and selected_sharpe+1e-12>=maximum_sharpe_floor
                  ),
                  "sharpe_indifference_selected_deployment_target_ratio":(
                      sharpe_indifference["selected_deployment_ratio"]
                      if sharpe_indifference is not None else None
                  ),
                  "sharpe_indifference_selected_turnover_target_ratio":(
                      sharpe_indifference["selected_turnover_ratio"]
                      if sharpe_indifference is not None else None
                  ),
                  "sharpe_indifference_selected_joint_attainment":(
                      sharpe_indifference["selected_joint"]
                      if sharpe_indifference is not None else None
                  ),
                  "portfolio_locked_copper_hours":float(
                      metrics["locked_equity_hours"]*equity
                  ),
                  "portfolio_weighted_cash_release_hours":(
                      float(metrics["weighted_cash_release_hours"])
                      if funding>1e-12 else None
                  ),
                  "portfolio_robust_pnl_per_copper_hour":float(
                      metrics["pnl_per_copper_hour"]
                  ),
                  "frontier": frontier,
                  "method": ((
                      sharpe_indifference_method
                      + "; no infeasible capacity equality imposed; model estimate, "
                        "not realized Sharpe"
                      if sharpe_indifference_active else (
                              "MILP maximizing stress- and uncertainty-adjusted "
                              "net daily run-rate; model estimate"
                              if continuous_profit else
                              "SLSQP efficient-frontier relaxation with grouped "
                              "mixed-integer variance-tangent projections and "
                              "exact small-universe enumeration maximizing modeled "
                              "net Sharpe"
                              + (" with balanced deployment/turnover hard floors"
                                 if balanced_active else "")
                              + (" subject to a gross daily capital-turnover floor"
                                 if enforced_turnover else "")
                              + "; exact constraint revalidation; model estimate, "
                              "not realized Sharpe"
                          )
                  ) + ("; exact alpha-efficient grouped capacity enumeration"
                       if capacity_exact else
                       "; conservative alpha-efficient capacity lower-bound heuristic"))}

def legacy_research(db, cfg, now=None):
    now = int(now or time.time())
    cfg=dict(cfg)
    today=datetime.fromtimestamp(now,ZoneInfo(cfg["timezone"])).strftime("%Y-%m-%d")
    ts, prices = market(db, cfg["house"], now)
    infos = item_map(db)
    holdings, warnings = inventory(db, cfg, prices, infos, now)
    balance=None
    if cfg.get('capital_mode')=='addon':
        from .balance import addon_balance
        balance=addon_balance(db,cfg,holdings,now)
        cfg['equity_gold']=balance['risk_equity']/10000
        cfg['liquid_gold']=balance['cash']/10000
        cfg['capital_as_of']=datetime.fromtimestamp(balance['cash_at'],ZoneInfo(cfg['timezone'])).isoformat()
        budget_fresh=not balance['blocking_reasons']
        warnings.extend(balance['blocking_reasons'])
        unknown=0
    else:
        budget_fresh=(cfg.get('capital_as_of') or '')[:10]==today
        unknown=max(0,cfg['equity_gold']*10000-cfg['liquid_gold']*10000-sum(h['value'] for h in holdings))
    if cfg['equity_gold']<=0:
        # Report a zero-capital state without dividing by zero or inventing funding.
        return {'ts':now,'feed_ts':ts,'config':cfg,'inventory':holdings,'warnings':warnings,
                'balance_sheet':balance,'history_days':0,'rejected_counts':{},'plan':[],
                'risk':{'reason':'No positive recorded equity; refresh the addon balances'},'candidates':[],
                'coverage':{'priced_items':len(prices),'known_items':len(infos)}}
    risk_holdings = holdings + ([{"item":-1,"cluster":"unreconciled","value":unknown}] if unknown>0 else [])
    if unknown > 10000:
        warnings.append(f"{unknown/10000:.2f}g of the user's estimated total capital is not explained by cash plus the discounted saved-inventory marks. It is included as uncertain market exposure in portfolio risk, not assumed to be spare cash or a proven loss.")
    returns, stats = historical(db, cfg, prices, now)
    cands, rejects = candidates(db, cfg, prices, infos, stats, now, ts)
    held_qty = defaultdict(float)
    for h in holdings: held_qty[h["item"]] += h["qty"]
    for c in cands:
        c.max_batches = max(0,c.max_batches-math.ceil(held_qty[c.item]/c.output))
    cands = [c for c in cands if c.max_batches>0]
    # Keep computational work bounded before scenario evaluation without claiming this is a global optimum.
    cands.sort(key=lambda c: c.output*c.target*(1-cfg["faction_cut"])/(c.cost+c.deposit), reverse=True)
    cands = cands[:120]
    matrix, base = simulate(cands, risk_holdings, stats, returns, cfg)
    qualified = [i for i,c in enumerate(cands) if c.robust_pnl > 0 and c.robust_pnl/c.cost >= cfg["min_robust_roi"]]
    qualified.sort(key=lambda i: cands[i].robust_pnl/max(cands[i].pnl_sd,1), reverse=True)
    qualified = qualified[:24]
    chosen = [cands[i] for i in qualified]
    plan, risk = allocate(chosen, matrix[:,qualified], base, risk_holdings, cfg)
    baseline_risk={"cash_required_gold":0,"robust_expected_new_pnl_gold":0,
                   "existing_inventory_sd_gold":float(np.std(base,ddof=1))/10000,
                   "total_book_sd_gold":float(np.std(base,ddof=1))/10000,
                   "total_book_cvar95_gold":max(0,-float(np.sort(base)[:max(1,int(len(base)*.05))].mean()))/10000}
    risk={**baseline_risk,**risk}
    risk["unreconciled_capital_gold"] = unknown/10000
    groups=defaultdict(float)
    for h in holdings:groups[h['cluster']]+=h['value']
    risk['existing_group_exposures']=[{'group':k,'gold':v/10000,'equity_fraction':v/(cfg['equity_gold']*10000),
                                     'limit_fraction':cfg['max_cluster_equity_fraction'],
                                     'over_limit':v>cfg['max_cluster_equity_fraction']*cfg['equity_gold']*10000}
                                    for k,v in sorted(groups.items(),key=lambda x:-x[1])]
    from .history import summary
    relevant = {h['item'] for h in holdings} | {c.item for c in cands} | {i for c in cands for i in c.inputs}
    history = summary(db,cfg,stats,relevant,now)
    history['items'] = {i: {'name':infos.get(i,{}).get('name',str(i)), **stats[i]}
                        for i in sorted(relevant) if i in stats}
    hist_ids = sorted({h['item'] for h in holdings} | {c.item for c in cands})
    overlaps = [len(set(returns.get(i,{})) & set(returns.get(j,{})))
                for k,i in enumerate(hist_ids) for j in hist_ids[:k]]
    history['risk_pairs'] = len(overlaps)
    history['risk_pairs_with_empirical_correlation'] = sum(n>=10 for n in overlaps)
    risk['price_risk_source'] = 'Historical daily minimum-ask returns shrunk to priors; fills and crash probabilities remain assumptions'
    # A conditional plan is a shopping/research list, not executable authorization.
    for trade in plan:
        if not budget_fresh:
            trade["blockers"].append("refresh recorded wallet, mailbox and owned auctions; saved balances are not coherent/fresh")
        if any(h["stale"] for h in holdings):
            trade["blockers"].append("stale personal inventory")
        # Every ingredient quote is checked at its TOTAL demand across all selected recipes.
        all_need = defaultdict(int)
        for t in plan:
            for i, q in t["inputs"].items():
                all_need[int(i)] += q*t["batches"]
        for item, need in all_need.items():
            book = depth_book(db, cfg, item, now)
            cost = book_cost(book, need) if book else None
            ceiling = min(t["input_prices"].get(item, math.inf) for t in plan)
            if not cost or cost[0] > ceiling*need:
                if item in trade["inputs"]:
                    trade["blockers"].append(f"ingredient {item}: insufficient fresh depth or buy ceiling exceeded")
        book = depth_book(db, cfg, trade["item"], now)
        if book:
            visible = [x["price"] for x in vals(book.get("tiers")) if x.get("price",0)>0 and x.get("qty",0)>x.get("own",0)]
            if not visible or min(visible)*(1-cfg["sell_buffer"]) < trade["target"]:
                trade["blockers"].append("fresh sell-side competition below modeled target")
        trade["status"] = "READY_FOR_MANUAL_REVIEW" if not trade["blockers"] else "CONDITIONAL_RESEARCH_ONLY"
    return {"ts": now, "feed_ts": ts, "config": cfg, "inventory": holdings, "warnings": warnings,"balance_sheet":balance,
            "history_days": max((s["n"] for s in stats.values()),default=0), "history":history,"rejected_counts": rejects,
            "plan": plan, "risk": risk, "candidates": [asdict(c) for c in cands],
            "coverage": {"priced_items":len(prices), "known_items":len(infos)}}


def research(db,cfg,now=None,*,forecast_workers=1,prepared=None,defer_shadow=None):
    """The decision-sheet entry point, also used for addon NAV marks."""
    from .live import decision
    fit_options={"forecast_workers":forecast_workers}
    if prepared is not None:
        fit_options["prepared"]=prepared
    if defer_shadow is not None:
        fit_options["defer_shadow"]=defer_shadow
    if db.in_transaction:
        return decision(db,cfg,now,**fit_options)
    with db:
        db.execute("BEGIN")
        # Pin the WAL snapshot before decision() timestamps a new live build.
        # A collector commit during a long fit must not change its inventory.
        db.execute("SELECT source FROM personal LIMIT 1").fetchone()
        return decision(db,cfg,now,**fit_options)
