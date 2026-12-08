"""Causal four-hour regret forecasting, confirmed-trade price anchoring, and portfolio diagnostics.

The four-hour regret objective evaluates each funded trade at ``t + regret_horizon_hours``
(default 4h) under conservative liquidation accounting:
  - Sold units credit ``floor(price * (1 - faction_cut))`` and refund their posting deposit.
  - Unsold output at cutoff receives ``unsold_salvage_copper`` (default ``0.0``) and
    forfeits its posting deposit.
  - Repricing (rolling first-ask) charges the incremental deposit on remaining listed units.
  - Trade regret is ``max(0, -pnl_4h)`` and portfolio regret/spend is
    ``sum(regret_i) / sum(input_basis_i)``.
"""

from __future__ import annotations

import math

HOUR = 3600


def recent_confirmed_trade_median(tape, item, hour, lookback_hours=24):
    """Volume-weighted median confirmed trade price in ``(hour - lookback_hours, hour]``.

    Strictly causal: only reads tape quotes at ``<= hour``.
    """
    trades = []
    for h in range(int(hour) - int(lookback_hours) + 1, int(hour) + 1):
        quote = tape.get(item, h)
        if not quote:
            continue
        detail = getattr(quote, "sure_trades", None)
        if detail:
            for price, qty in detail:
                if qty > 0 and price > 0:
                    trades.append((int(price), int(qty)))
        elif getattr(quote, "sure", None) and getattr(quote, "low_trade", None):
            if quote.sure > 0 and quote.low_trade > 0:
                trades.append((int(quote.low_trade), int(quote.sure)))
    if not trades:
        return None
    trades.sort()
    remaining = sum(qty for _, qty in trades) / 2.0
    for price, qty in trades:
        remaining -= qty
        if remaining <= 0:
            return price
    return trades[-1][0]


def _price_compatible_units(quote, limit):
    detail = getattr(quote, "sure_trades", None)
    if detail is not None:
        return float(sum(units for price, units in detail if price >= limit))
    sure = getattr(quote, "sure", None) or 0
    low = getattr(quote, "low_trade", None)
    if sure > 0 and low is not None and low >= limit:
        return float(sure)
    return 0.0


def simulate_horizon_liquidation_outcome(
    tape,
    item,
    decision_hour,
    decision_ts,
    qty,
    target,
    break_even,
    cast_seconds,
    *,
    horizon_hours=4.0,
    first_post_lag_hours=0.75,
    staged=True,
    rolling_reprice=True,
    unit_deposit_copper=1.0,
    faction_cut=0.05,
    unsold_salvage_copper=0.0,
):
    """Simulate realized sales, net revenue, and deposit cost over ``(decision_ts, decision_ts + horizon]``.

    Returns ``(sold_units, gross_net_revenue_copper, net_deposit_cost_copper, salvage_copper)``.
    """
    qty = int(qty)
    if qty <= 0:
        return 0, 0.0, 0.0, 0.0
    end_ts = float(decision_ts) + float(horizon_hours) * HOUR
    lag_sec = max(0.0, float(first_post_lag_hours)) * HOUR
    fee_net = 1.0 - float(faction_cut)
    sold_total = 0
    gross_rev = 0.0
    reprice_deposits = 0.0
    current_price = int(target)
    prev_ts = float(decision_ts)
    posted_total = 0

    max_step = int(math.ceil(float(horizon_hours))) + 2
    for h in range(int(decision_hour) + 1, int(decision_hour) + max_step):
        quote = tape.get(item, h)
        if not quote or quote.ts <= decision_ts:
            continue
        bar_start = max(prev_ts, float(quote.ts) - HOUR)
        bar_end = min(float(quote.ts), end_ts)
        if bar_end <= decision_ts:
            prev_ts = float(quote.ts)
            continue
        if bar_start >= end_ts:
            break

        if staged:
            avail_sec = max(0.0, (bar_end - float(decision_ts)) - lag_sec)
            if cast_seconds > 0:
                crafted_by_end = min(qty, int(math.floor(qty * avail_sec / float(cast_seconds))))
            else:
                crafted_by_end = qty if avail_sec > 0 else 0
            first_ready = float(decision_ts) + lag_sec + (float(cast_seconds) / max(1, qty))
            live_start = max(bar_start, first_ready)
        else:
            ready_ts = float(decision_ts) + lag_sec + float(cast_seconds)
            crafted_by_end = qty if bar_end > ready_ts else 0
            live_start = max(bar_start, ready_ts)

        if crafted_by_end <= 0 or live_start >= bar_end:
            prev_ts = float(quote.ts)
            continue

        posted_total = max(posted_total, crafted_by_end)
        remaining = max(0, crafted_by_end - sold_total)
        if remaining <= 0:
            prev_ts = float(quote.ts)
            continue

        bar_frac = max(0.0, min(1.0, (bar_end - live_start) / max(1.0, float(quote.ts) - bar_start)))

        if rolling_reprice and quote.ask and quote.ask > 0 and quote.ask < current_price:
            new_price = max(int(break_even), int(quote.ask) - 1)
            if new_price < current_price and new_price >= int(break_even):
                reprice_deposits += remaining * float(unit_deposit_copper)
                current_price = new_price

        bar_vol = _price_compatible_units(quote, current_price)
        eligible_vol = int(math.floor(bar_vol * bar_frac))
        fill = min(remaining, eligible_vol)
        if fill > 0:
            sold_total += fill
            gross_rev += fill * math.floor(current_price * fee_net)

        prev_ts = float(quote.ts)

    unsold = max(0, qty - sold_total)
    net_deposit_cost = max(0, posted_total - sold_total) * float(unit_deposit_copper) + reprice_deposits
    salvage = unsold * float(unsold_salvage_copper)
    return sold_total, gross_rev, net_deposit_cost, salvage


def evaluate_4h_regret_metrics(
    tape,
    item,
    decision_hour,
    live_ask,
    target,
    unit_cost_copper,
    qty,
    cast_seconds,
    unit_deposit_copper,
    *,
    horizon_hours=4.0,
    first_post_lag_hours=0.75,
    staged=True,
    rolling_reprice=True,
    faction_cut=0.05,
    lookback_days=14,
    step_hours=4,
    unsold_salvage_copper=0.0,
    min_observations=8,
):
    """Compute strictly causal empirical 4-hour regret and P&L metrics over matured past windows.

    Every sampled window ``h`` satisfies ``h <= decision_hour - ceil(horizon_hours) - 1`` so
    its entire ``horizon_hours`` realization is observed strictly before ``decision_hour``.
    """
    qty = int(qty)
    basis = float(qty) * float(unit_cost_copper)
    if qty <= 0 or basis <= 0 or not live_ask or live_ask <= 0:
        return None
    fee_net = 1.0 - float(faction_cut)
    break_even = int(math.ceil(float(unit_cost_copper) / max(1e-9, fee_net)))
    cutoff_hour = int(decision_hour) - int(math.ceil(float(horizon_hours))) - 1
    start_hour = int(decision_hour) - int(lookback_days) * 24

    # Prefer time-of-day matched windows (within +/- 4h of decision hour-of-day)
    # so daytime decisions are not distorted by dead overnight hours, while overnight
    # decisions accurately reflect overnight illiquidity. Fall back to all hours
    # if fewer than min_observations HoD-matched quotes exist.
    decision_hod = int(decision_hour) % 24
    hod_hours = []
    all_hours = []
    for h in range(start_hour, cutoff_hour + 1, max(1, int(step_hours))):
        qh = tape.get(item, h)
        if not qh or not qh.ask or qh.ask <= 0:
            continue
        all_hours.append((h, qh))
        hod_diff = abs((h % 24) - decision_hod)
        hod_dist = min(hod_diff, 24 - hod_diff)
        if hod_dist <= 4:
            hod_hours.append((h, qh))
    sample_quotes = hod_hours if len(hod_hours) >= int(min_observations) else all_hours
    if len(sample_quotes) < int(min_observations):
        return None

    pnls = []
    regrets = []
    fill_rates = []
    for h, qh in sample_quotes:
        hist_tgt = min(
            int(target),
            max(break_even, int(math.floor(qh.ask * (float(target) / float(live_ask))))),
        )
        hist_tgt = max(break_even, min(hist_tgt, int(qh.ask) - 1))
        sold, rev, dep_cost, salvage = simulate_horizon_liquidation_outcome(
            tape,
            item,
            h,
            qh.ts,
            qty,
            hist_tgt,
            break_even,
            cast_seconds,
            horizon_hours=horizon_hours,
            first_post_lag_hours=first_post_lag_hours,
            staged=staged,
            rolling_reprice=rolling_reprice,
            unit_deposit_copper=unit_deposit_copper,
            faction_cut=faction_cut,
            unsold_salvage_copper=unsold_salvage_copper,
        )
        pnl = rev + salvage - basis - dep_cost
        pnls.append(pnl)
        regrets.append(max(0.0, -pnl))
        fill_rates.append(float(sold) / float(qty))

    if len(pnls) < int(min_observations):
        return None
    mean_pnl = sum(pnls) / len(pnls)
    mean_regret = sum(regrets) / len(regrets)
    mean_fill = sum(fill_rates) / len(fill_rates)
    return {
        "regret_horizon_hours": float(horizon_hours),
        "expected_4h_regret_copper": float(mean_regret),
        "expected_4h_regret_ratio": float(mean_regret / basis),
        "expected_4h_pnl_copper": float(mean_pnl),
        "expected_4h_fill_rate": float(mean_fill),
        "regret_observations": len(pnls),
    }


def portfolio_regret_summary(cands, x, state_batches):
    """Aggregate expected 4-hour regret and input basis for an allocation vector ``x``."""
    total_regret = 0.0
    total_basis = 0.0
    covered = 0
    for idx, cand in enumerate(cands):
        weight = float(x[idx])
        if weight <= 1e-12:
            continue
        forecast = cand.forecast or {}
        basis = float(cand.cost) * float(state_batches[idx]) * weight
        total_basis += basis
        reg = forecast.get("expected_4h_regret_copper")
        if reg is not None and not isinstance(reg, bool) and math.isfinite(float(reg)):
            indivisible = bool(forecast.get("indivisible_lot", False))
            scale = weight if indivisible else float(state_batches[idx]) * weight
            total_regret += float(reg) * scale
            covered += 1
    return {
        "portfolio_expected_4h_regret_copper": total_regret,
        "portfolio_expected_4h_regret_gold": total_regret / 10000.0,
        "portfolio_input_basis_copper": total_basis,
        "portfolio_expected_4h_regret_ratio": (
            total_regret / total_basis if total_basis > 1e-12 else 0.0
        ),
        "portfolio_4h_regret_covered_positions": covered,
    }
