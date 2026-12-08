"""Research-only point-in-time input checks for repeated rolling lots.

The production rolling replay prices every modeled input basket from the
decision-time curve.  This sidecar asks a narrower question without changing
that forecast: when a replacement output lot became fundable historically,
was a complete input ladder actually observable and affordable then?

Every function in this module is pure with respect to ``plan`` and ``risk``.
Missing full ladders are instrumentation misses, not economic failures, and
are reported separately.  The abbreviated ``depth5`` quote field is never
treated as an exact ladder.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math

from .tape import HOUR


CLASSIFICATION = "RESEARCH_ONLY_CHRONOLOGICAL_JIT_INPUT_SHADOW"


def _positive_number(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and value > 0)


def _complete_ladder_at(tape, item, at_ts, max_age_seconds,
                        after_quote_ts=None):
    """Return the latest complete ladder observable by ``at_ts``.

    Both the market snapshot and its retrieval must precede the decision.
    ``after_quote_ts`` requires an actually newer book for the one-hour lag
    stress rather than silently reusing the nominal snapshot.
    """
    if not _positive_number(at_ts) or not _positive_number(max_age_seconds):
        return None
    best = None
    for (asset, quote_ts), versions in tape.levels.items():
        if asset != item or quote_ts > at_ts:
            continue
        if after_quote_ts is not None and quote_ts <= after_quote_ts:
            continue
        quote = tape.get(item, int(quote_ts // HOUR))
        if quote is None or quote.ts != quote_ts or quote.ask <= 0:
            continue
        for seen, levels in reversed(versions):
            if seen > at_ts:
                continue
            if at_ts - quote_ts > max_age_seconds or at_ts - seen > max_age_seconds:
                continue
            clean = []
            previous = 0
            valid = bool(levels)
            for level in levels or ():
                if (not isinstance(level, (list, tuple)) or len(level) < 2
                        or not _positive_number(level[0])
                        or isinstance(level[1], bool)
                        or not isinstance(level[1], (int, float))
                        or not math.isfinite(level[1]) or level[1] <= 0
                        or float(level[0]) <= previous):
                    valid = False
                    break
                price = float(level[0])
                quantity = int(level[1])
                if quantity <= 0:
                    valid = False
                    break
                clean.append((price, quantity))
                previous = price
            if not valid or not clean or clean[0][0] != float(quote.ask):
                continue
            candidate = {
                "item": int(item),
                "quote_ts": int(quote_ts),
                "observed_at": int(seen),
                "age_minutes": float(at_ts - seen) / 60.,
                "levels": clean,
                "quantity": sum(quantity for _, quantity in clean),
                "key": f"{int(item)}:{int(quote_ts)}:{int(seen)}",
            }
            marker = (seen, quote_ts)
            if best is None or marker > best[0]:
                best = marker, candidate
            break
    return best[1] if best else None


def _cost_after_prefix(levels, units, consumed=0):
    """Exact cost of ``units`` after an already-consumed cheapest prefix."""
    if (isinstance(units, bool) or not isinstance(units, (int, float))
            or not math.isfinite(units) or units <= 0
            or isinstance(consumed, bool) or not isinstance(consumed, (int, float))
            or not math.isfinite(consumed) or consumed < 0):
        return None
    skip = int(math.ceil(consumed - 1e-12))
    left = int(math.ceil(units - 1e-12))
    total = 0.
    for price, quantity in levels:
        available = int(quantity)
        skipped = min(skip, available)
        skip -= skipped
        available -= skipped
        if skip:
            continue
        take = min(left, available)
        total += take * float(price)
        left -= take
        if left == 0:
            return float(total)
    return None


def _opening_demands(plan):
    demand = Counter()
    for trade in plan:
        if trade.get("strategy") == "working_inventory":
            continue
        batches = int(trade.get("batches", 0) or 0)
        for item, quantity in (trade.get("inputs") or {}).items():
            demand[int(item)] += batches * int(quantity)
    return demand


def _request_priority(trade):
    funding = float(trade.get("cash_required", 0) or 0)
    alpha = float(trade.get("expected_daily_pnl", 0) or 0)
    return alpha / funding if funding > 0 else -math.inf


def _cycle_requests(plan):
    rows = []
    for trade in plan:
        forecast = trade.get("forecast") or {}
        turns = float(forecast.get("capital_turns_per_day", 1) or 1)
        traces = forecast.get("rolling_cycle_summaries_by_path") or {}
        if not (forecast.get("rolling_first_ask") is True and turns > 1
                and traces):
            continue
        requirements = {
            int(item): int(quantity) * int(trade.get("batches", 0) or 0)
            for item, quantity in (trade.get("inputs") or {}).items()
            if int(quantity) > 0
        }
        if not requirements:
            continue
        ceiling = forecast.get(
            "rolling_maximum_marginal_cycle_input_cost_copper"
        )
        if not _positive_number(ceiling):
            ceiling = None
        for day_text, cycles in traces.items():
            ordered = sorted(cycles, key=lambda row: row.get("cycle_index", 0))
            for index, cycle in enumerate(ordered):
                cycle_index = int(cycle.get("cycle_index", index))
                if cycle_index < 1:
                    continue
                prior = ordered[index - 1] if index else None
                start_ts = cycle.get("start_ts")
                if prior is None or not _positive_number(start_ts):
                    continue
                settled_cash = max(
                    0., float(prior.get("fee_net_receipts", 0) or 0)
                    - float(prior.get("lost_deposits", 0) or 0)
                )
                rows.append({
                    "day_hour": int(day_text),
                    "output_item": int(trade["item"]),
                    "output_name": str(trade.get("name", trade["item"])),
                    "cycle_index": cycle_index + 1,
                    "cycle_start_ts": float(start_ts),
                    "prior_settled_ts": prior.get("settled_ts"),
                    "settled_input_cash_copper": settled_cash,
                    "input_requirements": requirements,
                    "input_cost_ceiling_copper": ceiling,
                    "priority": _request_priority(trade),
                })
    return sorted(rows, key=lambda row: (
        row["day_hour"], row["cycle_start_ts"], -row["priority"],
        row["output_item"], row["cycle_index"],
    ))


def _opening_ladder_keys(tape, request, max_age_seconds):
    keys = {}
    output = tape.get(request["output_item"], request["day_hour"])
    if output is None:
        return keys
    for item in request["input_requirements"]:
        ladder = _complete_ladder_at(
            tape, item, float(output.ts), max_age_seconds
        )
        if ladder:
            keys[item] = ladder["key"]
    return keys


def _evaluate_request(tape, request, max_age_seconds, consumed, opening_demand,
                      stress=False):
    """Evaluate and atomically commit one pooled request in one policy world."""
    at_ts = float(request["cycle_start_ts"])
    missing = []
    ladders = {}
    costs = {}
    opening_keys = _opening_ladder_keys(tape, request, max_age_seconds)
    for item, units in request["input_requirements"].items():
        nominal = _complete_ladder_at(tape, item, at_ts, max_age_seconds)
        if nominal is None:
            missing.append(item)
            continue
        pair = [nominal]
        if stress:
            lag = _complete_ladder_at(
                tape, item, at_ts + HOUR, max_age_seconds,
                after_quote_ts=nominal["quote_ts"],
            )
            if lag is None:
                missing.append(item)
                continue
            pair.append(lag)
        item_costs = []
        for ladder in pair:
            key = (request["day_hour"], item, ladder["key"])
            prefix = consumed.get(key, 0)
            if (ladder["key"] == opening_keys.get(item)
                    and key not in consumed):
                prefix = int(opening_demand.get(item, 0))
            cost = _cost_after_prefix(ladder["levels"], units, prefix)
            if cost is None:
                costs[item] = None
                break
            item_costs.append(cost)
        ladders[item] = pair
        if item not in costs:
            costs[item] = max(item_costs) if item_costs else None
    if missing:
        return {
            "covered": False, "supported": False,
            "abort_reason": (
                "MISSING_PAIRED_COMPLETE_LADDER"
                if stress else "MISSING_COMPLETE_LADDER"
            ),
            "missing_input_items": sorted(set(missing)),
            "input_cost_copper": None,
            "ladder_keys": {},
        }
    if any(cost is None for cost in costs.values()):
        return {
            "covered": True, "supported": False,
            "abort_reason": "INSUFFICIENT_COMPLETE_LADDER_DEPTH",
            "missing_input_items": [], "input_cost_copper": None,
            "ladder_keys": {
                str(item): [row["key"] for row in rows]
                for item, rows in ladders.items()
            },
        }
    total = float(sum(costs.values()))
    ceiling = request.get("input_cost_ceiling_copper")
    if ceiling is not None and total > float(ceiling) + 1e-9:
        reason = "INPUT_PRICE_CEILING"
    elif total > float(request["settled_input_cash_copper"]) + 1e-9:
        reason = "SETTLED_CASH_SHORTFALL"
    else:
        reason = "EXECUTED"
    supported = reason == "EXECUTED"
    if supported:
        for item, units in request["input_requirements"].items():
            for ladder in ladders[item]:
                key = (request["day_hour"], item, ladder["key"])
                if key not in consumed and ladder["key"] == opening_keys.get(item):
                    consumed[key] = int(opening_demand.get(item, 0))
                consumed[key] = consumed.get(key, 0) + int(units)
    return {
        "covered": True, "supported": supported,
        "abort_reason": reason, "missing_input_items": [],
        "input_cost_copper": total,
        "ladder_keys": {
            str(item): [row["key"] for row in rows]
            for item, rows in ladders.items()
        },
        "snapshot_ages_minutes": {
            str(item): [row["age_minutes"] for row in rows]
            for item, rows in ladders.items()
        },
    }


def _rollup(rows, key):
    reasons = Counter(row[key]["abort_reason"] for row in rows)
    covered = sum(row[key]["covered"] for row in rows)
    supported = sum(row[key]["supported"] for row in rows)
    spend = sum(
        float(row[key].get("input_cost_copper") or 0)
        for row in rows if row[key]["supported"]
    )
    return {
        "requests": len(rows),
        "covered_requests": covered,
        "coverage_rate": covered / len(rows) if rows else None,
        "supported_requests": supported,
        "conditional_economic_pass_rate": (
            supported / covered if covered else None
        ),
        "supported_cash_funding_copper": spend,
        "abort_reasons": dict(sorted(reasons.items())),
    }


def _dual_ledger(plan, risk):
    turnover = float(risk.get("daily_notional_turnover_gold", 0) or 0)
    alpha = float(risk.get("robust_expected_new_pnl_gold", 0) or 0)
    opening_turnover = opening_alpha = 0.
    for trade in plan:
        if trade.get("strategy") == "working_inventory":
            continue
        opening_turnover += float(trade.get("cash_required", 0) or 0) / 10000
        opening_alpha += float(trade.get("expected_pnl", 0) or 0) / 10000
        forecast = trade.get("forecast") or {}
        turns = float(forecast.get("capital_turns_per_day", 1) or 1)
        if turns < 1:
            raise ValueError("capital turns cannot be below one")
    return {
        "official_funded_one_turn_floor": {
            "classification": "CONSERVATIVE_RESEARCH_DECOMPOSITION",
            "deployment_gold": float(risk.get("deployed_capital_gold", 0) or 0),
            "deployment_fraction": float(
                risk.get("capital_utilization_fraction", 0) or 0
            ),
            # Exact sum of selected opening acquisition cash, not COGS
            # relabeled as a later cash-funding event.
            "daily_cash_funding_turnover_gold": opening_turnover,
            "robust_expected_pnl_gold": opening_alpha,
            "note": (
                "All selected opening lots plus one turn of every rolling "
                "sleeve; covariance and tail metrics are not decomposed."
            ),
        },
        "contingent_v29_multi_turn_upper_bound": {
            "classification": "UNVERIFIED_JIT_RESEARCH_UPPER_BOUND",
            "deployment_gold": float(risk.get("deployed_capital_gold", 0) or 0),
            "deployment_fraction": float(
                risk.get("capital_utilization_fraction", 0) or 0
            ),
            "daily_cash_funding_turnover_gold": turnover,
            "robust_expected_pnl_gold": alpha,
            "note": (
                "Frozen selected-plan estimate; replacement input availability is "
                "measured by this sidecar and is not yet production-verified."
            ),
        },
    }


def chronological_jit_input_shadow(tape, plan, risk, *,
                                   max_ladder_age_minutes=90):
    """Return a research sidecar without mutating official portfolio state."""
    max_age = float(max_ladder_age_minutes) * 60.
    if not math.isfinite(max_age) or max_age <= 0:
        raise ValueError("max_ladder_age_minutes must be positive")
    requests = _cycle_requests(plan)
    opening_demand = _opening_demands(plan)
    nominal_consumed = {}
    stress_consumed = {}
    rows = []
    for request in requests:
        nominal = _evaluate_request(
            tape, request, max_age, nominal_consumed, opening_demand,
            stress=False,
        )
        stress = _evaluate_request(
            tape, request, max_age, stress_consumed, opening_demand,
            stress=True,
        )
        detail = {key: value for key, value in request.items() if key != "priority"}
        detail.update(nominal=nominal, one_hour_lag_stress=stress)
        rows.append(detail)
    by_sleeve = {}
    for item in sorted({row["output_item"] for row in rows}):
        subset = [row for row in rows if row["output_item"] == item]
        by_sleeve[str(item)] = {
            "name": subset[0]["output_name"],
            "nominal": _rollup(subset, "nominal"),
            "one_hour_lag_stress": _rollup(
                subset, "one_hour_lag_stress"
            ),
        }
    return {
        "classification": CLASSIFICATION,
        "research_only": True,
        "official_metrics_inclusion": False,
        "production_plan_mutation": False,
        "max_complete_ladder_age_minutes": float(max_ladder_age_minutes),
        "complete_ladders_required": True,
        "depth5_fallback_allowed": False,
        "stack_partition_observed": False,
        "coverage_note": (
            "Missing complete ladders are instrumentation misses and are "
            "excluded from the conditional economic pass denominator."
        ),
        "requests": rows,
        "portfolio": {
            "nominal": _rollup(rows, "nominal"),
            "one_hour_lag_stress": _rollup(
                rows, "one_hour_lag_stress"
            ),
        },
        "by_sleeve": by_sleeve,
        "ledger": _dual_ledger(plan, risk),
        "limitations": [
            "Public complete tiers do not expose per-auction stack partitions.",
            "The sidecar checks replacement input sourcing only; it does not "
            "change output fills, covariance, allocation, or official P&L.",
            "The one-hour-lag result is a slippage stress using later data, "
            "not a causal decision rule.",
        ],
    }

