"""Quantity- and evidence-aware craft service lag and ex-ante attribution helpers.

Every operational measurement (cast time, facility, buy-to-post sample) is
filtered strictly by its causal observation timestamp ``<= as_of`` so archived
replays never inherit later in-game timings.  Sparse observations shrink toward
principled defaults instead of treating one session as definitive for every
recipe.
"""

from __future__ import annotations

import math


DEFAULT_CAST_TIME_SECONDS = 6.0
CAST_TIME_GLOBAL_PRIOR_WEIGHT = 6.0
DEFAULT_OVERHEAD_HOURS = 0.50
OVERHEAD_GLOBAL_PRIOR_WEIGHT = 6.0
OVERHEAD_RECIPE_PRIOR_WEIGHT = 3.0
SHARED_QUEUE_SAMPLE_WEIGHT = 0.5
OVERLAP_FRACTION_PORTABLE = 0.60
OVERLAP_FRACTION_SEQUENTIAL = 1.0
SPARSE_UNCERTAINTY_BASE_HOURS = 0.25
FIRST_CHUNK_TARGET_SECONDS = 300.0


def _finite_number(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(float(value)))


def _visible(stamp, as_of):
    return (type(as_of) is int and as_of > 0
            and type(stamp) is int and 0 < stamp <= as_of)


def cast_time_seconds_as_of(item, recipe, operations=None, as_of=None):
    """Return causal cast time per batch (seconds) and its provenance label."""
    operations = operations or {}
    key = (int(item), str(recipe) if recipe is not None else "")
    profile = operations.get(key) or {}
    measured = profile.get("cast_time_seconds")
    verified_at = profile.get("cast_time_verified_at", profile.get("verified_at"))
    if _finite_number(measured) and float(measured) > 0 and _visible(verified_at, as_of):
        return float(measured), "measured_recipe_profile"

    other_casts = []
    for candidate in operations.values():
        if not isinstance(candidate, dict):
            continue
        other = candidate.get("cast_time_seconds")
        other_at = candidate.get("cast_time_verified_at", candidate.get("verified_at"))
        if _finite_number(other) and float(other) > 0 and _visible(other_at, as_of):
            other_casts.append(float(other))
    if other_casts:
        shrunk = (
            CAST_TIME_GLOBAL_PRIOR_WEIGHT * DEFAULT_CAST_TIME_SECONDS
            + sum(other_casts)
        ) / (CAST_TIME_GLOBAL_PRIOR_WEIGHT + len(other_casts))
        return float(shrunk), "shrunk_measured_prior"
    return float(DEFAULT_CAST_TIME_SECONDS), "default_prior"


def craft_service_lag_basis(item,recipe,base_lag,operations,as_of):
    """Summarize the verified time inputs shared by every lot of a recipe."""
    operations = operations or {}
    key = (int(item), str(recipe) if recipe is not None else "")
    profile = operations.get(key) or {}
    cast_seconds, cast_source = cast_time_seconds_as_of(
        item, recipe, operations=operations, as_of=as_of
    )

    facility = profile.get("facility")
    facility_visible = (
        isinstance(facility, str) and bool(facility.strip())
        and _visible(profile.get("verified_at"), as_of)
    )
    list_while_crafting = (
        facility_visible and facility.strip().lower() == "portable"
    )
    overlap_fraction = (
        OVERLAP_FRACTION_PORTABLE
        if list_while_crafting
        else OVERLAP_FRACTION_SEQUENTIAL
    )

    prior_overhead = (
        DEFAULT_OVERHEAD_HOURS
        if base_lag <= 1.0
        else max(DEFAULT_OVERHEAD_HOURS, base_lag - 0.50)
    )

    global_samples = []
    recipe_samples = []
    for profile_key, candidate in operations.items():
        if not isinstance(candidate, dict):
            continue
        samples = candidate.get("buy_to_post_samples") or ()
        if not isinstance(samples, (list, tuple)):
            continue
        cand_cast = candidate.get("cast_time_seconds")
        cand_cast_at = candidate.get(
            "cast_time_verified_at", candidate.get("verified_at")
        )
        sample_cast = (
            float(cand_cast)
            if _finite_number(cand_cast) and float(cand_cast) > 0
            and _visible(cand_cast_at, as_of)
            else DEFAULT_CAST_TIME_SECONDS
        )
        for sample in samples:
            if not isinstance(sample, dict):
                continue
            if not _visible(sample.get("observed_at"), as_of):
                continue
            sample_batches = sample.get("batches")
            weighted_hours = sample.get("weighted_post_hours")
            if (type(sample_batches) is not int or sample_batches < 1
                    or not _finite_number(weighted_hours) or float(weighted_hours) <= 0):
                continue
            sample_overlap = (
                OVERLAP_FRACTION_PORTABLE
                if sample.get("craft_post_overlap")
                else OVERLAP_FRACTION_SEQUENTIAL
            )
            sample_craft_hours = (sample_batches * sample_cast) / 3600.0
            implied_overhead = max(
                0.0, float(weighted_hours) - sample_overlap * sample_craft_hours
            )
            weight = (
                SHARED_QUEUE_SAMPLE_WEIGHT
                if sample.get("shared_queue")
                else 1.0
            )
            global_samples.append((weight, implied_overhead))
            if profile_key == key:
                recipe_samples.append((weight, implied_overhead))

    global_w = sum(weight for weight, _ in global_samples)
    global_overhead = (
        OVERHEAD_GLOBAL_PRIOR_WEIGHT * prior_overhead
        + sum(weight * value for weight, value in global_samples)
    ) / (OVERHEAD_GLOBAL_PRIOR_WEIGHT + global_w)

    recipe_w = sum(weight for weight, _ in recipe_samples)
    overhead_hours = (
        OVERHEAD_RECIPE_PRIOR_WEIGHT * global_overhead
        + sum(weight * value for weight, value in recipe_samples)
    ) / (OVERHEAD_RECIPE_PRIOR_WEIGHT + recipe_w)

    if recipe_samples:
        overhead_source = "shrunk_recipe_and_global_samples"
    elif global_samples:
        overhead_source = "shrunk_global_samples"
    else:
        overhead_source = "default_prior"

    uncertainty_hours = SPARSE_UNCERTAINTY_BASE_HOURS / math.sqrt(
        1.0 + recipe_w + 0.25 * global_w
    )
    return (cast_seconds,cast_source,overhead_hours,overhead_source,overlap_fraction,
            list_while_crafting,uncertainty_hours,len(recipe_samples),len(global_samples))


def craft_service_lag_estimate(
    item,
    recipe,
    batches,
    *,
    base_lag_hours=1.0,
    operations=None,
    as_of=None,
    horizon_hours=24.0,
    _basis=None,
):
    """Estimate quantity-dependent purchase-to-post timing as of ``as_of``.

    Returns a dictionary containing first/weighted/final post lags in hours,
    the effective ``modeled_lag_hours`` used on the hourly replay tape, and
    the exact causal inputs used so ex-ante assumptions can be compared to
    realized execution receipts.
    """
    base_lag = float(base_lag_hours) if _finite_number(base_lag_hours) else 0.0
    if base_lag <= 0:
        return {
            "modeled_lag_hours": 0,
            "first_post_lag_hours": 0.0,
            "weighted_post_lag_hours": 0.0,
            "final_post_lag_hours": 0.0,
            "craft_duration_hours": 0.0,
            "cast_time_seconds": None,
            "cast_time_source": "disabled",
            "overhead_hours": 0.0,
            "overhead_source": "disabled",
            "overlap_fraction": 1.0,
            "list_while_crafting_assumed": False,
            "uncertainty_hours": 0.0,
            "recipe_sample_count": 0,
            "global_sample_count": 0,
            "as_of": int(as_of) if type(as_of) is int and as_of > 0 else None,
        }

    batches = max(1, int(batches))
    if _basis is None:
        _basis=craft_service_lag_basis(item,recipe,base_lag,operations,as_of)
    (cast_seconds,cast_source,overhead_hours,overhead_source,overlap_fraction,
     list_while_crafting,uncertainty_hours,recipe_sample_count,global_sample_count)=_basis
    craft_duration_hours = (batches * cast_seconds) / 3600.0
    if list_while_crafting:
        first_chunk_batches = min(
            batches,
            max(1, int(round(FIRST_CHUNK_TARGET_SECONDS / max(cast_seconds, 0.5)))),
        )
    else:
        first_chunk_batches = batches
    first_chunk_hours = (first_chunk_batches * cast_seconds) / 3600.0

    first_post_lag_hours = overhead_hours + first_chunk_hours + 0.5 * uncertainty_hours
    weighted_post_lag_hours = (
        overhead_hours + overlap_fraction * craft_duration_hours + uncertainty_hours
    )
    final_post_lag_hours = overhead_hours + craft_duration_hours + uncertainty_hours

    raw_modeled = max(base_lag, weighted_post_lag_hours)
    if _finite_number(horizon_hours) and float(horizon_hours) > 0:
        # Preserve a positive modeled lag without overflowing finite bounds;
        # craft_post_quote handles lag >= horizon cleanly as unpostable.
        raw_modeled = min(raw_modeled, float(horizon_hours))
    rounded_lag = round(raw_modeled, 4)
    modeled_lag = int(rounded_lag) if rounded_lag == int(rounded_lag) else rounded_lag

    return {
        "modeled_lag_hours": modeled_lag,
        "first_post_lag_hours": round(first_post_lag_hours, 4),
        "weighted_post_lag_hours": round(weighted_post_lag_hours, 4),
        "final_post_lag_hours": round(final_post_lag_hours, 4),
        "craft_duration_hours": round(craft_duration_hours, 4),
        "cast_time_seconds": round(cast_seconds, 4),
        "cast_time_source": cast_source,
        "overhead_hours": round(overhead_hours, 4),
        "overhead_source": overhead_source,
        "overlap_fraction": overlap_fraction,
        "list_while_crafting_assumed": list_while_crafting,
        "uncertainty_hours": round(uncertainty_hours, 4),
        "recipe_sample_count": recipe_sample_count,
        "global_sample_count": global_sample_count,
        "as_of": int(as_of) if type(as_of) is int and as_of > 0 else None,
    }


def extract_ex_ante_estimates(trade, *, batches=None, craft_batches=None):
    """Build a compact ex-ante forecast snapshot for attribution, or None for legacy rows."""
    if not isinstance(trade, dict):
        return None
    forecast = trade.get("forecast")
    if not isinstance(forecast, dict):
        return None
    base = forecast.get("ex_ante_estimates")
    has_timing = (
        isinstance(base, dict)
        or "expected_cash_release_hours" in forecast
        or "craft_weighted_post_lag_hours" in forecast
    )
    if not has_timing:
        return None
    snapshot = dict(base) if isinstance(base, dict) else {}
    modeled_batches = snapshot.get("modeled_batches", trade.get("batches"))
    if not _finite_number(modeled_batches) or float(modeled_batches) <= 0:
        modeled_batches = 1.0
    else:
        modeled_batches = float(modeled_batches)
    target_batches = (
        float(craft_batches)
        if _finite_number(craft_batches) and float(craft_batches) > 0
        else float(batches)
        if _finite_number(batches) and float(batches) > 0
        else modeled_batches
    )
    scale = target_batches / modeled_batches

    def _scaled(key, fallback=None):
        value = snapshot.get(key, fallback)
        if _finite_number(value):
            return round(float(value) * scale, 4)
        return None

    def _keep(key, fallback=None):
        value = snapshot.get(key, fallback)
        if _finite_number(value):
            return round(float(value), 6)
        return value

    release = _keep("expected_cash_release_hours", forecast.get("expected_cash_release_hours"))
    locked_ch = _scaled(
        "expected_locked_copper_hours",
        trade.get("locked_copper_hours", forecast.get("state_locked_copper_hours")),
    )
    robust_pnl = _scaled(
        "expected_robust_pnl_copper",
        trade.get("expected_daily_pnl", trade.get("expected_pnl")),
    )
    pnl_per_ch = (
        round(robust_pnl / locked_ch, 8)
        if _finite_number(robust_pnl) and _finite_number(locked_ch) and float(locked_ch) > 0
        else _keep("robust_pnl_per_copper_hour", trade.get("robust_pnl_per_copper_hour"))
    )
    return {
        "mode_id": snapshot.get("mode_id", forecast.get("mode_id")),
        "pricing_rule": snapshot.get("pricing_rule", forecast.get("pricing_rule")),
        "listing_hours": snapshot.get("listing_hours", trade.get("listing_hours")),
        "modeled_target_copper": snapshot.get(
            "modeled_target_copper", forecast.get("modeled_target", trade.get("target"))
        ),
        "modeled_competing_ask_copper": snapshot.get(
            "modeled_competing_ask_copper", forecast.get("modeled_competing_ask", forecast.get("ask"))
        ),
        "modeled_batches": int(round(target_batches)),
        "modeled_output_units": (
            int(round(target_batches * int(trade.get("output") or 1)))
            if _finite_number(trade.get("output")) and int(trade.get("output") or 0) > 0
            else snapshot.get("modeled_output_units")
        ),
        "modeled_entry_cost_copper": _scaled("modeled_entry_cost_copper"),
        "modeled_deposit_copper": _scaled("modeled_deposit_copper"),
        "modeled_funding_copper": _scaled("modeled_funding_copper", trade.get("cash_required")),
        "expected_fill_fraction": _keep("expected_fill_fraction", trade.get("fill_probability")),
        "expected_sold_units": _scaled("expected_sold_units"),
        "expected_fee_net_proceeds_copper": _scaled("expected_fee_net_proceeds_copper"),
        "expected_mean_pnl_copper": _scaled("expected_mean_pnl_copper"),
        "expected_robust_pnl_copper": robust_pnl,
        "craft_purchase_to_post_lag_hours": _keep(
            "craft_purchase_to_post_lag_hours", forecast.get("craft_purchase_to_post_lag_hours")
        ),
        "craft_first_post_lag_hours": _keep(
            "craft_first_post_lag_hours", forecast.get("craft_first_post_lag_hours")
        ),
        "craft_weighted_post_lag_hours": _keep(
            "craft_weighted_post_lag_hours", forecast.get("craft_weighted_post_lag_hours")
        ),
        "craft_final_post_lag_hours": _keep(
            "craft_final_post_lag_hours", forecast.get("craft_final_post_lag_hours")
        ),
        "craft_cast_time_seconds": _keep(
            "craft_cast_time_seconds", forecast.get("craft_cast_time_seconds")
        ),
        "expected_cash_release_hours": release,
        "mean_cash_release_hours": _keep(
            "mean_cash_release_hours", forecast.get("mean_cash_release_hours")
        ),
        "expected_locked_copper_hours": locked_ch,
        "robust_pnl_per_copper_hour": pnl_per_ch,
        "capital_turns_per_day": _keep(
            "capital_turns_per_day",
            trade.get("capital_turns_per_day", forecast.get("capital_turns_per_day", 1)),
        ),
    }
