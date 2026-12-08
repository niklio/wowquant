"""Verified per-recipe operational latency for capital-recycling research.

Market fills release capital only after a buyer arrives and settlement clears.
Crafting strategies can then have an additional repeatable service cycle:
collecting mail, buying inputs, travelling to a facility, crafting, returning to
the auction house and posting.  This module keeps that latency separate from
the market forecast and fails closed when it has not been measured.

The optional ``data/recipe_operations.json`` file uses this shape::

    {
      "schema": "recipe-operations-1",
      "profiles": {
        "11371:14891": {
          "operational_cycle_hours": 1.5,
          "facility": "Example facility",
          "cooldown_hours": 0,
          "verified_at": 1795970000,
          "source": "https://example.invalid/evidence"
        }
      }
    }

Partial profiles are allowed so a verified facility or cooldown can be
recorded before end-to-end cycle time is measured.  They do not produce an
operational turnover estimate until every required field is present.
"""

import json
import math
from pathlib import Path


SCHEMA = "recipe-operations-1"
REQUIRED_FIELDS = (
    "operational_cycle_hours",
    "facility",
    "cooldown_hours",
    "verified_at",
    "source",
)


def _finite_nonnegative(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)) and float(value) >= 0)


def _finite_positive(value):
    return _finite_nonnegative(value) and float(value) > 0


def _normalize_buy_to_post_sample(sample):
    if not isinstance(sample, dict):
        raise ValueError("buy_to_post_samples entries must be objects")
    observed_at = sample.get("observed_at")
    if type(observed_at) is not int or observed_at <= 0:
        raise ValueError("buy_to_post sample observed_at must be a positive Unix timestamp")
    batches = sample.get("batches")
    if type(batches) is not int or batches <= 0:
        raise ValueError("buy_to_post sample batches must be a positive integer")
    first_hours = sample.get("first_post_hours")
    weighted_hours = sample.get("weighted_post_hours")
    final_hours = sample.get("final_post_hours")
    if not all(_finite_nonnegative(v) for v in (first_hours, weighted_hours, final_hours)):
        raise ValueError("buy_to_post sample hours must be finite and nonnegative")
    first_hours = float(first_hours)
    weighted_hours = float(weighted_hours)
    final_hours = float(final_hours)
    if weighted_hours <= 0 or not (first_hours <= weighted_hours <= final_hours + 1e-9):
        raise ValueError(
            "buy_to_post sample must satisfy 0 <= first_post_hours <= weighted_post_hours <= final_post_hours with weighted_post_hours > 0"
        )
    shared_queue = sample.get("shared_queue", False)
    craft_post_overlap = sample.get("craft_post_overlap", False)
    if not isinstance(shared_queue, bool) or not isinstance(craft_post_overlap, bool):
        raise ValueError("buy_to_post sample shared_queue and craft_post_overlap must be booleans")
    source = sample.get("source")
    if source is not None and (not isinstance(source, str) or not source.strip()):
        raise ValueError("buy_to_post sample source must be a nonempty string")
    return {
        "observed_at": observed_at,
        "batches": batches,
        "first_post_hours": first_hours,
        "weighted_post_hours": weighted_hours,
        "final_post_hours": final_hours,
        "shared_queue": shared_queue,
        "craft_post_overlap": craft_post_overlap,
        "source": source.strip() if isinstance(source, str) else None,
    }


def normalize_operation_profile(profile):
    """Validate and normalize one possibly partial operation profile."""
    if profile is None:
        profile = {}
    if not isinstance(profile, dict):
        raise ValueError("Recipe operation profile must be an object")
    result = {
        "operational_cycle_hours": profile.get("operational_cycle_hours"),
        "facility": profile.get("facility"),
        "cooldown_hours": profile.get("cooldown_hours"),
        "verified_at": profile.get("verified_at"),
        "source": profile.get("source"),
        "cast_time_seconds": profile.get("cast_time_seconds"),
        "cast_time_verified_at": profile.get("cast_time_verified_at"),
        "cast_time_source": profile.get("cast_time_source"),
        "buy_to_post_samples": [],
    }
    for key in ("operational_cycle_hours", "cooldown_hours"):
        value = result[key]
        if value is not None and not _finite_nonnegative(value):
            raise ValueError(f"{key} must be finite and nonnegative")
        if value is not None:
            result[key] = float(value)
    cast_time = result["cast_time_seconds"]
    if cast_time is not None:
        if not _finite_positive(cast_time):
            raise ValueError("cast_time_seconds must be finite and positive")
        result["cast_time_seconds"] = float(cast_time)
    for key in ("facility", "source", "cast_time_source"):
        value = result[key]
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{key} must be a nonempty string")
        if isinstance(value, str):
            result[key] = value.strip()
    verified_at = result["verified_at"]
    if (verified_at is not None
            and (type(verified_at) is not int or verified_at <= 0)):
        raise ValueError("verified_at must be a positive Unix timestamp")
    cast_verified_at = result["cast_time_verified_at"]
    if (cast_verified_at is not None
            and (type(cast_verified_at) is not int or cast_verified_at <= 0)):
        raise ValueError("cast_time_verified_at must be a positive Unix timestamp")
    if result["cast_time_seconds"] is not None and cast_verified_at is None:
        result["cast_time_verified_at"] = verified_at
    raw_samples = profile.get("buy_to_post_samples")
    if raw_samples is not None:
        if not isinstance(raw_samples, list):
            raise ValueError("buy_to_post_samples must be a list")
        result["buy_to_post_samples"] = [
            _normalize_buy_to_post_sample(sample) for sample in raw_samples
        ]
    missing = [key for key in REQUIRED_FIELDS if result[key] is None]
    result.update(
        metadata_complete=not missing,
        missing_fields=missing,
    )
    return result


def load_operation_profiles(path):
    """Load optional verified profiles keyed by ``(output item, spell)``.

    A missing file means that no recipe has operationally verified capacity;
    it is not an instruction to assume zero latency.
    """
    path = Path(path)
    if not path.exists():
        return {}
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        raise ValueError(f"Recipe operations file must use schema {SCHEMA}")
    profiles = payload.get("profiles")
    if not isinstance(profiles, dict):
        raise ValueError("Recipe operations profiles must be an object")
    result = {}
    for identity, profile in profiles.items():
        if not isinstance(identity, str) or identity.count(":") != 1:
            raise ValueError("Recipe operation keys must be output_item:spell")
        raw_item, spell = identity.split(":", 1)
        try:
            item = int(raw_item)
        except ValueError as exc:
            raise ValueError("Recipe operation item must be an integer") from exc
        if item <= 0 or not spell:
            raise ValueError("Recipe operation identity must be positive and nonempty")
        result[item, spell] = normalize_operation_profile(profile)
    return result


def operationalize_market_metrics(metrics, profile=None):
    """Split a market-capacity forecast from verified operational capacity.

    ``market_capital_turns_per_day`` is the empirical fill-to-settlement
    ceiling.  When metadata is complete, the repeatable service time is added
    to that market cycle.  A recipe cooldown, when positive, is a further
    lower bound on cycle length.  Daily turnover and P&L are rescaled by the
    resulting turns; opening funding does not change.
    """
    market_turns = float(metrics["capital_turns_per_day"])
    funding = float(metrics["funding_gold"])
    market_turnover = float(metrics["daily_turnover_gold"])
    market_robust = float(metrics["robust_daily_pnl_gold"])
    market_mean = float(metrics["mean_daily_pnl_gold"])
    values = (market_turns, funding, market_turnover, market_robust, market_mean)
    if (any(not math.isfinite(value) for value in values)
            or market_turns <= 0 or funding < 0 or market_turnover < 0):
        raise ValueError("Market operation metrics must be finite and valid")
    normalized = normalize_operation_profile(profile)
    market_cycle = 24. / market_turns
    result = {
        "market_capital_turns_per_day": market_turns,
        "market_cycle_hours": market_cycle,
        "market_daily_turnover_gold": market_turnover,
        "market_robust_daily_pnl_gold": market_robust,
        "market_mean_daily_pnl_gold": market_mean,
        "daily_turnover_gold_is_market_upper_bound": True,
        "operational_metadata_complete": normalized["metadata_complete"],
        "operational_metadata_missing": list(normalized["missing_fields"]),
        "operational_cycle_hours": normalized["operational_cycle_hours"],
        "operational_facility": normalized["facility"],
        "operational_cooldown_hours": normalized["cooldown_hours"],
        "operational_verified_at": normalized["verified_at"],
        "operational_source": normalized["source"],
        "operational_effective_cycle_hours": None,
        "operational_capital_turns_per_day": None,
        "operational_daily_turnover_gold": None,
        "operational_robust_daily_pnl_gold": None,
        "operational_mean_daily_pnl_gold": None,
    }
    if not normalized["metadata_complete"]:
        return result
    service_cycle = market_cycle + normalized["operational_cycle_hours"]
    effective_cycle = max(service_cycle, normalized["cooldown_hours"])
    operational_turns = min(market_turns, 24. / effective_cycle)
    scale = operational_turns / market_turns
    result.update(
        operational_effective_cycle_hours=effective_cycle,
        operational_capital_turns_per_day=operational_turns,
        operational_daily_turnover_gold=funding * operational_turns,
        operational_robust_daily_pnl_gold=market_robust * scale,
        operational_mean_daily_pnl_gold=market_mean * scale,
    )
    return result
