import json

import pytest

from wowquant.operations import (
    load_operation_profiles,
    normalize_operation_profile,
    operationalize_market_metrics,
)


def metrics():
    return {
        "capital_turns_per_day":2.,
        "funding_gold":1.,
        "daily_turnover_gold":2.,
        "robust_daily_pnl_gold":.5,
        "mean_daily_pnl_gold":.8,
    }


def profile(**overrides):
    value={
        "operational_cycle_hours":4.,
        "facility":"Verified forge",
        "cooldown_hours":0.,
        "verified_at":123,
        "source":"https://example.invalid/evidence",
    }
    value.update(overrides)
    return value


def test_missing_operation_metadata_leaves_capacity_unavailable():
    result=operationalize_market_metrics(metrics())

    assert result["market_cycle_hours"]==12
    assert result["market_daily_turnover_gold"]==2
    assert result["operational_metadata_complete"] is False
    assert result["operational_daily_turnover_gold"] is None
    assert "operational_cycle_hours" in result["operational_metadata_missing"]


def test_verified_latency_recomputes_turnover_and_daily_pnl():
    result=operationalize_market_metrics(metrics(),profile())

    assert result["operational_effective_cycle_hours"]==16
    assert result["operational_capital_turns_per_day"]==pytest.approx(1.5)
    assert result["operational_daily_turnover_gold"]==pytest.approx(1.5)
    assert result["operational_robust_daily_pnl_gold"]==pytest.approx(.375)
    assert result["operational_mean_daily_pnl_gold"]==pytest.approx(.6)


def test_verified_cooldown_is_additional_cycle_floor():
    result=operationalize_market_metrics(
        metrics(),profile(operational_cycle_hours=1.,cooldown_hours=24.)
    )

    assert result["operational_effective_cycle_hours"]==24
    assert result["operational_capital_turns_per_day"]==1
    assert result["operational_daily_turnover_gold"]==1


def test_partial_profile_records_evidence_but_stays_incomplete():
    result=normalize_operation_profile({
        "facility":"Black Forge",
        "cooldown_hours":0,
        "verified_at":123,
        "source":"https://example.invalid/evidence",
    })

    assert result["facility"]=="Black Forge"
    assert result["metadata_complete"] is False
    assert result["missing_fields"]==["operational_cycle_hours"]


def test_operation_profile_file_is_strict_and_keyed_by_recipe(tmp_path):
    path=tmp_path/"recipe_operations.json"
    path.write_text(json.dumps({
        "schema":"recipe-operations-1",
        "profiles":{"11371:14891":profile()},
    }))

    loaded=load_operation_profiles(path)

    assert loaded[11371,"14891"]["metadata_complete"] is True
    with pytest.raises(ValueError,match="schema"):
        bad=tmp_path/"bad.json"
        bad.write_text('{"schema":"wrong","profiles":{}}')
        load_operation_profiles(bad)
