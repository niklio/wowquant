import json

import pytest

from wowquant.acquisition import UNLOCK_PROFILES_PATH, acquisition_rows
from wowquant.unlocks import (
    SCHEMA,
    load_unlock_profiles,
    normalize_unlock_profile,
)
from test_acquisition import _forecast


def profile(**updates):
    value={
        "skill_requirement":50,
        "learning_cost":"4s vendor price",
        "learning_type":"vendor",
        "learning_location":"Example vendor",
        "faction":"alliance",
        "sources":["https://example.invalid/recipe"],
        "verification":"forever_verified",
        "verification_note":"Verified example.",
        "checked_at":123,
    }
    value.update(updates)
    return value


def test_normalize_unlock_profile_preserves_missing_cost_without_inference():
    result=normalize_unlock_profile(profile(learning_cost=None))

    assert result["learning_cost"] is None
    assert result["skill_requirement"]==50


@pytest.mark.parametrize("update",[
    {"skill_requirement":-1},
    {"learning_type":"nonsense"},
    {"sources":[]},
    {"sources":["http://not-secure.invalid"]},
    {"checked_at":0},
])
def test_normalize_unlock_profile_rejects_malformed_evidence(update):
    with pytest.raises(ValueError):
        normalize_unlock_profile(profile(**update))


def test_load_unlock_profiles_validates_identity_and_schema(tmp_path):
    path=tmp_path/"unlocks.json"
    path.write_text(json.dumps({
        "schema":SCHEMA,
        "profiles":{"4592:7753":profile()},
    }))

    result=load_unlock_profiles(path)

    assert result[4592,"7753"]["learning_type"]=="vendor"


def test_shipped_unlock_feed_covers_prioritized_recipes():
    result=load_unlock_profiles(UNLOCK_PROFILES_PATH)

    assert len(result)==22
    assert result[11371,"14891"]["verification"]=="mixed_forever_classic"
    assert result[12643,"16640"]["skill_requirement"]==250
    assert result[4592,"7753"]["skill_requirement"]==50
    assert result[14530,"18630"]["skill_requirement"]==290
    assert result[14529,"18629"]["skill_requirement"]==260
    assert result[250070,"1250147"]["learning_type"]=="drop"
    assert result[3726,"3397"]["skill_requirement"]==110
    assert result[12209,"15853"]["learning_cost"].startswith("16s")
    assert result[249868,"1249960"]["learning_type"]=="drop"
    assert result[249874,"1249966"]["skill_requirement"]==180
    assert result[3727,"3398"]["skill_requirement"]==125
    assert result[6887,"18238"]["learning_location"].startswith("Gikkix")
    assert result[249866,"1249958"]["learning_type"]=="drop"
    assert result[250069,"1250146"]["learning_location"].startswith("Ghostfang Alpha")
    assert result[250068,"1250145"]["skill_requirement"]==275
    assert result[12404,"16641"]["skill_requirement"]==225
    assert result[13932,"18244"]["learning_location"].startswith("Gikkix")


def test_acquisition_row_exports_skill_gap_but_remains_blocked():
    row=_forecast("craft:4592:7753",8)
    row.candidate.item=4592
    row.candidate.recipe="7753"
    metadata={(4592,"7753"):{
        "profession":"Cooking",
        "character_profession":{
            "id":185,"name":"Cooking","skill":50,"max_skill":75,
            "observed_at":123,
        },
        **profile(),
        "learning_faction":"alliance",
        "learning_sources":["https://example.invalid/recipe"],
        "learning_verification":"forever_verified",
        "learning_verification_note":"Verified example.",
        "learning_metadata_checked_at":123,
    }}

    exported=acquisition_rows([row],metadata,1.)[0]

    assert exported["skill_ready_now"] is True
    assert exported["skill_gap"]==0
    assert exported["profession_rank_upgrade_required"] is False
    assert "skill_requirement_missing" not in exported["blockers"]
    assert "learning_cost_missing" not in exported["blockers"]
    assert "learning_location_missing" not in exported["blockers"]
    assert "unknown_recipe" in exported["blockers"]
    assert exported["execution_authorized"] is False
