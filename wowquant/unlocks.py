"""Validated, research-only recipe unlock metadata.

The saved addon data supplies recipe formulas and known/unknown flags, but it
does not describe how an unknown recipe is learned.  This module loads a small
manually sourced evidence file.  It never changes the production recipe
catalogue or authorizes an acquisition.
"""

import json
from pathlib import Path


SCHEMA = "recipe-unlocks-1"
LEARNING_TYPES = {
    "trainer",
    "vendor",
    "quest",
    "currency_vendor",
    "vendor_or_auction_house",
    "special_interaction",
    "drop",
}
VERIFICATION_LEVELS = {
    "forever_verified",
    "forever_community_verified",
    "mixed_forever_classic",
    "classic_derived_verify_in_game",
}
FACTIONS = {"alliance", "horde", "neutral", "mixed", "all"}


def _optional_text(profile, key):
    value=profile.get(key)
    if value is None:
        return None
    if not isinstance(value,str) or not value.strip():
        raise ValueError(f"{key} must be null or a nonempty string")
    return value.strip()


def normalize_unlock_profile(profile):
    """Validate one sourced unlock record without inferring missing facts."""
    if not isinstance(profile,dict):
        raise ValueError("Recipe unlock profile must be an object")
    skill=profile.get("skill_requirement")
    if skill is not None and (type(skill) is not int or skill<0):
        raise ValueError("skill_requirement must be null or a nonnegative integer")
    learning_type=profile.get("learning_type")
    if learning_type not in LEARNING_TYPES:
        raise ValueError("Unknown recipe learning_type")
    verification=profile.get("verification")
    if verification not in VERIFICATION_LEVELS:
        raise ValueError("Unknown recipe unlock verification level")
    faction=profile.get("faction")
    if faction not in FACTIONS:
        raise ValueError("Unknown recipe unlock faction")
    checked_at=profile.get("checked_at")
    if type(checked_at) is not int or checked_at<=0:
        raise ValueError("checked_at must be a positive Unix timestamp")
    sources=profile.get("sources")
    if (not isinstance(sources,list) or not sources
            or any(not isinstance(source,str)
                   or not source.startswith("https://") for source in sources)):
        raise ValueError("sources must be a nonempty list of HTTPS URLs")
    note=_optional_text(profile,"verification_note")
    if note is None:
        raise ValueError("verification_note is required")
    return {
        "skill_requirement":skill,
        "learning_cost":_optional_text(profile,"learning_cost"),
        "learning_type":learning_type,
        "learning_location":_optional_text(profile,"learning_location"),
        "faction":faction,
        "sources":list(dict.fromkeys(source.strip() for source in sources)),
        "verification":verification,
        "verification_note":note,
        "checked_at":checked_at,
    }


def load_unlock_profiles(path):
    """Load profiles keyed by ``(output item, recipe spell)``."""
    path=Path(path)
    if not path.exists():
        return {}
    payload=json.loads(path.read_text())
    if not isinstance(payload,dict) or payload.get("schema")!=SCHEMA:
        raise ValueError(f"Recipe unlocks file must use schema {SCHEMA}")
    profiles=payload.get("profiles")
    if not isinstance(profiles,dict):
        raise ValueError("Recipe unlock profiles must be an object")
    result={}
    for identity,profile in profiles.items():
        if not isinstance(identity,str) or identity.count(":")!=1:
            raise ValueError("Recipe unlock keys must be output_item:spell")
        raw_item,spell=identity.split(":",1)
        try:
            item=int(raw_item)
        except ValueError as exc:
            raise ValueError("Recipe unlock item must be an integer") from exc
        if item<=0 or not spell:
            raise ValueError("Recipe unlock identity must be positive and nonempty")
        result[item,spell]=normalize_unlock_profile(profile)
    return result
