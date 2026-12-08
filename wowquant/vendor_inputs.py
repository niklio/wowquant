"""Shared validation for manually observed replenishable NPC supplies."""
from __future__ import annotations

import math

from .tape import HOUR


def npc_vendor_verification(cfg,item,source,required_units,now):
    """Validate a recent, item-specific merchant price/pack/stock record.

    ``source`` is the modeled source ceiling exported by a craft forecast or
    synthesized from :class:`wowquant.capacity.Supply`.  The observation is
    execution evidence only; it never changes the modeled source cost.
    """
    required=max(0,int(math.ceil(float(required_units))))
    checks=cfg.get("npc_vendor_verifications") or {}
    record=checks.get(str(int(item)),checks.get(int(item)))
    maximum_age=float(cfg.get("npc_vendor_verification_max_age_hours",24))*HOUR
    expected_cost=int(source.get("vendor_unit_cost_copper",0) or 0)
    expected_pack=int(source.get("vendor_pack_units",0) or 0)
    blockers=[]
    if not isinstance(record,dict) or record.get("verified") is not True:
        blockers.append(
            "record a fresh in-game NPC vendor price, pack, and stock verification"
        )
        record={}
    as_of=record.get("as_of")
    fresh=(type(as_of) is int and 0<=int(now)-as_of<=maximum_age)
    if record and not fresh:
        blockers.append("refresh the stale or future-dated NPC vendor verification")
    actual_cost=record.get("unit_cost_copper")
    if record and (type(actual_cost) is not int or actual_cost<=0
                   or expected_cost<=0 or actual_cost>expected_cost):
        blockers.append("NPC vendor unit price exceeds the modeled ceiling")
    actual_pack=record.get("pack_units")
    if record and (type(actual_pack) is not int or actual_pack!=expected_pack):
        blockers.append("NPC vendor pack size differs from the modeled source")
    in_stock=record.get("in_stock") is True
    unlimited=record.get("unlimited_stock") is True
    available=record.get("available_units")
    sufficient=(in_stock and (unlimited or
                (type(available) is int and available>=required)))
    if record and not sufficient:
        blockers.append(
            f"NPC vendor stock does not cover {required} modeled daily units"
        )
    if record and record.get("extended_cost") not in (None,False):
        blockers.append("NPC vendor item requires an extended cost")
    if record and record.get("purchasable") not in (None,True):
        blockers.append("NPC vendor item is not purchasable")
    if record and record.get("usable") not in (None,True):
        blockers.append("NPC vendor item is not usable")
    raw_merchant=record.get("merchant") if record else None
    observed_merchant=(
        raw_merchant.strip()
        if isinstance(raw_merchant,str) and raw_merchant.strip()
        else None
    )
    return {
        "verified":not blockers,
        "required_daily_units":required,
        "modeled_unit_cost_ceiling_copper":expected_cost,
        "modeled_pack_units":expected_pack,
        "observed_unit_cost_copper":actual_cost if type(actual_cost) is int else None,
        "observed_pack_units":actual_pack if type(actual_pack) is int else None,
        "observed_available_units":available if type(available) is int else None,
        "observed_unlimited_stock":unlimited,
        "observed_in_stock":in_stock,
        "observed_merchant":observed_merchant,
        "as_of":as_of if type(as_of) is int else None,
        "maximum_age_hours":maximum_age/HOUR,
        "blockers":blockers,
    }
