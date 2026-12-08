"""Reconcile one opening craft portfolio against directly available bag stock."""

from collections.abc import Mapping
import hashlib
import json
import math


def _whole(value):
    if type(value) is int:
        return value
    if type(value) is float and math.isfinite(value) and value.is_integer():
        return int(value)
    raise ValueError("quantity must be a whole number")


def _item(value):
    if type(value) is str and value.isascii() and value.isdecimal():
        item = int(value)
        if str(item) == value and item > 0:
            return item
    elif type(value) is int and value > 0:
        return value
    raise ValueError("item ID must be a positive integer")


def _quantities(values):
    if not isinstance(values, Mapping):
        raise ValueError("quantities must be keyed by item ID")
    result = {}
    for key, value in values.items():
        item = _item(key)
        quantity = _whole(value)
        if quantity < 0 or item in result:
            raise ValueError("invalid or duplicate item quantity")
        result[item] = quantity
    return result


def verified_bag_stock(account, character, now, *, maximum_age_seconds,
                       required_after=None, cfg=None):
    """Read one complete bag snapshot for the configured character (or verified alias).

    A captured empty bag map is known zero. Missing data is unknown. An
    optional mutation cutoff requires a snapshot strictly after that event.
    """
    observed_at = None

    def blocked(reason):
        return {"status": "BLOCKED", "observed_at": observed_at,
                "quantities": None, "fingerprint": None, "blockers": [reason]}

    if not isinstance(account, Mapping) or type(character) is not str or not character:
        return blocked("capture the configured character's bags")
    if cfg is not None:
        from .character_identity import resolve_inventory_entry
        _, inventory = resolve_inventory_entry(account, cfg, now, place="bags")
    else:
        inventories = account.get("inventory")
        inventory = inventories.get(character) if isinstance(inventories, Mapping) else None
    if not isinstance(inventory, Mapping):
        return blocked("capture the configured character's bags")
    clocks, places = inventory.get("at"), inventory.get("places")
    if not isinstance(clocks, Mapping) or not isinstance(places, Mapping):
        return blocked("capture a complete bag snapshot")
    try:
        observed_at = _whole(clocks.get("bags"))
        quantities = _quantities(places.get("bags"))
        now = _whole(now)
        maximum_age_seconds = _whole(maximum_age_seconds)
        if required_after is not None:
            required_after = _whole(required_after)
    except ValueError:
        return blocked("capture a valid complete bag snapshot")
    if observed_at <= 0 or not 0 <= now - observed_at <= maximum_age_seconds:
        return blocked("refresh the configured character's bag snapshot")
    if required_after is not None and observed_at <= required_after:
        return blocked("refresh bags after the last recorded inventory change")
    contents = sorted((item, quantity) for item, quantity in quantities.items() if quantity > 0)
    canonical = json.dumps([character, contents], separators=(",", ":")).encode("utf-8")
    return {"status": "VERIFIED", "observed_at": observed_at,
            "quantities": quantities, "fingerprint": hashlib.sha256(canonical).hexdigest(),
            "blockers": []}


def verified_bag_capacity(capture, character, house, now, *, maximum_age_seconds,
                          bag_quantities, required_after=None):
    """Use a complete capacity sample tied to the same character and bag counts."""
    short_name, separator, realm = character.partition("-")
    capacities = capture.get("bagCapacity")
    entry = capacities.get(character) if isinstance(capacities, Mapping) else None
    if (not separator or not isinstance(entry, Mapping)
            or entry.get("complete") is not True or entry.get("house") != house
            or entry.get("character") != short_name or entry.get("realm") != realm):
        return None
    try:
        observed_at = _whole(entry.get("at"))
        free_slots = _whole(entry.get("ordinaryFreeSlots"))
        total_slots = _whole(entry.get("ordinaryTotalSlots"))
        counts = _quantities(entry.get("counts"))
    except ValueError:
        return None
    if (not 0 <= free_slots <= total_slots or total_slots <= 0
            or not 0 <= now - observed_at <= maximum_age_seconds
            or observed_at <= 0 or (required_after is not None and observed_at <= required_after)
            or counts != bag_quantities):
        return None
    return {"observed_at": observed_at, "ordinary_free_slots": free_slots, "ordinary_total_slots": total_slots}


def checkout_slot_envelope(purchase_quantities, output_items, item_stacks, bag_capacity):
    """Conservatively bound checkout ordinary bag slots when fresh capacity metadata exists."""
    if not isinstance(bag_capacity, Mapping) or not isinstance(purchase_quantities, Mapping):
        return None
    bought = {item: qty for item, qty in purchase_quantities.items() if type(qty) is int and qty > 0}
    if not bought:
        return None
    free_slots = bag_capacity.get("ordinary_free_slots")
    if type(free_slots) is not int or free_slots < 0:
        return None
    stacks = item_stacks if isinstance(item_stacks, Mapping) else {}
    purchase_slots = 0
    for item, qty in sorted(bought.items()):
        stack = stacks.get(item)
        if type(stack) is not int or stack <= 0:
            return None
        purchase_slots += math.ceil(qty / stack)
    output_headroom = len({item for item in (output_items or ()) if item is not None})
    required_slots = purchase_slots + output_headroom
    return {
        "fits": required_slots <= free_slots,
        "observed_at": bag_capacity.get("observed_at"),
        "ordinary_free_slots": free_slots,
        "ordinary_total_slots": bag_capacity.get("ordinary_total_slots"),
        "estimated_purchase_slots": purchase_slots,
        "craft_output_headroom_slots": output_headroom,
        "required_ordinary_slots": required_slots,
    }


def reconcile_ingredient_stock(plan, bag_stock, *, locked_units=None,
                               credit_finished_output=True, finished_output_items=None):
    """Return opening craft quantities and stock reservations in priority order.

    Finished units are reserved first across the portfolio. An intermediate
    reserved for an output order is therefore unavailable as a reagent. The
    remaining physical reagents are consumed against tickets in plan order.
    Each ticket only authorizes the shortfall for its opening craft batches.
    """
    stock = bag_stock if isinstance(bag_stock, Mapping) else {}
    observed_at = stock.get("observed_at")

    def blocked(reasons):
        return {"status": "BLOCKED", "observed_at": observed_at, "tickets": [],
                "gross_inputs": None, "craft_inputs": None, "owned_inputs": None,
                "purchase_inputs": None, "remaining_available_units": None,
                "inventory_fingerprint": None, "blockers": reasons}

    if stock.get("status") != "VERIFIED":
        return blocked(stock.get("blockers") or ["capture a verified bag snapshot"])
    try:
        available = _quantities(stock.get("quantities"))
        for item, quantity in _quantities({} if locked_units is None else locked_units).items():
            available[item] = max(0, available.get(item, 0) - quantity)
        if type(credit_finished_output) is not bool:
            raise ValueError("invalid finished-stock credit setting")
        if isinstance(finished_output_items, (str, bytes)):
            raise ValueError("finished-stock scope must contain item IDs")
        output_scope = (None if finished_output_items is None else
                        {_item(item) for item in finished_output_items})
        tickets = []
        for index, trade in enumerate(plan):
            if not isinstance(trade, Mapping) or trade.get("strategy") != "craft":
                raise ValueError("reconciliation requires ordinary craft tickets")
            item = _item(trade.get("item"))
            output_per_batch = _whole(trade.get("output"))
            batches = _whole(trade.get("batches"))
            target = _whole(trade.get("quantity"))
            recipe = _quantities(trade.get("inputs"))
            if (output_per_batch <= 0 or batches <= 0 or target != batches * output_per_batch
                    or not recipe or any(quantity <= 0 for quantity in recipe.values())):
                raise ValueError("invalid output lot or recipe quantities")
            use_finished = credit_finished_output and (output_scope is None or item in output_scope)
            owned_output = min(target, available.get(item, 0)) if use_finished else 0
            if owned_output:
                available[item] -= owned_output
            unmet_target = target - owned_output
            # Stay inside the forecast's output capacity even when the held
            # units leave a shortfall smaller than one complete recipe batch.
            craft_batches = unmet_target // output_per_batch
            craft_output = craft_batches * output_per_batch
            tickets.append({
                "ticket_index": index, "ticket_key": trade.get("key"), "item": item,
                "target_output_units": target, "owned_output_units": owned_output,
                "craft_batches": craft_batches, "craft_output_units": craft_output,
                "unfilled_target_output_units": unmet_target - craft_output,
                "gross_inputs": {reagent: quantity * batches for reagent, quantity in recipe.items()},
                "craft_inputs": {reagent: quantity * craft_batches for reagent, quantity in recipe.items()},
            })
    except (TypeError, ValueError) as exc:
        return blocked([f"cannot reconcile opening materials: {exc}"])

    totals = {"gross_inputs": {}, "craft_inputs": {}, "owned_inputs": {}, "purchase_inputs": {}}
    for ticket in tickets:
        owned, purchases = {}, {}
        for item, need in sorted(ticket["craft_inputs"].items()):
            used = min(need, available.get(item, 0))
            if used:
                available[item] -= used
            owned[item], purchases[item] = used, need - used
        ticket.update(owned_inputs=owned, purchase_inputs=purchases)
        for field, quantities in totals.items():
            for item, quantity in ticket[field].items():
                quantities[item] = quantities.get(item, 0) + quantity
    return {"status": "READY", "observed_at": observed_at, "tickets": tickets,
            **totals, "remaining_available_units": available,
            "inventory_fingerprint": stock.get("fingerprint"), "blockers": []}
