"""Adapt selected ordinary craft openings to the verified size of the live ask book."""

import math

from .ingredient_stock import checkout_slot_envelope
from .model import depth_book, vals
from .rolling import is_rolling_forecast


_LOT_VALUES = (
    "expected_pnl", "expected_daily_pnl", "leave_one_ticket_out_robust_pnl",
    "cash_required", "cash_required_with_relist_reserve", "relist_reserve",
    "additional_reprice_deposit_cash", "operational_reserve",
    "locked_copper_hours", "craft_queue_minutes",
)


def _ask_quantity(book, ceiling):
    return sum(
        max(0, math.floor(tier.get("qty", 0) - tier.get("own", 0)))
        for tier in vals(book.get("tiers"))
        if 0 < tier.get("price", 0) <= ceiling and not tier.get("bidOnly")
    )


def _batches_that_fit(db, trade, ticket, needed, upper, bag_capacity):
    if bag_capacity is None:
        return upper
    from .craft_execution import _item_stacks

    stacks = _item_stacks(db, needed)
    inputs = trade["inputs"]
    low, high = 0, upper
    while low < high:
        batches = (low + high + 1) // 2
        quantities = {
            item: max(0, batches * inputs.get(item, inputs.get(str(item), 0))
                      - ticket["owned_inputs"][item])
            for item in needed
        }
        check = checkout_slot_envelope(quantities, [trade["item"]], stacks, bag_capacity)
        if check is None or check["fits"]:
            low = batches
        else:
            high = batches - 1
    return low


def _max_affordable_batches(db, cfg, trade, ticket, upper, cash, now):
    """Largest whole-batch partial opening that fits within verified available cash."""
    if cash is None or upper <= 0:
        return upper
    from .craft_execution import _price_purchases

    inputs = trade["inputs"]
    caps = trade["input_prices"]
    names = trade.get("input_names") or {}
    output = trade["output"]
    owned_output = ticket["owned_output_units"]
    prior_batches = trade["batches"]
    existing_reserve = 10000 * float(cfg.get("existing_relist_reserve_gold", 0))
    op_reserve_full = float(trade.get("operational_reserve", 0))

    def fits_cash(craft_batches):
        target_qty = owned_output + craft_batches * output
        deposit = math.ceil(target_qty * trade.get("deposit", 0) / output)
        total_batches = (owned_output + output - 1) // output + craft_batches
        fraction = total_batches / prior_batches if prior_batches > 0 else 1.0
        reserve = math.ceil(existing_reserve + op_reserve_full * fraction)
        wallet_budget = math.floor(cash) - deposit - reserve
        if wallet_budget < 0:
            return False
        purchase_inputs = {}
        for item, per_batch in inputs.items():
            item_id = int(item)
            owned = ticket["owned_inputs"].get(item_id, ticket["owned_inputs"].get(item, 0))
            need = max(0, craft_batches * per_batch - owned)
            if need > 0:
                purchase_inputs[item_id] = need
        if not purchase_inputs:
            return True
        probe_row = {**ticket, "craft_batches": craft_batches,
                     "craft_output_units": craft_batches * output,
                     "purchase_inputs": purchase_inputs}
        purchases, reasons = _price_purchases(db, cfg, trade, probe_row, names, now)
        if not reasons and purchases and all(p.get("quoted_total_cost_copper") is not None for p in purchases):
            cost = sum(p["quoted_total_cost_copper"] for p in purchases)
        else:
            cost = sum(
                qty * float(caps.get(item_id, caps.get(str(item_id), 0)))
                for item_id, qty in purchase_inputs.items()
            )
            cost = math.ceil(cost)
        return cost <= wallet_budget

    if fits_cash(upper):
        return upper
    low, high = 0, upper - 1
    while low < high:
        mid = (low + high + 1) // 2
        if fits_cash(mid):
            low = mid
        else:
            high = mid - 1
    return low


def resize_craft_openings(db, cfg, plan, opening, now, *, cash=None):
    """Shrink eligible lots to verified whole-batch capacity (depth, bags, and cash)."""
    by_key = {ticket["ticket_key"]: ticket for ticket in opening["tickets"]}
    books = {}

    def book(item):
        if item not in books:
            books[item] = depth_book(db, cfg, item, now)
        return books[item]

    changed = False
    for trade in plan:
        ticket = by_key.get(trade["key"])
        if trade["strategy"] != "craft" or ticket is None or trade["robust_pnl"] <= 0:
            continue
        forecast = trade["forecast"] or {}
        needed = [item for item, qty in ticket["purchase_inputs"].items() if qty > 0]
        vendor_sources = forecast.get("vendor_input_sources") or {}
        prior_opening = ticket["craft_batches"]
        if prior_opening <= 0:
            continue
        depth_feasible = prior_opening
        capacity = {}
        if (not is_rolling_forecast(forecast) and needed
                and not any(vendor_sources.get(item, vendor_sources.get(str(item))) for item in needed)):
            output_book = book(trade["item"])
            input_books = {item: book(item) for item in needed}
            if output_book and _ask_quantity(output_book, math.inf) and all(input_books.values()):
                caps = trade["input_prices"]
                inputs = trade["inputs"]
                for item, market_book in input_books.items():
                    unit_cap = caps.get(item, caps.get(str(item), 0))
                    per_batch = inputs.get(item, inputs.get(str(item), 0))
                    owned = ticket["owned_inputs"][item]
                    at_cap = _ask_quantity(market_book, unit_cap)
                    capacity[item] = (owned + at_cap) // per_batch
                depth_feasible = min(prior_opening, *capacity.values())
        bag_feasible = _batches_that_fit(
            db, trade, ticket, needed, depth_feasible, opening.get("ordinary_bag_capacity"),
        ) if needed else depth_feasible
        cash_feasible = _max_affordable_batches(
            db, cfg, trade, ticket, bag_feasible, cash, now,
        )
        feasible = cash_feasible
        if not 0 < feasible < prior_opening or feasible * trade["robust_pnl"] < cfg["min_profit_gold"] * 10000:
            continue
        output = trade["output"]
        prior_batches = trade["batches"]
        owned_output = ticket["owned_output_units"]
        batches = (owned_output + output - 1) // output + feasible
        fraction = batches / prior_batches
        if feasible < bag_feasible:
            reason = "verified_available_cash"
        elif feasible < depth_feasible:
            reason = "verified_ordinary_bag_capacity"
        else:
            reason = "complete_live_input_depth_at_saved_unit_ceilings"
        forecast["live_opening_sizing"] = {
            "reason": reason,
            "estimated_lot_scaling": "same forecast per batch for the smaller opening",
            "modeled_batches": prior_batches,
            "modeled_quantity": trade["quantity"],
            "modeled_opening_craft_batches": prior_opening,
            "opening_craft_batches": feasible,
            "maximum_batches_by_input": capacity,
        }
        trade.update(batches=batches, quantity=batches * output, forecast=forecast)
        for key in _LOT_VALUES:
            if key in trade:
                trade[key] *= fraction
        changed = True
    return changed
