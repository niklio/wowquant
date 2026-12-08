"""Conditional recovery of stock already owned. Monetary values are copper."""

from collections import defaultdict
import hashlib
import math
from statistics import mean, stdev

from .forecasts import DURATIONS, price_compatible_sure_units, unit_deposit
from .model import book_cost, depth_book, vals
from .store import saved, table_get
from .tape import HOUR


RESERVED_ITEM_CLASSES = frozenset({2, 4, 9, 12})  # weapons, armor, recipes, quest
RESERVED_BIND_TYPES = frozenset({1, 4})  # soulbound, quest-bound
CHARACTER_TOOLS = frozenset({2901, 4471, 5956, 6948})  # Mining Pick, Flint and Tinder, Hammer, Hearthstone


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _integer(value):
    return int(value) if _number(value) and value == int(value) and value > 0 else 0


def _is_ordinary_tradable_info(item, info):
    """Exclude character tools, quest/soulbound items, and equipment/recipe reserves."""
    if item in CHARACTER_TOOLS:
        return False
    if not isinstance(info, dict):
        return True
    if info.get("class") in RESERVED_ITEM_CLASSES:
        return False
    if info.get("bind_type") in RESERVED_BIND_TYPES:
        return False
    return True


def _stack_size(info):
    if not isinstance(info, dict):
        return None
    stack = _integer(info.get("stack"))
    return stack if stack > 0 else None


def _levels(book):
    levels = defaultdict(int)
    for row in vals((book or {}).get("tiers")):
        price = _integer(row.get("price"))
        quantity = _integer(row.get("qty")) - _integer(row.get("own"))
        if price and quantity > 0 and not row.get("bidOnly"):
            levels[price] += quantity
    return sorted(levels.items())


def _action_prices(levels, cfg, lot_depth_price):
    first = levels[0][0]
    # Compare the first tick, the next distinct tier and the same discount
    # modes used for new stock. The relist recommendation always needs a
    # refreshed book after mail returns the cancelled items.
    prices = {max(1, first - 1), first}
    if len(levels) > 1:
        prices.add(max(1, levels[1][0] - 1))
    if lot_depth_price is not None:
        prices.add(max(1, lot_depth_price - 1))
    prices.update(max(1, math.floor(first * (1 - gap)))
                  for gap in cfg.get("price_discount_grid", (.01, .02, .05, .10, .15))
                  if _number(gap) and 0 < gap < 1)
    return sorted(prices)


def _matured_paths(session, item, now):
    for day in session.days:
        quotes = [session.tape.get(item, day + hour) for hour in range(25)]
        if (any(q is None or q.ask <= 0 for q in quotes)
                or quotes[-1].ts > now):
            continue
        if any(right.sure is None or not 0 < right.ts - left.ts <= 1.5 * HOUR
               for left, right in zip(quotes, quotes[1:])):
            continue
        yield day, quotes


def _lower_mean(values):
    return mean(values) - stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None


def _action_summary(*, action, quantity, target, duration, delay, ahead, new_deposit,
                    old_deposit, outcomes, fingerprint, capital_rate_per_hour):
    path_values = {day: row[0] for day, row in outcomes.items()}
    values = list(path_values.values())
    if len(values) < 2:
        return None
    sold = [entry[1] for entry in outcomes.values()]
    cash_times = [entry[2] for entry in outcomes.values()]
    support = sum(qty > 0 for qty in sold)
    return {
        "action_id": hashlib.sha256(repr((fingerprint, action, quantity, target,
                                          duration, delay)).encode()).hexdigest()[:20],
        "action": action,
        "quantity": quantity,
        "target_copper": target,
        "listing_hours": duration,
        "delay_hours": delay,
        "queue_ahead_units": ahead,
        "new_deposit_copper": new_deposit,
        "maximum_new_cash_copper": new_deposit,
        "existing_refundable_deposit_copper": old_deposit,
        "definite_forfeited_deposit_copper": old_deposit if action == "cancel_relist" else 0,
        "mean_value_copper": mean(values),
        "robust_value_copper": _lower_mean(values),
        "mean_sold_units": mean(sold),
        "mean_cash_release_hours": mean(cash_times),
        "market_path_days": len(values),
        "market_days_with_proxy_sales": support,
        "capital_opportunity_rate_per_hour": capital_rate_per_hour,
        "capital_opportunity_basis": ("caller-supplied alternative opportunity rate"
                                      if capital_rate_per_hour else "no verified displaced trade priced"),
        "requires_fresh_book_at_post": delay > 0,
        "value_basis": ("24-hour single-listing fee-net recovery and discounted residual stock, "
                        "using confirmed public flow and a one-standard-error mean haircut"),
        "_paths": path_values,
    }


def _listing_path(quotes, *, quantity, delay, duration, limit, priced_limit, ahead,
                  deposit, old_refund, cash_settlement, terminal_mark, cut,
                  rate_per_hour, current_mark, bag_slot_cost_per_hour=0., bag_slots=0):
    """Apply confirmed price-compatible clears to a bounded listing and mark the residue."""
    horizon = quotes[0].ts + 24 * HOUR
    expiry = quotes[delay].ts + duration * HOUR
    remaining = quantity
    proceeds = sold = 0
    occupied_hours = 0.
    for hour in range(delay + 1, 25):
        quote = quotes[hour]
        if quote.ts > min(horizon, expiry):
            break
        compatible = price_compatible_sure_units(quote, limit)
        if quote.sure_trades is None and quote.ask < limit:
            # Old aggregate flow cannot establish the execution ordering while
            # a lower ask persists. Exact reconciled trade prices can.
            compatible = 0.
        if quote.ask == limit and (quote.added or 0) > 0:
            ahead += math.ceil(quote.added)
        blocked = min(ahead, compatible)
        ahead -= blocked
        filled = min(remaining, int(compatible - blocked))
        if filled <= 0:
            continue
        proceeds += math.floor(filled * priced_limit * (1 - cut))
        sold += filled
        remaining -= filled
        occupied_hours += filled * min(24., (quote.ts - quotes[0].ts) / HOUR + cash_settlement)
        if remaining == 0:
            break
    occupied_hours += remaining * 24.
    # The AH deducts the sale cut and returns the matched deposit. An old
    # refundable deposit belongs to today's
    # balance sheet, so cancelling forgoes a keep-only refund; charging it
    # again as a cash expense on cancellation would count the loss twice.
    expired = expiry <= horizon
    value = (proceeds + remaining * terminal_mark
             - deposit * remaining / quantity * expired
             + old_refund * (sold + (0 if expired else remaining)) / quantity
             - rate_per_hour * current_mark * occupied_hours
             - bag_slot_cost_per_hour * bag_slots * occupied_hours / quantity)
    return value, sold, occupied_hours / quantity


def score_owned_stock(session, *, item, quantity, book, now, listing=None,
                      cash_copper=None, acquisition_delay_hours=0,
                      capital_rate_per_hour=0., other_owned_listings=(),
                      bag_slot_cost_per_hour=0.):
    """Rank one confirmed lot; original purchase basis does not enter recovery.

    Delayed actions follow a predeclared policy to post at the first available
    competing tick on the next fresh book. They carry no promised limit price.
    All compared paths use the same observed market days and common endpoint.
    """
    cfg = session.cfg
    levels = _levels(book)
    paths = list(_matured_paths(session, item, now))
    minimum = max(2, int(cfg.get("forecast_min_days", 5)))
    info = session.infos.get(item, {})
    raw_vendor = info.get("vendor") if isinstance(info, dict) else None
    vendor = raw_vendor if _number(raw_vendor) and raw_vendor >= 0 else 0
    stack_size = _stack_size(info)
    bag_slots = math.ceil(quantity / stack_size) if stack_size and _integer(quantity) else 0
    vendor_benchmark = ({"vendor_salvage_benchmark_copper": quantity * vendor,
                         "vendor_quote_requires_in_game_verification": True}
                        if _number(vendor) and vendor > 0 and _integer(quantity) else {})
    if not _number(capital_rate_per_hour) or capital_rate_per_hour < 0:
        raise ValueError("capital opportunity rate must be finite and nonnegative")
    if not _number(bag_slot_cost_per_hour) or bag_slot_cost_per_hour < 0:
        raise ValueError("bag slot cost per hour must be finite and nonnegative")

    live_floor = levels[0][0] if levels else None
    lot_depth_price = None
    if levels and _integer(quantity):
        running = 0
        for price, units in levels:
            running += units
            if running >= quantity:
                lot_depth_price = price
                break
    max_depth_age = int(cfg.get("max_depth_age_minutes", 15) * 60)
    recheck_at = ((book.get("ts") + max_depth_age + 1)
                  if isinstance(book, dict) and _integer(book.get("ts")) else now + max_depth_age)

    if not levels or len(paths) < minimum or not _integer(quantity):
        return {
            "selected": None,
            "actions": [],
            "blockers": ["need a complete current competing book, confirmed quantity and sufficient mature flow days"],
            "hold_reason": "insufficient_auction_evidence",
            "recheck_at": recheck_at,
            **vendor_benchmark,
        }

    reference = lot_depth_price or live_floor
    cut = cfg["faction_cut"]
    discount = cfg.get("sell_buffer", .2)
    current_mark = max(vendor, live_floor * (1 - cut) * (1 - discount))
    deposit_in_wallet = _number(cash_copper) and cash_copper >= 0
    settlement = cfg.get("settlement_hours", 1)
    actions = []
    fingerprint = item, (listing or {}).get("auction_id"), book.get("ts"), now

    def attempt(action, target, duration, delay=0):
        old_deposit = (listing or {}).get("deposit_copper", 0)
        deposit = quantity * unit_deposit(vendor, duration, cfg) if action != "keep" else 0
        if action != "keep" and (not deposit_in_wallet or deposit > cash_copper):
            return
        ahead = (sum(units for price, units in levels if price <= target)
                 if target is not None else None)
        if ahead is not None:
            ahead += sum(units for price, units in other_owned_listings if price <= target)
        outcomes = {}
        post_minus_hold = []
        post_minus_salvage = []
        hold_carry = (capital_rate_per_hour * current_mark * quantity
                      + bag_slot_cost_per_hour * bag_slots) * 24
        for day, quotes in paths:
            # A discounted mark is a value for unsold residual stock, never
            # spendable cash. Cap residual/hold marks at today's level so
            # holding in bags never earns a passive price-recovery bet.
            closing_quote = quotes[-1] if quotes[-1].ts <= quotes[0].ts + 24 * HOUR else quotes[-2]
            closing_move = closing_quote.ask / quotes[0].ask
            if listing is None and acquisition_delay_hours <= 0:
                closing_move = min(1.0, closing_move)
            terminal = max(vendor, live_floor * closing_move * (1 - cut) * (1 - discount))
            # Gate both the absolute buyer price and the quote-relative state.
            # Using the lot-depth reference preserves economically important
            # thin-tier cases even when today's very first ask is anomalous.
            priced = target if target is not None else max(
                1, math.floor(live_floor * quotes[delay].ask / quotes[0].ask) - 1
            )
            limit = max(priced, math.ceil(priced * quotes[0].ask / reference))
            outcomes[day] = _listing_path(
                quotes, quantity=quantity, delay=delay, duration=duration,
                limit=limit, priced_limit=priced,
                ahead=(ahead if ahead is not None else
                       sum(units for price, units in other_owned_listings if price <= priced)),
                deposit=deposit,
                old_refund=old_deposit if action == "keep" else 0,
                cash_settlement=settlement, terminal_mark=terminal, cut=cut,
                rate_per_hour=capital_rate_per_hour, current_mark=current_mark,
                bag_slot_cost_per_hour=bag_slot_cost_per_hour, bag_slots=bag_slots,
            )
            if action == "post":
                # Retaining the lot earns only the downside-capped terminal mark.
                hold_value = quantity * terminal - hold_carry
                post_minus_hold.append(outcomes[day][0] - hold_value)
                salvage_value = quantity * vendor - hold_carry
                post_minus_salvage.append(outcomes[day][0] - salvage_value)
        summary = _action_summary(
            action=action, quantity=quantity, target=target, duration=duration, delay=delay,
            ahead=ahead, new_deposit=deposit, old_deposit=old_deposit,
            outcomes=outcomes, fingerprint=fingerprint, capital_rate_per_hour=capital_rate_per_hour,
        )
        if summary is not None:
            summary["decision_at"] = now
            summary["earliest_recheck_at"] = now + delay * HOUR if delay else None
            summary["requires_returned_inventory_before_repost"] = action == "cancel_relist"
            summary["acquisition_basis_used"] = False
            if stack_size:
                summary["stack_size"] = stack_size
                summary["bag_slots_occupied"] = bag_slots
                summary["estimated_bag_slots_freed"] = round(
                    bag_slots * summary["mean_sold_units"] / quantity, 3
                )
            if action == "post":
                paired_hold = _lower_mean(post_minus_hold)
                paired_salvage = _lower_mean(post_minus_salvage)
                net_unit = math.floor(target * (1 - cut))
                unit_dep = deposit / quantity
                mean_sold = summary["mean_sold_units"]
                unsold_frac = max(0.0, quantity - mean_sold) / quantity
                expected_over_vendor = mean_sold * (net_unit - vendor) - deposit * unsold_frac
                summary["paired_post_minus_hold_copper"] = paired_hold
                summary["paired_post_minus_salvage_copper"] = paired_salvage
                summary["net_if_sold_copper"] = quantity * net_unit
                summary["vendor_unit_copper"] = vendor
                summary["expected_fee_net_recovery_over_vendor_copper"] = expected_over_vendor
                if paired_hold is not None and paired_hold > 0 and expected_over_vendor > 0:
                    summary["forward_exit_value_copper"] = paired_hold
                    summary["exit_mode"] = "modeled_post"
                elif (net_unit - unit_dep > vendor and expected_over_vendor > 0
                      and paired_salvage is not None and paired_salvage > 0):
                    summary["forward_exit_value_copper"] = min(expected_over_vendor, paired_salvage)
                    summary["exit_mode"] = "modeled_loss_aware_exit"
                else:
                    summary["forward_exit_value_copper"] = 0.0
                    summary["exit_mode"] = "hold_no_positive_exit"
            actions.append(summary)

    if listing is None and acquisition_delay_hours <= 0:
        for target in _action_prices(levels, cfg, lot_depth_price):
            for duration in DURATIONS:
                attempt("post", target, duration)
        # An hour is the observable resolution of the replay. Recheck once;
        # additional holds must be reconsidered on a current book.
        for duration in DURATIONS:
            attempt("wait_recheck", None, duration, 1)
        baseline_name = "post"
    elif listing is None:
        delay = max(1, math.ceil(acquisition_delay_hours))
        for duration in DURATIONS:
            if delay < 24:
                attempt("post_after_craft", None, duration, delay)
        baseline_name = "post_after_craft"
    else:
        remaining = max(0., (listing["ends_at"] - now) / HOUR)
        # Keeping a nearly expired lot still provides a no-sale baseline. A
        # fractional public interval cannot be credited as an observed fill.
        attempt("keep", listing["target_copper"], remaining)
        delay = max(1, math.ceil(cfg.get("rolling_cancel_mail_latency_hours", settlement)))
        if listing["deposit_exact"]:
            for duration in DURATIONS:
                if delay < 24:
                    attempt("cancel_relist", None, duration, delay)
        baseline_name = "keep"

    def rank(action):
        return action.get("robust_value_copper", action.get("forward_exit_value_copper", -math.inf)), -action.get("mean_cash_release_hours", 24.0)

    baselines = [a for a in actions if a["action"] == baseline_name and
                 (baseline_name == "keep" or a["market_days_with_proxy_sales"] >= minimum)]
    selected = max(baselines, key=rank, default=None)
    if selected is not None:
        for a in sorted(actions, key=rank, reverse=True):
            if (a["action"] in {"wait_recheck", "cancel_relist"}
                    and a["market_days_with_proxy_sales"] >= minimum):
                gain = _lower_mean([value - selected["_paths"][day]
                                    for day, value in a["_paths"].items()])
                a["paired_robust_gain_copper"] = gain
                if gain > 0:
                    selected = a
                    break

    hold_reason = None
    hold_recheck_at = None
    if selected is None or (
        selected["action"] == "post" and selected["forward_exit_value_copper"] <= 0
    ):
        hold_reason = "no_supported_exit"
        hold_recheck_at = recheck_at
    elif selected["action"] == "wait_recheck":
        hold_reason = "delayed_recheck_beats_immediate_post"
        hold_recheck_at = selected.get("earliest_recheck_at") or recheck_at

    extra = {}
    if hold_reason is not None:
        extra["hold_reason"] = hold_reason
        extra["recheck_at"] = hold_recheck_at
    return {
        "selected": selected,
        "actions": sorted(actions, key=rank, reverse=True),
        "book_floor_copper": live_floor,
        "book_price_at_lot_depth_copper": lot_depth_price,
        **vendor_benchmark,
        **extra,
        "blockers": [] if selected is not None else [
            "no sale policy has sufficient confirmed price-compatible flow, or available cash cannot fund its deposit"
        ],
    }


def _export(action):
    return {key: value for key, value in action.items() if key != "_paths"} if action else None


def _bag_quantities(account, character, *, cfg=None):
    if cfg is not None:
        from .character_identity import resolve_inventory_entry
        _, inv = resolve_inventory_entry(account, cfg, place="bags")
        inv = inv or {}
    else:
        inv = account.get("inventory", {}).get(character, {})
    bags = {int(item): _integer(qty) for item, qty in inv.get("places", {}).get("bags", {}).items()
            if str(item).isdigit() and _integer(qty)}
    return bags, _integer(inv.get("at", {}).get("bags"))


def _auction_rows(account, character, now, *, cfg=None):
    if cfg is not None:
        from .character_identity import resolve_auctions_by_char
        _, snapshot = resolve_auctions_by_char(account, cfg, now, market_key="f")
        snapshot = snapshot or {}
    else:
        snapshot = account.get("auctionsByChar", {}).get(character, {}).get("f", {})
    for listing in vals(snapshot.get("rows")):
        item, qty, target, ends, ident = (_integer(table_get(listing, k)) for k in (1, 2, 3, 5, 6))
        deposit = table_get(listing, 7)
        if (not all((item, qty, target, ident)) or ends <= now
                or table_get(listing, 4) in {None, "sold", "expired", "cancelled"}):
            continue
        yield item, qty, {
            "auction_id": ident, "target_copper": target, "ends_at": ends,
            "deposit_copper": deposit if _number(deposit) and deposit >= 0 else 0,
            "deposit_exact": _number(deposit) and deposit >= 0 and not table_get(listing, 8, False),
            "observed_at": _integer(snapshot.get("at")),
        }


def owned_inventory_reviews(db, session, holdings, now, *, pending=(), staged=(),
                            cash_copper=None, balance_blockers=(), capital_rate_per_hour=0.):
    """Return independent manual reviews on reconciled bag and owned-auction lots."""
    cfg = session.cfg
    account = saved(db)
    bags, bag_at = _bag_quantities(account, cfg["character"], cfg=cfg)
    tracked = {int(item) for item in pending}
    tracked.update(int(row["item"]) for row in staged if row.get("item"))
    recipes = [row for row in session.specs if row.strategy == "craft"]
    craft_outputs = {r.item for r in recipes}
    tradable_items = {row["item"]: row for row in holdings}
    max_age = min(cfg.get("max_personal_age_hours", 24), cfg.get("max_balance_age_hours", 2)) * HOUR
    common_blockers = list(balance_blockers)
    if cash_copper is None:
        common_blockers.append("refresh a reconciled wallet and auction snapshot")
    books, reviewed = {}, {}
    active_auctions = list(_auction_rows(account, cfg["character"], now, cfg=cfg))

    def book(item):
        if item not in books:
            books[item] = depth_book(db, cfg, item, now)
        return books[item]

    def review(item, quantity, listing=None, delay=0, spending=0):
        key = item, quantity, (listing or {}).get("auction_id"), delay, spending
        if key not in reviewed:
            cash = None if cash_copper is None else max(0., cash_copper - spending)
            other_owned = [(other["target_copper"], units) for auction_item, units, other in active_auctions
                           if auction_item == item and other["auction_id"] != key[2]]
            reviewed[key] = score_owned_stock(
                session, item=item, quantity=quantity, book=book(item), now=now,
                listing=listing, cash_copper=cash, acquisition_delay_hours=delay,
                capital_rate_per_hour=capital_rate_per_hour, other_owned_listings=other_owned,
            )
        return reviewed[key]

    def base(item, qty, listing=None):
        auction_id = (listing or {}).get("auction_id")
        timestamp = listing["observed_at"] if listing else bag_at
        blockers = common_blockers.copy()
        if not 0 <= now - timestamp <= max_age or not timestamp:
            blockers.append("refresh the owned lot snapshot")
        if item in tracked:
            blockers.append("resolve pending postings or scheduled ownership before reviewing this lot")
        if item not in tradable_items:
            blockers.append("owned units are absent from the reconciled strategy inventory")
        elif tradable_items[item].get("places") is not None:
            place = "ah" if listing else "bags"
            verified = tradable_items[item]["places"].get(place, 0)
            listed = sum(units for auction_item, units, _ in active_auctions if auction_item == item)
            if verified < (listed if listing else qty):
                blockers.append("owned lot quantity disagrees with the reconciled strategy inventory")
        return {
            "item": item, "name": session.infos.get(item, {}).get("name", str(item)),
            "quantity": qty, "location": "auction" if auction_id else "bags",
            "auction_id": auction_id, "owned_observed_at": timestamp,
            "book_observed_at": (book(item) or {}).get("ts"),
            "status": "BLOCKED" if blockers else "REVIEW",
            "blockers": blockers, "recommended_action": None, "alternatives": [],
        }

    def set_recommendation(row, result):
        row["blockers"].extend(result["blockers"])
        row["status"] = "BLOCKED" if row["blockers"] else "REVIEW"
        row["book_floor_copper"] = result.get("book_floor_copper")
        row["book_price_at_lot_depth_copper"] = result.get("book_price_at_lot_depth_copper")
        for key in ("vendor_salvage_benchmark_copper", "vendor_quote_requires_in_game_verification",
                    "hold_reason", "recheck_at"):
            if key in result:
                row[key] = result[key]
        row["recommended_action"] = (_export(result["selected"]) if row["status"] == "REVIEW" else None)
        row["alternatives"] = [_export(action) for action in result["actions"]]

    finished = []
    for item, qty, listing in active_auctions:
        if item not in craft_outputs or item in tracked:
            continue
        row = base(item, qty, listing)
        if not row["blockers"]:
            set_recommendation(row, review(item, qty, listing))
        finished.append(row)
    for item, qty in sorted(bags.items()):
        if (item not in craft_outputs or item not in tradable_items or item in tracked
                or not _is_ordinary_tradable_info(item, session.infos.get(item, {}))):
            continue
        row = base(item, qty)
        if not row["blockers"]:
            set_recommendation(row, review(item, qty))
        finished.append(row)

    # Each recipe uses one existing basket. Display missing market evidence
    # explicitly when a held input cannot be compared with the output.
    raw = []
    for recipe in recipes:
        if recipe.item in tracked:
            continue
        owned = {item: bags[item] for item in recipe.inputs if item in bags and item not in tracked
                 and item in tradable_items}
        if not owned:
            continue
        anchor = next(iter(owned))
        row = base(anchor, owned[anchor])
        row.update(recipe=recipe.key, output_item=recipe.item,
                   output_name=session.infos.get(recipe.item, {}).get("name", str(recipe.item)),
                   continuation_options=[], shared_materials=True)
        if not book(recipe.item):
            row["blockers"].append("refresh a complete finished-output book before comparing raw resale with crafting")
            row["status"] = "BLOCKED"
        if not row["blockers"]:
            _raw_review(row, recipe, owned, book, review, cfg, cash_copper)
        raw.append(row)
    return {
        "finished_stock": finished, "raw_materials": raw,
        "manual_review_only": True,
        "raw_options_may_share_bag_units": True,
        "sequential_independent_reviews": True,
        "note": ("Verify quantity and free deposit cash before acting. Use these reviews independently "
                 "and refresh between actions. Compare raw recipes as mutually exclusive alternatives "
                 "when they share materials. Post after a new quote following mail or any planned wait."),
    }


def _raw_review(row, recipe, owned, book, review, cfg, cash):
    minimum = max(2, int(cfg.get("forecast_min_days", 5)))
    maximum = max(owned[item] // recipe.inputs[item] for item in owned)
    delay = cfg.get("craft_purchase_to_post_lag_hours", 1)
    if not _number(delay) or delay <= 0:
        delay = 1
    for batch_count in sorted({1, maximum} - {0}):
        material_values = []
        material_actions = []
        consumed, missing = {}, {}
        spent = 0.
        for item, per_batch in recipe.inputs.items():
            used = min(owned.get(item, 0), per_batch * batch_count)
            need = per_batch * batch_count - used
            if used:
                sale = review(item, used)["selected"]
                if sale is None:
                    break
                material_values.append(sale["_paths"])
                material_actions.append({"item": item, **_export(sale)})
                consumed[item] = used
            if need:
                input_book = book(item)
                quote = book_cost(input_book, need) if input_book else None
                if quote is None:
                    break
                missing[item] = need
                spent += quote[0]
        else:
            if cash is None or spent > cash:
                continue
            output = review(recipe.item, batch_count * recipe.output, delay=delay, spending=spent)["selected"]
            if output is None:
                continue
            paired = [value - spent - sum(material[day] for material in material_values)
                      for day, value in output["_paths"].items()
                      if all(day in material for material in material_values)]
            if len(paired) >= minimum:
                gain = _lower_mean(paired)
                resale_cash = sum(action["new_deposit_copper"] for action in material_actions)
                if resale_cash > cash:
                    continue
                finish_cash = spent + output["new_deposit_copper"]
                option = {
                    "action_id": hashlib.sha256(repr((output["action_id"], recipe.key,
                                                      consumed, batch_count)).encode()).hexdigest()[:20],
                    "action": "finish_craft" if gain > 0 else "resell_reagents",
                    "recipe": recipe.key, "batches": batch_count, "owned_reagents": consumed,
                    "missing_reagents": missing, "remaining_cost_copper": spent,
                    "quantity": (batch_count * recipe.output if gain > 0 else sum(consumed.values())),
                    "target_copper": None, "listing_hours": None,
                    "maximum_new_cash_copper": finish_cash if gain > 0 else resale_cash,
                    "finish_output_sale": _export(output), "reagent_resale_actions": material_actions,
                    "finish_maximum_new_cash_copper": finish_cash,
                    "resell_maximum_new_cash_copper": resale_cash,
                    "paired_craft_minus_resale_copper": gain, "paired_days": len(paired),
                }
                row["continuation_options"].append(option)
    if row["continuation_options"]:
        best = max(row["continuation_options"], key=lambda option: option["paired_craft_minus_resale_copper"])
        row["recommended_action"] = best
    else:
        row["status"] = "BLOCKED"
        row["blockers"].append("need verified reagent resale paths, remaining input depth and delayed finished-output evidence")
