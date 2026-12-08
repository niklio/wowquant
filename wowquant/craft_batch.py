"""One coordinated auction-house opening for several approved crafts."""

import json
import math
import sqlite3
import uuid
from collections import defaultdict
from copy import deepcopy

from .balance import RECEIVABLES_OUT_OF_SYNC, addon_balance, reconcile_executor_seller_invoices
from .craft_execution import (
    SCHEMA as CRAFT_SCHEMA,
    _authorize_purchases,
    _claim_output_baseline,
    _item_stacks,
    _vendor_source,
    auction_checkout_capture_step,
    current_bag_stock,
    execution_contract,
    opening_stock_plan,
)
from .ingredient_stock import checkout_slot_envelope, reconcile_ingredient_stock
from .model import book_cost, depth_book, inventory, vals
from .seasonality import WEEK, scheduled_positions
from .service_lag import extract_ex_ante_estimates
from .store import (
    CRAFT_CLAIM_GRANT_SCHEMA,
    claimed_craft_ticket_keys,
    item_map,
    market,
    save_craft_claim_grant,
    save_craft_claim_orders,
    saved,
)
from .strategy import unresolved_postings, unresolved_posting_deposits


SCHEMA = "wowquant.craft_batch.v1"
CHECKOUT_SECONDS_PER_ITEM = 25


def _blocked(reason):
    return {"schema": SCHEMA, "status": "BLOCKED", "blockers": [reason]}


def _is_positive(trade):
    value = trade.get("expected_pnl", 0)
    marginal = trade.get("leave_one_ticket_out_robust_pnl", value)
    return value > 0 and marginal > 0


def conservative_craft_value(trade, craft_units, target_units):
    """Attribute only the craft portion of the checked opening's robust value."""
    if not target_units or not craft_units or not _is_positive(trade):
        return 0.
    value = trade["expected_pnl"]
    return min(value, trade.get("leave_one_ticket_out_robust_pnl", value)) * craft_units / target_units


def recent_depth_pass(db, cfg, now):
    scan = saved(db, "capture").get("depthScan") or {}
    started, finished = scan.get("startedAt"), scan.get("finishedAt")
    if (scan.get("house") != cfg["house"] or scan.get("character") != cfg["character"].split("-", 1)[0]
            or type(started) is not int or type(finished) is not int or not 0 < started <= finished <= now
            or now - finished >= cfg["max_depth_age_minutes"] * 60):
        return None
    release = db.execute(
        "SELECT max(released_at) FROM craft_execution_claims WHERE character=? AND house=?",
        (cfg["character"], cfg["house"]),
    ).fetchone()[0]
    return scan if not release or release < started else None


def _wallet_blocked(wallet, allow_unsynced_receivables=False):
    reasons = wallet["blocking_reasons"]
    if not reasons:
        return False
    return not (allow_unsynced_receivables and reasons == [RECEIVABLES_OUT_OF_SYNC])


def _reprice_scanned_openings(db, cfg, report, report_ts, scan, now, wallet, *,
                              allow_unsynced_receivables=False):
    """Recheck selected forecast lots with new books and bags, without refitting models."""
    from .crowding import CROWD
    from .live import ticket_checks, unlisted_posting_reserve
    from .opening_size import resize_craft_openings
    from .upstream import UPSTREAM

    feed_ts = report.get("feed_ts")
    market_age = int(cfg["max_feed_age_hours"] * 3600)
    if type(feed_ts) is not int or not 0 < feed_ts <= now < min(feed_ts, report_ts) + market_age:
        return None
    def scan_ids(key):
        entries = scan.get(key) or []
        return set(entries.values() if isinstance(entries, dict) else entries)

    item_ids, passed_ids = scan_ids("items"), scan_ids("passed")
    if not item_ids:
        return None
    if (_wallet_blocked(wallet, allow_unsynced_receivables)
            or wallet.get("unbounded_estimated_deposit_rows", wallet.get("estimated_deposit_rows"))):
        return None
    unresolved = unresolved_postings(db, cfg, wallet["auction_at"], now)
    staged = scheduled_positions(db, now, (WEEK, CROWD, UPSTREAM))
    pending = set(unresolved) | {row["item"] for row in staged}
    plan = []
    for original in report.get("plan", []):
        if (original["strategy"] != "craft" or original.get("item") in pending
                or original.get("robust_pnl", 0) <= 0
                or (original.get("forecast") or {}).get("allocation_checks")):
            continue
        markets = {
            original["item"],
            *(int(i) for i in original["inputs"] if not _vendor_source(original, i)),
        }
        if markets.intersection(item_ids - passed_ids):
            continue
        trade = deepcopy(original)
        for field in ("inputs", "input_prices"):
            trade[field] = {int(key): value for key, value in trade[field].items()}
        plan.append(trade)
    if not plan:
        return None
    _, prices = market(db, cfg["house"], now)
    infos = item_map(db)
    holdings, _ = inventory(db, cfg, prices, infos, now)
    live_cfg = {**report["config"], **cfg}
    cycles = live_cfg["relist_reserve_cycles"]
    staged_deposit = sum(row["held"] * row["deposit"] for row in staged)
    reserve = cycles * (wallet.get("active_relist_deposit_basis", wallet["refundable_deposits"])
                        + staged_deposit
                        + unresolved_posting_deposits(db, cfg, wallet["auction_at"], now))
    reserve += unlisted_posting_reserve(holdings, infos, staged, live_cfg)
    live_cfg.update(existing_relist_reserve_gold=reserve / 10000,
                    staged_initial_posting_earmark_gold=staged_deposit / 10000)
    effective_cash = wallet["cash"] + max(0, int(wallet.get("arrived_mailbox_cash", 0)))
    opening = opening_stock_plan(db, live_cfg, plan, now, pending, staged)
    if opening["status"] != "READY":
        return None
    if resize_craft_openings(db, live_cfg, plan, opening, now, cash=effective_cash - staged_deposit):
        opening = opening_stock_plan(db, live_cfg, plan, now, pending, staged)
    ticket_checks(db, live_cfg, plan, now, feed_ts, [], holdings, opening)
    contract = execution_contract(db, live_cfg, plan, opening, now, effective_cash - staged_deposit)
    contract["report_ts"] = report_ts
    return {**report, "plan": plan, "execution_contract": contract, "config": live_cfg,
            "opening_quote_expires_at": min(feed_ts, report_ts) + market_age}


class _BatchPlanner:
    def __init__(self, db, cfg, now, report, bag, wallet, minimum_seconds):
        self.db = db
        self.cfg = cfg
        self.now = now
        self.report = report
        self.bag = bag
        self.wallet = wallet
        self.minimum_seconds = minimum_seconds
        self.contract = report["execution_contract"]
        self.max_age = int(cfg["max_depth_age_minutes"] * 60)
        self.books = {}
        self.stacks = {}

    def stacks_for(self, item_ids):
        missing = [item for item in item_ids if item not in self.stacks]
        if missing:
            found = _item_stacks(self.db, missing)
            for item in missing:
                self.stacks[item] = found.get(item)
        return self.stacks

    def book(self, item):
        if item not in self.books:
            self.books[item] = depth_book(self.db, self.cfg, item, self.now)
        return self.books[item]

    def quote(self, trades, tickets):
        from .live import continuous_live_target

        opening = reconcile_ingredient_stock(trades, self.bag, locked_units=self.contract["locked_units"])
        if opening["status"] != "READY":
            return _blocked("Reconcile the combined craft requirements against current bags.")
        expiry = min(self.report.get("opening_quote_expires_at", self.contract["report_ts"] + self.max_age),
                     self.bag["observed_at"] + self.max_age)
        orders, requirements = [], defaultdict(list)
        for trade, ticket, stock in zip(trades, tickets, opening["tickets"], strict=True):
            if stock["owned_output_units"] != ticket["owned_output_units"]:
                return _blocked(f"Refresh the finished-stock allocation for {trade['name']}.")
            prior_purchases = {row["item"]: row for row in ticket.get("purchases") or []}
            if any(need > prior_purchases.get(item, {}).get("quantity", 0)
                   for item, need in stock["purchase_inputs"].items()):
                return _blocked(f"The combined shortage for {trade['name']} exceeds its published quantities.")
            output = self.book(trade["item"])
            asks = [tier["price"] for tier in vals((output or {}).get("tiers"))
                    if tier.get("price", 0) > 0 and tier.get("qty", 0) > tier.get("own", 0)
                    and not tier.get("bidOnly")]
            if not asks or continuous_live_target(trade, min(asks)) < ticket["target_copper"]:
                return _blocked(f"Refresh the output book and recheck the entry economics for {trade['name']}.")
            expiry = min(expiry, output["ts"] + self.max_age)
            names = trade.get("input_names") or {}
            for item, need in stock["purchase_inputs"].items():
                if not need:
                    continue
                published = prior_purchases[item]
                if published["source"] != "auction_house" or _vendor_source(trade, item):
                    return _blocked("Buy merchant-dependent inputs separately from this auction-house batch.")
                prices = trade["input_prices"]
                maximum = min(published["maximum_unit_price_copper"],
                              math.floor(prices.get(item, prices.get(str(item), 0))))
                requirements[item].append({
                    "ticket_key": trade["key"], "quantity": need, "source": "auction_house",
                    "item": item, "name": names.get(str(item), names.get(item, str(item))),
                    "maximum_unit_price_copper": maximum,
                    "published_total_limit": (published["maximum_total_cost_copper"]
                                              if "quoted_new_input_cash_copper" not in ticket else None),
                })
            assumptions = extract_ex_ante_estimates(
                trade,
                craft_batches=(stock["craft_batches"] if stock["craft_batches"] else None),
            )
            orders.append({
                "ticket_key": trade["key"], "item": trade["item"], "name": trade["name"],
                "target_copper": ticket["target_copper"], "listing_hours": ticket["listing_hours"],
                "target_output_units": stock["target_output_units"],
                "owned_output_units": stock["owned_output_units"],
                "craft_batches": stock["craft_batches"],
                "craft_output_units": stock["craft_output_units"],
                "conservative_craft_value_copper": conservative_craft_value(
                    trade, stock["craft_output_units"], stock["target_output_units"],
                ),
                "unfilled_target_output_units": stock["unfilled_target_output_units"],
                "owned_inputs": {item: qty for item, qty in stock["owned_inputs"].items() if qty},
                "purchase_inputs": {item: need for item, need in stock["purchase_inputs"].items() if need},
                "post_deposit_copper": ticket["post_deposit_copper"],
                **({"forecast_assumptions": assumptions} if assumptions is not None else {}),
            })

        by_ticket = defaultdict(list)
        for item, segments in requirements.items():
            book = self.book(item)
            if not book:
                return _blocked(f"Capture fresh ask depth for {segments[0]['name']}.")
            expiry = min(expiry, book["ts"] + self.max_age)
            # Assign the cheapest asks to the member with the lowest ceiling
            # before pricing the next slice. A shared item only sweeps once.
            segments.sort(key=lambda row: row["maximum_unit_price_copper"])
            quantity = previous_cost = 0
            for segment in segments:
                quantity += segment["quantity"]
                quote = book_cost(book, quantity)
                if not quote or quote[1] > segment["maximum_unit_price_copper"]:
                    return _blocked(f"Combined ask depth exceeds an approved price ceiling for {segment['name']}.")
                total_cost = math.ceil(quote[0])
                cost = total_cost - previous_cost
                legacy_cap = segment.pop("published_total_limit")
                if legacy_cap is not None and cost > legacy_cap:
                    return _blocked(f"Combined live depth exceeds a published cash cap for {segment['name']}.")
                segment.update(through_quantity=quantity, quoted_total_cost_copper=cost,
                               quoted_worst_unit_price_copper=quote[1],
                               maximum_total_cost_copper=cost)
                previous_cost = total_cost
                by_ticket[segment["ticket_key"]].append(segment)

        checkout_seconds = self.minimum_seconds + CHECKOUT_SECONDS_PER_ITEM * len(requirements)
        if expiry - self.now <= checkout_seconds:
            return _blocked("Refresh the batch books to leave enough time for the full checkout.")
        report_cfg = self.report["config"]
        post_deposit = sum(order["post_deposit_copper"] for order in orders)
        reserves = math.ceil(10000 * (
            float(report_cfg.get("existing_relist_reserve_gold", 0))
            + float(report_cfg.get("staged_initial_posting_earmark_gold", 0))
        ) + sum(float(trade.get("operational_reserve", 0)) for trade in trades))
        quoted_cash = sum(segment["quoted_total_cost_copper"] for segments in requirements.values()
                          for segment in segments)
        buffer = math.floor(self.wallet["cash"]) - reserves - post_deposit - quoted_cash
        if buffer < 0:
            return _blocked("The combined shopping, deposits and reserves exceed verified spendable gold.")
        for trade, ticket, stock, order in zip(trades, tickets, opening["tickets"], orders, strict=True):
            legs = by_ticket[trade["key"]]
            quoted = sum(leg["quoted_total_cost_copper"] for leg in legs)
            budget = min(quoted + buffer, ticket["new_input_cash_copper"])
            if "quoted_new_input_cash_copper" in ticket:
                if reason := _authorize_purchases(trade, stock, legs, budget):
                    return _blocked(f"{trade['name']}. {reason}.")
            elif quoted > budget:
                return _blocked(f"{trade['name']} exceeds its published cash cap.")
            authorized = sum(leg["maximum_total_cost_copper"] for leg in legs)
            order.update(new_input_cash_copper=authorized, quoted_new_input_cash_copper=quoted)
            buffer -= authorized - quoted

        bought = {item: segments[-1]["through_quantity"] for item, segments in requirements.items()}
        slot_check = checkout_slot_envelope(
            bought,
            [order["item"] for order in orders if order["craft_output_units"] > 0],
            self.stacks_for(bought),
            self.bag.get("ordinary_bag_capacity"),
        )
        if slot_check is not None and not slot_check["fits"]:
            return _blocked(
                f"Combined purchases budget {slot_check['required_ordinary_slots']} ordinary bag slots "
                f"({slot_check['estimated_purchase_slots']} inputs + "
                f"{slot_check['craft_output_headroom_slots']} craft headroom), "
                f"exceeding {slot_check['ordinary_free_slots']} verified free ordinary slots."
            )

        purchases = []
        for item, segments in requirements.items():
            purchases.append({
                "item": item, "name": segments[0]["name"], "source": "auction_house",
                "quantity": segments[-1]["through_quantity"],
                "maximum_unit_price_copper": max(row["maximum_unit_price_copper"] for row in segments),
                "quoted_worst_unit_price_copper": segments[-1]["quoted_worst_unit_price_copper"],
                "quoted_total_cost_copper": sum(row["quoted_total_cost_copper"] for row in segments),
                "maximum_total_cost_copper": sum(row["maximum_total_cost_copper"] for row in segments),
                "segments": [{key: value for key, value in row.items() if key not in {"item", "name", "source"}}
                             for row in segments],
            })
        purchases.sort(key=lambda row: (
            min(segment["maximum_total_cost_copper"] / max(1, segment["quoted_total_cost_copper"])
                for segment in row["segments"]),
            -row["quoted_total_cost_copper"],
        ))
        return {
            "schema": SCHEMA, "status": "CHECK_REQUIRED", "report_ts": self.contract["report_ts"],
            "ticket_keys": [trade["key"] for trade in trades], "orders": orders, "purchases": purchases,
            "purchase_cap_valid_until": expiry, "inventory_observed_at": self.bag["observed_at"],
            "checkout_seconds": checkout_seconds, "post_deposit_copper": post_deposit,
            "quoted_new_input_cash_copper": quoted_cash,
            "new_input_cash_copper": sum(row["maximum_total_cost_copper"] for row in purchases),
            "recheck_output_before_crafting": True,
            **({"bag_capacity": slot_check} if slot_check is not None else {}),
        }


def preview_craft_batch(db, cfg, report_ts, now, ticket_keys=None, *, minimum_seconds=30, after_scan=None,
                        allow_unsynced_receivables=False):
    """Quote all jointly feasible openings, or a specific all-or-nothing set."""
    active = db.execute(
        """SELECT id,report_ts,ticket_key,claimed_at FROM craft_execution_claims
           WHERE character=? AND house=? AND released_at IS NULL""",
        (cfg["character"], cfg["house"]),
    ).fetchone()
    if active:
        return {**_blocked("Reconcile and release the outstanding craft claim first."),
                "active_claim": dict(active)}
    stored = db.execute("SELECT ts,payload FROM reports ORDER BY ts DESC LIMIT 1").fetchone()
    if stored is None or stored["ts"] != report_ts:
        return _blocked("Use the newest stored decision report.")
    if after_scan is None and not 0 <= now - report_ts <= cfg["max_depth_age_minutes"] * 60:
        return _blocked("The decision is stale. Refresh books and regenerate the report.")
    report = json.loads(stored["payload"])
    wallet = reconcile_executor_seller_invoices(db, cfg, now, addon_balance(db, cfg, [], now))
    min_tickets = 2
    if after_scan is not None:
        scan = recent_depth_pass(db, cfg, now)
        if not scan or scan["startedAt"] != after_scan:
            return _blocked("Use the current completed price-check pass.")
        report = _reprice_scanned_openings(
            db, cfg, report, report_ts, scan, now, wallet,
            allow_unsynced_receivables=allow_unsynced_receivables,
        )
        if not report:
            return _blocked("The completed price-check pass produced no current craft quote from this forecast.")
        min_tickets = 1
    contract = report.get("execution_contract") or {}
    if ((contract.get("schema"), contract.get("report_ts"), contract.get("character"), contract.get("house"))
            != (CRAFT_SCHEMA, report_ts, cfg["character"], cfg["house"])
            or contract.get("status") != "CHECK_REQUIRED"):
        return _blocked("The current decision has no checked inventory-netted craft contract.")
    bag = current_bag_stock(db, cfg, now)
    if (bag["status"] != "VERIFIED" or bag["observed_at"] != contract["inventory_observed_at"]
            or bag["fingerprint"] != contract["inventory_fingerprint"]):
        return _blocked("Bag state changed or is stale. Capture and rerun before spending.")
    if _wallet_blocked(wallet, allow_unsynced_receivables):
        return _blocked("Reconcile the wallet before opening a craft batch.")
    claimed = claimed_craft_ticket_keys(db, cfg["character"], cfg["house"], report_ts)
    tickets = {ticket["ticket_key"]: ticket for ticket in contract["tickets"]
               if ticket["status"] == "CHECK_REQUIRED" and ticket["craft_batches"] > 0
               and all(row["source"] == "auction_house" for row in ticket["purchases"] or [])}
    from .quest_items import protected_items, trade_uses_protected_item

    protected = protected_items(db, cfg)
    eligible = [trade for trade in report["plan"] if (
        trade["strategy"] == "craft" and trade["key"] in tickets and trade["key"] not in claimed
        and _is_positive(trade) and not trade_uses_protected_item(trade, protected)
    )]
    planner = _BatchPlanner(db, cfg, now, report, bag, wallet, minimum_seconds)

    def quote(trades):
        return planner.quote(trades, [tickets[trade["key"]] for trade in trades])

    if ticket_keys is not None:
        requested = set(ticket_keys)
        if len(requested) != len(ticket_keys) or len(requested) < min_tickets:
            return _blocked(f"At least {min_tickets} distinct checked ticket keys are required.")
        chosen = [trade for trade in eligible if trade["key"] in requested]
        if len(chosen) != len(requested):
            return _blocked("An explicit ticket is not a checked, unclaimed auction-house craft on this report.")
        result = quote(chosen)
    else:
        if len(eligible) < min_tickets:
            return _blocked("There are too few checked auction-house crafts in this pass.")
        result = quote(eligible)
        if result["status"] == "BLOCKED":
            def _copper_hour_rate(trade):
                value = trade.get("robust_pnl_per_copper_hour")
                if value is None:
                    value = (trade.get("forecast") or {}).get("robust_pnl_per_copper_hour")
                if (not isinstance(value, bool) and isinstance(value, (int, float))
                        and math.isfinite(float(value))):
                    return float(value)
                return None

            ordered = list(eligible)
            if any((_copper_hour_rate(trade) or 0.) > 0 for trade in ordered):
                ordered.sort(
                    key=lambda trade: (
                        _copper_hour_rate(trade) if _copper_hour_rate(trade) is not None else -math.inf
                    ),
                    reverse=True,
                )
            chosen = []
            for trade in ordered:
                trial = quote([*chosen, trade])
                if trial["status"] == "CHECK_REQUIRED":
                    chosen.append(trade)
                    result = trial
    if result["status"] != "CHECK_REQUIRED":
        return result
    if len(result["ticket_keys"]) < min_tickets or (after_scan is None and not result["purchases"]):
        return _blocked("The checked crafts do not form an executable opening.")
    return result


def claim_craft_batch(db, cfg, report_ts, now, ticket_keys=None, *, after_scan=None):
    """Serialize revalidation and reserve the exact basket under one lease."""
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            result = preview_craft_batch(db, cfg, report_ts, now, ticket_keys, after_scan=after_scan)
            if result["status"] != "CHECK_REQUIRED":
                return result
            claim_id = uuid.uuid4().hex
            db.execute(
                """INSERT INTO craft_execution_claims
                       (id,character,house,report_ts,ticket_key,claimed_at) VALUES (?,?,?,?,?,?)""",
                (claim_id, cfg["character"], cfg["house"], report_ts, result["ticket_keys"][0], now),
            )
            db.executemany(
                "INSERT INTO craft_execution_claim_members (claim_id,ticket_key) VALUES (?,?)",
                [(claim_id, key) for key in result["ticket_keys"]],
            )
            account = saved(db)
            bag = current_bag_stock(db, cfg, now)
            order_rows = []
            grant_orders = {}
            for order in result["orders"]:
                bag_units, listed_units, auction_ids = _claim_output_baseline(
                    account, cfg["character"], now, bag, order["item"], cfg=cfg,
                )
                order_rows.append({
                    "ticket_key": order["ticket_key"],
                    "item": order["item"],
                    "name": order["name"],
                    "target_output_units": order["target_output_units"],
                    "owned_output_units": order["owned_output_units"],
                    "craft_batches": order["craft_batches"],
                    "craft_output_units": order["craft_output_units"],
                    "inventory_observed_at": result["inventory_observed_at"],
                    "baseline_bag_output_units": bag_units,
                    "baseline_listed_output_units": listed_units,
                    "baseline_auction_ids": auction_ids,
                })
                output_book = depth_book(db, cfg, order["item"], now)
                asks = [
                    tier["price"] for tier in vals((output_book or {}).get("tiers"))
                    if tier.get("price", 0) > 0 and tier.get("qty", 0) > tier.get("own", 0)
                    and not tier.get("bidOnly")
                ]
                grant_orders[order["ticket_key"]] = {
                    "ticket_key": order["ticket_key"],
                    "item": order["item"],
                    "target_output_units": order["target_output_units"],
                    "owned_output_units": order["owned_output_units"],
                    "craft_batches": order["craft_batches"],
                    "craft_output_units": order["craft_output_units"],
                    "target_copper": order["target_copper"],
                    "listing_hours": order["listing_hours"],
                    "post_deposit_copper": order["post_deposit_copper"],
                    "output_book_ts": output_book.get("ts") if isinstance(output_book, dict) else None,
                    "competing_ask_copper": min(asks) if asks else None,
                }
            save_craft_claim_orders(db, claim_id, order_rows)
            save_craft_claim_grant(db, claim_id, {
                "schema": CRAFT_CLAIM_GRANT_SCHEMA,
                "claim_id": claim_id,
                "character": cfg["character"],
                "house": cfg["house"],
                "report_ts": report_ts,
                "claimed_at": now,
                "after_scan": after_scan,
                "inventory_observed_at": result["inventory_observed_at"],
                "purchase_cap_valid_until": result["purchase_cap_valid_until"],
                "new_input_cash_copper": result["new_input_cash_copper"],
                "quoted_new_input_cash_copper": result["quoted_new_input_cash_copper"],
                "post_deposit_copper": result["post_deposit_copper"],
                "orders": grant_orders,
            })
    except sqlite3.IntegrityError:
        return _blocked("An opening claim or a member ticket was already reserved.")
    return {**result, "status": "CLAIMED", "claim_id": claim_id,
            **auction_checkout_capture_step(cfg, claim_id, result["purchases"], now)}
