"""Order verified executor work using the latest persisted evidence."""

import json
import math
from copy import deepcopy
from functools import lru_cache

from .balance import (
    CASH_MISSING,
    CASH_STALE,
    OWNED_AUCTIONS_EXPIRED,
    OWNED_AUCTIONS_MISSING,
    OWNED_AUCTIONS_STALE,
    RECEIVABLES_OUT_OF_SYNC,
    addon_balance,
    reconcile_executor_seller_invoices,
)
from .character_identity import (
    is_known_recipe, query_ledger_rows, resolve_auctions_by_char,
    resolve_character_identities, resolve_inventory_entry,
)
from .craft_batch import conservative_craft_value
from .craft_execution import (
    SCHEMA as CRAFT_SCHEMA,
    _item_stacks,
    _price_purchases,
    attribute_pre_claim_sales,
    current_bag_stock,
    passive_bag_stock,
    resolve_craft_claim_terms,
    validate_craft_claim_posting_receipts,
)
from .forecasts import DURATIONS, Session, unit_deposit
from .ingredient_stock import checkout_slot_envelope, reconcile_ingredient_stock
from .model import book_cost, depth_book
from .operations import load_operation_profiles
from .owned_inventory import (
    _auction_rows, _export, _is_ordinary_tradable_info, _levels, score_owned_stock,
)
from .passive_posting import posting_window
from .quest_items import protected_items, trade_uses_protected_item
from .service_lag import cast_time_seconds_as_of, extract_ex_ante_estimates
from .skillup_sales import (
    STRATEGY as SKILLUP_SALE, orders as sale_orders, progress as sale_progress,
    recovery_quote, vendor_fallback_reason,
)
from .store import (
    ROOT,
    claimed_craft_ticket_keys,
    craft_claim_orders,
    craft_claim_ticket_keys,
    saved,
    table_get,
)
from .tape import BOOK, HOUR, Tape


SCHEMA = "wowquant.next_task.v1"
STATIONS = ("unknown", "mailbox", "auction_house", "forge", "bank")
MARKET_CAPTURE_SECONDS = 30
REPORT_BUILD_SECONDS = 150
MAX_EXECUTOR_WAIT_SECONDS = 60
IDLE_BOOK_RESCAN_SECONDS = 60
SKILLUP_BANK_LEG_SECONDS = 300
SKILLUP_SALE_MERCHANT = "Thurman Mullby"
SKILLUP_VENDOR_BANK_BATCH = 4
OWNED_VENDOR_EXIT = "owned_inventory_vendor_exit"
OWNED_BANK_SELLDOWN = "owned_inventory_bank_selldown"
CRAFT_AND_LIST_CHECKS = (
    "Verify the recipe can craft beside the Auction House and keep both windows open.",
    "If the recipe requires a separate facility, craft there and post after returning to the Auction House.",
    "While the queue runs, list only completed, unlisted units from the API-authorized order. Check the current approved price, "
    "duration, quantity and remaining deposit budget. Confirm each listing and verify the craft queue is still advancing.",
    "If the posting decision no longer applies, wait for a current approved exit before listing. "
    "Keep the profession window open and defer travel, reloads and any window-closing capture until a safe stopping point.",
)
LIVE_CRAFT_AND_LIST_CHECKS = (
    *CRAFT_AND_LIST_CHECKS[:-1],
    "If the posting decision no longer applies, wait for a current approved exit. "
    "Keep the profession window open until the native queue stops.",
)


def _task(kind, station, reason, **details):
    return {"kind": kind, "station": station, "reason": reason, **details}


def _market_refresh(reason, items, *, capture_bags=False, **details):
    command = "/wqscan " + " ".join(str(row["item"]) for row in items)
    checks = [
        "With the Auction House open, enter the game command once and wait for the depth scan to finish.",
        "Let any whole-house browse scan finish first. Check the scan result for incomplete items.",
        "Save addon state once, run ./wowq collect, then request the next task.",
    ]
    if capture_bags:
        checks.insert(0, "Capture complete current bags during this visit.")
    return _task("refresh_books", "auction_house", reason, items=items, game_command=command, checks=checks, **details)


def _number(value, default=0):
    return value if type(value) in (int, float) and math.isfinite(value) else default


def _fresh(stamp, now, max_age):
    return type(stamp) is int and stamp > 0 and 0 <= now - stamp <= max_age


@lru_cache(maxsize=1)
def _travel_seconds():
    directory = ROOT / "data/station-routes"
    try:
        catalog = json.loads((directory / "catalog.json").read_text())
        return {
            (row["from"], row["to"]): json.loads((directory / row["plan"]).read_text())
            ["path"]["expected_seconds"]
            for row in catalog["routes"]
        }
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _travel(source, target):
    if source == target or target is None:
        return 0
    if "bank" in (source, target):
        return 150 if target == "bank" and source != "mailbox" else 90
    return _number(_travel_seconds().get((source, target)), 90 if "forge" in (source, target) else 10)


@lru_cache(maxsize=2)
def _thurman_approach_seconds(station):
    """Budget the published route timeouts plus one merchant quote capture."""
    from navigation import go_station
    from .locomotion_planner import recommended_plan_timeout

    def timeout(catalog, source, destination):
        try:
            plan, _ = go_station.cached_leg(catalog, source, destination)
            document = json.loads(plan.read_text())
            if isinstance(document, dict):
                return recommended_plan_timeout(document, maximum_timeout=3570)
        except (OSError, ValueError, TypeError, KeyError):
            pass
        return 120

    budget = timeout(go_station.THURMAN_APPROACH_CACHE, "mailbox", "thurman_mullby")
    if station == "auction_house":
        budget += max(timeout(cache, "auction_house", "mailbox")
                      for cache in (go_station.DEFAULT_CACHE, go_station.FITCH_CACHE))
    return math.ceil(budget) + MARKET_CAPTURE_SECONDS


def _sale_deliveries(account, character, mailbox_at, now, cut, *, cfg=None):
    if cfg is not None:
        _, resolved_snap = resolve_auctions_by_char(account, cfg, now, market_key="f")
        snapshot = resolved_snap or {}
    else:
        snapshot = account.get("auctionsByChar", {}).get(character, {}).get("f", {})
    if not 0 < _number(snapshot.get("at")) <= now:
        return
    for row in snapshot.get("rows", {}).values():
        if table_get(row, 4) != "sold":
            continue
        delivery = table_get(row, 5)
        if type(delivery) is not int or delivery <= 0:
            yield None, 0
        elif delivery > mailbox_at:
            net = math.floor(_number(table_get(row, 2)) * _number(table_get(row, 3)) * (1 - cut))
            yield delivery, max(0, net)


def _competing_ask(book):
    tiers = (book or {}).get("tiers") or {}
    tiers = tiers.values() if isinstance(tiers, dict) else tiers
    return min((row["price"] for row in tiers
                if row.get("price", 0) > 0 and row.get("qty", 0) > row.get("own", 0)
                and not row.get("bidOnly")), default=None)


class _Decision:
    def __init__(self, db, cfg, now, station, vendor_at):
        self.db, self.cfg, self.now, self.station = db, cfg, now, station
        self.vendor_at = vendor_at
        self.craft_and_list_checks = (
            LIVE_CRAFT_AND_LIST_CHECKS if cfg.get("executor_live_bags_enabled") else CRAFT_AND_LIST_CHECKS
        )
        self.max_age = int(cfg["max_depth_age_minutes"] * 60)
        self.character = cfg["character"]
        self.account = saved(db)
        self.quest_protected = protected_items(db, cfg)
        self.operations = load_operation_profiles(ROOT / "data/recipe_operations.json")
        self.capture = saved(db, "capture")
        self.balance = reconcile_executor_seller_invoices(db, cfg, now, addon_balance(db, cfg, [], now))
        self.active = list(_auction_rows(self.account, self.character, now, cfg=cfg))
        self.auctions = {row["auction_id"]: (item, qty, row) for item, qty, row in self.active}
        self.bag = current_bag_stock(db, cfg, now)
        self.quantities = self.bag.get("quantities") or {}
        sale_lots = [lot for lot in sale_orders(db, cfg) if lot["item"] not in self.quest_protected]
        self.skillup_sales = sale_progress(db, cfg, self.account, self.bag, self.active, now, sale_lots)
        self.reserved_sale_items = {
            row["item"] for row in self.skillup_sales if row["remaining_units"] or row["keep"]
        }
        self.progress_bag = None
        self.running_auction_queue = False
        self.passive_posting = None
        stored = db.execute(
            "SELECT ts,payload FROM reports WHERE ts<=? ORDER BY ts DESC LIMIT 1", (now,)
        ).fetchone()
        self.report = json.loads(stored["payload"]) if stored else {}
        self.report_ts = stored["ts"] if stored else None
        cfg_report = self.report.get("config") or {}
        if (cfg_report.get("character", self.character) != self.character
                or cfg_report.get("house", cfg["house"]) != cfg["house"]):
            self.report, self.report_ts = {}, None
        self.contract = self.report.get("execution_contract") or {}
        reviews = self.report.get("owned_inventory_reviews") or {}
        self.reviews = {
            kind: [row for row in reviews.get(kind, [])
                   if row.get("item") not in self.quest_protected and row.get("output_item") not in self.quest_protected]
            for kind in ("finished_stock", "raw_materials")
        }
        self.plan = {row["key"]: row for row in self.report.get("plan", [])
                     if not trade_uses_protected_item(row, self.quest_protected)}
        self.inventory = {row["item"]: row for row in self.report.get("inventory", [])}
        self.books = {}
        self.reviewed_stock_items = set()
        self.candidates = []
        self.funding_candidates = []
        self.receipt_candidates = []
        self.vendor_preparations = []
        self.checkout_refreshes = []
        self.bank_refreshes = []
        self.collectible_cash = 0
        self.mail_due = False
        self.mail_times = []
        self.only_future_mail = False
        self.mailbox_state = None
        self.active_claim_context = None
        self._claim_report = None
        self._claim_report_cfg = {}
        self._order_deposit_evidence = {}
        self.depth_pass = None
        self.repriced_report = None

    def book(self, item):
        if item not in self.books:
            self.books[item] = depth_book(self.db, self.cfg, item, self.now)
        return self.books[item]

    def book_matches(self, row):
        book = self.book(row["item"])
        return book and book.get("ts") == row.get("book_observed_at")

    def same_bag_lot(self, row):
        return (self.bag["status"] == "VERIFIED" and self.quantities.get(row["item"]) == row["quantity"]
                and self.bag["observed_at"] >= (row.get("owned_observed_at") or 0))

    def _bank_max_age(self):
        return int(HOUR * self.cfg.get("max_personal_age_hours", 24))

    def _place_snapshot(self, place, max_age_seconds):
        _, inv = resolve_inventory_entry(self.account, self.cfg, self.now, place=place)
        if not inv:
            return None, {}
        stamp = (inv.get("at") or {}).get(place)
        raw = (inv.get("places") or {}).get(place)
        if not _fresh(stamp, self.now, max_age_seconds) or not isinstance(raw, dict):
            return None, {}
        counts = {}
        for item_key, qty in raw.items():
            if (str(item_key).isdigit() and type(qty) in (int, float)
                    and math.isfinite(qty) and qty > 0 and int(qty) == qty):
                counts[int(item_key)] = int(qty)
        return stamp, counts

    def _ordinary_free_bag_slots(self):
        if type(self.ordinary_free_slots) is int and self.ordinary_free_slots >= 0:
            return self.ordinary_free_slots
        capacity = self.bag.get("ordinary_bag_capacity")
        return capacity["ordinary_free_slots"] if capacity else None

    def _bank_lot_candidates(self, available_qty, info, cash, cfg, *, free_slots):
        stack = info.get("stack")
        stack = stack if type(stack) is int and stack > 0 else 1
        if free_slots is None or free_slots <= 0:
            return []
        upper = min(available_qty, free_slots * stack)
        if upper <= 0:
            return []
        candidates = {upper}
        min_dep = unit_deposit(info.get("vendor") or 0, min(DURATIONS), cfg)
        if min_dep > 0 and cash > 0:
            affordable = min(upper, int(cash // min_dep))
            if affordable > 0:
                candidates.add(affordable)
        for divisor in (2, 4):
            aligned = (upper // divisor // stack) * stack
            if aligned > 0:
                candidates.add(aligned)
        if stack < upper:
            candidates.add(stack)
        return sorted(candidates, reverse=True)

    def same_bank_lot(self, row):
        if row.get("location") != "bank" or self.bag["status"] != "VERIFIED":
            return False
        bank_at, bank_quantities = self._place_snapshot("bank", self._bank_max_age())
        qty = row.get("quantity")
        return (bank_at is not None and bank_at == row.get("bank_observed_at")
                and type(qty) is int and qty > 0 and bank_quantities.get(row["item"], 0) >= qty)

    def unreserved_cash(self, releasable=0, *, report_cfg=None):
        budget = (self.report.get("config") or {}) if report_cfg is None else report_cfg
        reserve = 10000 * (_number(budget.get("existing_relist_reserve_gold"))
                           + _number(budget.get("staged_initial_posting_earmark_gold"))) - releasable
        return self.balance["cash"] - max(0, math.ceil(reserve))

    def rank(self, task, value, seconds, followup_seconds=0, *, cash_due, usable_cash, checks_receipts=True):
        if _number(value) <= 0:
            return
        effort = seconds + followup_seconds + _travel(self.station, task["station"])
        shortfall = math.ceil(cash_due - usable_cash)
        if shortfall > 0:
            self.add_funding_candidate(task, value, effort, shortfall)
            return
        if checks_receipts and self.balance["blocking_reasons"]:
            self.receipt_candidates.append((value / effort, task))
            return
        task.update(conservative_value_copper=round(value, 3),
                    estimated_service_seconds=round(effort, 1),
                    priority_copper_per_service_minute=round(60 * value / effort, 6))
        self.candidates.append((60 * value / effort, -effort, task))

    def add_funding_candidate(self, task, value, effort, shortfall):
        if 0 < shortfall <= self.collectible_cash:
            service = effort + 30 + _travel(self.station, "mailbox") + _travel("mailbox", task["station"])
            self.funding_candidates.append((value / service, shortfall, task))

    def craft_workflow(self, item, recipe, current):
        recipe = str(recipe)
        facility = (self.operations.get((item, recipe), {}).get("facility") or "").lower()
        profession = self.account.get("crafts", {}).get(str(item), {}).get(recipe, {}).get("prof")
        if facility == "portable":
            station = "auction_house"
        elif "forge" in facility or "anvil" in facility or profession in ("Mining", "Smelting"):
            station = "forge"
        elif not facility and profession == "Blacksmithing" and current != "auction_house":
            station = "forge"
        elif not facility and recipe.isdecimal():
            station = "auction_house"
        else:
            station = current if current != "unknown" else None
        return {"station": station, "list_while_crafting": (station == "auction_house" and recipe.isdecimal()
                                                           and facility in ("", "portable"))}

    def craft_cast_time_seconds(self, item, recipe, minutes=None):
        seconds, source = cast_time_seconds_as_of(
            item, recipe, operations=self.operations, as_of=self.now,
        )
        if source != "measured_recipe_profile":
            legacy_seconds = 60.0 * _number(minutes)
            if legacy_seconds > 0:
                seconds = max(seconds, legacy_seconds)
            # Recent live Campfire batches progressed about 4–5 units per 45 seconds.
            if int(item) == 279981:
                seconds = max(seconds, 9.0)
        return float(seconds)

    def craft_timing(self, item, recipe, batches, minutes=None):
        cast_seconds = self.craft_cast_time_seconds(item, recipe, minutes=minutes)
        work_seconds = max(0.0, float(_number(batches))) * cast_seconds
        return cast_seconds, work_seconds, 30.0 + work_seconds

    def craft_and_post_seconds(self, workflow, craft_service, start_at):
        station = workflow["station"]
        travel = _travel(start_at, station)
        if workflow["list_while_crafting"]:
            # Setup takes 30 seconds. Posting overlaps casting once the
            # first units finish, with a minimum of one posting action.
            return travel + max(60, craft_service)
        return travel + craft_service + _travel(station, "auction_house") + 30

    def funded_craft_priority(self, order, trade, terms):
        if not trade or not terms or not order["materials"].get("can_craft_now"):
            return 0.
        from .live import continuous_live_target

        ask = _competing_ask(self.book(order["item"]))
        target = terms.get("target_copper")
        live_target = continuous_live_target(trade, ask) if ask else None
        if type(target) is not int or live_target is None or live_target < target:
            return 0.
        units = order["materials"]["authorized_output_units_now"]
        total_units = (order.get("planned_output_units") or 0) + (order.get("owned_output_units") or 0)
        value = conservative_craft_value(trade, units, total_units)
        _, _, service = self.craft_timing(
            order["item"], order["recipe"], order["materials"]["authorized_batches_now"], trade.get("minutes"),
        )
        return value / self.craft_and_post_seconds(order["craft_workflow"], service, self.station)

    def _claim_report_context(self, report_ts):
        self._claim_report = None
        self._claim_report_cfg = {}
        if type(report_ts) is not int:
            return {}, {}, {}
        if report_ts == self.report_ts and self.report:
            payload = self.report
        else:
            row = self.db.execute("SELECT payload FROM reports WHERE ts=?", (report_ts,)).fetchone()
            if not row:
                return {}, {}, {}
            try:
                payload = json.loads(row["payload"])
            except ValueError:
                return {}, {}, {}
        self._claim_report = payload
        self._claim_report_cfg = payload.get("config") or {}
        contract = payload.get("execution_contract") or {}
        tickets = {
            t["ticket_key"]: t for t in (contract.get("tickets") or [])
            if isinstance(t, dict) and t.get("ticket_key")
        }
        plans = {
            t["key"]: t for t in (payload.get("plan") or [])
            if isinstance(t, dict) and t.get("key")
        }
        raw_locked = contract.get("locked_units") or {}
        locked = {}
        if isinstance(raw_locked, dict):
            for k, v in raw_locked.items():
                try:
                    item_id = int(k)
                    qty = int(v)
                except (TypeError, ValueError):
                    continue
                if item_id > 0 and qty > 0:
                    locked[item_id] = qty
        return tickets, plans, locked

    def _active_progress_bag(self):
        if self.running_auction_queue and self.cfg.get("executor_live_owned_enabled"):
            passive = passive_bag_stock(self.db, self.cfg, self.now, include_post_evidence=True)
        else:
            passive = passive_bag_stock(self.db, self.cfg, self.now)
        if self.bag["status"] == "VERIFIED" and (
            passive is None or self.bag["observed_at"] >= passive["observed_at"]
        ):
            return {**self.bag, "source": "saved_variables"}
        if passive is not None and passive["status"] == "VERIFIED":
            return passive
        return {**self.bag, "source": None}

    def _recipe_inputs(self, trade, ticket):
        inputs = {}
        raw_inputs = (trade or {}).get("inputs") or {}
        if isinstance(raw_inputs, dict):
            for k, v in raw_inputs.items():
                try:
                    ing = int(k)
                    qty = int(v)
                except (TypeError, ValueError):
                    continue
                if ing > 0 and qty > 0:
                    inputs[ing] = qty
        if inputs:
            return inputs
        batches = (ticket or {}).get("craft_batches")
        if type(batches) is int and batches > 0:
            for row in (ticket or {}).get("ingredients") or []:
                ing = row.get("item")
                req = row.get("craft_requirement")
                if type(ing) is int and ing > 0 and type(req) is int and req > 0 and req % batches == 0:
                    inputs[ing] = req // batches
        return inputs

    def _order_materials(self, order, recipe_inputs, remaining_pool, input_names, progress_bag):
        progress = order["progress"]
        rem_batches = progress.get("remaining_craft_batches")
        planned_units = order.get("planned_output_units")
        planned_batches = order.get("planned_batches")
        output_per_batch = (
            planned_units // planned_batches
            if type(planned_units) is int and type(planned_batches) is int and planned_batches > 0
            else 1
        )
        if progress_bag["status"] != "VERIFIED":
            blocker = (progress_bag.get("blockers") or ["Bag snapshot is stale or incomplete."])[0]
            return {
                "status": "stale_inventory",
                "ready_batches": None,
                "can_craft_now": False,
                "authorized_batches_now": None,
                "authorized_output_units_now": None,
                "shortages": [],
                "reason": blocker,
            }
        if not recipe_inputs:
            return {
                "status": "unavailable",
                "ready_batches": None,
                "can_craft_now": False,
                "authorized_batches_now": None,
                "authorized_output_units_now": None,
                "shortages": [],
                "reason": "Recipe input requirements were not recorded for this claim.",
            }
        if progress["status"] == "verified" and rem_batches == 0:
            return {
                "status": "complete",
                "ready_batches": 0,
                "can_craft_now": False,
                "authorized_batches_now": 0,
                "authorized_output_units_now": 0,
                "shortages": [],
                "reason": None,
            }
        in_bag_batches = min(
            remaining_pool.get(ing, 0) // per_batch for ing, per_batch in recipe_inputs.items()
        )
        if progress["status"] != "verified" or rem_batches is None:
            return {
                "status": "waiting_for_evidence",
                "ready_batches": in_bag_batches,
                "can_craft_now": False,
                "authorized_batches_now": None,
                "authorized_output_units_now": None,
                "shortages": [],
                "reason": "Cannot authorize crafting until remaining order progress is verified.",
            }
        ready_batches = min(rem_batches, in_bag_batches)
        shortages = []
        for ing, per_batch in sorted(recipe_inputs.items()):
            required = rem_batches * per_batch
            avail = remaining_pool.get(ing, 0)
            if avail < required:
                name = (input_names or {}).get(str(ing)) or (input_names or {}).get(ing) or self._item_name(ing)
                shortages.append({
                    "item": ing,
                    "name": name,
                    "required": required,
                    "in_bags": avail,
                    "missing": required - avail,
                })
        if ready_batches > 0:
            for ing, per_batch in recipe_inputs.items():
                remaining_pool[ing] = max(0, remaining_pool.get(ing, 0) - ready_batches * per_batch)
        if ready_batches == rem_batches:
            status, reason = "ready", None
        elif ready_batches > 0:
            status = "partial"
            reason = f"Materials verified in bags for {ready_batches} of {rem_batches} remaining batches."
        else:
            status = "waiting_for_materials"
            reason = "Required inputs are not yet verified in bags."
        return {
            "status": status,
            "ready_batches": ready_batches,
            "can_craft_now": ready_batches > 0,
            "authorized_batches_now": ready_batches,
            "authorized_output_units_now": ready_batches * output_per_batch,
            "shortages": shortages,
            "reason": reason,
        }

    def _item_name(self, item_id, persisted=None, ticket=None):
        for candidate in (
            (persisted or {}).get("name"),
            (ticket or {}).get("name"),
            (self.inventory.get(item_id) or {}).get("name"),
        ):
            if isinstance(candidate, str) and candidate.strip():
                return candidate
        row = self.db.execute("SELECT name FROM items WHERE item=?", (item_id,)).fetchone()
        if row and isinstance(row["name"], str) and row["name"].strip():
            return row["name"]
        return str(item_id)

    def _claim_order_progress(self, claim, key, item_id, persisted, ticket, item_counts, progress_bag):
        bag_verified = progress_bag["status"] == "VERIFIED"
        bag_quantities = progress_bag.get("quantities") or {}
        bag_units = bag_quantities.get(item_id, 0) if bag_verified else None
        bags_at = progress_bag.get("observed_at")
        bag_source = progress_bag.get("source")
        name = self._item_name(item_id, persisted, ticket)

        def build(status, *, planned_units=None, planned_batches=None, owned_units=None,
                  posted_units=None, active_listed=None, completed_units=None,
                  remaining_units=None, remaining_batches=None, reason=None,
                  reconciled_posted_units=0, reconciled_receipt_count=0,
                  attributed_prior_sale_units=0, attributed_prior_sale_count=0,
                  attributed_post_sale_units=0, attributed_post_sale_count=0):
            progress = {
                "status": status,
                "bag_output_units": bag_units,
                "bag_source": bag_source,
                "posted_output_units": posted_units,
                "active_listed_output_units": active_listed,
                "completed_output_units": completed_units,
                "remaining_craft_units": remaining_units,
                "remaining_craft_batches": remaining_batches,
                "bags_observed_at": bags_at,
                "reason": reason,
            }
            if reconciled_posted_units > 0:
                progress["reconciled_posted_output_units"] = reconciled_posted_units
                progress["reconciled_receipt_count"] = reconciled_receipt_count
            if attributed_prior_sale_units > 0:
                progress["attributed_prior_sale_units"] = attributed_prior_sale_units
                progress["attributed_prior_sale_count"] = attributed_prior_sale_count
            if attributed_post_sale_units > 0:
                progress["attributed_post_sale_units"] = attributed_post_sale_units
                progress["attributed_post_sale_count"] = attributed_post_sale_count
            return {
                "name": name,
                "planned_output_units": planned_units,
                "planned_batches": planned_batches,
                "owned_output_units": owned_units,
                "progress": progress,
            }

        if persisted is None:
            checked_ticket = (ticket or {}) if (ticket or {}).get("status") == "CHECK_REQUIRED" else {}
            planned = checked_ticket.get("craft_output_units")
            batches = checked_ticket.get("craft_batches")
            owned = checked_ticket.get("owned_output_units")
            return build(
                "unpersisted_claim",
                planned_units=planned if type(planned) is int and planned >= 0 else None,
                planned_batches=batches if type(batches) is int and batches >= 0 else None,
                owned_units=owned if type(owned) is int and owned >= 0 else None,
                reason="This claim predates persisted order baselines; verified bag count is shown when available, "
                       "but remaining craft units cannot be reconstructed.",
            )

        planned_units = persisted["craft_output_units"]
        planned_batches = persisted["craft_batches"]
        owned_units = persisted["owned_output_units"]
        baseline_bag = persisted["baseline_bag_output_units"]
        cutoff = persisted["inventory_observed_at"]
        baseline_ids = persisted.get("baseline_auction_ids")
        common = dict(planned_units=planned_units, planned_batches=planned_batches, owned_units=owned_units)

        if item_counts.get(item_id, 0) > 1:
            return build("ambiguous", **common,
                         reason="Multiple orders in this claim share the same output item.")
        if not bag_verified:
            blocker = (progress_bag.get("blockers") or ["Bag snapshot is stale or incomplete."])[0]
            return build("stale_inventory", **common, reason=blocker)
        if bags_at <= claim["claimed_at"]:
            return build("awaiting_post_claim_capture", **common,
                         reason="Bag snapshot predates the claim; collect a post-claim save to verify progress.")

        # Inspect attributable ledger, execution, and auction events since the claim's bag baseline.
        resolution, ledger_rows = query_ledger_rows(
            self.db, self.cfg, account=self.account,
            item=item_id, after_ts=cutoff, until_ts=self.now,
        )
        if not resolution.valid:
            return build(
                "ambiguous", **common,
                reason=f"Character identity alias validation failed ({resolution.error}).",
            )
        ledger_posted = 0
        ledger_deposit_copper = 0
        has_sale_rows = False
        for row in ledger_rows:
            if row["kind"] == "sale":
                has_sale_rows = True
                continue
            if row["kind"] != "deposit":
                return build("ambiguous", **common,
                             reason=f"Non-posting ledger event ({row['kind']}) occurred for this item after claim baseline.")
            qty = row["qty"]
            if (row["quality"] != "recorded" or row["market"] not in (None, "f")
                    or type(qty) not in (int, float) or not math.isfinite(qty) or qty <= 0 or int(qty) != qty):
                return build("ambiguous", **common,
                             reason="Posting deposit ledger record could not be attributed cleanly.")
            ledger_posted += int(qty)
            amt = row["amount"]
            if type(amt) in (int, float) and math.isfinite(amt) and amt > 0 and int(amt) == amt:
                ledger_deposit_copper += int(amt)

        exec_count = self.db.execute(
            "SELECT count(*) FROM executions WHERE item=? AND ts>? AND ts<=?",
            (item_id, cutoff, self.now),
        ).fetchone()[0]
        if exec_count:
            return build("ambiguous", **common,
                         reason="Manual execution records exist for this item after claim baseline.")

        reconciled = validate_craft_claim_posting_receipts(
            self.db, self.cfg, claim, persisted, self.account, ledger_rows, self.now,
        )
        if not reconciled["valid"]:
            return build("ambiguous", **common, reason=reconciled["error"])
        reconciled_posted = reconciled["reconciled_units"]
        reconciled_ids = reconciled["auction_ids"]
        reconciled_count = reconciled["receipt_count"]
        passive_lots = self.passive_posting["postings"].get(item_id, ()) if self.passive_posting else ()
        if passive_lots:
            wallet_at = self.passive_posting["saved_wallet_at"]
            if ((reconciled["max_posted_at"] or 0) >= wallet_at
                    or any(row["ts"] >= wallet_at for row in ledger_rows)):
                return build("ambiguous", **common, reason="Passive postings overlap saved receipt activity.")
        passive_posted = sum(lot["units"] for lot in passive_lots)
        self._order_deposit_evidence[key] = {
            "ledger_deposit_copper": ledger_deposit_copper,
            "reconciled_deposit_copper": reconciled.get("reconciled_deposit_copper", 0),
            "passive_deposit_copper": sum(lot["deposit_copper"] for lot in passive_lots),
            "reconciled_units": reconciled_posted,
            "reconciled_receipt_count": reconciled_count,
            "reconciled_max_posted_at": reconciled.get("max_posted_at"),
        }
        if reconciled_posted > 0 and bags_at <= reconciled["max_posted_at"]:
            return build("stale_inventory", **common,
                         reason="Bag snapshot predates a reconciled posting receipt.")
        attributable_posted = ledger_posted + reconciled_posted + passive_posted

        prior_sales = attribute_pre_claim_sales(
            self.db, self.cfg, claim, persisted, self.account, ledger_rows, self.now,
        ) if has_sale_rows else {
            "valid": True,
            "attributed_sale_units": 0,
            "attributed_sale_count": 0,
            "error": None,
        }
        if not prior_sales["valid"]:
            return build("ambiguous", **common, reason=prior_sales["error"])
        attributed_prior_sale_units = prior_sales["attributed_sale_units"]
        attributed_prior_sale_count = prior_sales["attributed_sale_count"]
        attributed_post_sale_units = prior_sales.get("attributed_post_sale_units", 0)
        attributed_post_sale_count = prior_sales.get("attributed_post_sale_count", 0)

        short = self.character.split("-", 1)[0]
        event_rows = self.db.execute(
            """SELECT kind, auction_id FROM personal_auction_events
                WHERE character=? AND house=? AND item=? AND event_ts>? AND event_ts<=? AND observed_at<=?""",
            (short, self.cfg["house"], item_id, cutoff, self.now, self.now),
        ).fetchall()
        created_signals = 0
        untracked_disappeared = False
        unreconciled_disappeared = False
        for ev in event_rows:
            kind = ev["kind"]
            if kind in ("cancelled_signal", "purchase_succeeded", "commodity_purchase_succeeded", "buyer_mail_arrival"):
                return build("ambiguous", **common,
                             reason=f"Auction lifecycle event ({kind}) occurred for this item after claim baseline.")
            if kind == "created_signal":
                created_signals += 1
            elif kind in ("disappeared", "sold_status"):
                aid = ev["auction_id"]
                if baseline_ids is None or aid is None or aid not in baseline_ids:
                    untracked_disappeared = True
                    if aid is None or aid not in reconciled_ids:
                        unreconciled_disappeared = True

        _, resolved_snap = resolve_auctions_by_char(self.account, self.cfg, self.now, market_key="f")
        auction_snap = resolved_snap or {}
        auction_at = auction_snap.get("at")
        has_post_claim_auctions = type(auction_at) is int and claim["claimed_at"] < auction_at <= self.now
        new_active = None
        new_auction_units = None
        unidentified_sold = False
        if has_post_claim_auctions and baseline_ids is not None:
            new_active = sum(
                qty for a_item, qty, row in self.active
                if a_item == item_id and row["auction_id"] not in baseline_ids
            )
            new_sold = 0
            rows_map = auction_snap.get("rows") or {}
            rows_iter = rows_map.values() if isinstance(rows_map, dict) else rows_map
            for row in rows_iter:
                if table_get(row, 1) != item_id or table_get(row, 4) != "sold":
                    continue
                aid = table_get(row, 6)
                qty = table_get(row, 2)
                if type(aid) is not int or aid <= 0:
                    unidentified_sold = True
                elif aid not in baseline_ids and type(qty) is int and qty > 0:
                    new_sold += qty
            new_auction_units = new_active + new_sold

        # Cross-check passive CharacterFeed wallet and faction listings if newer than the claim.
        if bag_source == "passive_character_feed":
            live_wallet = progress_bag.get("wallet_copper")
            cash_unreliable = any(r in (CASH_MISSING, CASH_STALE) for r in self.balance["blocking_reasons"])
            verified_cash = self.passive_posting["cash_copper"] if self.passive_posting else self.balance["cash"]
            if cash_unreliable or live_wallet is None or live_wallet != verified_cash:
                return build(
                    "ambiguous", **common,
                    reason="Live wallet differs from saved ledger/wallet snapshot; uncollected postings or "
                           "purchases cannot be reconciled from passive bags alone.",
                )
        passive_faction = progress_bag.get("faction") if bag_source == "passive_character_feed" else None
        if passive_faction and passive_faction["at"] > claim["claimed_at"]:
            if baseline_ids is None:
                if any(r["item"] == item_id for r in passive_faction["rows"]):
                    return build("ambiguous", **common,
                                 reason="Passive auction listings exist without a claim-time auction baseline.")
            else:
                pf_active = sum(
                    r["quantity"] for r in passive_faction["rows"]
                    if r["item"] == item_id and r["status"] == 0 and r["auctionID"] not in baseline_ids
                )
                pf_sold = sum(
                    r["quantity"] for r in passive_faction["rows"]
                    if r["item"] == item_id and r["status"] == 1 and r["auctionID"] not in baseline_ids
                )
                pf_units = pf_active + pf_sold
                if pf_units > (new_auction_units or 0):
                    if passive_faction["at"] > bags_at:
                        return build("stale_inventory", **common, active_listed=pf_active,
                                     reason="Newer passive auction listings were observed after the last bag snapshot.")
                    if attributable_posted > 0 and pf_units > attributable_posted:
                        return build("ambiguous", **common, active_listed=pf_active,
                                     reason="Passive post-claim listings exceed recorded posting deposits.")
                    if attributable_posted == 0:
                        return build("ambiguous", **common, active_listed=pf_active,
                                     reason="Uncollected post-claim listings exist without recorded deposit receipts.")

        if attributable_posted > 0:
            if new_auction_units is not None and new_auction_units > attributable_posted:
                if auction_at > bags_at:
                    return build("stale_inventory", **common, active_listed=new_active,
                                 reason="Newer auction listings were observed after the last bag snapshot.")
                return build("ambiguous", **common, active_listed=new_active,
                             reason="Observed post-claim listings exceed recorded posting deposits.")
            if ledger_posted == 0 and (unidentified_sold or unreconciled_disappeared):
                return build("ambiguous", **common, active_listed=new_active,
                             reason="Sold or vanished listings cannot be attributed without posting deposit records.")
            posted_units = attributable_posted
        elif has_post_claim_auctions and baseline_ids is None:
            any_item_auction = any(a_item == item_id for a_item, _, _ in self.active)
            if any_item_auction or created_signals:
                return build("ambiguous", **common,
                             reason="No claim-time auction baseline was recorded to attribute current listings.")
            posted_units = 0
        elif new_auction_units is not None and new_auction_units > 0:
            if auction_at > bags_at:
                return build("stale_inventory", **common, active_listed=new_active,
                             reason="Post-claim listings were observed after the last bag snapshot.")
            if unidentified_sold or untracked_disappeared:
                return build("ambiguous", **common, active_listed=new_active,
                             reason="Sold or vanished listings cannot be attributed without posting deposit records.")
            posted_units = new_auction_units
        else:
            if created_signals or unidentified_sold or untracked_disappeared:
                return build("ambiguous", **common, active_listed=new_active,
                             reason="Listing activity occurred without attributable posting quantities.")
            posted_units = 0

        completed = bag_units + posted_units - baseline_bag
        if passive_lots:
            new_active = (new_active or 0) + sum(lot["active_units"] for lot in passive_lots)
        if completed < 0:
            return build("ambiguous", **common, posted_units=posted_units, active_listed=new_active,
                         reason="Verified bags and attributable postings are below the claim-time bag baseline.")
        output_per_batch = planned_units // planned_batches if planned_batches > 0 else 1
        if output_per_batch > 1 and completed < planned_units and completed % output_per_batch != 0:
            return build("ambiguous", **common, posted_units=posted_units, active_listed=new_active,
                         reason="Observed output progress does not align with the recipe batch size.")
        remaining_units = max(0, planned_units - completed)
        remaining_batches = remaining_units // output_per_batch if output_per_batch > 0 else 0
        return build(
            "verified", **common,
            posted_units=posted_units, active_listed=new_active,
            completed_units=completed, remaining_units=remaining_units,
            remaining_batches=remaining_batches,
            reconciled_posted_units=reconciled_posted,
            reconciled_receipt_count=reconciled_count,
            attributed_prior_sale_units=attributed_prior_sale_units,
            attributed_prior_sale_count=attributed_prior_sale_count,
            attributed_post_sale_units=attributed_post_sale_units,
            attributed_post_sale_count=attributed_post_sale_count,
        )

    def ensure_mailbox_state(self):
        if self.mailbox_state is not None:
            return self.mailbox_state
        mailbox = self.capture.get("mailboxes", {}).get(self.character.split("-", 1)[0], {})
        mail_at = mailbox.get("at")
        known_mailbox = bool(
            mailbox.get("complete") and mailbox.get("house") == self.cfg["house"]
            and type(mail_at) is int and 0 < mail_at <= self.now
        )
        fresh_mailbox = known_mailbox and _fresh(
            mail_at, self.now, self.cfg.get("max_balance_age_hours", 2) * 3600
        )
        deliveries = list(_sale_deliveries(
            self.account, self.character, mail_at if known_mailbox else 0,
            self.now, self.cfg["faction_cut"], cfg=self.cfg,
        ))
        self.mail_times = [stamp for stamp, _ in deliveries if stamp is not None]
        self.only_future_mail = (
            bool(deliveries) and all(stamp is not None and stamp > self.now for stamp, _ in deliveries)
            and not self.balance.get("has_unknown_sale_delivery", False)
            and not (known_mailbox and mailbox.get("money", 0))
        )
        wallet = self.capture.get("wallets", {}).get(self.character.split("-", 1)[0], {})
        same_cash = bool(
            wallet.get("house") == self.cfg["house"]
            and self.balance["cash_source"] == "Passive addon wallet observation"
            and mailbox.get("wallet_cash") == self.balance["cash"]
            and mailbox.get("wallet_revision") is not None
            and mailbox["wallet_revision"] == wallet.get("revision")
        )
        seen_cash = _number(mailbox.get("ahMoney")) if fresh_mailbox and same_cash else 0
        due_cash = sum(amount for stamp, amount in deliveries if stamp is not None and stamp <= self.now)
        future_cash = sum(amount for stamp, amount in deliveries if stamp is not None and stamp > self.now)
        future_times = [stamp for stamp in self.mail_times if stamp > self.now]
        arrived_mail = max(0, int(self.balance.get("arrived_mailbox_cash", 0)))
        self.collectible_cash = max(0, math.floor(seen_cash + due_cash), arrived_mail)
        self.mail_due = self.collectible_cash > 0 or any(stamp <= self.now for stamp in self.mail_times)
        self.mailbox_state = {
            "mailbox_at": mail_at if type(mail_at) is int and mail_at > 0 else None,
            "complete": bool(mailbox.get("complete")),
            "known_mailbox": known_mailbox,
            "fresh_mailbox": fresh_mailbox,
            "same_cash": same_cash,
            "mailbox_money_copper": max(0, math.floor(_number(mailbox.get("money")))) if known_mailbox else 0,
            "seen_ah_money_copper": max(0, math.floor(seen_cash)),
            "due_sale_deliveries_copper": max(0, math.floor(due_cash)),
            "future_sale_deliveries_copper": max(0, math.floor(future_cash)),
            "next_delivery_at": min(future_times) if future_times else None,
            "has_unknown_sale_delivery": bool(self.balance.get("has_unknown_sale_delivery", False)),
            "only_future_mail": self.only_future_mail,
            "mail_due": self.mail_due,
            "estimated_collectible_copper": self.collectible_cash,
        }
        return self.mailbox_state

    def account_task(self):
        active_claim = self.db.execute(
            """SELECT id,report_ts,ticket_key,claimed_at FROM craft_execution_claims
               WHERE character=? AND house=? AND released_at IS NULL""",
            (self.character, self.cfg["house"]),
        ).fetchone()
        if active_claim:
            claim = dict(active_claim)
            members = craft_claim_ticket_keys(self.db, claim["id"])
            if len(members) > 1:
                claim["ticket_keys"] = members
            persisted_orders = craft_claim_orders(self.db, claim["id"])
            report_tickets, report_plans, locked_units = self._claim_report_context(claim["report_ts"])
            if any(trade_uses_protected_item(report_plans.get(key, {}), self.quest_protected)
                   or report_tickets.get(key, {}).get("item") in self.quest_protected
                   or persisted_orders.get(key, {}).get("item") in self.quest_protected for key in members):
                self.active_claim_context = {
                    "claim": claim,
                    "members": members,
                    "persisted_orders": persisted_orders,
                    "report_tickets": report_tickets,
                    "report_plans": report_plans,
                    "locked_units": locked_units,
                    "claim_report_cfg": dict(self._claim_report_cfg),
                    "order_deposit_evidence": {},
                }
                return _task(
                    "continue_claim", None,
                    "One craft claim is already outstanding: Reconcile and release the claim at a safe stopping point. "
                    "An item in this claim is protected for questing.",
                    claim=claim, craft_gate="quest_protected",
                    checks=["Stop using or listing the protected item. Reconcile completed actions before releasing the claim."],
                )
            progress_bag = self._active_progress_bag()
            self.progress_bag = progress_bag
            claim_terms = resolve_craft_claim_terms(
                self.db, self.cfg, claim, members, persisted_orders, self._claim_report, self.now,
            )
            if self.running_auction_queue and claim_terms.get("valid") and progress_bag.get("posting_wallet"):
                terms_by_item = {
                    persisted_orders[key]["item"]: terms for key, terms in claim_terms["orders"].items()
                    if key in persisted_orders and self.craft_workflow(
                        persisted_orders[key]["item"], key.rsplit(":", 1)[-1], self.station,
                    )["list_while_crafting"] and persisted_orders[key]["item"] not in locked_units
                }
                self.passive_posting = posting_window(
                    progress_bag, self.capture, self.cfg, claim, terms_by_item, self.balance["cash"], self.max_age,
                )
            remaining_pool = {}
            if progress_bag["status"] == "VERIFIED":
                remaining_pool = dict(progress_bag.get("quantities") or {})
                for item_id, qty in locked_units.items():
                    remaining_pool[item_id] = max(0, remaining_pool.get(item_id, 0) - qty)
            parsed_members = []
            item_counts = {}
            for key in members:
                strategy, _, identity = key.partition(":")
                item, _, recipe = identity.partition(":")
                if strategy == "craft" and item.isdecimal() and recipe.isdecimal():
                    item_id = int(item)
                    parsed_members.append((key, item_id, recipe))
                    item_counts[item_id] = item_counts.get(item_id, 0) + 1
            orders = []
            for key, item_id, recipe in parsed_members:
                ticket = report_tickets.get(key)
                trade = report_plans.get(key)
                progress_info = self._claim_order_progress(
                    claim, key, item_id, persisted_orders.get(key), ticket, item_counts, progress_bag,
                )
                remaining = progress_info["progress"].get("remaining_craft_batches")
                if remaining is not None:
                    cast, work, _ = self.craft_timing(item_id, recipe, remaining)
                    progress_info["progress"].update(
                        craft_cast_time_seconds=round(cast, 4), remaining_craft_work_seconds=round(work, 4),
                    )
                order = {
                    "ticket_key": key,
                    "item": item_id,
                    "recipe": recipe,
                    "craft_workflow": self.craft_workflow(item_id, recipe, self.station),
                    **progress_info,
                }
                recipe_inputs = self._recipe_inputs(trade, ticket)
                order["materials"] = self._order_materials(
                    order, recipe_inputs, remaining_pool, (trade or {}).get("input_names"), progress_bag,
                )
                orders.append(order)
            all_verified = bool(orders) and all(o["progress"]["status"] == "verified" for o in orders)
            all_crafted = all_verified and all(o["progress"]["remaining_craft_units"] == 0 for o in orders)
            any_unlisted_bags = any((o["progress"]["bag_output_units"] or 0) > 0 for o in orders)
            if not all_verified:
                # Preserve the conservative global hold across all sibling orders while
                # retaining observational physical material capacity (ready_batches).
                for order in orders:
                    mat = order["materials"]
                    mat["can_craft_now"] = False
                    mat["authorized_batches_now"] = None
                    mat["authorized_output_units_now"] = None
                    if mat["status"] not in ("complete", "stale_inventory", "unavailable", "waiting_for_evidence"):
                        mat["status"] = "waiting_for_evidence"
                        mat["reason"] = "Held until all orders in this claim have verified progress."
            any_craft_ready = all_verified and any(o["materials"]["can_craft_now"] for o in orders)
            any_list_while = any(o["craft_workflow"]["list_while_crafting"] for o in orders)
            if all_crafted:
                craft_gate = "complete"
                if any_unlisted_bags:
                    checks = [
                        "Saved state accounts for all planned craft units; confirm no craft queue or unrecorded "
                        "action is still in flight.",
                        "Total bag count can include pre-claim or non-claim stock; post only approved lot units "
                        "that still pass current posting price, duration, quantity and deposit budget checks.",
                        "Reconcile uncertain actions before any retry.",
                        "Collect fresh reconciled bags and wallet and release the claim after completion or abort.",
                    ]
                else:
                    checks = [
                        "Saved state accounts for all planned craft units with zero unlisted units in bags; "
                        "confirm no craft queue or unrecorded action is still in flight.",
                        "Reconcile uncertain actions before any retry.",
                        "Collect fresh reconciled bags and wallet and release the claim.",
                    ]
            elif not all_verified:
                craft_gate = "waiting_for_evidence"
                checks = [
                    "Await automatic inventory evidence before crafting more.",
                    "Reconcile uncertain actions before any retry.",
                ]
                if any_list_while:
                    checks.append(
                        "If a craft queue is already running, keep the profession window open and defer travel, "
                        "reloads and any window-closing capture until a safe stopping point."
                    )
                if any(o["progress"]["status"] in ("ambiguous", "awaiting_post_claim_capture") for o in orders):
                    checks.append("Save and collect addon state if unrecorded postings or wallet changes need reconciliation.")
            elif any_craft_ready:
                craft_gate = "ready"
                checks = [
                    "Craft up to the authorized batch count in orders[].materials.authorized_batches_now.",
                    "Reconcile uncertain actions before any retry.",
                ]
                if any(o["craft_workflow"]["list_while_crafting"] and o["materials"]["can_craft_now"] for o in orders):
                    checks.append("Use the following workflow for orders marked list_while_crafting.")
                    checks.extend(self.craft_and_list_checks)
                checks.append("Collect fresh state and release after completion or abort.")
            else:
                craft_gate = "waiting_for_materials"
                checks = [
                    "Do not start crafting yet; required materials are not yet verified in bags (see orders[].materials.shortages).",
                    "Collect purchased inputs from the mailbox and await automatic inventory evidence.",
                    "Reconcile uncertain actions before any retry.",
                ]
                if any_list_while:
                    checks.append(
                        "If a craft queue is already running, keep the profession window open and defer travel, "
                        "reloads and any window-closing capture until a safe stopping point."
                    )
            limit_labels = {
                "unpersisted_claim": "claim predates persisted order baselines",
                "awaiting_post_claim_capture": "awaiting post-claim bag capture",
                "stale_inventory": "saved bags are stale",
                "ambiguous": "inventory/listing evidence is ambiguous",
            }
            summary_parts = []
            for order in orders:
                p = order["progress"]
                m = order["materials"]
                name = order["name"]
                bags = p["bag_output_units"]
                if p["status"] == "verified" and p["remaining_craft_units"] is not None:
                    posted = p["posted_output_units"] or 0
                    planned = order["planned_output_units"]
                    rem = p["remaining_craft_units"]
                    if rem == 0:
                        bag_text = f"{bags} total in bags" if bags else "0 in bags"
                        summary_parts.append(
                            f"{name}: 0 of {planned} left to craft in saved state ({bag_text}, {posted} posted)"
                        )
                    else:
                        mat_status = m["status"]
                        auth = m["authorized_batches_now"]
                        phys = m["ready_batches"]
                        if mat_status == "ready" and auth is not None:
                            mat_text = f"{auth} batches authorized"
                        elif mat_status == "partial" and auth is not None:
                            mat_text = f"{auth} of {p['remaining_craft_batches']} batches authorized"
                        elif mat_status == "waiting_for_materials":
                            mat_text = "waiting for materials"
                        elif mat_status == "waiting_for_evidence":
                            mat_text = (
                                f"held pending claim evidence ({phys} batches in bags)"
                                if phys is not None else "held pending claim evidence"
                            )
                        else:
                            mat_text = "materials unverified"
                        summary_parts.append(
                            f"{name}: {rem} of {planned} left to craft ({mat_text}, {bags} output in bags, {posted} posted)"
                        )
                else:
                    limit = limit_labels.get(p["status"], "progress unverified")
                    if bags is not None:
                        summary_parts.append(
                            f"{name}: {bags} verified in bags; remaining craft units unverified ({limit})"
                        )
                    else:
                        summary_parts.append(f"{name}: remaining craft units unverified ({limit})")
            reason = (
                "One craft claim is already outstanding: " + "; ".join(summary_parts) + "."
                if summary_parts else "One craft claim is already outstanding."
            )
            if craft_gate == "ready" and len(orders) > 1 and claim_terms.get("valid"):
                terms_by_key = claim_terms["orders"]
                orders.sort(key=lambda order: self.funded_craft_priority(
                    order, report_plans.get(order["ticket_key"]), terms_by_key.get(order["ticket_key"]),
                ), reverse=True)
            self.active_claim_context = {
                "claim": claim,
                "members": members,
                "persisted_orders": persisted_orders,
                "report_tickets": report_tickets,
                "report_plans": report_plans,
                "locked_units": locked_units,
                "claim_report_cfg": dict(self._claim_report_cfg),
                "order_deposit_evidence": dict(self._order_deposit_evidence),
                "claim_terms": claim_terms,
            }
            return _task(
                "continue_claim", None, reason,
                claim=claim, craft_gate=craft_gate, orders=orders, checks=checks,
            )
        self.ensure_mailbox_state()
        auction_blockers = []
        for reason in self.balance["blocking_reasons"]:
            if reason in (CASH_MISSING, CASH_STALE):
                return _task(
                    "refresh_wallet", None, "Capture the character's spendable gold.",
                    blockers=[reason],
                    checks=["Capture the wallet at your current position.",
                            "Save addon state, run ./wowq collect, and request the next task."],
                )
            if reason in (OWNED_AUCTIONS_MISSING, OWNED_AUCTIONS_STALE, OWNED_AUCTIONS_EXPIRED):
                auction_blockers.append(reason)
        if auction_blockers:
            return _task(
                "refresh_owned_auctions", "auction_house", "Update the owned-auction rows and statuses.",
                blockers=auction_blockers,
                checks=["Open My Auctions and capture the full owned listing and sale snapshot.",
                        "Save addon state, run ./wowq collect, and request the next task."],
            )
        return None

    def refresh_finished_stock(self):
        """Price verified finished lots from their live books and item history."""
        feed_ts = self.report.get("feed_ts")
        if (self.bag["status"] != "VERIFIED" or self.balance["blocking_reasons"]
                or not _fresh(feed_ts, self.now, int(HOUR * self.cfg["max_feed_age_hours"]))
                or self.report.get("owned_inventory_reviews") is None):
            return
        from .crowding import CROWD
        from .seasonality import WEEK, scheduled_positions
        from .strategy import unresolved_postings
        from .upstream import UPSTREAM

        rows = self.reviews["finished_stock"]
        prior = {(row.get("location", "bags"), row["item"], row.get("auction_id")): row for row in rows}
        prior_items = {row["item"] for row in rows}
        identities = resolve_character_identities(self.cfg, self.account)
        if not identities.valid:
            return
        known = {
            int(item) for item, recipes in self.account.get("crafts", {}).items()
            if any(is_known_recipe(recipe, identities.short_names) for recipe in recipes.values())
        }
        locked = set(self.quest_protected | self.reserved_sale_items)
        locked.update(int(item) for item, qty in (self.contract.get("locked_units") or {}).items() if qty)
        locked.update(unresolved_postings(self.db, self.cfg, self.balance["auction_at"], self.now))
        locked.update(row["item"] for row in scheduled_positions(self.db, self.now, (WEEK, CROWD, UPSTREAM)))
        locked.update(
            row["item"] for ticket in self.contract.get("tickets", [])
            if ticket.get("status") == "CHECK_REQUIRED" and ticket.get("craft_batches")
            for row in ticket.get("ingredients") or [] if row.get("reserve_from_bags")
        )
        quantities = {
            ("bags", item, None): qty for item, qty in self.quantities.items()
            if item not in locked and (item in known or item in prior_items)
        }
        quantities.update({
            ("auction", item, listing["auction_id"]): qty for item, qty, listing in self.active
            if item not in locked and ("auction", item, listing["auction_id"]) in prior
        })
        bank_locked = set(locked)
        for ticket in self.contract.get("tickets", []):
            if isinstance(ticket, dict) and ticket.get("status") == "CHECK_REQUIRED":
                bank_locked.update(
                    ing["item"] for ing in ticket.get("ingredients") or []
                    if isinstance(ing, dict) and type(ing.get("item")) is int and _number(ing.get("craft_requirement")) > 0
                )
        for trade in [*self.plan.values(), *((self.report.get("after_mail") or {}).get("plan") or [])]:
            if isinstance(trade, dict) and _number(trade.get("expected_pnl")) > 0:
                bank_locked.update(int(ing) for ing in (trade.get("inputs") or {}) if str(ing).isdigit())
        bank_at, bank_quantities = self._place_snapshot("bank", self._bank_max_age())
        bank_items = {
            item: qty for item, qty in bank_quantities.items()
            if (self.active_claim_context is None and bank_at
                and item not in bank_locked and (item in known or item in prior_items)
                and not any(self._raw_row_uses_item(raw_row, item)
                            for raw_row in self.reviews.get("raw_materials", [])))
        }
        if not quantities and not bank_items:
            return

        items = sorted({item for _, item, _ in quantities} | set(bank_items))
        placeholders = ",".join("?" for _ in items)
        infos = {
            row["item"]: dict(row) for row in self.db.execute(
                f"SELECT item,name,vendor,class,stack,bind_type FROM items WHERE item IN ({placeholders})", items
            )
            if row["class"] is not None and _is_ordinary_tradable_info(row["item"], dict(row))
        }
        refreshed = {}
        to_score = {}
        for key, qty in quantities.items():
            _, item, auction_id = key
            if item not in infos:
                continue
            listing = self.auctions[auction_id][2] if auction_id is not None else None
            observed = listing["observed_at"] if listing else self.bag["observed_at"]
            book = self.book(item)
            if book and (book.get("ownershipSafe") is False or book.get("unresolvedGroupedItemQuantity")):
                self.books[item] = None
                book = None
            if book and _fresh(observed, self.now, self.max_age):
                existing = prior.get(key) or {}
                if (_fresh(self.report_ts, self.now, self.max_age)
                        and existing.get("status") == "REVIEW" and existing.get("quantity") == qty
                        and existing.get("owned_observed_at") == observed
                        and existing.get("book_observed_at") == book["ts"]
                        and self.balance["auction_at"] <= self.report_ts):
                    self.reviewed_stock_items.add(item)
                    continue
                to_score[key] = (qty, observed, listing, book)
            elif key not in prior:
                refreshed[key] = {
                    "item": item, "name": infos[item]["name"], "quantity": qty, "location": "bags",
                    "owned_observed_at": observed, "auction_id": None, "book_observed_at": None,
                    "status": "BLOCKED", "recommended_action": None,
                }
        to_score_bank = {}
        for item, bank_qty in bank_items.items():
            if item not in infos:
                continue
            key = ("bank", item, None)
            book = self.book(item)
            if book and (book.get("ownershipSafe") is False or book.get("unresolvedGroupedItemQuantity")):
                self.books[item] = None
                book = None
            if book:
                to_score_bank[key] = (bank_qty, bank_at, book)
            elif key not in prior:
                refreshed[key] = {
                    "item": item, "name": infos[item]["name"], "quantity": bank_qty, "location": "bank",
                    "bank_units": bank_qty, "bank_observed_at": bank_at,
                    "owned_observed_at": bank_at, "auction_id": None, "book_observed_at": None,
                    "status": "BLOCKED", "recommended_action": None,
                }

        if to_score or to_score_bank:
            cfg = {**self.cfg, "learned_deposit_rates": self.account.get("depositRates", {})}
            hour = feed_ts // HOUR
            score_items = sorted({item for _, item, _ in to_score} | {item for _, item, _ in to_score_bank})
            tape = Tape.load_owned_flow(self.db, cfg, score_items, hour, self.now)
            session = Session(tape, cfg, infos, [], hour, self.now, operations={})
            report_cfg = self.report.get("config") or {}
            cycles = cfg.get("relist_reserve_cycles", 1)
            reserve_delta = max(
                0, cycles * self.balance["active_relist_deposit_basis"]
                - 10000 * _number(report_cfg.get("active_book_relist_reserve_gold")),
            )
            for key, (qty, observed, listing, book) in to_score.items():
                _, item, auction_id = key
                if listing:
                    release = listing["deposit_copper"] if listing["deposit_exact"] else 0
                else:
                    previous = self.inventory.get(item, {}).get("places", {}).get("bags", 0)
                    deposit = unit_deposit(infos[item]["vendor"] or 0, max(DURATIONS), cfg)
                    release = min(cycles * min(qty, previous) * deposit,
                                  10000 * _number(report_cfg.get("unlisted_book_posting_reserve_gold")))
                cash = max(0, self.unreserved_cash(release) - math.ceil(reserve_delta))
                other_listings = [(other["target_copper"], units) for i, units, other in self.active
                                  if i == item and other["auction_id"] != auction_id]
                result = score_owned_stock(
                    session, item=item, quantity=qty, book=book, now=self.now, listing=listing,
                    cash_copper=cash, other_owned_listings=other_listings,
                )
                action = result["selected"]
                self.reviewed_stock_items.add(item)
                refreshed[key] = {
                    "item": item, "name": infos[item]["name"], "quantity": qty,
                    "location": "auction" if listing else "bags", "auction_id": auction_id,
                    "owned_observed_at": observed, "book_observed_at": book["ts"],
                    "status": "REVIEW" if action else "BLOCKED", "blockers": result["blockers"],
                    "recommended_action": _export(action) if action else None,
                    "local_cash_copper": cash, "local_review": True,
                }
            free_slots = self._ordinary_free_bag_slots()
            for key, (bank_qty, observed, book) in to_score_bank.items():
                _, item, _ = key
                cash = max(0, self.unreserved_cash(0) - math.ceil(reserve_delta))
                other_listings = [(other["target_copper"], units) for i, units, other in self.active if i == item]
                if free_slots is None:
                    stack = infos[item].get("stack")
                    stack = stack if type(stack) is int and stack > 0 else 1
                    probe_qty = min(bank_qty, stack)
                    probe = score_owned_stock(
                        session, item=item, quantity=probe_qty, book=book, now=self.now,
                        cash_copper=cash, other_owned_listings=other_listings,
                    )
                    probe_action = probe["selected"]
                    probe_val = (
                        _number(probe_action.get("forward_exit_value_copper"),
                                _number(probe_action.get("paired_post_minus_hold_copper")))
                        if probe_action and probe_action.get("action") == "post" else 0
                    )
                    self.reviewed_stock_items.add(item)
                    refreshed[key] = {
                        "item": item, "name": infos[item]["name"], "quantity": probe_qty,
                        "location": "bank", "auction_id": None,
                        "bank_units": bank_qty, "bank_observed_at": observed,
                        "owned_observed_at": observed, "book_observed_at": book["ts"],
                        "status": "BLOCKED",
                        "blockers": ["bag_capacity_missing"] if probe_val > 0 else probe["blockers"],
                        "recommended_action": None,
                        "needs_bag_capacity": probe_val > 0,
                        "capacity_probe_value_copper": probe_val if probe_val > 0 else 0,
                        "local_cash_copper": cash, "local_review": True,
                    }
                    continue
                best = None
                last_result = {"blockers": ["no ordinary bag slots available for bank withdrawal"]}
                for lot_qty in self._bank_lot_candidates(bank_qty, infos[item], cash, cfg, free_slots=free_slots):
                    result = score_owned_stock(
                        session, item=item, quantity=lot_qty, book=book, now=self.now,
                        cash_copper=cash, other_owned_listings=other_listings,
                    )
                    last_result = result
                    action = result["selected"]
                    if action and action.get("action") == "post":
                        value = _number(action.get("forward_exit_value_copper"),
                                        _number(action.get("paired_post_minus_hold_copper")))
                        if value > 0 and (best is None or (value, -lot_qty) > best[0]):
                            best = ((value, -lot_qty), lot_qty, action, result["blockers"])
                self.reviewed_stock_items.add(item)
                chosen_qty = best[1] if best else bank_qty
                chosen_action = best[2] if best else None
                refreshed[key] = {
                    "item": item, "name": infos[item]["name"], "quantity": chosen_qty,
                    "location": "bank", "auction_id": None,
                    "bank_units": bank_qty, "bank_observed_at": observed,
                    "owned_observed_at": observed, "book_observed_at": book["ts"],
                    "status": "REVIEW" if chosen_action else "BLOCKED",
                    "blockers": best[3] if best else last_result["blockers"],
                    "recommended_action": _export(chosen_action) if chosen_action else None,
                    "local_cash_copper": cash, "local_review": True,
                }
        self.reviews["finished_stock"] = [
            row for key, row in prior.items() if key not in refreshed
        ] + list(refreshed.values())

    def add_owned_actions(self, *, local_only=False):
        posting_earmark = 10000 * _number((self.report.get("config") or {}).get("unlisted_book_posting_reserve_gold"))
        cash = self.unreserved_cash(posting_earmark)
        bag_post_items = set()
        bank_rows = []
        for row in self.reviews.get("finished_stock", []):
            action = row.get("recommended_action") or {}
            location = row.get("location", "bags")
            if (row["item"] in self.reserved_sale_items
                    or not self.book_matches(row) or (local_only and not row.get("local_review"))):
                continue
            if location == "bank":
                if row["status"] == "REVIEW" and action.get("action") == "post":
                    bank_rows.append((row, action))
                elif row.get("needs_bag_capacity"):
                    bank_rows.append((row, None))
                continue
            if row["status"] != "REVIEW":
                continue
            kind = action.get("action")
            if kind == "post" and location == "bags" and self.same_bag_lot(row):
                before = (len(self.candidates), len(self.funding_candidates), len(self.receipt_candidates))
                self.add_post(row, action, row.get("local_cash_copper", cash))
                if (len(self.candidates), len(self.funding_candidates), len(self.receipt_candidates)) != before:
                    bag_post_items.add(row["item"])
            if kind == "cancel_relist" and row.get("auction_id") in self.auctions:
                item, qty, listing = self.auctions[row["auction_id"]]
                deposit = _number(action.get("maximum_new_cash_copper"), math.inf)
                if ((item, qty) != (row["item"], row["quantity"])
                        or listing["observed_at"] != row["owned_observed_at"] or not math.isfinite(deposit)):
                    continue
                self.rank(_task(
                    "cancel_listing", "auction_house", "The checked cancel-and-relist path beats keeping this listing.",
                    item=item, name=row["name"], quantity=qty, auction_id=row["auction_id"],
                    book_observed_at=row["book_observed_at"], review_action=action,
                    **({"recheck_by": min(listing["observed_at"], row["book_observed_at"]) + self.max_age}
                       if row.get("local_review") else {}),
                    return_from_mail={"auction_id": row["auction_id"], "item": item, "quantity": qty},
                    checks=["Confirm the current listing and book, then cancel this auction only.",
                            "After a confirmed cancellation, collect this exact returned lot when it arrives.",
                            "Obtain a fresh next task before reposting the returned inventory."],
                ), action.get("paired_robust_gain_copper"), seconds=30,
                    followup_seconds=60 + _travel("auction_house", "mailbox") + _travel("mailbox", "auction_house"),
                    cash_due=deposit, usable_cash=row.get(
                        "local_cash_copper", self.unreserved_cash(listing["deposit_copper"]),
                    ))
        if bank_rows:
            _, mail_quantities = self._place_snapshot(
                "mail", int(HOUR * self.cfg.get("max_balance_age_hours", 2)),
            )
            for row, action in bank_rows:
                item = row["item"]
                if item in bag_post_items or (self.mail_due and mail_quantities.get(item, 0) > 0):
                    continue
                if action is None:
                    self._queue_bank_capacity_refresh(row)
                else:
                    self.add_bank_withdrawal(row, action, row.get("local_cash_copper", self.unreserved_cash()))
        if local_only:
            return
        for row in self.reviews.get("raw_materials", []):
            action = row.get("recommended_action") or {}
            if row["status"] != "REVIEW" or not action or self.bag["status"] != "VERIFIED":
                continue
            if self.bag["observed_at"] > self.report_ts:
                continue
            owned = {int(item): qty for item, qty in action.get("owned_reagents", {}).items()}
            if (not owned or owned.keys() & self.reserved_sale_items or row["output_item"] in self.reserved_sale_items
                    or any(self.quantities.get(item, 0) < qty for item, qty in owned.items())
                    or any(not self.book(item) or self.book(item)["ts"] > self.report_ts for item in owned)):
                continue
            if action["action"] == "resell_reagents":
                for sale in action.get("reagent_resale_actions", []):
                    if sale["action"] == "post":
                        item = sale["item"]
                        self.add_post({"item": item, "name": self.inventory.get(item, {}).get("name", str(item)),
                                       "quantity": sale["quantity"], "book_observed_at": self.book(item)["ts"]},
                                      sale, cash)
            deposit = _number(action.get("maximum_new_cash_copper"), math.inf)
            if action["action"] != "finish_craft" or action.get("missing_reagents") or not math.isfinite(deposit):
                continue
            item = row["output_item"]
            book = self.book(item)
            if not book or book.get("ts", 0) > self.report_ts:
                continue
            spell = str(row["recipe"]).rsplit(":", 1)[-1]
            workflow = self.craft_workflow(item, spell, self.station)
            destination = workflow["station"]
            live_capture = self.cfg.get("executor_live_bags_enabled")
            checks = ["Confirm the recipe and output book before crafting the scheduler-verified reagent basket."]
            if workflow["list_while_crafting"]:
                checks.extend(self.craft_and_list_checks)
                checks.append("A craft review alone supplies no posting quote. Request a posting decision at a safe stop "
                              "if the completed stock has no current approved exit.")
            elif not live_capture:
                checks.append("Capture the resulting stock and rerun the decision before posting.")
            capture = {}
            if live_capture:
                capture["after_craft"] = {
                    "capture_transport": "passive_character_feed",
                    "requires_native_queue_idle": True,
                    "command_argv": ["./wowq", "collect", "--receipt", "--station", destination,
                                     "--live-bags-after", str(self.now)],
                }
                checks.append("Verify the native queue is idle and run after_craft.command_argv for live bags and the next decision.")
            cast_seconds, work_seconds, craft_service = self.craft_timing(item, spell, action["batches"])
            self.rank(_task(
                "finish_owned_craft", destination, "Finishing this owned basket beats reselling its reagents.",
                item=item, name=row["output_name"], recipe=spell, batches=action["batches"],
                quantity=action["quantity"], owned_reagents=owned, purchases=[],
                action_id=action["action_id"], book_observed_at=book["ts"], craft_workflow=workflow,
                craft_cast_time_seconds=round(cast_seconds, 4),
                craft_work_seconds=round(work_seconds, 4),
                checks=checks, **capture,
            ), action.get("paired_craft_minus_resale_copper"),
                self.craft_and_post_seconds(workflow, craft_service, destination),
                cash_due=deposit, usable_cash=self.unreserved_cash(), checks_receipts=False)

    def add_post(self, row, action, cash):
        if row["item"] in self.reserved_sale_items:
            return
        deposit = _number(action.get("new_deposit_copper"), math.inf)
        target = action.get("target_copper")
        duration = action.get("listing_hours")
        quantity = action.get("quantity")
        if not (0 <= deposit < math.inf and type(target) is int and target > 0
                and type(duration) is int and duration > 0 and type(quantity) is int
                and quantity == row["quantity"] and quantity > 0):
            return
        exit_mode = action.get("exit_mode")
        value = _number(action.get("forward_exit_value_copper"),
                        _number(action.get("paired_post_minus_hold_copper")))
        reason = "Posting this owned stock improves expected recovery versus holding it."
        details = {}
        if row.get("local_review"):
            details["recheck_by"] = min(row["owned_observed_at"], row["book_observed_at"]) + self.max_age
            details["quote_source"] = "owned_stock_live_book"
        if exit_mode == "modeled_loss_aware_exit":
            reason = "Post these owned units to recover cash on the current market."
            details["exit_mode"] = exit_mode
        self.rank(_task(
            "post_stock", "auction_house", reason,
            item=row["item"], name=row["name"], quantity=quantity, target_copper=target,
            listing_hours=duration, maximum_deposit_copper=deposit, action_id=action["action_id"],
            book_observed_at=row["book_observed_at"],
            checks=["Confirm the competing ask and deposit in game before posting the scheduler-verified lot.",
                    "If a craft queue is running, keep the profession window open while posting and defer any "
                    "window-closing capture until a safe stopping point.",
                    "Capture new bags and owned auctions after posting."],
            **details,
        ), value, seconds=30, cash_due=deposit, usable_cash=cash)

    def _bank_transfer_deadline(self, row):
        bag_expiry = self.bag["observed_at"] + self.max_age
        book_expiry = row["book_observed_at"] + self.max_age
        bank_expiry = row["bank_observed_at"] + self._bank_max_age()
        cutoff = self.now + _travel(self.station, "bank") + MARKET_CAPTURE_SECONDS
        return min(bag_expiry, book_expiry, bank_expiry), cutoff, bag_expiry, book_expiry, bank_expiry

    def _queue_bank_capacity_refresh(self, row):
        if row["item"] in self.reserved_sale_items or not self.same_bank_lot(row):
            return
        value = _number(row.get("capacity_probe_value_copper"))
        if value <= 0:
            return
        recheck_by, cutoff, _, book_expiry, bank_expiry = self._bank_transfer_deadline(row)
        if bank_expiry <= cutoff:
            return
        if book_expiry <= cutoff:
            self.bank_refreshes.append((value, _market_refresh(
                "Refresh the quote that would expire before bank withdrawal.",
                [{"item": row["item"], "name": row["name"]}],
            )))
            return
        self.bank_refreshes.append((value, _task(
            "refresh_bags", None,
            "Capture current bags and ordinary free slots before withdrawing banked finished stock.",
            item=row["item"], name=row["name"], blockers=["bag_capacity_missing"],
            checks=["Capture complete bags and ordinary free slots, save addon state, and run ./wowq collect."],
        )))

    def add_bank_withdrawal(self, row, action, cash):
        if row["item"] in self.reserved_sale_items or not self.same_bank_lot(row):
            return
        deposit = _number(action.get("new_deposit_copper"), math.inf)
        target = action.get("target_copper")
        duration = action.get("listing_hours")
        quantity = action.get("quantity")
        if not (0 <= deposit < math.inf and type(target) is int and target > 0
                and type(duration) is int and duration > 0 and type(quantity) is int
                and quantity == row["quantity"] and quantity > 0):
            return
        recheck_by, cutoff, bag_expiry, book_expiry, bank_expiry = self._bank_transfer_deadline(row)
        value = _number(action.get("forward_exit_value_copper"),
                        _number(action.get("paired_post_minus_hold_copper")))
        if recheck_by <= cutoff:
            if value > 0 and deposit <= cash and bank_expiry > cutoff:
                if book_expiry <= cutoff:
                    self.bank_refreshes.append((value, _market_refresh(
                        "Refresh the quote that would expire before bank withdrawal.",
                        [{"item": row["item"], "name": row["name"]}],
                    )))
                elif bag_expiry <= cutoff:
                    self.bank_refreshes.append((value, _task(
                        "refresh_bags", None, "Refresh bags before the bank withdrawal window expires.",
                        item=row["item"], name=row["name"],
                        checks=["Capture current bags, save addon state, and run ./wowq collect."],
                    )))
            return
        exit_mode = action.get("exit_mode")
        reason = (
            "Withdraw these banked units to recover cash on the current market."
            if exit_mode == "modeled_loss_aware_exit"
            else "Withdraw this banked finished stock for sell-down on the current market."
        )
        details = {"recheck_by": recheck_by, "quote_source": "owned_stock_live_book"}
        if exit_mode == "modeled_loss_aware_exit":
            details["exit_mode"] = exit_mode
        self.rank(_task(
            "withdraw_bank_stock", "bank", reason,
            item=row["item"], name=row["name"], quantity=quantity,
            strategy=OWNED_BANK_SELLDOWN, reserved_quantity=0,
            bank_observed_at=row["bank_observed_at"], bank_units=row["bank_units"],
            target_copper=target, listing_hours=duration, maximum_deposit_copper=deposit,
            action_id=action["action_id"], book_observed_at=row["book_observed_at"],
            checks=[
                "Confirm the exact tradable item, verified bank count, and enough ordinary bag slots before withdrawing.",
                "Withdraw only the approved quantity, then capture the updated bank and bags.",
                "Save addon state, run ./wowq collect, and request a fresh next-task before posting.",
            ],
            **details,
        ), value, seconds=30, followup_seconds=_travel("bank", "auction_house") + 30,
            cash_due=deposit, usable_cash=cash)

    def skillup_task(self, *, quote_only=False):
        pending = [row for row in self.skillup_sales if row["remaining_units"]]
        check = [row for row in pending if row["needs_bank_check"]]
        if check and not quote_only:
            return _task(
                "check_bank_stock", "bank", "Verify the owner-designated skill-up stock in the bank.",
                items=[{"item": row["item"], "name": row["name"], "quantity": row["quantity"] + row["keep"]}
                       for row in check],
                checks=[
                    "Open the personal bank and let the addon capture the complete bank and bags.",
                    "Save addon state, run ./wowq collect, then request the next task.",
                ],
            )
        execution_ready = not quote_only and not self.balance["blocking_reasons"] and self.bag["status"] == "VERIFIED"
        scan = []
        ready_to_post = set()
        withdrawals = []
        for lot in pending:
            if not quote_only and lot["mail_units"] and not lot["available_bags"] and not lot["listed_units"]:
                return _task(
                    "collect_mail", "mailbox", "Recover returned stock for the authorized skill-up sale.",
                    item=lot["item"], name=lot["name"], quantity=1, order_id=lot["order_id"],
                    strategy=SKILLUP_SALE, checks=[
                        "Collect one confirmed auction return for this exact item when an ordinary bag slot is free.",
                        "Capture the inbox and bags, save addon state, then request the next task.",
                    ],
                )
            if not quote_only and lot["needs_mail_check"]:
                return _task(
                    "inspect_mail", "mailbox", "Reconcile a skill-up listing that left My Auctions.",
                    item=lot["item"], name=lot["name"], order_id=lot["order_id"], strategy=SKILLUP_SALE,
                    checks=["Capture the fully loaded inbox, save addon state, and run ./wowq collect."],
                )
            if (lot["listed_units"] or lot["unresolved_units"]
                    or not (lot["available_bags"] or lot["available_bank"])):
                continue
            item, name = lot["item"], lot["name"]
            book = self.book(item)
            window_ended = self.now >= lot["target_at"]
            # A withdrawal changes the bank observation. Bind the subsequent
            # post to a market book captured after that physical move.
            if not window_ended and (not book or (
                lot["available_bags"] and book["ts"] < (lot["bank_observed_at"] or 0)
            )):
                scan.append({"item": item, "name": name})
                if lot["available_bags"]:
                    ready_to_post.add(item)
                continue
            if not execution_ready:
                continue
            cash = self.unreserved_cash()
            quote = None if window_ended else recovery_quote(self.db, self.cfg, lot, book, self.now, cash)
            if not quote:
                reason = vendor_fallback_reason(self.db, self.cfg, lot, book, self.now)
                if not reason:
                    continue
                # An unaffordable deposit doesn't establish that vendoring
                # has better economics. Preserve a supported AH exit while
                # the sale window remains open.
                if not window_ended and recovery_quote(self.db, self.cfg, lot, book, self.now, math.inf):
                    continue
                end = (self.bag["observed_at"] + self.max_age if window_ended else
                       min(book["ts"], self.bag["observed_at"]) + self.max_age)
                fields = {
                    "item": item, "name": name, "order_id": lot["order_id"], "strategy": SKILLUP_SALE,
                    "reserved_quantity": lot["keep"], "exit_route": "vendor",
                    "minimum_unit_vendor_copper": lot["vendor_unit_copper"], "recheck_by": end,
                }
                if lot["available_bags"]:
                    return self.skillup_vendor_task(fields, lot["available_bags"], reason)
                if not window_ended and end <= self.now + SKILLUP_BANK_LEG_SECONDS * 2:
                    scan.append({"item": item, "name": name})
                    continue
                withdrawals.append({
                    **fields, "quantity": min(lot["available_bank"], SKILLUP_VENDOR_BANK_BATCH),
                    "bank_observed_at": lot["bank_observed_at"], "bank_units": lot["bank_units"],
                })
                continue
            end = min(book["ts"] + self.max_age, lot["target_at"] - quote["listing_hours"] * 3600)
            fields = {
                **quote, "item": item, "name": name, "order_id": lot["order_id"],
                "strategy": SKILLUP_SALE, "reserved_quantity": lot["keep"], "recheck_by": end,
            }
            if lot["available_bags"]:
                if end <= self.now + _travel(self.station, "auction_house") + MARKET_CAPTURE_SECONDS:
                    scan.append({"item": item, "name": name})
                    ready_to_post.add(item)
                    continue
                fields["action_id"] = f"{lot['order_id']}:{book['ts']}:{self.bag['observed_at']}"
                reason = ("Post a short trial listing on the current skill-up book."
                          if quote["quote_evidence"] in ("thin_market_probe", "empty_buyout_probe")
                          else "Recover gold from an authorized skill-up lot.")
                return _task(
                    "post_stock", "auction_house", reason,
                    **fields, checks=[
                        "Confirm the exact tradable item and deposit; set the starting bid and buyout to the approved price.",
                        "Post only the approved quantity, then capture the listing ID and updated bags.",
                        "Save addon state, run ./wowq collect, then request the next task.",
                    ],
                )
            bank_roundtrip = SKILLUP_BANK_LEG_SECONDS * (1 if self.station == "bank" else 2)
            if end <= self.now + bank_roundtrip + 2 * MARKET_CAPTURE_SECONDS:
                scan.append({"item": item, "name": name})
                continue
            withdrawals.append({**fields, "bank_observed_at": lot["bank_observed_at"], "bank_units": lot["bank_units"]})
        if scan:
            attempted = self.recent_scan_attempts()
            scan = [item for item in scan if item["item"] not in attempted]
            if scan:
                scan.sort(key=lambda item: item["item"] not in ready_to_post)
                purpose = "skillup_post" if scan[0]["item"] in ready_to_post else "skillup"
                return _market_refresh("Price the authorized skill-up sale lots.", scan[:2], scan_purpose=purpose)
        if withdrawals:
            batch = withdrawals[:2]
            if sum(row.get("maximum_deposit_copper", 0) for row in batch) > max(0, self.unreserved_cash()):
                batch = batch[:1]
            if len(batch) == 1:
                fields = batch[0]
            else:
                fields = {"items": batch, "strategy": SKILLUP_SALE,
                          "recheck_by": min(row["recheck_by"] for row in batch)}
            return _task(
                "withdraw_bank_stock", "bank", "Retrieve the approved skill-up stock in one bank visit.",
                **fields, checks=[
                    "Confirm each exact item, its listed reserve across bank and bags, and enough ordinary bag slots.",
                    "Withdraw only the approved quantities and capture the updated bank and bags.",
                    "Save addon state and run ./wowq collect. Request the next task before posting or selling to a merchant.",
                ],
            )
        return None

    def _vendor_exit_task(self, fields, quantity, reason, *, merchant=SKILLUP_SALE_MERCHANT):
        fields = {**fields, "quantity": quantity, "merchant": merchant,
                  "minimum_total_vendor_copper": quantity * fields["minimum_unit_vendor_copper"]}
        if self.vendor_at != merchant:
            return _task(
                "prepare_vendor", None, reason, **fields,
                checks=[
                    f"Open the {merchant} merchant window.",
                    f"With the merchant window open, run ./wowq next-task --station unknown "
                    f'--vendor-at "{merchant}".',
                ],
            )
        if all(self.cfg.get(flag) for flag in ("executor_live_merchant_enabled", "executor_live_bags_enabled",
                                               "executor_live_ledger_enabled")):
            fields["command_argv"] = [
                "./wowq", "collect", "--receipt", "--station", "unknown", "--vendor-at", merchant,
                "--live-vendor-sale-after", str(self.now), "--prepare-vendor-sale",
                str(fields["item"]), str(quantity), str(fields["reserved_quantity"]),
                str(fields["minimum_unit_vendor_copper"]), str(fields["recheck_by"]),
            ]
            if fields.get("order_id"):
                fields["command_argv"].extend(["--vendor-sale-order", fields["order_id"]])
            return _task(
                "prepare_vendor_sale_receipt", None, reason, **fields, game_command="/wqcheckpoint",
                checks=["Refresh the live merchant checkpoint, then run command_argv for a sale cap."],
            )
        return _task(
            "vendor_stock", None, reason, **fields,
            checks=[
                "Confirm the merchant sell price, exact item, tradable unmodified copies, and authorized quantity.",
                "Keep the reserved quantity and sell only the approved units when the payout meets the stated minimum.",
                "Sell this lot separately from repairs or other merchant transactions. Save the itemized payout, "
                "updated bags and wallet before requesting another task.",
            ],
        )

    def skillup_vendor_task(self, fields, quantity, reason):
        return self._vendor_exit_task(fields, quantity, reason, merchant=SKILLUP_SALE_MERCHANT)

    def _vendor_dominated_book(self, book, quantity, vendor_copper):
        if (not isinstance(book, dict) or book.get("variant")
                or book.get("ownershipSafe") is False
                or book.get("unresolvedGroupedItemQuantity")):
            return None
        levels = _levels(book)
        if not levels:
            return None
        cut = self.cfg["faction_cut"]
        under_vendor_qty = sum(
            units for price, units in levels
            if math.floor(price * (1 - cut)) <= vendor_copper
        )
        if under_vendor_qty < max(2, quantity):
            return None
        floor_price = levels[0][0]
        return {
            "floor_price": floor_price,
            "floor_net": math.floor(floor_price * (1 - cut)),
            "under_vendor_qty": under_vendor_qty,
        }

    def _raw_row_uses_item(self, raw_row, item):
        if raw_row.get("item") == item:
            return True
        item_str = str(item)
        for option in (raw_row.get("recommended_action"), *(raw_row.get("continuation_options") or [])):
            if not isinstance(option, dict):
                continue
            owned = option.get("owned_reagents") or {}
            if item in owned or item_str in owned:
                return True
        output_item = raw_row.get("output_item")
        recipe = str(raw_row.get("recipe") or "").rsplit(":", 1)[-1]
        if output_item is not None and recipe:
            reagents = (
                self.account.get("crafts", {})
                .get(str(output_item), {})
                .get(recipe, {})
                .get("reagents")
                or {}
            )
            entries = reagents.values() if isinstance(reagents, dict) else reagents
            if any(
                isinstance(entry, dict) and (entry.get("itemID") == item or str(entry.get("itemID")) == item_str)
                for entry in entries
            ):
                return True
        return False

    def _item_reserved_by_deployment(self, item, qty, vendor_copper, row):
        if row.get("status") == "REVIEW":
            action = row.get("recommended_action") or {}
            if action.get("action") == "post" and _number(
                action.get("forward_exit_value_copper"), _number(action.get("paired_post_minus_hold_copper")),
            ) > 0:
                return True
            if (action.get("action") == "wait_recheck"
                    and _number(action.get("paired_robust_gain_copper")) > 0
                    and _number(action.get("robust_value_copper")) > qty * vendor_copper):
                return True
        for raw_row in self.reviews.get("raw_materials", []):
            if not self._raw_row_uses_item(raw_row, item):
                continue
            if raw_row.get("status") == "REVIEW":
                raw_action = raw_row.get("recommended_action") or {}
                if (raw_action.get("action") == "finish_craft"
                        and _number(raw_action.get("paired_craft_minus_resale_copper")) > 0):
                    return True
                if raw_action.get("action") == "resell_reagents" and any(
                    sale.get("item") == item and sale.get("action") == "post"
                    and _number(sale.get("forward_exit_value_copper"),
                                _number(sale.get("paired_post_minus_hold_copper"))) > 0
                    for sale in raw_action.get("reagent_resale_actions") or []
                ):
                    return True
                if any(
                    opt.get("action") == "finish_craft"
                    and _number(opt.get("paired_craft_minus_resale_copper")) > 0
                    for opt in raw_row.get("continuation_options") or []
                ):
                    return True
            else:
                output_item = raw_row.get("output_item")
                raw_blockers = raw_row.get("blockers") or []
                if (any(isinstance(b, str) and "finished-output book" in b for b in raw_blockers)
                        or (type(output_item) is int and output_item > 0 and self.book(output_item) is None)):
                    return True
        for ticket in self.contract.get("tickets", []):
            if not isinstance(ticket, dict) or ticket.get("status") != "CHECK_REQUIRED":
                continue
            if ticket.get("item") == item and _number(ticket.get("owned_output_units")) > 0:
                return True
            if any(
                ing.get("item") == item and _number(ing.get("reserve_from_bags")) > 0
                for ing in ticket.get("ingredients") or []
                if isinstance(ing, dict)
            ):
                return True
        item_str = str(item)
        plans = [*self.plan.values(), *((self.report.get("after_mail") or {}).get("plan") or [])]
        for trade in plans:
            if not isinstance(trade, dict) or trade_uses_protected_item(trade, self.quest_protected):
                continue
            expected = _number(trade.get("expected_pnl"))
            marginal = _number(trade.get("leave_one_ticket_out_robust_pnl"), expected)
            if expected <= 0 or marginal <= 0:
                continue
            inputs = trade.get("inputs") or {}
            if trade.get("item") == item or item in inputs or item_str in inputs:
                return True
        return False

    def owned_vendor_task(self):
        rows = self.reviews.get("finished_stock", [])
        if (not rows or self.active_claim_context is not None
                or not self.report or not _fresh(self.report_ts, self.now, self.max_age)
                or self.bag["status"] != "VERIFIED"):
            return None
        blockers = self.balance["blocking_reasons"]
        if blockers and blockers != [RECEIVABLES_OUT_OF_SYNC]:
            return None
        from .crowding import CROWD
        from .seasonality import WEEK, scheduled_positions
        from .strategy import unresolved_postings
        from .upstream import UPSTREAM

        locked = {}
        for k, v in (self.contract.get("locked_units") or {}).items():
            try:
                item_id, qty = int(k), int(v)
            except (TypeError, ValueError):
                continue
            if item_id > 0 and qty > 0:
                locked[item_id] = qty
        unresolved = set(unresolved_postings(self.db, self.cfg, self.balance.get("auction_at"), self.now))
        staged = {
            int(row["item"]) for row in scheduled_positions(self.db, self.now, (WEEK, CROWD, UPSTREAM))
            if row.get("item")
        }
        allowed_blocker_prefixes = (
            "no sale policy has sufficient",
            "need a complete current competing book",
        )
        best = None
        for row in rows:
            if row.get("location") != "bags" or row.get("auction_id") is not None:
                continue
            item = row.get("item")
            qty = row.get("quantity")
            if (type(item) is not int or item <= 0 or type(qty) is not int or qty <= 0
                    or item in self.quest_protected or item in self.reserved_sale_items
                    or item in locked or item in unresolved or item in staged
                    or not self.same_bag_lot(row)):
                continue
            row_blockers = row.get("blockers") or []
            if any(not isinstance(b, str) or not b.startswith(allowed_blocker_prefixes) for b in row_blockers):
                continue
            inv = self.inventory.get(item)
            if not inv or inv.get("stale"):
                continue
            places = inv.get("places")
            if not isinstance(places, dict) or places.get("bags") != qty:
                continue
            info = self.db.execute(
                "SELECT name, vendor, class, stack, bind_type FROM items WHERE item=?",
                (item,),
            ).fetchone()
            if (not info or info["class"] is None
                    or not _is_ordinary_tradable_info(item, dict(info))):
                continue
            vendor = info["vendor"]
            if type(vendor) not in (int, float) or not math.isfinite(vendor) or vendor <= 0 or int(vendor) != vendor:
                continue
            vendor_copper = int(vendor)
            if self._item_reserved_by_deployment(item, qty, vendor_copper, row):
                continue
            book = self.book(item)
            if not book or type(book.get("ts")) is not int:
                continue
            current_ev = self._vendor_dominated_book(book, qty, vendor_copper)
            if not current_ev:
                continue
            prior_rows = self.db.execute(
                """SELECT ts, payload FROM depth
                    WHERE house=? AND item=? AND complete=1
                      AND ts BETWEEN ? AND ? AND observed_at<=?
                    ORDER BY ts DESC LIMIT 5""",
                (self.cfg["house"], item, self.now - HOUR, book["ts"] - 60, self.now),
            )
            prior = None
            prior_ts = None
            for row_ts, raw in prior_rows:
                try:
                    parsed = json.loads(raw)
                except ValueError:
                    continue
                if isinstance(parsed, dict) and not parsed.get("variant"):
                    prior = parsed
                    prior_ts = parsed.get("ts") if type(parsed.get("ts")) is int else row_ts
                    break
            if not prior or type(prior_ts) is not int or not self.now - HOUR <= prior_ts <= book["ts"] - 60:
                continue
            prior_ev = self._vendor_dominated_book(prior, qty, vendor_copper)
            if not prior_ev:
                continue
            recheck_by = min(book["ts"], self.bag["observed_at"], self.report_ts) + self.max_age
            if recheck_by <= self.now:
                continue
            stack = info["stack"]
            slots_freed = math.ceil(qty / int(stack)) if type(stack) is int and stack > 0 else None
            min_deposit = unit_deposit(vendor_copper, min(DURATIONS), self.cfg)
            name = self._item_name(item, persisted={"name": row.get("name") or info["name"]})
            fields = {
                "item": item,
                "name": name,
                "strategy": OWNED_VENDOR_EXIT,
                "exit_route": "vendor",
                "reserved_quantity": 0,
                "minimum_unit_vendor_copper": vendor_copper,
                "book_observed_at": book["ts"],
                "prior_book_observed_at": prior_ts,
                "bags_observed_at": self.bag["observed_at"],
                "competing_ask_copper": current_ev["floor_price"],
                "competing_quantity_at_or_below_vendor": current_ev["under_vendor_qty"],
                "auction_net_unit_copper": current_ev["floor_net"],
                "minimum_auction_deposit_copper": min_deposit,
                "recheck_by": recheck_by,
            }
            if slots_freed is not None:
                fields["estimated_bag_slots_freed"] = slots_freed
            slot_note = f" Frees ~{slots_freed} bag slots." if slots_freed else ""
            reason = (
                f"Two completed books put competing auction net ({current_ev['floor_net']}c before "
                f"{min_deposit}c+ deposit) at or below the guaranteed {vendor_copper}c vendor payout "
                f"with no reserved craft or profitable AH exit.{slot_note}"
            )
            score = (qty * vendor_copper, slots_freed or 0, -item)
            if best is None or score > best[0]:
                best = (score, fields, qty, reason)
        if best is None:
            return None
        _, fields, qty, reason = best
        if blockers:
            self.receipt_candidates.append((
                (qty * fields["minimum_unit_vendor_copper"]) / 60.0,
                {"kind": "prepare_vendor", "item": fields["item"], "name": fields["name"]},
            ))
            return None
        return self._vendor_exit_task(fields, qty, reason)

    def _after_scan_report(self, *, allow_unsynced_receivables=False):
        if not self.depth_pass or not self.report_ts or not self.report:
            return None
        from .craft_batch import _reprice_scanned_openings
        return _reprice_scanned_openings(
            self.db, self.cfg, self.report, self.report_ts,
            self.depth_pass, self.now, self.balance,
            allow_unsynced_receivables=allow_unsynced_receivables,
        )

    def _partial_craft_quote(self, trade, ticket, purchases, max_cash):
        """Largest affordable partial craft lot (1..craft_batches-1) within max_cash."""
        batches = ticket.get("craft_batches") or 0
        if max_cash <= 0 or batches <= 1:
            return None
        output = trade["output"]
        owned_output = ticket.get("owned_output_units") or 0
        prior_batches = trade.get("batches") or batches
        op_reserve_full = _number(trade.get("operational_reserve"))
        inputs = trade.get("inputs") or {}
        prices = trade.get("input_prices") or {}
        by_item_purchase = {p["item"]: p for p in purchases}
        reserved_by_item = {
            row["item"]: row.get("reserve_from_bags", 0)
            for row in (ticket.get("ingredients") or [])
        }
        min_profit = float(self.cfg.get("min_profit_gold", 0)) * 10000

        def quote_for(k):
            target_qty = owned_output + k * output
            deposit = math.ceil(target_qty * trade["deposit"] / output)
            total_batches = (owned_output + output - 1) // output + k
            fraction = total_batches / prior_batches if prior_batches > 0 else 1.0
            op_reserve = op_reserve_full * fraction
            input_cash = 0
            net_buy_units = 0
            for raw_item, per_batch in inputs.items():
                item_id = int(raw_item)
                owned = reserved_by_item.get(item_id, 0)
                need = max(0, k * per_batch - owned)
                if need <= 0:
                    continue
                net_buy_units += need
                purchase = by_item_purchase.get(item_id)
                if purchase and purchase.get("quantity", 0) > 0:
                    unit_cap = purchase.get("maximum_unit_price_copper")
                    if unit_cap is None:
                        unit_cap = purchase["maximum_total_cost_copper"] / purchase["quantity"]
                    leg_cost = min(purchase["maximum_total_cost_copper"], math.ceil(need * unit_cap))
                else:
                    leg_cost = math.ceil(need * _number(prices.get(item_id, prices.get(str(item_id)))))
                input_cash += leg_cost
            total_due = input_cash + deposit + op_reserve
            return total_due, input_cash, deposit, op_reserve, net_buy_units

        low, high = 0, batches - 1
        while low < high:
            mid = (low + high + 1) // 2
            if quote_for(mid)[0] <= max_cash:
                low = mid
            else:
                high = mid - 1
        if low <= 0:
            return None
        partial_value = conservative_craft_value(trade, low * output, ticket["target_output_units"])
        if partial_value <= 0 or partial_value < min_profit:
            return None
        total_due, input_cash, deposit, op_reserve, net_buy_units = quote_for(low)
        return {
            "batches": low,
            "value": partial_value,
            "cash_due": total_due,
            "input_cash": input_cash,
            "deposit": deposit,
            "op_reserve": op_reserve,
            "net_buy_units": net_buy_units,
        }

    def add_craft_claims(self, *, report=None, after_scan=None, vendor_only=False):
        source_report = self.report if report is None else report
        contract = source_report.get("execution_contract") or {}
        plan_by_key = self.plan if report is None else {row["key"]: row for row in source_report.get("plan", [])}
        report_cfg = source_report.get("config") or {}
        if ((contract.get("schema"), contract.get("report_ts"), contract.get("character"), contract.get("house"))
                != (CRAFT_SCHEMA, self.report_ts, self.character, self.cfg["house"])
                or contract.get("status") != "CHECK_REQUIRED" or self.bag["status"] != "VERIFIED"
                or contract.get("inventory_fingerprint") != self.bag.get("fingerprint")
                or contract.get("inventory_observed_at") != self.bag.get("observed_at")):
            return
        claimed = claimed_craft_ticket_keys(self.db, self.character, self.cfg["house"], self.report_ts)
        from .live import continuous_live_target

        report_expiry = source_report.get("opening_quote_expires_at", self.report_ts + self.max_age)
        bag_expiry = self.bag["observed_at"] + self.max_age
        usable_cash = self.unreserved_cash(report_cfg=report_cfg)

        for ticket in contract.get("tickets", []):
            key = ticket["ticket_key"]
            trade = plan_by_key.get(key)
            batches = ticket.get("craft_batches") or 0
            if ticket["status"] != "CHECK_REQUIRED" or key in claimed or not trade or not batches:
                continue
            item = ticket["item"]
            if trade_uses_protected_item(trade, self.quest_protected) or item in self.reserved_sale_items or any(
                row["item"] in self.reserved_sale_items for row in ticket.get("ingredients") or []
            ):
                continue
            book = self.book(item)
            ask = _competing_ask(book)
            purchases = ticket.get("purchases") or []
            vendor_purchases = [p for p in purchases if p["source"] == "npc_vendor"]
            if vendor_only and not vendor_purchases:
                continue
            if report is None and self.depth_pass and vendor_purchases:
                continue
            if not ask or continuous_live_target(trade, ask) < ticket["target_copper"]:
                continue
            bought = {p["item"]: p["quantity"] for p in purchases if p.get("quantity", 0) > 0}
            if bought:
                slot_check = checkout_slot_envelope(
                    bought,
                    [item] if ticket.get("craft_output_units", 0) > 0 else [],
                    _item_stacks(self.db, bought),
                    self.bag.get("ordinary_bag_capacity"),
                )
                if slot_check is not None and not slot_check["fits"]:
                    continue
            value = conservative_craft_value(trade, ticket["craft_output_units"], ticket["target_output_units"])
            if value <= 0:
                continue
            ah_purchases = [p for p in purchases if p["source"] == "auction_house"]
            merchants = sorted({
                p["merchant"].strip() for p in vendor_purchases
                if isinstance(p.get("merchant"), str) and p["merchant"].strip()
            })
            if vendor_purchases and (len(merchants) != 1 or any(
                not isinstance(p.get("merchant"), str) or not p["merchant"].strip()
                for p in vendor_purchases
            )):
                continue
            recipe = trade.get("recipe") or key.rpartition(":")[2]
            workflow = self.craft_workflow(item, recipe, "auction_house" if ah_purchases else self.station)
            craft_at = workflow["station"]
            destination = None if merchants else "auction_house" if ah_purchases else craft_at
            output_expiry = book["ts"] + self.max_age
            if after_scan is not None:
                output_expiry = min(output_expiry, self.depth_pass["finishedAt"] + self.max_age)
            if purchases:
                checkout_seconds = 30 + 25 * len(purchases) + _travel(
                    self.station, "auction_house" if ah_purchases else None
                )
                checkout_by = self.now + checkout_seconds
                market_quotes = [(item, ticket["name"], output_expiry)]
                market_quotes.extend((p["item"], p["name"], p.get("quote_valid_until", 0))
                                     for p in ah_purchases)
                renew = [{"item": item_id, "name": name} for item_id, name, expiry in market_quotes
                         if expiry <= checkout_by]
                if renew:
                    self.checkout_refreshes.append((value, _market_refresh(
                        "Refresh the quotes that would expire during checkout.", renew, ticket_keys=[key],
                    )))
                    continue
                if min(report_expiry, bag_expiry) <= checkout_by:
                    if bag_expiry <= report_expiry:
                        refresh = _task("refresh_bags", None, "Refresh bags before the checkout window expires.",
                                        checks=["Capture current bags, save addon state, and run ./wowq collect."])
                    else:
                        refresh = _task("refresh_report", None, "Reprice before the report window expires.",
                                        command_argv=["./wowq", "report"])
                    self.checkout_refreshes.append((value, refresh))
                    continue
                if any(p.get("quote_valid_until", 0) <= checkout_by for p in purchases):
                    continue
            quote_expiries = [report_expiry, bag_expiry, output_expiry]
            quote_expiries.extend(p["quote_valid_until"] for p in purchases if "quote_valid_until" in p)
            quote_expiry = min(quote_expiries)
            cast_seconds, work_seconds, craft_service = self.craft_timing(
                item, recipe, batches, trade.get("minutes"),
            )
            cash_due = (ticket["new_input_cash_copper"] + ticket["post_deposit_copper"]
                        + _number(trade.get("operational_reserve")))
            if merchants and self.vendor_at != merchants[0]:
                if cash_due > usable_cash:
                    if cash_due <= usable_cash + self.collectible_cash:
                        effort = craft_service + 30 + 25 * len(purchases)
                        self.add_funding_candidate(
                            {"kind": "prepare_vendor", "item": item, "name": ticket["name"],
                             "ticket_key": key, "station": "auction_house"},
                            value, effort, math.ceil(cash_due - usable_cash),
                        )
                    partial = self._partial_craft_quote(trade, ticket, purchases, usable_cash)
                    if partial is None:
                        continue
                    batches = partial["batches"]
                    value = partial["value"]
                    cash_due = partial["cash_due"]
                    cast_seconds, work_seconds, craft_service = self.craft_timing(
                        item, recipe, batches, trade.get("minutes"),
                    )
                    est_net_buy = partial["net_buy_units"]
                    max_input_cash = partial["input_cash"]
                    post_dep = partial["deposit"]
                    is_partial = True
                else:
                    est_net_buy = sum(p["quantity"] for p in purchases)
                    max_input_cash = ticket["new_input_cash_copper"]
                    post_dep = ticket["post_deposit_copper"]
                    is_partial = False
                if cash_due <= usable_cash:
                    if self.balance["blocking_reasons"]:
                        effort = craft_service + 30 + 25 * len(purchases)
                        self.receipt_candidates.append((
                            value / max(1.0, effort),
                            {"kind": "prepare_vendor", "item": item, "name": ticket["name"], "ticket_keys": [key]},
                        ))
                    else:
                        depart_by = None
                        if merchants[0] == "Thurman Mullby" and self.station in {"auction_house", "mailbox"}:
                            travel_seconds = _thurman_approach_seconds(self.station)
                            depart_by = min(report_expiry, bag_expiry, *(until for _, _, until in market_quotes))
                            depart_by -= travel_seconds + checkout_seconds
                            if depart_by <= self.now:
                                if report_expiry <= self.now + travel_seconds + checkout_seconds:
                                    refresh = _task(
                                        "refresh_report", None, "Refresh the decision report before departing for the merchant.",
                                        command_argv=["./wowq", "report"],
                                    )
                                else:
                                    refresh = _market_refresh(
                                        "Refresh the market and bag evidence before departing for the merchant.",
                                        [{"item": market, "name": name} for market, name, _ in market_quotes],
                                        capture_bags=True, ticket_keys=[key],
                                    )
                                self.vendor_preparations.append((value, refresh))
                                continue
                        prep = _task(
                            "prepare_vendor", None, "Open the merchant window before starting a timed craft claim.",
                            item=item, name=ticket["name"], ticket_key=key, merchant=merchants[0],
                            batches=batches, estimated_net_buy_units=est_net_buy,
                            maximum_new_input_cash_copper=max_input_cash,
                            post_deposit_copper=post_dep,
                            target_copper=ticket["target_copper"],
                            recheck_by=quote_expiry,
                            checks=["Move into range and verify the named merchant window and input quote in game.",
                                    "While the window is open, request the next task with --vendor-at and this merchant name."],
                        )
                        if is_partial:
                            prep["partial_batches"] = batches
                            prep["modeled_batches"] = ticket["craft_batches"]
                        elif ticket.get("quoted_new_input_cash_copper") is not None:
                            prep["quoted_new_input_cash_copper"] = ticket["quoted_new_input_cash_copper"]
                        if ticket.get("listing_hours") is not None:
                            prep["listing_hours"] = ticket["listing_hours"]
                        if after_scan is not None:
                            prep["after_scan"] = after_scan
                        if depart_by is not None:
                            prep["merchant_depart_by"] = depart_by
                        self.vendor_preparations.append((value, prep))
                continue
            checks = ["Obtain a CLAIMED response before acting. Use its exact net quantities and purchase ceilings.",
                      "Check the live output price before crafting."]
            if workflow["list_while_crafting"]:
                checks.extend(self.craft_and_list_checks)
            checks.append("Reconcile after completion or abort, then release the claim.")
            command = ["./wowq", "craft-claim", "--report-ts", str(self.report_ts), "--ticket", key]
            if after_scan is not None:
                command.extend(("--after-scan", str(after_scan)))
            task = _task(
                "claim_craft", destination, "The inventory-netted opening craft passes the report checks.",
                item=item, name=ticket["name"], ticket_key=key, batches=batches,
                book_observed_at=book["ts"],
                command_argv=command,
                estimated_net_buy_units=sum(p["quantity"] for p in purchases), recipe=str(recipe),
                craft_workflow=workflow,
                craft_cast_time_seconds=round(cast_seconds, 4),
                craft_work_seconds=round(work_seconds, 4),
                target_copper=ticket["target_copper"],
                maximum_new_input_cash_copper=ticket["new_input_cash_copper"],
                post_deposit_copper=ticket["post_deposit_copper"],
                recheck_by=quote_expiry,
                checks=checks,
            )
            if ticket.get("quoted_new_input_cash_copper") is not None:
                task["quoted_new_input_cash_copper"] = ticket["quoted_new_input_cash_copper"]
            if ticket.get("listing_hours") is not None:
                task["listing_hours"] = ticket["listing_hours"]
            if after_scan is not None:
                task["after_scan"] = after_scan
            ex_ante = extract_ex_ante_estimates(trade, craft_batches=batches)
            if ex_ante is not None:
                task["forecast_assumptions"] = ex_ante
            service = self.craft_and_post_seconds(workflow, craft_service, destination or self.station)
            checkout = 25 * len(purchases)
            if ah_purchases:
                checkout += 30 + _travel("auction_house", "mailbox") + _travel("mailbox", "auction_house")
            self.rank(task, value, service + checkout, cash_due=cash_due, usable_cash=usable_cash)
            if cash_due > usable_cash:
                # Even if we cannot fund the full lot right now, rank the largest
                # affordable partial lot so we still take the most profitable trade
                # with our available cash (competing directly against mailbox pickup).
                partial = self._partial_craft_quote(trade, ticket, purchases, usable_cash)
                if partial is not None:
                    p_batches = partial["batches"]
                    p_cast, p_work, p_craft_service = self.craft_timing(
                        item, recipe, p_batches, trade.get("minutes"),
                    )
                    p_service = self.craft_and_post_seconds(workflow, p_craft_service, destination or self.station)
                    p_command = [*command, "--max-batches", str(p_batches)]
                    p_task = _task(
                        "claim_craft", destination,
                        "Partial opening craft sized to available cash while preserving the highest-profit trade.",
                        item=item, name=ticket["name"], ticket_key=key, batches=p_batches,
                        partial_batches=p_batches, modeled_batches=batches,
                        book_observed_at=book["ts"],
                        command_argv=p_command,
                        estimated_net_buy_units=partial["net_buy_units"], recipe=str(recipe),
                        craft_workflow=workflow,
                        craft_cast_time_seconds=round(p_cast, 4),
                        craft_work_seconds=round(p_work, 4),
                        target_copper=ticket["target_copper"],
                        maximum_new_input_cash_copper=partial["input_cash"],
                        post_deposit_copper=partial["deposit"],
                        recheck_by=quote_expiry,
                        checks=checks,
                    )
                    if ticket.get("listing_hours") is not None:
                        p_task["listing_hours"] = ticket["listing_hours"]
                    if after_scan is not None:
                        p_task["after_scan"] = after_scan
                    p_ex_ante = extract_ex_ante_estimates(trade, craft_batches=p_batches)
                    if p_ex_ante is not None:
                        p_task["forecast_assumptions"] = p_ex_ante
                    self.rank(p_task, partial["value"], p_service + checkout,
                              cash_due=partial["cash_due"], usable_cash=usable_cash)
                if cash_due > usable_cash + self.collectible_cash and self.collectible_cash > 0:
                    mail_partial = self._partial_craft_quote(
                        trade, ticket, purchases, usable_cash + self.collectible_cash,
                    )
                    if mail_partial is not None and (partial is None or mail_partial["batches"] > partial["batches"]):
                        m_batches = mail_partial["batches"]
                        _, _, m_craft_service = self.craft_timing(
                            item, recipe, m_batches, trade.get("minutes"),
                        )
                        m_service = self.craft_and_post_seconds(workflow, m_craft_service, destination or self.station)
                        self.add_funding_candidate(
                            {"kind": "claim_craft", "item": item, "name": ticket["name"],
                             "ticket_key": key, "station": destination or "auction_house",
                             "partial_batches": m_batches},
                            mail_partial["value"], m_service + checkout,
                            math.ceil(mail_partial["cash_due"] - usable_cash),
                        )

    def craft_batch_task(self, after_scan=None, *, allow_unsynced_receivables=False):
        if after_scan is None and sum(
            row["status"] == "CHECK_REQUIRED" and all(p["source"] == "auction_house" for p in row.get("purchases") or [])
            for row in self.contract.get("tickets", [])
        ) < 2:
            return None
        from .craft_batch import preview_craft_batch

        preview = preview_craft_batch(self.db, self.cfg, self.report_ts, self.now,
                                      minimum_seconds=math.ceil(30 + _travel(self.station, "auction_house")),
                                      after_scan=after_scan,
                                      allow_unsynced_receivables=allow_unsynced_receivables)
        if preview["status"] != "CHECK_REQUIRED" or any(
            row["item"] in self.reserved_sale_items for row in [*preview["orders"], *preview["purchases"]]
        ):
            return None
        ticket_keys = preview["ticket_keys"]
        command = ["./wowq", "craft-batch-claim", "--report-ts", str(self.report_ts)]
        if after_scan is not None:
            command.extend(("--after-scan", str(after_scan)))
        for key in ticket_keys:
            command.extend(("--ticket", key))
        buys = preview["purchases"]
        orders = []
        for order in preview["orders"]:
            key = order["ticket_key"]
            trade = self.plan.get(key)
            recipe = (trade or {}).get("recipe") or key.rpartition(":")[2]
            workflow = self.craft_workflow(order["item"], recipe, "auction_house")
            cast_seconds, work_seconds, craft_service = self.craft_timing(
                order["item"], recipe, _number(order.get("craft_batches")), (trade or {}).get("minutes"),
            )
            service = self.craft_and_post_seconds(workflow, craft_service, "auction_house")
            orders.append({
                **order,
                "recipe": str(recipe),
                "craft_workflow": workflow,
                "craft_cast_time_seconds": round(cast_seconds, 4),
                "craft_work_seconds": round(work_seconds, 4),
                "craft_and_post_service_seconds": service,
                "priority_copper_per_service_minute": round(
                    60 * order["conservative_craft_value_copper"] / service, 6,
                ),
            })
        orders.sort(key=lambda order: order["priority_copper_per_service_minute"], reverse=True)
        total_craft_work_seconds = 0.
        for order in orders:
            order["craft_queue_ahead_seconds"] = round(total_craft_work_seconds, 4)
            total_craft_work_seconds += order["craft_work_seconds"]
        checks = [
            "Run the claim command and use the exact sizes in its receipt.",
            "Use one craft queue in the listed order. Check each live output price before crafting or posting.",
        ]
        if buys:
            checks[1:1] = [
                "At the Auction House, verify the full shopping list and each ask segment before buying.",
                "Confirm each receipt and stop on a breached cap or partial fill.",
                "Collect the purchased items in one mailbox visit.",
            ]
        if any(order["craft_workflow"]["list_while_crafting"] for order in orders):
            checks.append("Use the following workflow for orders marked list_while_crafting.")
            checks.extend(self.craft_and_list_checks)
        checks.append("Save reconciled bags and wallet and release the claim after completion or abort.")
        return _task(
            "claim_craft_batch", "auction_house",
            "Buy the combined net ingredients for the checked craft tickets." if buys
            else "Use the verified materials already in bags for the checked crafts.",
            ticket_keys=ticket_keys, orders=orders, item=orders[0]["item"], name=orders[0]["name"],
            shopping_list=buys, command_argv=command,
            quoted_new_input_cash_copper=preview["quoted_new_input_cash_copper"],
            maximum_new_input_cash_copper=preview["new_input_cash_copper"],
            post_deposit_copper=preview["post_deposit_copper"],
            recheck_by=preview["purchase_cap_valid_until"],
            craft_work_seconds=round(total_craft_work_seconds, 4),
            **({"bag_capacity": preview["bag_capacity"]} if preview.get("bag_capacity") else {}),
            checks=checks,
        )

    def rank_craft_batch(self, task):
        orders = task["orders"]
        value = sum(order["conservative_craft_value_copper"] for order in orders)
        seconds = 30 + sum(order["craft_and_post_service_seconds"] for order in orders)
        buys = task["shopping_list"]
        if buys:
            seconds += (25 * len(buys) + 30 + _travel("auction_house", "mailbox")
                        + _travel("mailbox", "auction_house"))
        self.rank(
            task, value, seconds,
            cash_due=task["maximum_new_input_cash_copper"] + task["post_deposit_copper"],
            usable_cash=self.balance["cash"],
        )

    def add_market_flips(self):
        if self.bag["status"] != "VERIFIED" or self.bag["observed_at"] > self.report_ts:
            return
        if (self.balance["cash"] != (self.report.get("balance_sheet") or {}).get("cash")
                or self.balance.get("auction_at", 0) > self.report_ts):
            return
        for trade in self.plan.values():
            if (trade["strategy"] != "flip" or trade.get("execution_status") != "READY"
                    or trade["item"] in self.reserved_sale_items):
                continue
            cash_due = _number(trade.get("cash_required_with_relist_reserve"), math.inf)
            checked = self.checked_flip(trade)
            if not checked or not math.isfinite(cash_due):
                continue
            current, quote = checked
            item = trade["item"]
            self.rank(_task(
                "review_market_flip", "auction_house", "A funded flip still passes the current execution checks.",
                item=item, name=trade["name"], quantity=trade["quantity"], ticket_key=trade["key"],
                maximum_buy_cash_copper=math.ceil(quote[0]), maximum_unit_buy_copper=quote[1],
                target_copper=current["target"], listing_hours=current["listing_hours"],
                book_observed_at=self.book(item)["ts"],
                checks=["Confirm the exact buy tier, resale book and deposit immediately before spending.",
                        "Capture the fill, bags and wallet before requesting another task."],
            ), min(_number(trade.get("expected_pnl")), _number(current.get("expected_pnl"))), 90,
                cash_due=cash_due, usable_cash=self.unreserved_cash())

    def checked_flip(self, trade):
        from .live import ticket_checks

        item = trade["item"]
        book = self.book(item)
        quote = book_cost(book, trade["quantity"]) if book else None
        if not quote:
            return None
        current = deepcopy(trade)
        for key in ("inputs", "input_prices", "input_caps"):
            current[key] = {int(i): value for i, value in current[key].items()}
        ticket_checks(self.db, self.cfg, [current], self.now, self.report.get("feed_ts") or 0,
                      [], list(self.inventory.values()))
        if current["execution_status"] != "READY" or current["target"] < trade["target"]:
            return None
        cap = math.floor(trade["quantity"] * current["input_prices"][item])
        if math.ceil(quote[0]) > cap:
            return None
        return current, quote

    def check_after_mail(self):
        """Estimate what current cash plus deliverable proceeds would unlock."""
        if not self.collectible_cash or self.bag["status"] != "VERIFIED":
            return
        from .live import continuous_live_target

        conditional = self.report.get("after_mail") or {}
        allowed = {
            "hypothetical cash after collection",
            "collect mail, refresh bags and wallet, and regenerate the craft contract",
            RECEIVABLES_OUT_OF_SYNC,
        }
        usable = self.unreserved_cash()
        for trade in conditional.get("plan", []):
            if trade_uses_protected_item(trade, self.quest_protected) or trade["item"] in self.reserved_sale_items:
                continue
            value = _number(trade.get("expected_pnl"))
            if value <= 0 or set(trade.get("blockers") or []) - allowed:
                continue
            item = trade["item"]
            if trade["strategy"] == "craft":
                ask = _competing_ask(self.book(item))
                if not ask or continuous_live_target(trade, ask) < trade["target"]:
                    continue
                stock = reconcile_ingredient_stock([trade], self.bag, locked_units=self.contract.get("locked_units"))
                if stock["status"] != "READY":
                    continue
                lot, = stock["tickets"]
                if not lot["craft_batches"]:
                    continue
                names = {int(key): name for key, name in (trade.get("input_names") or {}).items()}
                purchases, blockers = _price_purchases(self.db, self.cfg, trade, lot, names, self.now)
                if blockers:
                    continue
                quantity = lot["craft_output_units"] + lot["owned_output_units"]
                deposit = math.ceil(quantity * trade["deposit"] / trade["output"])
                cash_due = sum(row["maximum_total_cost_copper"] for row in purchases) + deposit
                cash_due += _number(trade.get("operational_reserve"))
                recipe = trade.get("recipe") or str(trade.get("key") or "").rpartition(":")[2]
                _, _, craft_service = self.craft_timing(item, recipe, lot["craft_batches"], trade.get("minutes"))
                effort = craft_service + 30 + 25 * len(purchases)
                value *= lot["craft_output_units"] / trade["quantity"]
            elif trade["strategy"] == "flip":
                cash_due = _number(trade.get("cash_required_with_relist_reserve"), math.inf)
                if not usable < cash_due <= usable + self.collectible_cash or not self.checked_flip(trade):
                    continue
                effort = 90
            else:
                continue
            self.add_funding_candidate(
                {"kind": "reprice_after_mail", "item": item, "name": trade["name"],
                 "ticket_key": trade["key"], "station": "auction_house"},
                value, effort, math.ceil(cash_due - usable),
            )

    def craft_capture_inputs(self, ticket, trade):
        vendors = (trade.get("forecast") or {}).get("vendor_input_sources") or {}
        ingredients = ticket.get("ingredients") or []
        if ingredients:
            return [(row["item"], row["name"]) for row in ingredients if row["net_buy_quantity"] > 0
                    and str(row["item"]) not in vendors]
        if self.bag["status"] != "VERIFIED":
            return []
        names = trade.get("input_names") or {}
        batches = trade.get("batches") or 0
        return [(int(item), names.get(item, str(item))) for item, units in trade.get("inputs", {}).items()
                if item not in vendors and units * batches > self.quantities.get(int(item), 0)]

    def deployment_capture_bundles(self, *, include_attempted=False):
        """Order coherent evidence sets for proposed deployments."""
        wallet = max(0, self.unreserved_cash()) + self.collectible_cash
        tickets = {row["ticket_key"]: row for row in self.contract.get("tickets", [])}
        scan = self.capture.get("depthScan") or {}
        attempted = set()
        if (self.report_ts is not None
                and scan.get("character") == self.character.split("-", 1)[0]
                and scan.get("house") == self.cfg["house"]
                and self.report_ts <= _number(scan.get("startedAt")) <= _number(scan.get("finishedAt")) <= self.now):
            entries = scan.get("items") or []
            attempted = set(entries.values() if isinstance(entries, dict) else entries)
        ranked = []
        for key, trade in self.plan.items():
            value = _number(trade.get("expected_pnl"))
            if value <= 0:
                continue
            ticket = tickets.get(key)
            if trade["strategy"] == "craft" and ticket:
                if ticket.get("owned_output_units") and ticket.get("craft_batches") == 0:
                    continue
                inputs = self.craft_capture_inputs(ticket, trade)
                prices = trade.get("input_prices") or {}
                ingredients = ticket.get("ingredients") or []
                if ingredients:
                    net_cost = sum(row["net_buy_quantity"] * _number(prices.get(str(row["item"])))
                                   for row in ingredients)
                else:
                    net_cost = _number(trade.get("cash_required"))
                capital = _number(ticket.get("new_input_cash_copper"), net_cost)
                capital += _number(ticket.get("post_deposit_copper"))
                batches = _number(ticket.get("craft_batches"), _number(trade.get("batches")))
                recipe = trade.get("recipe") or key.rpartition(":")[2]
                workflow = self.craft_workflow(ticket["item"], recipe, "auction_house")
                _, _, craft_service = self.craft_timing(ticket["item"], recipe, batches, trade.get("minutes"))
                service = self.craft_and_post_seconds(workflow, craft_service, "auction_house")
                markets = [(ticket["item"], ticket["name"]), *inputs]
            elif trade["strategy"] == "flip":
                capital = _number(trade.get("cash_required"))
                service = 90
                markets = [(trade["item"], trade["name"])]
            else:
                continue
            markets = list(dict(markets).items())
            books = {item: self.book(item) for item, _ in markets}
            already_checked = ticket and ticket["status"] == "CHECK_REQUIRED"
            missing = [(item, name) for item, name in markets if not books[item]]
            if already_checked or missing or any(book and book["ts"] > self.report_ts for book in books.values()):
                reprice_window = min(self.max_age // 2, REPORT_BUILD_SECONDS + MARKET_CAPTURE_SECONDS * len(markets))
                missing = [(item, name) for item, name in markets
                           if not books[item] or books[item]["ts"] + self.max_age <= self.now + reprice_window]
            if missing and not already_checked and not include_attempted and {item for item, _ in markets} <= attempted:
                continue
            work_seconds = service + MARKET_CAPTURE_SECONDS * len(missing)
            ranked.append((value / work_seconds, min(max(0, capital), wallet) / work_seconds,
                           key, markets, missing))
        return sorted(ranked, key=lambda row: (tickets.get(row[2], {}).get("status") == "CHECK_REQUIRED",
                                               *row[:2]), reverse=True)

    def complete_missed_checked_markets(self):
        """Recover approved tickets omitted by a narrower market pass."""
        if not self.depth_pass or self.report_ts is None or self.balance["blocking_reasons"]:
            return None
        attempted = self.depth_pass.get("items") or []
        attempted = set(attempted.values() if isinstance(attempted, dict) else attempted)
        checked = {
            row["ticket_key"] for row in self.contract.get("tickets", [])
            if row["status"] == "CHECK_REQUIRED"
        } - claimed_craft_ticket_keys(self.db, self.character, self.cfg["house"], self.report_ts)
        missing, ticket_keys = {}, []
        for _, _, key, _, needed in self.deployment_capture_bundles():
            if key not in checked or not needed or any(item in attempted for item, _ in needed):
                continue
            missing.update(needed)
            ticket_keys.append(key)
        if not missing:
            return None
        return _market_refresh(
            "Complete the price check for approved trades omitted from the last pass.",
            [{"item": item, "name": name} for item, name in missing.items()],
            capture_bags=self.bag["status"] != "VERIFIED", ticket_keys=ticket_keys,
        )

    def craft_readiness(self):
        """Show current missing-market evidence alongside the report status."""
        results = []
        repriced_tickets = {
            row["ticket_key"]: row
            for row in ((self.repriced_report or {}).get("execution_contract") or {}).get("tickets", [])
        }
        for ticket in self.contract.get("tickets", []):
            trade = self.plan.get(ticket["ticket_key"])
            if not trade:
                continue
            inputs = self.craft_capture_inputs(ticket, trade)
            markets = [(ticket["item"], ticket["name"]), *inputs]
            missing = [{"item": item, "name": name} for item, name in dict(markets).items() if not self.book(item)]
            quantities = {row["item"]: row["net_buy_quantity"] for row in ticket.get("ingredients") or []}
            ceilings = trade.get("input_prices") or {}
            input_failures = []
            for item, name in inputs:
                book = self.book(item)
                need = quantities.get(item)
                cap = ceilings.get(str(item), ceilings.get(item))
                if not book or not need or cap is None:
                    continue
                quote = book_cost(book, need)
                if not quote or quote[1] > math.floor(cap):
                    input_failures.append({"item": item, "name": name, "quantity": need,
                                           "maximum_unit_price_copper": math.floor(cap),
                                           "quoted_worst_unit_price_copper": quote[1] if quote else None})
            entry = {"name": ticket["name"], "report_status": ticket["status"],
                     "missing_live_books": missing, "live_input_failures": input_failures,
                     "report_blockers": ticket.get("blockers", [])}
            live_ticket = repriced_tickets.get(ticket["ticket_key"])
            if live_ticket is not None:
                entry["live_status"] = live_ticket["status"]
                entry["live_blockers"] = live_ticket.get("blockers", [])
                if live_ticket.get("target_copper") is not None:
                    entry["live_target_copper"] = live_ticket["target_copper"]
            results.append(entry)
        return results

    def idle_market_refresh(self, markets, available_seconds):
        """Fill the idle window with a short scan of the least recent relevant books."""
        capacity = available_seconds // MARKET_CAPTURE_SECONDS
        if capacity <= 0:
            return None
        for lot in self.skillup_sales:
            if lot["remaining_units"] and lot["target_at"] > self.now:
                markets.setdefault(lot["item"], lot["name"])
        for _, _, _, bundle, _ in self.deployment_capture_bundles(include_attempted=True):
            for item, name in bundle:
                markets.setdefault(item, name)
        cutoff = self.now - IDLE_BOOK_RESCAN_SECONDS
        due = []
        for item, name in markets.items():
            if type(item) is int and item > 0 and item not in self.quest_protected:
                observed_at = (self.book(item) or {}).get("ts", 0)
                if observed_at <= cutoff:
                    due.append((observed_at, item, name))
        if not due:
            return None
        attempted = self.recent_scan_attempts()
        due.sort(key=lambda row: row[0])
        batch = [{"item": item, "name": name} for _, item, name in due if item not in attempted][:capacity]
        if batch:
            return _market_refresh("Scan the oldest available books for held inventory and selected trades.",
                                   batch, scan_purpose="idle")
        return None

    def recent_scan_attempts(self):
        # A failed search may leave no book. Read persisted attempt receipts
        # so a subsequent scan of another item cannot erase its cooldown.
        cutoff = self.now - IDLE_BOOK_RESCAN_SECONDS
        recent = self.db.execute(
            """SELECT json_extract(payload, '$.depthScan') FROM personal_history
               WHERE source='capture' AND observed_at>? AND observed_at<=?""",
            (cutoff, self.now),
        )
        scans = [self.capture.get("depthScan") or {}]
        scans.extend(json.loads(entry) for (entry,) in recent if entry)
        attempted = set()
        for scan in scans:
            if (not isinstance(scan, dict) or scan.get("house") != self.cfg["house"]
                    or scan.get("character") != self.character.split("-", 1)[0]
                    or not cutoff < _number(scan.get("finishedAt")) <= self.now):
                continue
            entries = scan.get("items") or []
            attempted.update(entries.values() if isinstance(entries, dict) else entries)

        return attempted

    def refresh_expired_forecast(self):
        feed_ts = self.report.get("feed_ts")
        if type(feed_ts) is not int or feed_ts <= 0 or self.report_ts is None:
            return None
        max_feed_age = int(self.cfg["max_feed_age_hours"] * 3600)
        if self.now < min(feed_ts, self.report_ts) + max_feed_age:
            return None
        newer_overview = self.db.execute(
            """SELECT 1 FROM history_points
               WHERE provider=? AND region=? AND house=? AND ts>? AND ts<=?
                 AND observed_at>? AND observed_at<=? LIMIT 1""",
            (BOOK, self.cfg.get("region", "us"), self.cfg["house"],
             max(feed_ts, self.now - max_feed_age), self.now, self.report_ts, self.now),
        ).fetchone()
        if not newer_overview or self.ensure_mailbox_state()["mail_due"]:
            return None
        return _task("refresh_report", None, "The forecast feed expired and a newer market overview is saved.",
                     command_argv=["./wowq", "report"])

    def collect_evidence(self):
        if not self.report:
            return _task("refresh_report", None, "Build a decision from the latest collected account and market data.",
                         command_argv=["./wowq", "report"])
        missing_books = []
        seen = {}
        watch_items = []

        def needs_books(items, reason):
            bundle = []
            for item, name in items:
                if not item or item in seen:
                    continue
                seen[item] = name
                book = self.book(item)
                if book:
                    watch_items.append({"item": item, "name": name, "book_observed_at": book["ts"],
                                        "refresh_at": book["ts"] + self.max_age + 1})
                else:
                    bundle.append({"item": item, "name": name})
            if bundle:
                missing_books.append((reason, bundle))

        finished = self.reviews.get("finished_stock", [])
        # Capture unlisted, owned stock first. It can go straight to market
        # after pricing. A new craft needs a separate set of executable quotes.
        held_output = {
            ticket["item"] for ticket in self.contract.get("tickets", [])
            if (trade := self.plan.get(ticket["ticket_key"])) and trade.get("strategy") == "craft"
            and _number(trade.get("expected_pnl")) > 0
            and not any(p.get("quantity") for p in ticket.get("purchases") or [])
            and not any(" within the buy ceiling" in reason for reason in ticket.get("blockers", []))
        }

        def order(row):
            return row["item"] not in held_output, -_number(self.inventory.get(row["item"], {}).get("value"))
        bags = sorted((row for row in finished if row["location"] == "bags"), key=order)
        auctions = sorted((row for row in finished if row["auction_id"] in self.auctions), key=order)
        bank = sorted((row for row in finished if row["location"] == "bank"), key=order)
        for row in [*bags, *auctions]:
            if row["location"] == "bags" and self.bag["status"] == "VERIFIED" and not self.quantities.get(row["item"]):
                continue
            needs_books([(row["item"], row["name"])], "Price owned stock against the current order book.")
        bank_missing = [(row["item"], row["name"]) for row in bank[:2]]
        if bank_missing:
            needs_books(bank_missing, "Price banked finished stock against the current order book.")
        for row in self.reviews.get("raw_materials", []):
            if self.quantities.get(row["item"]) or self.bag["status"] != "VERIFIED":
                # The reagent book is useful for an immediate exit. A raw
                # craft output is gathered below when a funded plan supports it.
                needs_books([(row["item"], row["name"])], "Compare sale of owned reagents with finishing the craft.")
        deployment = self.deployment_capture_bundles()
        captures, capture_keys, complete_keys = {}, [], []
        # Use up to a third of the freshness window for sequential searches,
        # leaving time for the report and execution with the earliest quote.
        capture_budget = max(1, self.max_age // (3 * MARKET_CAPTURE_SECONDS))
        for _, _, key, markets, needed in deployment:
            needs_books(markets, "Capture missing market data for a funded portfolio proposal.")
            if needed:
                additional = {item: name for item, name in needed if item not in captures}
                if captures and len(captures) + len(additional) > capture_budget:
                    continue
                captures.update(additional)
                capture_keys.append(key)
            elif any(self.book(item)["ts"] > self.report_ts for item, _ in markets):
                complete_keys.append(key)

        # An independently viable owned exit can justify an immediate reprice.
        owned_changes = False
        for row in finished:
            if row.get("local_review"):
                continue
            book = self.book(row["item"])
            if not self.depth_pass and book and (not self.book_matches(row) or (
                    (row.get("recommended_action") or {}).get("action") == "post"
                    and "paired_post_minus_hold_copper" not in row["recommended_action"])):
                if (book.get("ts", 0) > self.report_ts
                        or row.get("book_observed_at") is None
                        or (row.get("recommended_action") or {}).get("action") == "post"):
                    action = row.get("recommended_action") or {}
                    ready_post = (
                        action.get("action") == "post" and self.same_bag_lot(row)
                        and _number(action.get("forward_exit_value_copper"),
                                    _number(action.get("paired_post_minus_hold_copper"))) > 0
                    )
                    ready_relist = (action.get("action") == "cancel_relist" and row.get("auction_id") in self.auctions
                                    and _number(action.get("paired_robust_gain_copper")) > 0)
                    if ready_post or ready_relist:
                        return _task("refresh_report", None, "Reprice the checked owned exit with its current book.",
                                     command_argv=["./wowq", "report"])
                    owned_changes = True
        if complete_keys and not self.depth_pass:
            return _task("refresh_report", None, "Reprice portfolio opportunities whose market evidence is complete.",
                         ticket_keys=complete_keys, command_argv=["./wowq", "report"])
        if captures and not self.depth_pass:
            return _market_refresh(
                "Refresh the prices needed to authorize the combined shopping list.",
                [{"item": item, "name": name} for item, name in captures.items()],
                capture_bags=self.bag["status"] != "VERIFIED", ticket_keys=capture_keys,
            )
        if owned_changes:
            return _task("refresh_report", None, "Price the owned lot using newly collected evidence.",
                         command_argv=["./wowq", "report"])
        if missing_books and not self.depth_pass:
            reason, items = missing_books[0]
            return _market_refresh(reason, items, capture_bags=self.bag["status"] != "VERIFIED")
        if self.bag["status"] != "VERIFIED":
            return _task("refresh_bags", None, "Capture the items currently in bags.",
                         blockers=self.bag["blockers"],
                         checks=["Capture bags, save addon state, and run ./wowq collect."])
        changed_books = any(book and book["ts"] > self.report_ts and item not in self.reviewed_stock_items
                            for item, book in self.books.items())
        changed_account = any(stamp and stamp > self.report_ts for stamp in (
            self.bag["observed_at"], self.balance["receivables_at"], self.balance["auction_at"],
        ))
        if changed_account and self.reviewed_stock_items:
            # A capture of the same bags/wallet allows the direct quote to
            # proceed without waking the portfolio for a timestamp-only update.
            prior_balance = self.report.get("balance_sheet") or {}
            previous_bags = {row["item"]: row.get("places", {}).get("bags", 0)
                             for row in self.inventory.values()}
            changed_account = (
                self.balance["cash"] != prior_balance.get("cash")
                or self.balance["receivables"] != prior_balance.get("receivables")
                or any(self.quantities.get(item, 0) != previous_bags.get(item, 0)
                       for item in self.inventory.keys() - self.reviewed_stock_items)
            )
        changed = changed_books or changed_account
        if changed and not self.depth_pass:
            return _task("refresh_report", None, "New account or market evidence can change the next decision.",
                         command_argv=["./wowq", "report"])
        if self.mail_due:
            return _task(
                "collect_mail", "mailbox", "Auction mail is available or due. Collect it before waiting.",
                estimated_collectible_copper=self.collectible_cash,
                checks=["Verify the inbox and collect the available auction proceeds or confirmed returns.",
                        "Capture the inbox and wallet after collection, save addon state, then run ./wowq collect.",
                        "Request a new task after collection."],
            )
        imminent_future_mail = (
            self.only_future_mail
            and self.station != "mailbox"
            and min(self.mail_times) <= self.now + MAX_EXECUTOR_WAIT_SECONDS
        )
        if self.receipt_candidates and not imminent_future_mail:
            _, held = max(self.receipt_candidates, key=lambda row: row[0])
            extra = {"ticket_keys": held["ticket_keys"]} if held.get("ticket_keys") else {}
            return _task(
                "inspect_mail", "mailbox", "Verify pending proceeds for a checked opportunity whose funding is on hold.",
                funds_task=held["kind"], item=held["item"], name=held["name"],
                blockers=[RECEIVABLES_OUT_OF_SYNC],
                checks=["Capture the fully loaded inbox and the current wallet.",
                        "Save addon state, run ./wowq collect, and request the next task."],
                **extra,
            )
        decision_interval_seconds = max(1, int(self.cfg["decision_interval_minutes"] * 60))
        wait_until = self.now + min(MAX_EXECUTOR_WAIT_SECONDS, decision_interval_seconds)
        for stamp in self.mail_times:
            if self.now < stamp < wait_until:
                wait_until = stamp
        scan = self.idle_market_refresh(seen, wait_until - self.now)
        if scan:
            return scan
        for item in watch_items:
            wait_until = min(wait_until, item["refresh_at"])
        wait_reason = (
            "Wait for imminent auction mail to reconcile funding for a checked opening."
            if self.receipt_candidates and imminent_future_mail else
            "The price-check pass found no executable opening. Watch for the next market change."
            if self.depth_pass else "Monitor live auction prices while waiting for the next opportunity."
        )
        return _task("wait", "auction_house",
                     wait_reason,
                     recheck_at=wait_until,
                     watch_items=watch_items,
                     checks=["Keep the Auction House window open for the next order-book scan.",
                             "Request a new task at the recheck time or when evidence changes."])

    def report_pending_task(self):
        if self.bag["status"] != "VERIFIED":
            return _task(
                "refresh_bags", None, "Capture the items currently in bags.",
                blockers=self.bag["blockers"],
                checks=["Capture bags, save addon state, and run ./wowq collect."],
            )
        if self.mail_due:
            return _task(
                "collect_mail", "mailbox", "Auction mail is due while the forecast builds.",
                estimated_collectible_copper=self.collectible_cash,
                checks=["Verify the inbox and collect available auction proceeds or confirmed returns.",
                        "Capture the mailbox and wallet, save addon state, and run ./wowq collect."],
            )
        return _task(
            "wait", "auction_house", "A fresh forecast is building in the background.",
            recheck_at=self.now + MAX_EXECUTOR_WAIT_SECONDS,
            checks=["Keep the Auction House window open.",
                    "Request the next task at the recheck time or when account evidence changes."],
        )

    def vendor_carry_task(self):
        """Dispatch 0%-regret craft-to-vendor carry using residual dry powder when AH work is idle."""
        if not self.cfg.get("craft_to_vendor_carry_enabled", False) or not self.report:
            return None
        carry = (self.report.get("vendor_arbitrage") or {}).get("craft_to_vendor_carry") or {}
        actions = carry.get("actions") or []
        if not actions:
            return None
        # First, if any carry output is already crafted in bags, sell it to the NPC merchant!
        bags = self.bags or {}
        for action in actions:
            item_id = int(action["item"])
            held_qty = int(bags.get(item_id, 0) or bags.get(str(item_id), 0))
            if held_qty > 0:
                fields = {
                    "strategy": "craft_to_vendor_carry",
                    "item": item_id,
                    "name": action["name"],
                    "vendor_copper_per_unit": int(action["vendor_copper_per_unit"]),
                    "expected_4h_regret_ratio": 0.0,
                }
                return self._vendor_exit_task(
                    fields,
                    held_qty,
                    f"Sell {held_qty} × {action['name']} to {SKILLUP_SALE_MERCHANT} for guaranteed NPC vendor carry.",
                    merchant=SKILLUP_SALE_MERCHANT,
                )
        # Otherwise, dispatch the highest-ROI affordable carry lot from residual dry powder.
        spendable = max(0, int(self.spendable_cash or 0))
        for action in actions:
            spend = int(action.get("spend_copper", 0))
            if spend <= 0 or spend > spendable:
                continue
            inputs_desc = ", ".join(f"{qty} × item:{ing}" for ing, qty in action.get("inputs", {}).items())
            return _task(
                "craft_to_vendor_carry",
                "auction_house",
                f"Deploy dry powder into 0%-regret NPC-vendor carry: craft {action['output_units']} × {action['name']} (+{action['gross_profit_copper']}c guaranteed).",
                strategy="craft_to_vendor_carry",
                exit_channel="npc_vendor",
                item=int(action["item"]),
                name=action["name"],
                batches=int(action["batches"]),
                output_units=int(action["output_units"]),
                inputs=action["inputs"],
                spend_copper=spend,
                vendor_copper_per_unit=int(action["vendor_copper_per_unit"]),
                vendor_proceeds_copper=int(action["vendor_proceeds_copper"]),
                gross_profit_copper=int(action["gross_profit_copper"]),
                roi=float(action["roi"]),
                expected_4h_regret_ratio=0.0,
                merchant=SKILLUP_SALE_MERCHANT,
                checks=[
                    f"Buy {inputs_desc} on the Auction House within {spend}c total spend.",
                    f"Collect inputs from mailbox, craft {action['output_units']} × {action['name']}.",
                    f"Sell finished lot to {SKILLUP_SALE_MERCHANT} at {action['vendor_copper_per_unit']}c each, then run ./wowq collect.",
                ],
            )
        return None

    def choose(self, *, forecast_pending=False):
        if self.cfg.get("executor_live_merchant_enabled"):
            from .live_vendor import merchant_sale_confirm_argv, pending_merchant_sale

            pending = pending_merchant_sale(self.db, self.cfg)
            if pending:
                plan = pending["plan"]
                return _task(
                    "confirm_vendor_sale_receipt", None, "Reconcile the prepared merchant lot before selecting new work.",
                    item=plan["item"], name=plan["name"], merchant=plan["merchant"],
                    command_argv=merchant_sale_confirm_argv(plan["merchant"], pending["token"]),
                    checks=["Run command_argv to verify and record the prior merchant lot."],
                )
        account_task = self.account_task()
        if account_task:
            if account_task.get("craft_gate") == "waiting_for_materials":
                scan = self.skillup_task(quote_only=True)
                if scan:
                    account_task["followup_price_check"] = scan
                    account_task["checks"].append(
                        f"At the next safe Auction House stop, include {scan['game_command']} "
                        "in the price pass. Save the result at the next safe checkpoint."
                    )
            return account_task
        skillup = self.skillup_task()
        if skillup:
            return skillup
        self.refresh_finished_stock()
        owned_vendor = self.owned_vendor_task()
        if owned_vendor:
            return owned_vendor
        from .craft_batch import recent_depth_pass
        self.depth_pass = recent_depth_pass(self.db, self.cfg, self.now)
        blockers = self.balance["blocking_reasons"]
        can_price = (_fresh(self.report_ts, self.now, self.max_age)
                     and (not blockers or blockers == [RECEIVABLES_OUT_OF_SYNC]))
        if can_price or self.reviewed_stock_items:
            self.add_owned_actions(local_only=not can_price)
            exits = [row for row in self.candidates if row[2].get("exit_mode") == "modeled_loss_aware_exit"]
            if exits:
                return max(exits, key=lambda row: row[:2])[2]
        batch = None
        if self.depth_pass and self.report_ts:
            if not blockers:
                batch = self.craft_batch_task(after_scan=self.depth_pass["startedAt"])
                if batch:
                    self.rank_craft_batch(batch)
                else:
                    self.repriced_report = self._after_scan_report()
                if self.repriced_report:
                    self.add_craft_claims(
                        report=self.repriced_report,
                        after_scan=self.depth_pass["startedAt"],
                        vendor_only=True,
                    )
            elif blockers == [RECEIVABLES_OUT_OF_SYNC]:
                held_batch = self.craft_batch_task(after_scan=self.depth_pass["startedAt"],
                                                   allow_unsynced_receivables=True)
                if held_batch:
                    self.rank_craft_batch(held_batch)
                self.repriced_report = self._after_scan_report(allow_unsynced_receivables=True)
                if self.repriced_report:
                    self.add_craft_claims(
                        report=self.repriced_report,
                        after_scan=self.depth_pass["startedAt"],
                        vendor_only=True,
                    )
        if can_price:
            if not blockers and not batch:
                batch = self.craft_batch_task()
                if batch:
                    self.rank_craft_batch(batch)
            if not batch:
                self.add_craft_claims()
            self.add_market_flips()
        if can_price:
            self.check_after_mail()
        best_ready = max(self.candidates, key=lambda row: row[:2]) if self.candidates else None
        best_funded = max(self.funding_candidates, key=lambda row: row[0]) if self.funding_candidates else None
        if best_funded and (best_ready is None or 60.0 * best_funded[0] > best_ready[0]):
            _, shortfall, planned = best_funded
            return _task(
                "collect_mail", "mailbox", "Collect auction proceeds to cover the funding gap for this opportunity.",
                funds_task=planned["kind"], item=planned["item"], name=planned["name"],
                ticket_key=planned.get("ticket_key"), cash_shortfall_copper=shortfall,
                estimated_collectible_copper=self.collectible_cash,
                checks=["Verify actual auction proceeds in the inbox and collect enough cash to cover the gap.",
                        "Capture the inbox and wallet after collection, save addon state, then run ./wowq collect.",
                        "Request a new task and honor the latest funding and quote checks before acting."],
            )
        if best_ready:
            return best_ready[2]
        if forecast_pending:
            return self.report_pending_task()
        if self.bank_refreshes and not self.depth_pass:
            attempted = self.recent_scan_attempts()
            bank_refreshes = [
                row for row in self.bank_refreshes
                if row[1]["kind"] != "refresh_books"
                or any(item["item"] not in attempted for item in row[1].get("items", ()))
            ]
            if bank_refreshes:
                return max(bank_refreshes, key=lambda row: row[0])[1]
        refresh = self.refresh_expired_forecast()
        if refresh:
            return refresh
        correction = self.complete_missed_checked_markets()
        if correction:
            return correction
        evidence_task = self.collect_evidence()
        if evidence_task["kind"] in ("wait", "collect_mail") or evidence_task.get("scan_purpose") == "idle":
            if self.checkout_refreshes and not self.depth_pass:
                return max(self.checkout_refreshes, key=lambda row: row[0])[1]
            if self.vendor_preparations:
                return max(self.vendor_preparations, key=lambda row: row[0])[1]
            if can_price and not blockers and evidence_task["kind"] != "collect_mail":
                carry_task = self.vendor_carry_task()
                if carry_task is not None:
                    return carry_task
        return evidence_task


def next_task(
    db, cfg, now, *, station="unknown", vendor_at=None,
    include_compact=False, handoff_task=None, canaries=None, in_flight=None,
    ordinary_free_slots=None, pending_forecast_ts=None,
):
    """Return exactly one recommendation. The caller owns any read transaction."""
    if station not in STATIONS:
        raise ValueError(f"Unknown executor station {station!r}")
    decision = _Decision(db, cfg, now, station, vendor_at)
    decision.ordinary_free_slots = ordinary_free_slots
    if handoff_task is None and in_flight and station == "auction_house":
        from .executor_decision import KNOWN_IN_FLIGHT_QUEUE_STATES

        decision.running_auction_queue = (
            in_flight.get("queue_status") in KNOWN_IN_FLIGHT_QUEUE_STATES
            and not (in_flight.get("native_trip_in_flight") or in_flight.get("unknown_action"))
        )
    forecast_pending = pending_forecast_ts is not None and (decision.report_ts or 0) <= pending_forecast_ts
    task = decision.choose(forecast_pending=forecast_pending)
    if handoff_task is None:
        kind = task["kind"]
        if kind in ("refresh_bags", "refresh_wallet") and cfg.get("executor_live_bags_enabled"):
            task["reason"] = "Collect the next complete live bags and wallet checkpoint from the current station."
            task["command_argv"] = ["./wowq", "collect", "--receipt", "--station", station,
                                    "--live-bags-after", str(now)]
            task["checks"] = ["Run command_argv to collect live bags and wallet, then use the new decision."]
        elif kind == "refresh_owned_auctions" and cfg.get("executor_live_owned_enabled"):
            task["reason"] = "Refresh My Auctions, then collect the complete live rows."
            task["game_command"] = "/wqcheckpoint"
            task["command_argv"] = ["./wowq", "collect", "--receipt", "--station", "auction_house",
                                    "--live-owned-after", str(now)]
            task["checks"] = ["With the Auction House open, run game_command, then collect the live rows."]
    if handoff_task is None and cfg.get("executor_live_bank_enabled"):
        bank_argv = ["./wowq", "collect", "--receipt", "--station", "bank", "--live-bank-after", str(now)]
        if task["kind"] == "check_bank_stock":
            task["command_argv"] = bank_argv
            task["checks"] = ["Open the personal bank, then run command_argv for a complete live bank and bags snapshot."]
        elif task["kind"] == "withdraw_bank_stock":
            bank_argv.extend(["--prepare-bank-withdrawal", str(task["recheck_by"])])
            for item in task.get("items") or [task]:
                bank_argv.extend(["--bank-item", f"{item['item']},{item['quantity']},{item['reserved_quantity']}"])
            task["before_withdrawal_argv"] = bank_argv
            task["checks"] = ["With the personal bank open, run before_withdrawal_argv before moving approved items."]
    destination = task["station"]
    if destination and station != "unknown" and station != destination:
        next_stop = "mailbox" if {station, destination} == {"forge", "bank"} else destination
        task["navigate_argv"] = ["./wowq", "navigate", station, next_stop]
    if "conservative_value_copper" in task and "recheck_by" not in task:
        quotes = [decision.report_ts, task.get("book_observed_at")]
        if task["kind"] != "cancel_listing":
            quotes.append(decision.bag["observed_at"])
        task["recheck_by"] = min(stamp for stamp in quotes if stamp) + decision.max_age
    if task["kind"] in ("wait", "refresh_books"):
        task["craft_readiness"] = decision.craft_readiness()
    if handoff_task is not None:
        task = handoff_task
    active_bag = (
        decision.progress_bag
        if task["kind"] == "continue_claim" and decision.progress_bag is not None
        else decision.bag
    )
    account = {
        "spendable_cash_copper": decision.balance["cash"],
        "arrived_mailbox_cash_copper": decision.balance.get("arrived_mailbox_cash", 0),
        "effective_cash_copper": decision.balance.get("effective_cash", decision.balance["cash"]),
        "receivables_copper": decision.balance["receivables"],
        "estimated_collectible_copper": decision.collectible_cash,
        "funding_blockers": decision.balance["blocking_reasons"],
        "active_listings": len(decision.active),
        "bags_status": active_bag["status"],
    }
    if active_bag.get("source"):
        account["bags_source"] = active_bag["source"]
    response = {
        "schema": SCHEMA, "as_of": now, "report_ts": decision.report_ts,
        "character": cfg["character"], "house": cfg["house"], "station": station,
        "task": task,
        "account": account,
    }
    if decision.skillup_sales:
        response["skillup_sales"] = decision.skillup_sales
    if include_compact or bool((cfg.get("executor_decision_canaries") or {}).get("enabled")):
        from .executor_decision import build_compact_decision
        compact = build_compact_decision(
            decision, task, handoff_task=handoff_task, canaries=canaries, in_flight=in_flight,
        )
        response["compact_decision"] = compact
        after_idle = compact.get("after_queue_idle") or {}
        command = compact.get("command_argv") or []
        if task["kind"] == "continue_claim" and after_idle.get("publish_native_idle_checkpoint"):
            task["checks"] = [
                "Keep the profession window open and verify the native craft queue is idle before collecting.",
                "Follow compact_decision.after_queue_idle for the live checkpoint.",
            ]
        elif compact["action"] == "reconcile_claim_ambiguity" and compact["game_command"] == "/wqcheckpoint":
            task["checks"] = ["Follow compact_decision to refresh My Auctions and collect the live checkpoint."]
        elif compact.get("before_mail_pickup_argv"):
            task["checks"] = [
                "Open the complete inbox and run compact_decision.before_mail_pickup_argv before taking mail.",
                "Take only the prepared items or gold and run the receipt's after_mail_pickup_argv.",
            ]
        elif compact["action"] == "inspect_mailbox" and "--live-mail-after" in command:
            task["checks"] = [
                "Open the complete inbox and run compact_decision.command_argv for the live checkpoint.",
                "Leave attachments and gold in the inbox during this capture.",
            ]
        elif compact["reason_code"] == "no_verified_mail_pickup_tranche":
            task["checks"] = [compact["reason"]]
        elif compact["action"] == "refresh_owned_auctions" and "--live-owned-after" in command:
            task["checks"] = ["Refresh My Auctions and follow compact_decision to collect the live rows."]
        elif compact["action"] == "post_stock" and "--collect-live" in compact.get("post_observe_argv", ()):
            task["checks"] = [
                "Verify the exact tradable item, approved price, duration, quantity and deposit before posting.",
                "Submit only the approved lot, then run compact_decision.post_observe_argv for its live receipt.",
            ]
        elif compact["action"] == "post_stock" and compact.get("on_completed_arrival_argv"):
            task["checks"] = [
                "At verified Auction House arrival, run compact_decision.on_completed_arrival_argv before posting.",
            ]
        elif "--confirm-cancel" in (compact.get("after_confirmed_cancel") or {}).get("command_argv", ()):
            task["checks"] = [
                "Match the active lot in compact_decision.cancel_ui and cancel only that lot.",
                "Follow compact_decision.after_confirmed_cancel for live confirmation before retrieving the return.",
            ]
    return response
