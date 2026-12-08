"""Capped recovery of owner-designated skill-up output. Prices are copper."""

import json
import math
from statistics import median_low

from .character_identity import query_ledger_rows, resolve_inventory_entry
from .forecasts import DURATIONS, unit_deposit
from .owned_inventory import _levels
from .quest_items import protected_items
from .store import getmeta, setmeta
from .tape import FLOW, HOUR


STRATEGY = "blacksmithing_skillup"
THREE_DAYS = 72 * HOUR


def _key(cfg):
    return f"skillup_sales:{cfg['character']}:{cfg['house']}"


def orders(db, cfg):
    return getmeta(db, _key(cfg), [])


def enroll(db, cfg, now, *, item, quantity, keep=None, basis=None, hours=72, receipt=None):
    """Record a sale cap for a confirmed or owner-designated finished lot."""
    if quantity <= 0 or (keep is not None and keep < 0) or hours <= 0 or (basis is not None and basis < 0):
        raise ValueError("Use a positive sale quantity and target window, and nonnegative reserve and basis.")
    info = db.execute("SELECT name, class, bind_type, vendor FROM items WHERE item=?", (item,)).fetchone()
    if not info or info["class"] == 12 or info["bind_type"] in (1, 4):
        raise ValueError("Use the exact item ID of a tradable finished item.")
    if item in protected_items(db, cfg):
        raise ValueError("This item is protected for questing.")
    with db:
        db.execute("BEGIN IMMEDIATE")
        existing = orders(db, cfg)
        prior = next((row for row in existing if row["item"] == item), None)
        if prior:
            receipts = prior.get("added_receipts", {})
            if receipt and receipt in receipts:
                if receipts[receipt] != quantity:
                    raise ValueError("This receipt was already enrolled for a different quantity.")
                return prior
            if keep is not None and keep != prior["keep"]:
                raise ValueError("The designated reserve cannot change when adding a skill-up batch.")
            if not receipt:
                if (prior["quantity"], prior["basis_copper"], prior["hours"]) == (quantity, basis, hours):
                    return prior
                raise ValueError("Supply a distinct completed-craft receipt to add new units.")
            prior["basis_copper"] = (
                (prior["quantity"] * prior["basis_copper"] + quantity * basis) / (prior["quantity"] + quantity)
                if prior["basis_copper"] is not None and basis is not None else None
            )
            prior["quantity"] += quantity
            prior["added_receipts"] = {**receipts, receipt: quantity}
            prior["target_at"] = max(prior["target_at"], now + hours * HOUR)
            setmeta(db, _key(cfg), existing)
            return prior
        lot = {
            "order_id": f"skillup:{item}:{now}",
            "item": item, "name": info["name"], "quantity": quantity, "keep": keep or 0,
            "basis_copper": basis, "hours": hours, "enrolled_at": now,
            "target_at": now + hours * HOUR, "added_receipts": {receipt: quantity} if receipt else {},
        }
        setmeta(db, _key(cfg), [*existing, lot])
        return lot


def _whole(n):
    if type(n) in (int, float) and math.isfinite(n) and n > 0 and int(n) == n:
        return int(n)
    return 0


def _place_count(account, cfg, now, item, place):
    _, inventory = resolve_inventory_entry(account, cfg, now, place=place)
    if not inventory:
        return 0, 0
    at = _whole(inventory.get("at", {}).get(place))
    units = inventory.get("places", {}).get(place)
    if not 0 < at <= now or not isinstance(units, dict):
        return 0, 0
    return at, _whole(units.get(str(item), units.get(item)))


def _receipts(db, cfg, account, lot, now, active_ids):
    item, enrolled = lot["item"], lot["enrolled_at"]
    identities, ledger = query_ledger_rows(
        db, cfg, account=account, item=item, after_ts=enrolled - 1, until_ts=now,
        kinds=("sale", "deposit", "expired", "cancelled", "vsale"),
    )
    ledger = [row for row in ledger if row["market"] in (None, "f") or row["kind"] == "vsale"]
    payouts = [row for row in ledger if row["kind"] in ("sale", "vsale")]
    settled = sum(_whole(row["qty"]) for row in payouts)
    deposit_paid = sum(_whole(row["amount"]) for row in ledger if row["kind"] == "deposit")
    refunds = sum(_whole(row["refund"]) for row in ledger)
    recovered = sum(_whole(row["amount"]) for row in payouts)

    sold, vanished, returned = {}, {}, set()
    if identities.valid and identities.short_names:
        placeholders = ",".join("?" for _ in identities.short_names)
        telemetry = db.execute(
            f"""SELECT auction_id,kind,quantity,unit_price,event_ts FROM personal_auction_events
                 WHERE character IN ({placeholders}) AND house=? AND item=? AND auction_id IS NOT NULL
                   AND event_ts>=? AND event_ts<=? AND observed_at<=?
                   AND kind IN ('sold_status','disappeared','disappeared_after_cancel')
                 ORDER BY event_ts""",
            (*identities.short_names, cfg["house"], item, enrolled, now, now),
        )
        for auction_id, kind, units, price, stamp in telemetry:
            quantity = _whole(units)
            if kind == "sold_status":
                sold[auction_id] = (quantity, price, stamp)
            elif kind == "disappeared_after_cancel":
                returned.add(auction_id)
            else:
                vanished[auction_id] = (quantity, stamp)
    # Match on quantity and fee-net price, one receipt per observed sale.
    # Missing receipts leave auction-ID-confirmed sales counted in the cap.
    unmatched = {row["id"]: row for row in payouts if row["kind"] == "sale"}
    confirmed = settled
    for quantity, price, stamp in sold.values():
        expected = math.floor(quantity * price * (1 - cfg["faction_cut"])) if price else None
        match = next((key for key, row in unmatched.items() if row["qty"] == quantity and row["ts"] >= stamp
                      and expected is not None and abs(row["amount"] - (row["refund"] or 0) - expected) <= 1), None)
        if match is None:
            confirmed += quantity
        else:
            unmatched.pop(match)
    missing = [entry for auction_id, entry in vanished.items()
               if auction_id not in sold and auction_id not in returned and auction_id not in active_ids]
    returned_units = sum(_whole(row["qty"]) for row in ledger if row["kind"] in ("expired", "cancelled"))
    last_ah_fill = max([0, *(stamp for _, _, stamp in sold.values()),
                        *(row["ts"] for row in payouts if row["kind"] == "sale")])
    expired_units = sum(_whole(row["qty"]) for row in ledger
                        if row["kind"] == "expired" and row["ts"] > last_ah_fill)
    vendor_payouts = [row for row in payouts if row["kind"] == "vsale"]
    unresolved = max(0, sum(qty for qty, _ in missing) - returned_units
                     - sum(_whole(row["qty"]) for row in unmatched.values()))
    unresolved_at = max((stamp for _, stamp in missing), default=0) if unresolved else 0
    return {
        "confirmed": confirmed, "settled": settled, "unresolved": unresolved, "unresolved_at": unresolved_at,
        "recovered": recovered, "deposits": max(0, deposit_paid - refunds), "failed_listings": returned_units,
        "expired_listings": expired_units, "vendored_units": sum(_whole(row["qty"]) for row in vendor_payouts),
        "vendor_proceeds_copper": sum(_whole(row["amount"]) for row in vendor_payouts),
    }


def progress(db, cfg, account, bags, active, now, lots):
    """Use settled receipts and owned auction IDs without double-counting them."""
    rows = []
    for lot in lots:
        item = lot["item"]
        bank_at, bank_units = _place_count(account, cfg, now, item, "bank")
        mail_at, mail_units = _place_count(account, cfg, now, item, "mail")
        bag_units = bags["quantities"].get(item, 0) if bags["status"] == "VERIFIED" else 0
        bank_verified = bank_at >= lot["enrolled_at"]
        listings = {row["auction_id"]: qty for owned, qty, row in active if owned == item}
        listed = sum(listings.values())
        receipt = _receipts(db, cfg, account, lot, now, listings)
        sold, settled, unresolved = receipt["confirmed"], receipt["settled"], receipt["unresolved"]
        info = db.execute("SELECT vendor FROM items WHERE item=?", (item,)).fetchone()
        vendor = _whole(info["vendor"]) if info else 0
        remaining = max(0, lot["quantity"] - sold)
        authorized = max(0, remaining - listed - unresolved)
        # Count the reserve only from verified personal stock. A stale
        # pre-enrollment bank balance cannot satisfy the owner's keep floor.
        confirmed_bank = bank_units if bank_verified else 0
        keep_in_bags = max(0, lot["keep"] - confirmed_bank)
        keep_in_bank = max(0, lot["keep"] - bag_units)
        available_bags = min(authorized, max(0, bag_units - keep_in_bags))
        available_bank = min(authorized, max(0, confirmed_bank - keep_in_bank))
        rows.append({
            **lot,
            "bank_observed_at": bank_at or None, "bank_units": bank_units, "bank_verified": bank_verified,
            "bag_units": bag_units, "listed_units": listed, "sold_units": min(lot["quantity"], sold),
            "settled_units": min(lot["quantity"], settled), "remaining_units": remaining,
            "unresolved_units": unresolved, "available_bags": available_bags, "available_bank": available_bank,
            "mail_units": mail_units if mail_at >= lot["enrolled_at"] else 0,
            "needs_mail_check": receipt["unresolved_at"] > mail_at,
            "needs_bank_check": remaining > 0 and not bank_verified and bag_units < remaining + lot["keep"],
            "failed_listing_units": receipt["failed_listings"],
            "expired_listing_units": receipt["expired_listings"],
            "vendor_unit_copper": vendor, "vendored_units": receipt["vendored_units"],
            "vendor_proceeds_copper": receipt["vendor_proceeds_copper"],
            "recovered_copper": receipt["recovered"], "net_deposits_paid_copper": receipt["deposits"],
            "net_recovery_copper": receipt["recovered"] - receipt["deposits"],
        })
    return rows


def _under_vendor_book(cfg, book, vendor):
    levels = _levels(book)
    return sum(qty for _, qty in levels) >= 2 and all(
        math.floor(price * (1 - cfg["faction_cut"])) <= vendor for price, _ in levels
    )


def vendor_fallback_reason(db, cfg, lot, book, now):
    """Use reconciled expiries, a priced competing book, or the owner's deadline."""
    vendor = lot["vendor_unit_copper"]
    if vendor <= 0:
        return None
    if now >= lot["target_at"]:
        return "The AH sale window ended. Recover the vendor value of the remaining authorized stock."
    if book is None:
        return None
    if _under_vendor_book(cfg, book, vendor):
        older = db.execute(
            """SELECT payload FROM depth WHERE house=? AND item=? AND complete=1
               AND ts BETWEEN ? AND ? AND observed_at<=? ORDER BY ts DESC LIMIT 1""",
            (cfg["house"], lot["item"], now - HOUR, book["ts"] - 60, now),
        ).fetchone()
        prior = json.loads(older[0]) if older else None
        if prior and not prior.get("variant") and _under_vendor_book(cfg, prior, vendor):
            return "Two completed books put competing prices at or below the guaranteed vendor payout after fees."
    if lot["expired_listing_units"] >= 2:
        return "Two auction listings expired and the current book offers no supported improvement over vendor value."
    return None


def _empty_book_anchor(db, cfg, item, book, now, flow):
    """Use confirmed sale prices or two earlier comparable exact buyout books."""
    sales = [
        _whole(price) for hour in flow for price, qty in hour.get("sure_trades") or []
        if _whole(price) and _whole(qty) and _whole(hour.get("sure"))
    ]
    if sales:
        return median_low(sales)
    previous = db.execute(
        """SELECT ts,payload FROM depth WHERE house=? AND item=? AND complete=1
           AND ts BETWEEN ? AND ? AND observed_at<=? ORDER BY ts DESC LIMIT 32""",
        (cfg["house"], item, now - 24 * HOUR, book["ts"] - 60, now),
    )
    asks = {}
    for stamp, raw in previous:
        earlier = json.loads(raw)
        if earlier.get("variant") or earlier.get("itemKey") != book.get("itemKey"):
            continue
        levels = _levels(earlier)
        if levels and all(abs(stamp - seen) >= 60 for seen in asks):
            asks[stamp] = levels[0][0]
            if len(asks) == 2:
                return min(asks.values())
    return None


def recovery_quote(db, cfg, lot, book, now, cash):
    """Compare listing terms against retaining the vendor-value fallback."""
    info = db.execute("SELECT vendor FROM items WHERE item=?", (lot["item"],)).fetchone()
    levels = _levels(book)
    empty_book = bool(
        book and book.get("complete") is True and book.get("ownershipSafe") is True
        and book.get("tiers") == {} and type(book.get("resultCount")) is int and book["resultCount"] == 0
        and not book.get("variant") and not book.get("unresolvedGroupedItemQuantity")
        and type(book.get("ts")) is int and 0 <= now - book["ts"] <= cfg["max_depth_age_minutes"] * 60
    )
    if not info or (not levels and not empty_book):
        return None
    vendor = _whole(info["vendor"])
    flow = [
        json.loads(row[0]) for row in db.execute(
            """SELECT payload FROM (
                   SELECT payload, row_number() OVER (PARTITION BY ts ORDER BY observed_at DESC, rowid DESC) AS revision
                   FROM history_points WHERE provider=? AND region=? AND house=? AND item=?
                     AND ts>? AND ts<=? AND observed_at<=?
               ) WHERE revision=1""",
            (FLOW, cfg.get("region", "us"), cfg["house"], lot["item"], now - 168 * HOUR, now, now),
        )
    ]
    floor = levels[0][0] if levels else 0
    prices = {max(1, floor - 1), floor, max(1, floor * 98 // 100)} if levels else set()
    if len(levels) > 1:
        prices.add(levels[1][0] - 1)
    target_at = lot["target_at"] or now + THREE_DAYS
    remaining_hours = (target_at - now) / HOUR
    if levels and remaining_hours <= 24:
        prices.add(max(1, floor * 95 // 100))
    quotes = []
    net_budget = max(0, 2 * lot["quantity"] * unit_deposit(vendor, 8, cfg)
                     - lot["net_deposits_paid_copper"])
    for price in sorted(prices):
        compatible = 0
        for hour in flow:
            levels_sold = hour.get("sure_trades") or []
            if levels_sold:
                compatible += sum(qty for paid, qty in levels_sold if paid >= price)
            elif (hour.get("low_trade") or 0) >= price:
                compatible += _whole(hour.get("sure"))
        ahead = sum(qty for ask, qty in levels if ask <= price)
        # A weak prior allows a single test listing on a sparse item at the
        # market front. Coverage and actual price-compatible sales dominate.
        rate = (compatible + (1 / 3 if ahead == 0 else 0)) / (len(flow) + 24)
        net_per_sale = math.floor(price * (1 - cfg["faction_cut"]))
        for duration in DURATIONS:
            if duration > remaining_hours:
                continue
            deposit = unit_deposit(vendor, duration, cfg)
            if deposit > min(cash, net_budget) or net_per_sale - deposit < vendor:
                continue
            sell_probability = -math.expm1(-rate * duration / (1 + ahead))
            edge = sell_probability * (net_per_sale - vendor) - (1 - sell_probability) * deposit
            if edge > 0:
                quotes.append((edge, price, -duration, deposit, net_per_sale, sell_probability, compatible))
    market_sales_confirmed = any(_whole(hour.get("sure")) for hour in flow)
    if quotes and market_sales_confirmed:
        edge, price, duration, deposit, net, probability, compatible = max(quotes)
        duration = -duration
        evidence = "modeled_recovery"
    else:
        # A thin item can have no measured clears even with a substantial
        # live premium. Limit discovery to two short deposits per sale order.
        duration = min(DURATIONS)
        deposit = unit_deposit(vendor, duration, cfg)
        public = db.execute(
            """SELECT p.payload FROM prices p JOIN snapshots s ON s.house=p.house AND s.ts=p.ts
               WHERE p.house=? AND p.item=? AND p.ts BETWEEN ? AND ? AND s.observed_at<=?
               ORDER BY p.ts DESC LIMIT 1""",
            (cfg["house"], lot["item"], now - int(cfg.get("max_feed_age_hours", 2) * HOUR), now, now),
        ).fetchone()
        indicative = _whole(json.loads(public[0]).get("min_buyout")) if public else 0
        if empty_book:
            anchor = _empty_book_anchor(db, cfg, lot["item"], book, now, flow)
            price = (min(anchor, indicative) if indicative else anchor) if anchor else 0
        else:
            price = min(floor - 1, indicative) if indicative else floor - 1
        net = math.floor(price * (1 - cfg["faction_cut"]))
        forfeiture = lot["net_deposits_paid_copper"] + deposit
        if (price <= 0 or duration > remaining_hours or (market_sales_confirmed and not empty_book)
                or deposit > min(cash, net_budget) or net - forfeiture < vendor
                or lot.get("failed_listing_units", 0) >= 2 or forfeiture > 2 * deposit):
            return None
        edge = probability = None
        compatible = 0
        evidence = "empty_buyout_probe" if empty_book else "thin_market_probe"
    return {
        "quantity": 1, "target_copper": price, "minimum_bid_copper": price, "listing_hours": duration,
        "maximum_deposit_copper": deposit, "net_if_sold_copper": net,
        "expected_recovery_over_vendor_copper": round(edge, 2) if edge is not None else None,
        "estimated_sell_probability": round(probability, 4) if probability is not None else None,
        "breakeven_sell_probability": round(deposit / (net - vendor + deposit), 4),
        "vendor_unit_copper": vendor,
        "quote_evidence": evidence,
        "confirmed_compatible_units": compatible, "flow_hours": len(flow),
        "book_observed_at": book["ts"],
    }
