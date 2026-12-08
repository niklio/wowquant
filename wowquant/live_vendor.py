"""Reconcile authorized merchant transactions with native ledger, bags and wallet."""

from collections import Counter
from uuid import uuid4

from .character_identity import resolve_character_identities, resolve_inventory_entry
from .live_ledger import ledger_rows, prefix_checksum
from .store import craft_claim_grant, getmeta, saved, setmeta


def vendor_checkout_terms(purchases, bag_units, cash):
    if (not purchases or any(row["source"] != "npc_vendor" for row in purchases)
            or type(cash) is not int or cash < 0):
        return None
    return {
        "wallet_before": cash,
        "lines": [[row["item"], bag_units.get(row["item"], 0), row["quantity"],
                   row["quoted_worst_unit_price_copper"]] for row in sorted(purchases, key=lambda row: row["item"])],
    }


def verify_vendor_purchase(db, cfg, account, bags, expected, now):
    claim_id, ticket = expected["claim_id"], expected["ticket"]
    claim = db.execute(
        """SELECT claimed_at FROM craft_execution_claims
           WHERE id=? AND character=? AND house=? AND released_at IS NULL""",
        (claim_id, cfg["character"], cfg["house"]),
    ).fetchone()
    _, grant = craft_claim_grant(db, claim_id)
    if (not claim or not grant or grant.get("claim_id") != claim_id or grant.get("character") != cfg["character"]
            or grant.get("house") != cfg["house"] or ticket not in (grant.get("orders") or {})):
        raise ValueError("Merchant evidence does not match an active craft claim")
    after = expected["after"]
    expires = grant.get("purchase_cap_valid_until")
    cap = grant.get("new_input_cash_copper")
    lines = sorted([list(row) for row in expected["lines"]])
    before = expected["wallet_before"]
    if (type(expires) is not int or type(cap) is not int
            or not claim["claimed_at"] <= after < bags["at"] <= now
            or sum(qty * price for _, _, qty, price in lines) > cap):
        raise ValueError("Merchant evidence falls outside the claim's timing or spend cap")
    verified = grant.get("vendor_checkout")
    if verified is not None and verified != {"wallet_before": before, "lines": lines}:
        raise ValueError("Merchant purchase inputs differ from the persisted grant")
    # Earlier grants only persisted their aggregate spend cap. Honor the SKU
    # and unit bounds from the verified native vendor record for those grants.
    if verified is None:
        sources = cfg.get("npc_vendor_verifications") or {}
        for item, _, _, price in lines:
            source = sources.get(str(item), sources.get(item)) or {}
            if (source.get("verified") is not True or source.get("merchant") != expected["merchant"]
                    or type(source.get("unit_cost_copper")) is not int
                    or not 0 < price <= source["unit_cost_copper"]):
                raise ValueError("Earlier grant lacks a matching verified merchant price")

    resolution = resolve_character_identities(cfg, account)
    if not resolution.valid:
        raise ValueError("Ledger character cannot be resolved for the merchant checkout")
    by_item = {item: (baseline, qty, price) for item, baseline, qty, price in lines}
    native = [
        row for row in ledger_rows(account)
        if row["type"] == "vbuy" and row["char"] in resolution.identities and after <= row["t"] <= bags["at"]
    ]
    quantities, costs = Counter(), Counter()
    for row in native:
        item, qty, cost = row.get("itemID"), row.get("qty"), row.get("amount")
        if (item not in by_item or row["t"] >= expires or row["t"] >= bags["at"]
                or type(qty) is not int or type(cost) is not int
                or qty <= 0 or not 0 < cost <= qty * by_item[item][2]):
            raise ValueError("An unapproved, late or unpriced native purchase overlaps the checkout")
        quantities[item] += qty
        costs[item] += cost
    wallet = bags["wallet"]["amount"]
    if not native or before - wallet != sum(costs.values()) or wallet != expected["wallet_after"]:
        raise ValueError("Merchant wallet debit does not reconcile to native vendor purchases")
    for item, (baseline, quantity, _) in by_item.items():
        actual = quantities[item]
        if not 0 <= actual <= quantity or bags["counts"].get(item, 0) - baseline != actual:
            raise ValueError("Merchant ledger and bags do not match the approved quantity")
    return {"claim_id": claim_id, "ticket": ticket, "observed_at": bags["at"],
            "wallet_copper": wallet, "wallet_debit_copper": before - wallet, "native_purchase_rows": len(native),
            "complete_purchase": all(quantities[item] == requested[1] for item, requested in by_item.items()),
            "items": [{"item": item, "quantity": quantities[item], "cost_copper": costs[item]} for item in sorted(quantities)]}

def _merchant_sale_key(cfg):
    return f"live_merchant_sale_v1:{cfg['character']}:{cfg['house']}"


def pending_merchant_sale(db, cfg):
    return getmeta(db, _merchant_sale_key(cfg))


def merchant_sale_baseline(db, cfg, token):
    current = pending_merchant_sale(db, cfg)
    if current and current["token"] == token:
        return current
    committed = getmeta(db, f"{_merchant_sale_key(cfg)}:{token}")
    if committed:
        return committed
    raise ValueError("No matching prepared merchant sale")


def merchant_sale_confirm_argv(merchant, token):
    return ["./wowq", "collect", "--receipt", "--station", "unknown", "--vendor-at", merchant,
            "--confirm-vendor-sale", token]


def prepare_merchant_sale(db, cfg, merchant, request, bags, ledger, now):
    from .next_task import next_task

    with db:
        db.execute("BEGIN IMMEDIATE")
        current = pending_merchant_sale(db, cfg)
        if current:
            return current, False
        if not 0 < ledger["at"] <= bags["at"] <= now < request["recheck_by"] or now - ledger["at"] > 30:
            raise ValueError("Merchant sale requires current ledger and bags inside the quote window")
        account = saved(db)
        _, inventory = resolve_inventory_entry(account, cfg, now, place="bags")
        counts = {str(item): qty for item, qty in bags["counts"].items()}
        rows = ledger_rows(account)
        if ((inventory or {}).get("at", {}).get("bags") != bags["at"]
                or (inventory or {}).get("places", {}).get("bags") != counts
                or len(rows) != ledger["total"]
                or prefix_checksum(rows[:ledger["prefix"]]) != ledger["checksum"]
                or rows[ledger["prefix"]:] != ledger["rows"]):
            raise ValueError("Merchant baseline changed before preparation")
        char = cfg["character"].partition("-")[0]
        wallet = bags["wallet"]
        committed_wallet = saved(db, "capture").get("wallets", {}).get(char) or {}
        if any(committed_wallet.get(k) != wallet[k] for k in ("amount", "revision", "at")):
            raise ValueError("Wallet changed before the merchant sale")
        task = next_task(db, cfg, now, station="unknown", vendor_at=merchant)["task"]
        if (task["kind"] != "prepare_vendor_sale_receipt" or task["item"] != request["item"]
                or task["merchant"] != merchant or task.get("order_id") != request["order_id"]):
            raise ValueError("The scheduler has no matching merchant sale for the verified stock")
        limit = {
            "item": task["item"], "name": task["name"], "merchant": merchant,
            "quantity": min(request["quantity"], task["quantity"]),
            "reserved_quantity": max(request["reserve"], task["reserved_quantity"]),
            "minimum_unit_vendor_copper": max(request["unit_price"], task["minimum_unit_vendor_copper"]),
        }
        limit["minimum_total_vendor_copper"] = limit["quantity"] * limit["minimum_unit_vendor_copper"]
        if counts.get(str(limit["item"]), 0) < limit["quantity"]:
            raise ValueError("The approved lot no longer fits in the current bags")
        if (limit["reserved_quantity"] > task["reserved_quantity"]
                and counts[str(limit["item"])] - limit["quantity"] < limit["reserved_quantity"]):
            raise ValueError("The sale would exceed the requested personal reserve")
        state = {
            "token": uuid4().hex, "plan": limit, "before_bags": counts, "wallet": wallet,
            "native_rows": len(rows), "native_checksum": prefix_checksum(rows),
            "after": now, "expires_at": min(request["recheck_by"], task["recheck_by"], now + 90),
            "order_id": task.get("order_id"),
        }
        setmeta(db, _merchant_sale_key(cfg), state)
        return state, True


def verify_merchant_sale(db, cfg, account, bags, confirmation):
    original = merchant_sale_baseline(db, cfg, confirmation["token"])
    plan, token = original["plan"], original["token"]
    if original.get("receipt") is not None:
        return original["receipt"]
    ledger_at = confirmation["ledger_at"]
    if plan["merchant"] != confirmation["merchant"] or not original["after"] < ledger_at <= bags["at"]:
        raise ValueError("Merchant sale evidence predates its preparation")
    rows = ledger_rows(account)
    prefix = original["native_rows"]
    identities = resolve_character_identities(cfg, account)
    if (not identities.valid or prefix > len(rows)
            or prefix_checksum(rows[:prefix]) != original["native_checksum"]):
        raise ValueError("Merchant ledger continuity with the prepared sale is unavailable")
    new = [row for row in rows[prefix:] if row["char"] in identities.identities]
    wallet = bags["wallet"]
    previous = original["wallet"]
    counts = {str(item): qty for item, qty in bags["counts"].items()}
    before = original["before_bags"]
    item = plan["item"]
    diff = {key: change for key in before.keys() | counts.keys()
            if (change := before.get(key, 0) - counts.get(key, 0))}
    units = diff.get(str(item), 0)
    cash = wallet["amount"] - previous["amount"]
    expired = ledger_at >= original["expires_at"]
    if not new and not diff and cash == 0 and wallet["revision"] == previous["revision"]:
        if not expired:
            raise ValueError("No completed sale is visible yet")
        outcome = "expired_without_sale"
    else:
        if (not new or set(diff) != {str(item)} or not 0 < units <= plan["quantity"]
                or wallet["revision"] <= previous["revision"] or wallet["at"] < max(row["t"] for row in new)):
            raise ValueError("Merchant wallet and bag changes do not match the authorized lot")
        sold, payout = 0, 0
        for row in new:
            qty, amount = row.get("qty"), row.get("amount")
            if (row["type"] != "vsale" or row.get("itemID") != item
                    or not original["after"] <= row["t"] < original["expires_at"] or row["t"] > ledger_at
                    or type(qty) is not int or qty <= 0
                    or type(amount) is not int or amount < qty * plan["minimum_unit_vendor_copper"]):
                raise ValueError("Native merchant entries do not identify only the approved sale")
            sold += qty
            payout += amount
        if sold != units or payout != cash:
            raise ValueError("Native merchant proceeds do not match the bag decrease and wallet credit")
        outcome = "confirmed"
    result = {
        "token": token, "outcome": outcome, "item": item, "order_id": original["order_id"],
        "quantity": units, "wallet_credit_copper": cash, "wallet_copper": wallet["amount"],
        "bags_observed_at": bags["at"], "ledger_observed_at": ledger_at,
        "complete_sale": units == plan["quantity"],
    }
    original["receipt"] = result
    setmeta(db, f"{_merchant_sale_key(cfg)}:{token}", original)
    setmeta(db, _merchant_sale_key(cfg), None)
    return result
