"""Prepare and reconcile one mailbox transfer against paired physical observations."""

from collections import Counter
from hashlib import sha256
import math

from .mail_pickup import exact_pickup_attachments
from .store import getmeta, jdump, setmeta

MODES = {"buyer", "returned", "mixed", "proceeds"}
PLAN_SECONDS = 120


def pickup_key(cfg):
    return f"live_mail_pickup_v1:{cfg['character']}:{cfg['house']}"


def _counts(values):
    return {int(item): qty for item, qty in values.items() if qty}


def _layout_counts(mail, mode):
    layout = mail["buyerLetters"] if mode == "buyer" else mail["returnLetters"]
    return _attachment_totals(layout)


def _attachment_totals(layout):
    result = Counter()
    for letter in layout:
        for slot in letter["attachments"]:
            result[slot["item"]] += slot["quantity"]
    return result


def _require_paired_wallet(mail, bags):
    wallet = bags["wallet"]
    if ((mail["wallet_cash"], mail["wallet_revision"]) != (wallet["amount"], wallet["revision"])
            or not 0 <= bags["at"] - mail["at"] <= 25):
        raise ValueError("Inbox and bags do not show the same wallet revision")


def _plan_attachments(db, cfg, mail, mode, caps):
    from .quest_items import protected_items

    counts = _layout_counts(mail, mode)
    caps = {item: min(qty, counts.get(item, 0)) for item, qty in caps.items()}
    if not caps or protected_items(db, cfg).intersection(caps) or not all(caps.values()):
        raise ValueError("Authorized items are missing from the requested inbox source")
    layout = {**mail, "buyerLetters": mail["returnLetters"]} if mode == "returned" else mail
    attachment_plan = exact_pickup_attachments(layout, cfg["character"], cfg["house"], mail["at"], counts, caps)
    if not attachment_plan:
        raise ValueError("Authorized pickup does not match complete inbox attachments")
    stacks = {}
    needed = 0
    for letter in attachment_plan["letters"]:
        for attachment in letter["attachments"]:
            item = attachment["item"]
            if item not in stacks:
                row = db.execute("SELECT stack FROM items WHERE item=?", (item,)).fetchone()
                if row is None or type(row[0]) is not int or row[0] <= 0:
                    raise ValueError("Missing stack size for the mailbox pickup")
                stacks[item] = row[0]
            needed += math.ceil(attachment["quantity"] / stacks[item])
    return caps, attachment_plan, needed


def prepare_mail_pickup(db, cfg, baseline, specification, now):
    mail, items, bags = baseline
    _require_paired_wallet(mail, bags)
    mode = specification["mode"]
    if mode not in MODES or not 0 <= now - mail["at"] <= 30 or not 0 <= now - bags["at"] <= 25:
        raise ValueError("Mail pickup preparation requires fresh mailbox and bag observations")
    existing = getmeta(db, pickup_key(cfg)) or {}
    if existing and not existing.get("receipt") and now <= existing["expires_at"]:
        if existing["specification"] != specification:
            raise ValueError("Finish the pending mailbox transfer before preparing another")
        return existing, False
    caps = _counts(specification.get("caps") or {})
    if mode == "proceeds":
        money_cap = min(mail["ahMoney"], specification["maximum_copper"])
        if money_cap <= 0:
            raise ValueError("No collectible auction proceeds in the fresh inbox")
        plan = {"maximum_copper": money_cap, "minimum_copper": specification["minimum_copper"]}
    else:
        requests = {"buyer": caps, "returned": _counts(specification["return_caps"])} if mode == "mixed" else {mode: caps}
        plan, required = {}, int("buyer" in requests)
        for source, limits in requests.items():
            selected, layout, slots = _plan_attachments(db, cfg, mail, source, limits)
            plan[source] = {"caps": {str(item): qty for item, qty in selected.items()}, "attachment_plan": layout}
            required += slots
        capacity = (bags.get("capacity") or {}).get("ordinaryFreeSlots", 0)
        if required > capacity:
            raise ValueError("The live bags do not have room for the selected attachments")
    state = {
        "before_mail": mail, "before_mail_items": {str(item): qty for item, qty in items.items()},
        "before_bags": {str(item): qty for item, qty in bags["counts"].items()},
        "after": max(mail["at"], bags["at"]) + 1,
        "expires_at": now + PLAN_SECONDS,
        "specification": specification,
        "plan": plan,
    }
    state["token"] = sha256(jdump([cfg["character"], cfg["house"], state]).encode()).hexdigest()[:24]
    with db:
        setmeta(db, pickup_key(cfg), state)
    return state, True


def pickup_baseline(db, cfg, token):
    state = getmeta(db, pickup_key(cfg)) or {}
    if not token or state.get("token") != token:
        raise ValueError("No matching prepared mail pickup")
    return state


def verify_mail_pickup(db, cfg, token, mailbox, items, bags):
    baseline = pickup_baseline(db, cfg, token)
    if baseline.get("receipt"):
        return baseline["receipt"]
    _require_paired_wallet(mailbox, bags)
    if not baseline["after"] <= mailbox["at"] <= baseline["expires_at"]:
        raise ValueError("Mail pickup observation is outside the prepared window")
    before = baseline["before_mail"]
    initial_bags = _counts(baseline["before_bags"])
    initial_items = _counts(baseline["before_mail_items"])
    later_bags, later_items = _counts(bags["counts"]), _counts(items)
    cash_gain = mailbox["wallet_cash"] - before["wallet_cash"]
    mode, plan = baseline["specification"]["mode"], baseline["plan"]
    result = {"token": token, "mode": mode, "mail_observed_at": mailbox["at"],
              "bag_observed_at": bags["at"], "wallet_copper": mailbox["wallet_cash"]}
    if mode == "proceeds":
        if (initial_bags != later_bags or initial_items != later_items
                or not 0 < cash_gain <= plan["maximum_copper"]
                or cash_gain != before["ahMoney"] - mailbox["ahMoney"]
                or cash_gain != before["money"] - mailbox["money"]
                or mailbox["wallet_revision"] <= before["wallet_revision"]):
            raise ValueError("Auction proceeds have not reconciled to the spendable wallet")
        result.update(copper_collected=cash_gain, funds_minimum_met=cash_gain >= plan["minimum_copper"])
    else:
        if (cash_gain or mailbox["wallet_revision"] < before["wallet_revision"]
                or (before["money"], before["ahMoney"]) != (mailbox["money"], mailbox["ahMoney"])):
            raise ValueError("Wallet or money attachments changed during the item pickup")
        mail_delta = _diff(initial_items, later_items)
        bag_delta = _diff(later_bags, initial_bags)
        collected = Counter()
        by_source = {}
        for source, selection in plan.items():
            caps = _counts(selection["caps"])
            delta = _diff(_layout_counts(before, source), _layout_counts(mailbox, source))
            if any(not 0 < qty <= caps.get(item, 0) for item, qty in delta.items()):
                raise ValueError("A mailbox source changed outside the prepared pickup")
            collected.update(delta)
            by_source[source] = {str(item): qty for item, qty in delta.items()}
        if not mail_delta or mail_delta != bag_delta or mail_delta != dict(collected):
            raise ValueError("Inbox, authorized attachments, and bag changes do not reconcile")
        result["items_collected"] = {str(item): qty for item, qty in mail_delta.items()}
        result["collected_by_source"] = by_source
    baseline["receipt"] = result
    setmeta(db, pickup_key(cfg), baseline)
    return result


def _diff(left, right):
    return {key: delta for key in left.keys() | right.keys()
            if (delta := left.get(key, 0) - right.get(key, 0))}
