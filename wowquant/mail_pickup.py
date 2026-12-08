"""Pack an already-paid claim pickup into verified ordinary bag space."""

from collections import defaultdict
from collections.abc import Mapping


def claim_mail_pickup(orders, bag, mail, stacks, free_slots):
    """Return one conservative collection tranche without using stack headroom."""
    if not mail or free_slots < 2:
        return None
    available = dict(bag)
    mail = dict(mail)
    picked = defaultdict(int)
    budget = free_slots - 1
    planned = []

    def needed(inputs, batches):
        return {item: missing for item, amount in inputs.items()
                if (missing := amount * batches - available.get(item, 0)) > 0}

    def slots(quantities):
        return sum((amount + stacks[item] - 1) // stacks[item] for item, amount in quantities.items())

    def fits(quantities):
        return (all(amount <= mail.get(item, 0) and stacks.get(item, 0) > 0
                    for item, amount in quantities.items())
                and slots(quantities) <= budget)

    def full_order_priority(order):
        _, inputs, batches = order
        quantities = needed(inputs, batches)
        return slots(quantities) if fits(quantities) else float("inf")

    for ticket, inputs, maximum in sorted(orders, key=full_order_priority):
        low, high = 0, maximum
        while low < high:
            middle = (low + high + 1) // 2
            if fits(needed(inputs, middle)):
                low = middle
            else:
                high = middle - 1
        if not low:
            continue
        quantities = needed(inputs, low)
        for item, amount in quantities.items():
            picked[item] += amount
            mail[item] -= amount
            available[item] = available.get(item, 0) + amount
        for item, per_batch in inputs.items():
            available[item] -= low * per_batch
        budget -= slots(quantities)
        planned.append({"ticket_key": ticket, "batches_supported": low})

    if not picked:
        return None
    return {
        "pickup_caps": dict(picked),
        "planned_orders": planned,
        "ordinary_slots_used_upper_bound": free_slots - 1 - budget,
        "ordinary_slots_reserved_for_output": 1,
        "leave_excess_in_mail": True,
    }


def exact_pickup_attachments(mailbox, character, house, observed_at, mail_counts, caps):
    """Map an authorized quantity to whole buyer-mail attachments from the same inbox snapshot."""
    def rows(table):
        return table.values() if isinstance(table, Mapping) else table if isinstance(table, list) else None

    name, _, realm = character.partition("-")
    letters = rows(mailbox.get("buyerLetters"))
    loaded = mailbox.get("loaded")
    if (mailbox.get("complete") is not True or mailbox.get("at") != observed_at
            or mailbox.get("character") != name or mailbox.get("realm") != realm
            or mailbox.get("house") != house or letters is None
            or type(loaded) is not int or loaded != mailbox.get("total")):
        return None

    by_item = defaultdict(list)
    seen_indexes = set()
    for letter in letters:
        attachments = rows(letter.get("attachments")) if isinstance(letter, Mapping) else None
        if attachments is None:
            return None
        index = letter.get("index")
        if type(index) is not int or not 1 <= index <= loaded or index in seen_indexes:
            return None
        seen_indexes.add(index)
        seen_slots = set()
        for row in attachments:
            if not isinstance(row, Mapping):
                return None
            slot, item, quantity = row.get("slot"), row.get("item"), row.get("quantity")
            if (type(slot) is not int or slot <= 0 or slot in seen_slots or type(item) is not int
                    or item <= 0 or type(quantity) is not int or quantity <= 0):
                return None
            seen_slots.add(slot)
            by_item[item].append((index, slot, quantity))

    pickup = defaultdict(list)
    for item, cap in sorted(caps.items()):
        options = by_item[item]
        if sum(quantity for _, _, quantity in options) != mail_counts.get(item):
            return None
        combinations = {0: None}
        for row in sorted(options, key=lambda row: (row[2], row[0], row[1]), reverse=True):
            quantity = row[2]
            combinations.update({
                current + quantity: (current, row) for current in combinations
                if current + quantity <= cap and current + quantity not in combinations
            })
            if cap in combinations:
                break
        if cap not in combinations:
            return None
        remaining = cap
        while remaining:
            remaining, (index, slot, quantity) = combinations[remaining]
            pickup[index].append({"slot_hint": slot, "item": item, "quantity": quantity})
    return {
        "mail_observed_at": observed_at,
        "verify_each_letter_and_attachment_before_pickup": True,
        "letters": [{"inbox_index_hint": index,
                     "attachments": sorted(rows, key=lambda row: row["slot_hint"], reverse=True)}
                    for index, rows in sorted(pickup.items(), reverse=True)],
    }
