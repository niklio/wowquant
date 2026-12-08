import json

from wowquant.lua_data import loads
from wowquant.mail_pickup import claim_mail_pickup, exact_pickup_attachments


def test_oversized_checkout_gets_a_mail_pickup_wave_within_observed_slots():
    orders = [
        ("coarse", {2836: 2}, 477),
        ("wheel", {2835: 1, 2840: 1}, 3),
        ("aid", {1251: 3, 159: 1}, 90),
    ]
    paid_mail = {2836: 954, 2835: 3, 2840: 3, 159: 90}
    stacks = dict.fromkeys(paid_mail, 20)

    result = claim_mail_pickup(orders, {1251: 460}, paid_mail, stacks, 31)

    assert result["pickup_caps"] == {2835: 3, 2840: 3, 159: 90, 2836: 460}
    assert result["ordinary_slots_used_upper_bound"] == 30
    assert result["ordinary_slots_reserved_for_output"] == 1
    assert result["planned_orders"] == [
        {"ticket_key": "wheel", "batches_supported": 3},
        {"ticket_key": "aid", "batches_supported": 90},
        {"ticket_key": "coarse", "batches_supported": 230},
    ]


def test_mail_pickup_uses_shared_stock_once():
    orders = [("a", {1: 2, 2: 1}, 5), ("b", {1: 2, 3: 1}, 5)]
    result = claim_mail_pickup(orders, {1: 10}, {2: 5, 3: 5}, {2: 20, 3: 20}, 3)
    assert result["pickup_caps"] == {2: 5}


def test_attachment_plan_matches_complete_lua_snapshot_with_unrelated_returns():
    raw = loads("""Mailbox = {
        character = "Steve", realm = "?", house = 111, complete = true,
        at = 100, loaded = 3, total = 3,
        buyerLetters = {
            {index = 2, attachments = {{slot = 1, item = 2836, quantity = 20}}},
            {index = 3, attachments = {{slot = 1, item = 2836, quantity = 14},
                                        {slot = 2, item = 2836, quantity = 20}}},
        },
    }""")
    mailbox = json.loads(json.dumps(raw["Mailbox"]))
    counts = {2836: 54, 7964: 134}
    plan = exact_pickup_attachments(mailbox, "Steve-?", 111, 100, counts, {2836: 34})
    assert plan["letters"] == [{"inbox_index_hint": 3, "attachments": [
        {"slot_hint": 2, "item": 2836, "quantity": 20},
        {"slot_hint": 1, "item": 2836, "quantity": 14},
    ]}]
    assert exact_pickup_attachments(mailbox, "Steve-?", 111, 101, counts, {2836: 34}) is None
    assert exact_pickup_attachments(mailbox, "Steve-?", 111, 100, {2836: 74}, {2836: 34}) is None
    assert exact_pickup_attachments(mailbox, "Steve-?", 111, 100, counts, {2836: 35}) is None

    mailbox["buyerLetters"]["1"]["attachments"]["1"]["quantity"] = 6
    for attachment in mailbox["buyerLetters"]["2"]["attachments"].values():
        attachment["quantity"] = 5
    selected = exact_pickup_attachments(mailbox, "Steve-?", 111, 100, {2836: 16}, {2836: 10})
    assert [row["quantity"] for row in selected["letters"][0]["attachments"]] == [5, 5]
