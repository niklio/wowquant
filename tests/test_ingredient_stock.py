import pytest

from wowquant.ingredient_stock import reconcile_ingredient_stock, verified_bag_stock


NOW = 1770000100
CHARACTER = "Executor-Example"


def account(bags, observed_at=NOW - 5):
    return {
        "inventory": {
            CHARACTER: {"at": {"bags": observed_at}, "places": {"bags": bags}},
            "Other-Example": {"at": {"bags": NOW}, "places": {"bags": {4470: 900}}},
        }
    }


def snapshot(bags):
    return verified_bag_stock(account(bags), CHARACTER, NOW, maximum_age_seconds=60)


def craft(item, batches, inputs, output=1):
    return {
        "strategy": "craft", "key": f"craft:{item}", "item": item,
        "batches": batches, "quantity": batches * output, "output": output,
        "inputs": inputs,
    }


def test_campfire_repeat_purchase_uses_bagged_kits_and_wood():
    plan = [craft(279981, 331, {4470: 1})]
    stock = snapshot({"4470": 400, "279981": 81})

    result = reconcile_ingredient_stock(plan, stock)

    assert result["status"] == "READY"
    ticket, = result["tickets"]
    assert ticket["target_output_units"] == 331
    assert ticket["owned_output_units"] == 81
    assert ticket["craft_batches"] == 250
    assert ticket["craft_output_units"] == 250
    assert result["gross_inputs"] == {4470: 331}
    assert result["craft_inputs"] == result["owned_inputs"] == {4470: 250}
    assert ticket["purchase_inputs"] == result["purchase_inputs"] == {4470: 0}
    assert result["remaining_available_units"] == {4470: 150, 279981: 0}
    assert stock["quantities"] == {4470: 400, 279981: 81}
    assert plan[0]["batches"] == 331


def test_reconciliation_reserves_intermediate_and_shared_reagent_once():
    plan = [craft(10, 2, {3: 2}), craft(3, 3, {4: 1}), craft(11, 2, {4: 1})]
    result = reconcile_ingredient_stock(plan, snapshot({3: 4, 4: 3}), locked_units={4: 1})

    first, intermediate, last = result["tickets"]
    assert intermediate["owned_output_units"] == 3
    assert intermediate["craft_batches"] == 0
    assert first["owned_inputs"] == {3: 1}
    assert first["purchase_inputs"] == {3: 3}
    assert last["owned_inputs"] == {4: 2}
    assert result["owned_inputs"] == {3: 1, 4: 2}
    assert result["purchase_inputs"] == {3: 3, 4: 0}


def test_partial_finished_credit_preserves_whole_batch_and_uses_priority():
    plan = [craft(10, 3, {3: 1}, output=2), craft(11, 2, {3: 1})]
    result = reconcile_ingredient_stock(plan, snapshot({10: 3, 3: 2}))

    first, second = result["tickets"]
    assert first["owned_output_units"] == 3
    assert first["craft_batches"] == 1
    assert first["unfilled_target_output_units"] == 1
    assert first["owned_inputs"] == {3: 1}
    assert second["owned_inputs"] == second["purchase_inputs"] == {3: 1}


def test_partially_owned_sub_batch_keeps_explicit_zero_at_opening_index():
    plan = [craft(10, 1, {3: 2}, output=3), craft(20, 1, {3: 2})]
    result = reconcile_ingredient_stock(plan, snapshot({10: 2, 3: 1}))

    first, second = result["tickets"]
    assert (first["ticket_index"], second["ticket_index"]) == (0, 1)
    assert first["owned_output_units"] == 2
    assert first["craft_batches"] == first["craft_output_units"] == 0
    assert first["unfilled_target_output_units"] == 1
    assert first["craft_inputs"] == first["owned_inputs"] == first["purchase_inputs"] == {3: 0}
    assert second["craft_batches"] == 1
    assert second["owned_inputs"] == second["purchase_inputs"] == {3: 1}
    assert result["purchase_inputs"] == {3: 1}


def test_verified_empty_differs_from_missing_or_pre_mutation_stock():
    empty = snapshot({})
    missing = snapshot(None)
    stale = verified_bag_stock(account({4470: 400}, NOW - 61), CHARACTER, NOW,
                               maximum_age_seconds=60)
    future = verified_bag_stock(account({}, NOW + 1), CHARACTER, NOW,
                                maximum_age_seconds=60)
    pre_mutation = verified_bag_stock(account({4470: 400}), CHARACTER, NOW,
                                      maximum_age_seconds=60, required_after=NOW - 5)
    plan = [craft(279981, 331, {4470: 1})]

    assert empty["quantities"] == {}
    assert reconcile_ingredient_stock(plan, empty)["purchase_inputs"] == {4470: 331}
    for invalid in (missing, stale, future, pre_mutation):
        result = reconcile_ingredient_stock(plan, invalid)
        assert result["status"] == "BLOCKED"
        assert result["purchase_inputs"] is None
        assert result["tickets"] == []


@pytest.mark.parametrize("bags", [{4470: True}, {4470: -1}, {"4470": 3.5}, {4470: 1, "4470": 2}])
def test_malformed_stock_cannot_enable_purchase(bags):
    result = reconcile_ingredient_stock([craft(279981, 1, {4470: 1})], snapshot(bags))
    assert result["status"] == "BLOCKED"
    assert result["purchase_inputs"] is None


def test_finished_credit_can_be_scoped_without_creating_usable_stock():
    plan = [craft(10, 2, {3: 2}), craft(3, 3, {4: 1})]
    result = reconcile_ingredient_stock(plan, snapshot({3: 4, 10: 4}),
                                        finished_output_items={3}, locked_units={3: 1, 4: 2})
    first, second = result["tickets"]
    assert first["owned_output_units"] == 0
    assert second["owned_output_units"] == 3
    assert result["purchase_inputs"] == {3: 4, 4: 0}
    assert result["remaining_available_units"] == {3: 0, 10: 4, 4: 0}


def test_inventory_fingerprint_binds_character_and_stock_not_capture_timestamp():
    first = snapshot({4470: 400, 279981: 81})
    refreshed = verified_bag_stock(account({"279981": 81, "4470": 400, 10: 0}, NOW),
                                   CHARACTER, NOW, maximum_age_seconds=60)
    changed = snapshot({4470: 401, 279981: 81})
    other_account = {"inventory": {"Deputy-Example": account({4470: 400, 279981: 81})
                     ["inventory"][CHARACTER]}}
    other = verified_bag_stock(other_account, "Deputy-Example", NOW, maximum_age_seconds=60)

    assert refreshed["observed_at"] != first["observed_at"]
    assert refreshed["fingerprint"] == first["fingerprint"]
    assert changed["fingerprint"] != first["fingerprint"]
    assert other["fingerprint"] != first["fingerprint"]
    assert reconcile_ingredient_stock([], first)["inventory_fingerprint"] == first["fingerprint"]


def test_malformed_output_lot_cannot_enable_purchase():
    row = {**craft(279981, 331, {4470: 1}), "quantity": 330}
    result = reconcile_ingredient_stock([row], snapshot({}))
    assert result["status"] == "BLOCKED"
    assert result["purchase_inputs"] is None
