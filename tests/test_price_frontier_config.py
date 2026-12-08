import json

import pytest

from wowquant.store import config


def write_config(tmp_path, mutate):
    payload = config()
    mutate(payload)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload))
    return path


def test_production_price_frontier_configuration_is_valid():
    payload = config()
    assert payload["price_frontier_enabled"] is True
    assert payload["price_discount_grid"] == [.01, .02, .05, .10, .15]
    assert payload["price_frontier_max_evaluated_lots"] == 160
    assert payload["price_frontier_max_lot_states"] == 12
    assert payload["price_frontier_max_states_per_item"] == 16
    assert payload["minimum_daily_equity_turnover"] == 3.0
    assert payload["joint_target_attainment"] is True
    assert payload["craft_purchase_to_post_lag_hours"] == 1


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda row: row.update(price_frontier_enabled=1), "price_frontier_enabled"),
        (lambda row: row.update(joint_target_attainment=1), "joint_target_attainment"),
        (lambda row: row.update(portfolio_target_role="floor"), "portfolio_target_role"),
        (lambda row: row.update(craft_purchase_to_post_lag_hours=True), "craft_purchase_to_post_lag_hours"),
        (lambda row: row.update(craft_purchase_to_post_lag_hours=24), "craft_purchase_to_post_lag_hours"),
        (lambda row: row.update(price_discount_grid=[.05, .02]), "strictly increasing"),
        (lambda row: row.update(price_discount_grid=[0]), "between zero and one"),
        (lambda row: row.update(price_frontier_max_evaluated_lots=0), "positive integer"),
        (lambda row: row.update(price_frontier_max_lot_states=0), "positive integer"),
        (lambda row: row.update(price_frontier_max_states_per_item=0), "positive integer"),
    ],
)
def test_invalid_price_frontier_configuration_is_rejected(tmp_path, mutate, message):
    path = write_config(tmp_path, mutate)
    with pytest.raises(ValueError, match=message):
        config(path)
