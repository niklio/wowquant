import pytest
from wowquant.report import merchant_resale_section

@pytest.mark.parametrize("ask,gain,include_gain,expected", [
    (1000, None, True, "10s / unavailable"),
    (1000, None, False, "10s / unavailable"),
    (None, 25, True, "unavailable"),
    (1000, 25, True, "10s / 25c"),
    (1000, 0, True, "10s / 0c"),
    (1000, -25, True, "10s / −25c"),
])
def test_merchant_diagnostic_keeps_unknown_gain_distinct(ask, gain, include_gain, expected):
    row = {"item": 1, "name": "Fixture SKU", "current_ask": ask}
    if include_gain:
        row["current_fee_net_gain_per_unit"] = gain
    result = {"capacity": {"diagnostics": [row]}}
    lines = merchant_resale_section(result, lambda ts: str(ts))
    rendered = next(line for line in lines if line.startswith("| Fixture SKU |"))
    assert rendered.split("|")[2].strip() == expected
