from dataclasses import replace

import pytest

from tests.test_thin_lot_capacity import CURRENT_HOUR, INPUT, OUTPUT, _settings, _tape
from wowquant.forecasts import (
    Recipe, Session, clear_events, craft_horizon_mark_quote, craft_post_quote,
    rolling_first_ask_sequential_events,
)
from wowquant.tape import HOUR, Quote, Tape


def quote(hour, ask, flow=0, lowest_trade=None, offset=60):
    return Quote(hour * HOUR + offset, ask, ask + 1, 100, 100, flow, lowest_trade)


def test_delayed_static_post_uses_observed_quote_and_commitment_cutoff():
    item, hour = 7, 20
    tape = Tape({item: {
        hour: quote(hour, 100),
        hour + 1: quote(hour + 1, 90, 100, 99, offset=59),
        hour + 2: quote(hour + 2, 80, 100, 89),
        hour + 3: quote(hour + 3, 80, 10, 79),
        hour + 4: quote(hour + 4, 80, 100, 79),
    }})
    committed = tape.get(item, hour).ts
    end_ts = committed + 3 * HOUR

    assert craft_post_quote(tape, item, hour, committed, 1, 3) == (
        hour + 2, tape.get(item, hour + 2),
    )
    assert clear_events(tape, item, hour + 2, 79, 8, end_ts=end_ts) == [(end_ts, 10)]
    assert craft_horizon_mark_quote(tape, item, hour, committed, 3) == tape.get(item, hour + 3)


def test_rolling_craft_delays_each_new_funded_lot_and_preserves_commitment_time():
    item, hour = 7, 20
    tape = Tape({item: {
        hour: quote(hour, 100),
        hour + 1: quote(hour + 1, 80, 100, 99),
        hour + 2: quote(hour + 2, 80, 10, 79),
        hour + 3: quote(hour + 3, 70, 100, 79),
        hour + 4: quote(hour + 4, 70, 100, 69),
        hour + 5: quote(hour + 5, 70, 10, 69),
    }})
    committed = tape.get(item, hour).ts

    result = rolling_first_ask_sequential_events(
        tape, item, hour, 8, 100, 99, 99, 10, 2,
        purchase_to_post_lag_hours=1, horizon_hours=5,
        cycle_cost=500, faction_cut=.05,
    )

    assert result["priced_events"] == [
        (committed + 2 * HOUR, 10, 79, 79),
        (committed + 5 * HOUR, 10, 69, 69),
    ]
    first, replacement = result["cycle_summaries"]
    assert first["start_ts"] == committed
    assert first["first_post_ts"] == committed + HOUR
    assert replacement["start_ts"] == first["settled_ts"] == committed + 3 * HOUR
    assert replacement["first_post_ts"] == committed + 4 * HOUR


def test_rolling_craft_deposit_remains_locked_until_delayed_listing_expiry():
    item, hour = 7, 20
    tape = Tape({item: {h: quote(h, 100) for h in range(hour, hour + 5)}})
    committed = tape.get(item, hour).ts
    result = rolling_first_ask_sequential_events(
        tape, item, hour, 8, 100, 99, 99, 10, 1, deposit_per_unit=2,
        purchase_to_post_lag_hours=1, horizon_hours=4,
    )

    assert result["lost_deposits"] == 0
    assert result["cycle_summaries"][0]["active_listing"] == {
        "post_ts": committed + HOUR, "limit": 99,
        "expiry_ts": committed + 9 * HOUR, "locked_deposit_copper": 20,
    }


def test_craft_forecast_reports_delay_and_charges_delayed_sale_price():
    cfg = {**_settings(), "execution_mode": "continuous"}
    tape, decision_time = _tape(confirmed=48, rate=.99)
    for day in range(0, CURRENT_HOUR, 24):
        for hour in (day + 1, day + 2, day + 3):
            tape.items[OUTPUT][hour] = replace(tape.get(OUTPUT, hour), ask=80, low_trade=80)
    spec = Recipe(OUTPUT, "spell", {INPUT: 1}, 2, "test")
    infos = {INPUT: {"name": "Input", "vendor": 1}, OUTPUT: {"name": "Output", "vendor": 1}}

    def two_hour_model(lag, quote_age=0):
        session = Session(tape, {**cfg, "craft_purchase_to_post_lag_hours": lag},
                          infos, [spec], CURRENT_HOUR, decision_time + quote_age)
        return next(row for row in session.predict(spec) if row.candidate.listing_hours == 2)

    delayed = two_hour_model(1)
    fields = delayed.candidate.forecast
    assert fields["craft_purchase_to_post_lag_hours"] == 1
    assert fields["craft_funding_horizon_hours"] == 24
    assert fields["craft_first_post_observed_days"] == 7
    assert fields["craft_effective_purchase_to_post_lag_hours_median"] == 1
    assert fields["craft_first_post_ask_change_p10"] == pytest.approx(-.2)
    assert delayed.candidate.fill_probability > 0
    assert max(delayed.paths.values()) == pytest.approx(150 - delayed.candidate.cost)

    aged = two_hour_model(1, quote_age=60).candidate.forecast
    assert aged["craft_decision_quote_age_seconds"] == 60
    assert aged["craft_effective_purchase_to_post_lag_hours_median"] == pytest.approx(119 / 60)


def test_post_window_cache_keeps_fractional_lags_causal():
    import math

    from wowquant.forecasts import craft_post_window_index, craft_post_window_key

    item = 12
    first = 499000
    days = (first, first + 24, first + 48)
    rows = {
        day + offset: Quote(
            (day + offset) * HOUR + day % 7 * 11 + offset * 13,
            40 + offset, 42 + offset, 30, 15,
        )
        for day in days for offset in range(7)
    }
    tape = Tape({item: rows})
    commit_offset = 901
    horizon = 6.
    index = craft_post_window_index(tape, item, days, commit_offset, horizon)
    assert index is not None

    windows_by_key={}
    thresholds=[seconds/HOUR for seconds in index[1] if seconds>0]
    lags=[0.,.01,1.,2.,4.,5.9]
    for boundary in thresholds:
        lags.extend((boundary, math.nextafter(boundary, 0.),
                     math.nextafter(boundary, math.inf), boundary+0.00000001))
    for lag in lags:
        key = craft_post_window_key(lag, index)
        current = tuple(craft_post_quote(tape,item,day,rows[day].ts+commit_offset,lag,horizon)
                        for day in days)
        assert windows_by_key.setdefault(key,current) == current
    assert len(windows_by_key) < len(lags)
