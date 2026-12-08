from types import SimpleNamespace

import pytest

from wowquant.replenishment import (
    depth5_price_ceiling,
    identity_free_daily_capacity,
    relative_daily_capacities,
    replenishment_diagnostic,
)


def quote(ask,depth,**fields):
    return SimpleNamespace(ask=ask,depth=depth,**fields)


def test_depth5_ceiling_is_rounded_up():
    assert depth5_price_ceiling(quote(101,20))==107
    assert depth5_price_ceiling(quote(0,20)) is None
    assert depth5_price_ceiling(quote(100,0)) is None


def test_repeated_or_recovered_depth_is_not_summed():
    rows=[
        quote(100,100,added=100),
        quote(100,150,added=500),
        quote(100,40,added=0),
        quote(100,150,added=800),
    ]
    # Only the running maximum is identity-free.  The final recovery could be
    # the same inventory seen at the second snapshot.
    assert identity_free_daily_capacity(rows,105)==150


def test_raw_additions_cannot_increase_supported_capacity():
    small=[quote(100,25,added=0),quote(100,25,added=0)]
    huge=[quote(100,25,added=100000),quote(100,25,added=100000)]
    assert identity_free_daily_capacity(small,105)==25
    assert identity_free_daily_capacity(huge,105)==25


def test_price_ceiling_filters_unaffordable_depth():
    rows=[quote(100,20),quote(110,1000),quote(99,30)]
    assert identity_free_daily_capacity(rows,105)==30


def test_relative_price_replay_and_sparse_day_exclusion():
    days=[
        (quote(200,1),[quote(200,10)]*16),
        (quote(100,1),[quote(100,30)]*16),
        (quote(100,1),[quote(100,999)]*15),
    ]
    # Live willingness to pay 110 on an ask of 100 maps to 220 and 110.
    assert relative_daily_capacities(days,100,110)==[10,30]


def test_live_complete_prefix_dominates_smaller_historical_p25():
    days=[(quote(100,1),[quote(100,units)]*16)
          for units in (20,30,40,50)]
    result=replenishment_diagnostic(
        days,[(100,60),(110,20),(150,500)],100,110
    )
    assert result["daily_capacity_p25"]==pytest.approx(27.5)
    assert result["live_affordable_prefix_units"]==80
    assert result["supported_incremental_daily_units"]==0
    assert result["hard_daily_capacity_units"]==80
    assert result["raw_additions_used"] is False


def test_only_lower_quantile_excess_can_be_incremental():
    days=[(quote(100,1),[quote(100,units)]*16)
          for units in (100,120,140,160)]
    result=replenishment_diagnostic(
        days,[(100,50)],100,105,quantile=.25
    )
    assert result["selected_historical_capacity"]==115
    assert result["supported_incremental_daily_units"]==65
    assert result["hard_daily_capacity_units"]==115


@pytest.mark.parametrize("ceiling",[0,-1,float("nan"),True])
def test_invalid_price_ceiling_fails_closed(ceiling):
    with pytest.raises(ValueError):
        identity_free_daily_capacity([],ceiling)
