"""Conservative diagnostics for intraday input-book replenishment.

Hourly aggregate auction feeds do not expose seller or auction identities.  A
sum of their ``added`` field can therefore count the same physical inventory
again after a cancellation and relist.  It also has no price allocation.  The
only identity-free quantity supported by repeated affordable book snapshots is
the running maximum affordable depth: after buying ``q`` units, a later book
showing ``Q > q`` units must contain at least ``Q - q`` additional units, but a
drop followed by a recovery need not contain any new inventory.

These helpers intentionally do not turn raw additions into funding capacity.
They provide the conservative daily-capacity statistic that can be compared
with a complete live ladder.  Production may add a replenishment tier only
when a predeclared lower quantile of this statistic exceeds the live affordable
prefix, and every incremental unit must be priced at the tested ceiling.
"""

from __future__ import annotations

import math

import numpy as np


def depth5_price_ceiling(quote):
    """Return a safe unit-price ceiling for one provider ``depth5`` band."""
    ask=getattr(quote,"ask",0)
    depth=getattr(quote,"depth",0)
    if (isinstance(ask,bool) or not isinstance(ask,(int,float))
            or not math.isfinite(ask) or ask<=0
            or isinstance(depth,bool) or not isinstance(depth,(int,float))
            or not math.isfinite(depth) or depth<=0):
        return None
    # The provider defines depth5 as units within five percent of the floor.
    # Rounding upward prevents assigning any of those units a cheaper price.
    return int(math.ceil(float(ask)*1.05))


def identity_free_daily_capacity(quotes, price_ceiling):
    """Return the non-double-counted affordable depth supported by snapshots.

    ``added``/``sold``/``cancelled`` fields are deliberately ignored.  Without
    listing identities, assigning an aggregate outflow to old rather than
    same-interval inventory would manufacture replenishment.  Taking the
    maximum qualifying depth is equivalent to buying only positive increments
    in the running maximum and therefore cannot reuse a prior snapshot's units.
    """
    if (isinstance(price_ceiling,bool)
            or not isinstance(price_ceiling,(int,float))
            or not math.isfinite(price_ceiling) or price_ceiling<=0):
        raise ValueError("price_ceiling must be finite and positive")
    maximum=0
    for quote in quotes:
        ceiling=depth5_price_ceiling(quote)
        if ceiling is None or ceiling>price_ceiling:
            continue
        maximum=max(maximum,int(getattr(quote,"depth")))
    return maximum


def relative_daily_capacities(day_quotes, live_ask, live_price_ceiling,
                              minimum_observations=16):
    """Replay a live input-price ratio across completed historical days.

    ``day_quotes`` is an iterable of ``(opening_quote, hourly_quotes)`` pairs.
    A day's ceiling is scaled from its opening ask, which avoids treating an
    old absolute copper regime as today's executable price.  Sparse days are
    excluded rather than filled with zero or forward-filled depth.
    """
    numeric=(live_ask,live_price_ceiling)
    if (any(isinstance(value,bool) or not isinstance(value,(int,float))
            or not math.isfinite(value) or value<=0 for value in numeric)
            or type(minimum_observations) is not int
            or minimum_observations<1):
        raise ValueError("invalid relative-capacity settings")
    ratio=float(live_price_ceiling)/float(live_ask)
    capacities=[]
    for opening,quotes in day_quotes:
        rows=list(quotes)
        ask=getattr(opening,"ask",0) if opening is not None else 0
        if (not ask or len(rows)<minimum_observations):
            continue
        capacities.append(identity_free_daily_capacity(
            rows,float(ask)*ratio
        ))
    return capacities


def replenishment_diagnostic(day_quotes, live_levels, live_ask,
                             live_price_ceiling, quantile=.25,
                             minimum_observations=16):
    """Compare historical non-reused depth with today's executable prefix.

    The returned increment is the only quantity eligible for a future daily
    replenishment tier.  It is zero when the complete live affordable prefix is
    already at least as large as the lower-quantile historical daily maximum.
    Raw aggregate additions are reported as unsupported by construction.
    """
    if (isinstance(quantile,bool) or not isinstance(quantile,(int,float))
            or not math.isfinite(quantile) or not 0<=quantile<=1):
        raise ValueError("quantile must be between zero and one")
    levels=[]
    for level in live_levels:
        if not isinstance(level,(list,tuple)) or len(level)<2:
            raise ValueError("live levels must contain price and quantity")
        price,quantity=level[:2]
        if (isinstance(price,bool) or isinstance(quantity,bool)
                or not isinstance(price,(int,float))
                or not isinstance(quantity,(int,float))
                or not math.isfinite(price) or not math.isfinite(quantity)
                or price<=0 or quantity<0):
            raise ValueError("invalid live level")
        levels.append((float(price),int(quantity)))
    live_units=sum(quantity for price,quantity in levels
                   if price<=live_price_ceiling)
    paths=relative_daily_capacities(
        day_quotes,live_ask,live_price_ceiling,minimum_observations
    )
    supported=(int(math.floor(float(np.quantile(paths,quantile))))
               if paths else 0)
    incremental=max(0,supported-live_units)
    return {
        "method":"identity-free running-maximum affordable depth",
        "raw_additions_used":False,
        "price_allocation":"all incremental units at tested ceiling",
        "daily_path_count":len(paths),
        "zero_path_count":sum(value==0 for value in paths),
        "daily_capacity_paths":paths,
        "daily_capacity_p25":(
            float(np.quantile(paths,.25)) if paths else None
        ),
        "daily_capacity_p50":(
            float(np.quantile(paths,.50)) if paths else None
        ),
        "selected_quantile":float(quantile),
        "selected_historical_capacity":supported,
        "live_affordable_prefix_units":live_units,
        "supported_incremental_daily_units":incremental,
        "hard_daily_capacity_units":max(live_units,supported),
        "note":(
            "Aggregate additions lack price and identity allocation; repeated "
            "depth is never summed."
        ),
    }
