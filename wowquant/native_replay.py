"""Native kernels for historical auction-flow replay and lot accounting."""

import ctypes as c
import math

from .store import ROOT
from .tape import HOUR, Quote


class QuoteRow(c.Structure):
    _fields_=[("timestamp",c.c_double),("ask",c.c_double),("sure",c.c_double),
              ("lowest_trade",c.c_double),("added",c.c_double),
              ("first_trade",c.c_int),("trade_count",c.c_int),("observed",c.c_int)]


class ConfirmedTrade(c.Structure):
    _fields_=[("price",c.c_double),("units",c.c_double)]


class VolumeResult(c.Structure):
    _fields_=[("sold",c.c_double),("started",c.c_int)]


lib=c.CDLL(str(ROOT/"native/forecast/replay.dylib"))
volume=lib.rolling_volume
volume.argtypes=[c.POINTER(QuoteRow),c.c_int,c.POINTER(ConfirmedTrade),
                 *([c.c_double]*7),c.c_int,*([c.c_double]*4),c.c_int]
volume.restype=VolumeResult


def packed_window(tape,item,first,last):
    cache=getattr(tape,"_native_volume_windows",None)
    if cache is None:
        cache={}
        tape._native_volume_windows=cache
    key=(item,first,last)
    if key not in cache:
        rows=[]
        trades=[]
        for hour in range(first,last+1):
            quote=tape.get(item,hour)
            if not quote:
                rows.append(QuoteRow())
                continue
            if type(quote) is not Quote:
                return None
            detail=quote.sure_trades
            rows.append(QuoteRow(
                quote.ts,quote.ask,quote.sure or 0,quote.low_trade or 0,
                quote.added or 0,len(trades),len(detail) if detail is not None else -1,1,
            ))
            if detail:
                trades.extend(ConfirmedTrade(*trade) for trade in detail)
        cache[key]=((QuoteRow*len(rows))(*rows),(ConfirmedTrade*len(trades))(*trades))
    return cache[key]


class ReplayFill(c.Structure):
    _fields_=[("timestamp",c.c_double),("units",c.c_double),
              ("historical_limit",c.c_double),("live_limit",c.c_double),("cycle",c.c_int)]


class ReplayPosting(c.Structure):
    _fields_=[("limit",c.c_double),("live_limit",c.c_double)]


class ReplayCycle(c.Structure):
    _fields_=[(key,c.c_double) for key in (
        "start","first_post","completion","settled","sold","receipts","gross","lost","remaining"
    )]+[(key,c.c_int) for key in ("posted","canceled","expired")]


class ReplaySummary(c.Structure):
    _fields_=[(key,c.c_double) for key in (
        "gross","lost","unavailable","ending_units","active_post_time","active_expiry","active_limit"
    )]+[(key,c.c_int) for key in (
        "posted","canceled","expired","started","completed","fills","active","funding_exhausted"
    )]


funded=lib.rolling_funded
funded.argtypes=[*volume.argtypes,*([c.c_double]*3),c.c_int,
                 c.POINTER(ReplayCycle),c.POINTER(ReplayPosting),c.POINTER(ReplayFill)]
funded.restype=ReplaySummary


class AllocationStats(c.Structure):
    _fields_=[(key,c.c_double) for key in ("sold","receipts","release","occupancy","maximum_cycle_gross")]


allocation_stats=lib.allocation_stats
allocation_stats.argtypes=[ReplaySummary,c.POINTER(ReplayCycle),c.POINTER(ReplayFill),*([c.c_double]*6)]
allocation_stats.restype=AllocationStats


class CompactReplay:
    __slots__=("result","cycles","posts","fills","lot","deposit","lagged","stats")

    def __init__(self,result,cycles,posts,fills,lot,deposit,lagged,occupancy):
        self.result=result
        self.cycles=c.string_at(c.addressof(cycles),c.sizeof(ReplayCycle)*result.started)
        self.posts=c.string_at(c.addressof(posts),c.sizeof(ReplayPosting)*result.posted)
        self.fills=c.string_at(c.addressof(fills),c.sizeof(ReplayFill)*result.fills)
        self.lot=lot
        self.deposit=deposit
        self.lagged=lagged
        self.stats=allocation_stats(result,cycles,fills,lot,*occupancy)

    def materialize(self):
        result=self.result
        cycles=(ReplayCycle*result.started).from_buffer_copy(self.cycles)
        posts=(ReplayPosting*result.posted).from_buffer_copy(self.posts)
        fills=(ReplayFill*result.fills).from_buffer_copy(self.fills)
        return decode_funded(result,cycles,posts,fills,self.lot,self.deposit,self.lagged)

    def __getitem__(self,key):
        field={
            "cycles_started":"started","gross_posting_deposits":"gross","lost_deposits":"lost",
            "postings":"posted","cancellations":"canceled","expirations":"expired",
            "cycle_funding_exhausted":"funding_exhausted",
        }[key]
        return getattr(self.result,field)


def optional_time(stamp):
    return None if math.isnan(stamp) else stamp


def decode_funded(result,cycles,posts,fills,lot,deposit_per_unit,lagged):
    priced=[]
    cycle_events=[[] for _ in range(result.started)]
    cycle_priced=[]
    for fill in fills[:result.fills]:
        event=(int(fill.timestamp),fill.units,int(fill.historical_limit),int(fill.live_limit))
        priced.append(event)
        cycle_events[fill.cycle].append(event)
        cycle_priced.append((fill.cycle,*event))
    cycle_summaries=[]
    for cycle,row in enumerate(cycles[:result.started]):
        summary={
            "cycle":cycle,"start_ts":row.start,
            "completion_ts":optional_time(row.completion),"settled_ts":optional_time(row.settled),
            "sold_units":row.sold,"fee_net_receipts":row.receipts,
            "gross_posting_deposits":row.gross,"lost_deposits":row.lost,
            "postings":row.posted,"cancellations":row.canceled,"expirations":row.expired,
            "remaining_units":row.remaining,"priced_events":cycle_events[cycle],
        }
        if lagged:
            summary["first_post_ts"]=optional_time(row.first_post)
        cycle_summaries.append(summary)
    if result.active:
        cycle_summaries[-1]["active_listing"]={
            "post_ts":result.active_post_time,"limit":int(result.active_limit),
            "expiry_ts":result.active_expiry,
            "locked_deposit_copper":result.ending_units*float(deposit_per_unit),
        }
    return {
        "events":[event[:2] for event in priced],"priced_events":priced,
        "cycle_priced_events":cycle_priced,"gross_posting_deposits":result.gross,
        "lost_deposits":result.lost,"postings":result.posted,
        "cancellations":result.canceled,"expirations":result.expired,
        "limits":[int(post.limit) for post in posts[:result.posted]],
        "live_equivalent_limits":[int(post.live_limit) for post in posts[:result.posted]],
        "deposit_cash_exhausted":False,
        "cycle_funding_exhausted":bool(result.funding_exhausted),
        "unavailable_hours":result.unavailable,"cycles_started":result.started,
        "cycles_completed":result.completed,"cycle_summaries":cycle_summaries,
        "total_started_units":float(result.started)*float(lot),
        "ending_units":result.ending_units,"sequential_recycling_exact":True,
    }


def native_replay(tape,item,hour,duration,live_ask,target,one_copper_target,lot,
                  maximum_cycles,deposit_per_unit=0.,queue_multiple=1.,post_ts=None,
                  future_competition_multiple=0.,cancel_mail_latency_hours=1.,
                  sale_settlement_hours=1.,horizon_hours=24.,absolute_target_cap=False,
                  cycle_cost=None,faction_cut=None,per_cycle_gross_posting_deposit_limit=None,
                  purchase_to_post_lag_hours=0,normalize_posting_prices=True, _volume_only=False,
                  _allocation_occupancy=None):
    args=(
        tape,item,hour,duration,live_ask,target,one_copper_target,lot,maximum_cycles,
        deposit_per_unit,queue_multiple,post_ts,future_competition_multiple,
        cancel_mail_latency_hours,sale_settlement_hours,horizon_hours,absolute_target_cap,
        cycle_cost,faction_cut,per_cycle_gross_posting_deposit_limit,
        purchase_to_post_lag_hours,normalize_posting_prices,_volume_only,
    )
    if (per_cycle_gross_posting_deposit_limit is not None
            or (_volume_only and cycle_cost is not None)
            or (not _volume_only and (cycle_cost is None or faction_cut is None))):
        return _python(*args)
    opening=tape.get(item,hour)
    if not opening or opening.ask<=0:
        return _python(*args)
    start=max(opening.ts,post_ts or opening.ts)
    horizon=start+float(horizon_hours)*HOUR
    last=(math.floor(horizon/HOUR)+1 if purchase_to_post_lag_hours
          else hour+int(math.ceil(float(horizon_hours))))
    packed=packed_window(tape,item,hour,last)
    if packed is None:
        return _python(*args)
    quotes,trades=packed
    shared=(
        quotes,len(quotes),trades,start,horizon,duration*HOUR,live_ask,target,
        one_copper_target,lot,maximum_cycles,cancel_mail_latency_hours*HOUR,
        sale_settlement_hours*HOUR,purchase_to_post_lag_hours*HOUR,
        future_competition_multiple,int(absolute_target_cap),
    )
    if _volume_only:
        result=volume(*shared)
        return {"cycles_started":result.started,"sold_units":result.sold}
    cycles=(ReplayCycle*(len(quotes)+1))()
    posts=(ReplayPosting*(len(quotes)+1))()
    fills=(ReplayFill*len(quotes))()
    result=funded(*shared,deposit_per_unit,cycle_cost,1-faction_cut,
                  int(normalize_posting_prices),cycles,posts,fills)
    if _allocation_occupancy is not None:
        return CompactReplay(result,cycles,posts,fills,lot,deposit_per_unit,
                             bool(purchase_to_post_lag_hours),_allocation_occupancy)
    return decode_funded(result,cycles,posts,fills,lot,deposit_per_unit,
                         bool(purchase_to_post_lag_hours))


from .forecasts import rolling_first_ask_sequential_events as _python


class StaticClear(c.Structure):
    _fields_=[("timestamp",c.c_double),("units",c.c_double)]


class StaticPath(c.Structure):
    _fields_=[("opening_ts",c.c_double),("sale_price",c.c_double),
              ("first_event",c.c_int),("event_count",c.c_int)]


class StaticLot(c.Structure):
    _fields_=[("sold",c.c_double),("receipts",c.c_double),("occupied",c.c_double)]


_static_fills=lib.static_lot_paths
_static_fills.argtypes=[c.POINTER(StaticPath),c.c_int,c.POINTER(StaticClear),
                        *([c.c_double]*6),c.c_int,c.POINTER(StaticLot)]
_static_fills.restype=None


class StaticReplay:
    def __init__(self, inputs):
        rows=[]
        events=[]
        for opening_ts,sale_price,clears in inputs:
            rows.append(StaticPath(opening_ts,sale_price,len(events),len(clears)))
            events.extend(StaticClear(*clear) for clear in clears)
        self.paths=(StaticPath*len(rows))(*rows)
        self.events=(StaticClear*len(events))(*events)
        self.results=(StaticLot*len(rows))()

    def __call__(self, lot, fee_factor, interval, commitment_offset, settlement,
                 weighted_post, continuous):
        _static_fills(self.paths,len(self.paths),self.events,lot,fee_factor,
                      interval,commitment_offset,settlement,weighted_post,int(continuous),
                      self.results)
        return self.results


class StaticDayRisk(c.Structure):
    _fields_=[("mark",c.c_double),("maximum_clear_units",c.c_double),("expired",c.c_int)]


class StaticDayOutcome(c.Structure):
    _fields_=[(key,c.c_double) for key in ("pnl","fraction","sold","release","receipts")]


_static_payoffs=lib.static_day_payoffs
_static_payoffs.argtypes=[c.POINTER(StaticLot),c.POINTER(StaticDayRisk),c.c_int,
                          *([c.c_double]*11),c.c_int,c.c_int,c.POINTER(StaticDayOutcome)]
_static_payoffs.restype=None


def static_risk_array(inputs):
    risks=[StaticDayRisk(mark,maximum,int(expired)) for mark,maximum,expired in inputs]
    return (StaticDayRisk*len(risks))(*risks)


def static_payoffs(fills,risks,lot,batches,output,cost,deposit,unit_receipt,interval,duration,
                   settlement,horizon,unsold_extra,continuous,lagged):
    out=(StaticDayOutcome*len(fills))()
    _static_payoffs(fills,risks,len(fills),lot,batches,output,cost,deposit,unit_receipt,interval,
                    duration,settlement,horizon,unsold_extra,int(continuous),int(lagged),out)
    return out
