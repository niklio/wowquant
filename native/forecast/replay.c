#include <math.h>
#include <stdint.h>

#define HOUR 3600.0

typedef struct {
    double timestamp;
    double ask;
    double sure;
    double lowest_trade;
    double added;
    int first_trade;
    int trade_count;
    int observed;
} QuoteRow;

typedef struct {
    double price;
    double units;
} ConfirmedTrade;

typedef struct {
    double sold;
    int started;
} VolumeResult;

static double compatible_units(const QuoteRow *row, const ConfirmedTrade *trades, double limit) {
    if (row->trade_count < 0)
        return row->lowest_trade >= limit ? row->sure : 0;
    double units = 0;
    for (int i = 0; i < row->trade_count; i++) {
        const ConfirmedTrade *trade = &trades[row->first_trade + i];
        if (trade->price >= limit)
            units += trade->units;
    }
    return units;
}

static double posting_price(double ask, double live_ask, double target, double anchor,
                            int absolute_cap) {
    const double undercut = floor(ask) - 1;
    if (absolute_cap)
        return fmax(1, fmin(undercut, target));
    if (target == anchor)
        return fmax(1, undercut);
    return fmax(1, fmin(undercut, floor(ask * (target / live_ask))));
}

VolumeResult rolling_volume(const QuoteRow *quotes, int count, const ConfirmedTrade *trades,
                            double start, double horizon, double duration, double live_ask,
                            double target, double anchor, double lot, int maximum_cycles,
                            double cancel_latency, double settlement, double purchase_lag,
                            double future_competition, int absolute_cap) {
    VolumeResult result = {0, 0};
    if (count <= 0 || !quotes[0].observed || quotes[0].ask <= 0)
        return result;
    double remaining = lot;
    double ready = start + purchase_lag;
    double expiry = start + duration;
    double queue = 0;
    double limit = posting_price(quotes[0].ask, live_ask, target, anchor, absolute_cap);
    int active = purchase_lag == 0;
    result.started = 1;
    for (int i = 1; i < count; i++) {
        const QuoteRow *before = &quotes[i - 1];
        const QuoteRow *after = &quotes[i];
        if (!before->observed || (!after->observed && purchase_lag == 0))
            continue;
        const double boundary = fmax(start, before->timestamp);
        if (boundary >= horizon)
            break;
        if (active && (expiry <= boundary || (before->ask > 0 && before->ask <= limit))) {
            active = 0;
            ready = boundary + cancel_latency;
        }
        if (!active && remaining > 0) {
            if (boundary >= ready && before->ask > 0) {
                limit = posting_price(before->ask, live_ask, target, anchor, absolute_cap);
                expiry = boundary + duration;
                active = 1;
                queue = 0;
            }
        } else if (!active && remaining <= 0 && boundary >= ready
                   && boundary + purchase_lag < horizon && result.started < maximum_cycles) {
            result.started++;
            remaining = lot;
            ready = boundary + purchase_lag;
            if (purchase_lag == 0 && before->ask > 0) {
                limit = posting_price(before->ask, live_ask, target, anchor, absolute_cap);
                expiry = boundary + duration;
                active = 1;
                queue = 0;
            }
        }
        if (!after->observed || !active)
            continue;
        const double span = after->timestamp - before->timestamp;
        if (before->timestamp < start || after->timestamp > horizon || span <= 0 ||
            span > 1.5 * HOUR || after->timestamp > expiry ||
            (future_competition > 0 && after->ask < limit))
            continue;
        const double compatible = compatible_units(after, trades, limit);
        if (compatible <= 0)
            continue;
        if (future_competition > 0 && after->ask == limit && after->added > 0)
            queue += ceil(future_competition * after->added);
        const double ahead = fmin(queue, compatible);
        queue -= ahead;
        const double units = fmin(remaining, compatible - ahead);
        if (units <= 0)
            continue;
        result.sold += units;
        remaining -= units;
        if (remaining <= 1e-12) {
            remaining = 0;
            ready = after->timestamp + settlement;
            active = 0;
        }
    }
    return result;
}

typedef struct {
    double timestamp;
    double units;
    double historical_limit;
    double live_limit;
    int cycle;
} ReplayFill;

typedef struct {
    double limit;
    double live_limit;
} ReplayPosting;

typedef struct {
    double start;
    double first_post;
    double completion;
    double settled;
    double sold;
    double receipts;
    double gross;
    double lost;
    double remaining;
    int posted;
    int canceled;
    int expired;
} ReplayCycle;

typedef struct {
    double gross;
    double lost;
    double unavailable;
    double ending_units;
    double active_post_time;
    double active_expiry;
    double active_limit;
    int posted;
    int canceled;
    int expired;
    int started;
    int completed;
    int fills;
    int active;
    int funding_exhausted;
} ReplaySummary;

static void post_auction(
    ReplaySummary *result, ReplayCycle *cycle, ReplayPosting *posts,
    double ask, double boundary, double duration, double original_ask,
    double live_ask, double target, double anchor, double deposit,
    double purchase_lag, int absolute_cap, int normalize_posting,
    double *limit, double *live_limit, double *expiry, double *queue, int *active,
    double *posting_ts) {
    if (ask <= 0 || cycle->remaining <= 0)
        return;
    *limit = posting_price(ask, live_ask, target, anchor, absolute_cap);
    if (absolute_cap || !normalize_posting)
        *live_limit = *limit;
    else if (purchase_lag)
        *live_limit = fmax(1, floor(*limit * live_ask / original_ask));
    else if (cycle->posted == 0)
        *live_limit = trunc(target);
    else
        *live_limit = fmax(1, fmin(trunc(live_ask) - 1,
                                  floor(*limit * live_ask / original_ask)));

    const double charge = cycle->remaining * deposit;
    cycle->gross += charge;
    result->gross += charge;
    if (purchase_lag && isnan(cycle->first_post))
        cycle->first_post = boundary;
    cycle->posted++;
    posts[result->posted++] = (ReplayPosting){*limit, *live_limit};
    *queue = 0;
    *active = 1;
    *posting_ts = boundary;
    *expiry = boundary + duration;
}

static ReplayCycle open_cycle(double start, double lot) {
    return (ReplayCycle){
        .start = start, .first_post = NAN, .completion = NAN,
        .settled = NAN, .remaining = lot
    };
}

ReplaySummary rolling_funded(
    const QuoteRow *quotes, int count, const ConfirmedTrade *trades,
    double start, double horizon, double duration, double live_ask, double target,
    double anchor, double lot, int maximum_cycles, double cancel_latency,
    double settlement, double purchase_lag, double future_competition,
    int absolute_cap, double deposit, double cycle_cost, double fee_factor,
    int normalize_posting, ReplayCycle *cycles, ReplayPosting *posts, ReplayFill *fills) {
    ReplaySummary result = {0};
    if (count <= 0 || !quotes[0].observed || quotes[0].ask <= 0)
        return result;
    const double orig_ask = quotes[0].ask;
    int active = 0;
    double ready = start + purchase_lag;
    double expiry = NAN;
    double limit = 0;
    double live_limit = 0;
    double posting_ts = NAN;
    double queue = 0;
    ReplayCycle *current = &cycles[result.started++];
    *current = open_cycle(start, lot);

#define POST(ask, boundary) post_auction(&result, current, posts, (ask), (boundary), duration, \
    orig_ask, live_ask, target, anchor, deposit, purchase_lag, absolute_cap, normalize_posting, \
    &limit, &live_limit, &expiry, &queue, &active, &posting_ts)

    if (!purchase_lag)
        POST(orig_ask, start);
    for (int i = 1; i < count; i++) {
        const QuoteRow *before = &quotes[i - 1];
        const QuoteRow *after = &quotes[i];
        if (!before->observed || (!after->observed && !purchase_lag))
            continue;
        const double boundary = fmax(start, before->timestamp);
        if (boundary >= horizon)
            break;
        if (active && expiry <= boundary) {
            const double amount = current->remaining * deposit;
            current->lost += amount;
            result.lost += amount;
            current->expired++;
            result.expired++;
            active = 0;
            ready = boundary + cancel_latency;
        }
        if (active && before->ask > 0 && before->ask <= limit) {
            const double amount = current->remaining * deposit;
            current->lost += amount;
            result.lost += amount;
            current->canceled++;
            result.canceled++;
            active = 0;
            ready = boundary + cancel_latency;
        }
        if (!active && current->remaining > 0) {
            if (boundary >= ready)
                POST(before->ask, boundary);
        } else if (!active && current->remaining <= 0 && boundary >= ready
                   && boundary + purchase_lag < horizon && result.started < maximum_cycles) {
            if (current->receipts + 1e-9 < cycle_cost + current->lost) {
                result.funding_exhausted = 1;
            } else {
                current = &cycles[result.started++];
                *current = open_cycle(boundary, lot);
                ready = boundary + purchase_lag;
                if (!purchase_lag)
                    POST(before->ask, boundary);
            }
        }
        if (!after->observed)
            continue;
        if (!active) {
            result.unavailable += fmax(0, fmin(after->timestamp, horizon) - boundary) / HOUR;
            continue;
        }
        const double span = after->timestamp - before->timestamp;
        if (before->timestamp < start || after->timestamp > horizon || span <= 0 ||
            span > 1.5 * HOUR || after->timestamp > expiry ||
            (future_competition > 0 && after->ask < limit))
            continue;
        const double compatible = compatible_units(after, trades, limit);
        if (compatible <= 0)
            continue;
        if (future_competition > 0 && after->ask == limit && after->added > 0)
            queue += ceil(future_competition * after->added);
        const double ahead = fmin(queue, compatible);
        queue -= ahead;
        const double units = fmin(current->remaining, compatible - ahead);
        if (units <= 0)
            continue;
        fills[result.fills++] = (ReplayFill){after->timestamp, units, limit, live_limit, result.started - 1};
        current->sold += units;
        current->receipts += floor(units * live_limit * fee_factor);
        current->remaining -= units;
        if (current->remaining <= 1e-12) {
            current->remaining = 0;
            current->completion = after->timestamp;
            current->settled = after->timestamp + settlement;
            ready = current->settled;
            active = 0;
            result.completed++;
        }
    }
    if (current->remaining > 0 && active && (!purchase_lag || expiry <= horizon)) {
        const double amount = current->remaining * deposit;
        current->lost += amount;
        result.lost += amount;
        current->expired++;
        result.expired++;
        active = 0;
    }
    if (purchase_lag && active) {
        result.active = 1;
        result.active_post_time = posting_ts;
        result.active_expiry = expiry;
        result.active_limit = limit;
    }
    result.ending_units = current->remaining;
#undef POST
    return result;
}

typedef struct {
    double sold;
    double receipts;
    double release;
    double occupancy;
    double maximum_cycle_gross;
} AllocationStats;

AllocationStats allocation_stats(
    ReplaySummary replay, const ReplayCycle *cycles, const ReplayFill *fills,
    double lot, double interval, double settlement, double weighted_post, double horizon,
    double unsold_extra) {
    AllocationStats stats = {0, 0, horizon + unsold_extra, horizon + unsold_extra, 0};
    if (replay.started == 0)
        return stats;
    double occupied = 0;
    int next_fill = 0;
    const double horizon_ts = cycles[0].start + horizon * HOUR;
    for (int i = 0; i < replay.started; i++) {
        const ReplayCycle *cycle = &cycles[i];
        stats.sold += cycle->sold;
        stats.receipts += cycle->receipts;
        stats.maximum_cycle_gross = fmax(stats.maximum_cycle_gross, cycle->gross);
        while (next_fill < replay.fills && fills[next_fill].cycle == i) {
            const ReplayFill *fill = &fills[next_fill++];
            const double spendable = (fill->timestamp - cycle->start) / HOUR + settlement;
            occupied += fill->units * fmax(interval, fmax(spendable, weighted_post));
        }
        if (cycle->remaining > 0)
            occupied += cycle->remaining * (fmax(0, (horizon_ts - cycle->start) / HOUR) + unsold_extra);
    }
    stats.occupancy = fmax(interval, occupied / lot);
    stats.release = fmax(interval, occupied / (lot * replay.started));
    return stats;
}

typedef struct {
    double timestamp;
    double units;
} StaticClear;

typedef struct {
    double opening_ts;
    double sale_price;
    int first_event;
    int event_count;
} StaticPath;

typedef struct {
    double sold;
    double receipts;
    double occupied;
} StaticLot;

typedef struct {
    double hi;
    double lo;
} AccurateSum;

static void accumulate(AccurateSum *sum, double term) {
    const double next = sum->hi + term;
    if (fabs(sum->hi) >= fabs(term))
        sum->lo += (sum->hi - next) + term;
    else
        sum->lo += (term - next) + sum->hi;
    sum->hi = next;
}

void static_lot_paths(
    const StaticPath *paths, int path_count, const StaticClear *events, double lot,
    double fee_factor, double interval, double commitment_offset, double settlement,
    double weighted_post, int continuous, StaticLot *out) {
    for (int i = 0; i < path_count; i++) {
        const StaticPath *path = &paths[i];
        double remaining = lot;
        double receipts = 0;
        AccurateSum sold = {0};
        AccurateSum occupied = {0};
        for (int j = 0; j < path->event_count; j++) {
            const StaticClear *clear = &events[path->first_event + j];
            const double take = fmin(clear->units, remaining);
            accumulate(&sold, take);
            receipts += floor(take * path->sale_price * fee_factor);
            if (continuous) {
                double release = (clear->timestamp - path->opening_ts - commitment_offset) / HOUR + settlement;
                accumulate(&occupied, take * fmax(interval, fmax(release, weighted_post)));
            }
            remaining -= take;
            if (remaining == 0)
                break;
        }
        out[i] = (StaticLot){sold.hi + sold.lo, receipts, occupied.hi + occupied.lo};
    }
}

typedef struct {
    double mark;
    double maximum_clear_units;
    int expired;
} StaticDayRisk;

typedef struct {
    double pnl;
    double fraction;
    double sold;
    double release;
    double receipts;
} StaticDayOutcome;

void static_day_payoffs(
    const StaticLot *fills, const StaticDayRisk *risk, int count, double lot, double batches,
    double output, double input_cost, double deposit, double unit_receipt, double interval,
    double duration, double settlement, double horizon, double unsold_extra, int continuous,
    int lagged, StaticDayOutcome *out) {
    for (int i = 0; i < count; i++) {
        const StaticLot *fill = &fills[i];
        const StaticDayRisk *day = &risk[i];
        const double fraction = fill->sold / lot;
        double sold = fill->sold;
        double pnl;
        double release;
        if (continuous) {
            const double spendable = fill->occupied + (lot - sold)*(horizon + unsold_extra);
            release = fmax(interval, spendable / lot);
            sold = fmin(day->maximum_clear_units, fmin(sold, lot));
            const double sold_batches = sold / output;
            const double unsold_batches = batches - sold_batches;
            if (lagged) {
                pnl = fill->receipts - sold_batches*input_cost
                    + unsold_batches*(output*day->mark - input_cost)
                    - (day->expired ? unsold_batches*deposit : 0);
            } else {
                pnl = sold*unit_receipt - sold_batches*input_cost
                    + unsold_batches*(output*day->mark - input_cost - deposit);
            }
            pnl /= batches;
        } else {
            release = fmax(interval, duration + settlement + (1 - fraction)*unsold_extra);
            pnl = fill->receipts / batches + (1 - fraction)*(output*day->mark - deposit) - input_cost;
        }
        out[i] = (StaticDayOutcome){pnl, fraction, sold, release, fill->receipts};
    }
}
