from wowquant.forecasts import Recipe, Session, clear_events
from wowquant.store import config
from wowquant.tape import HOUR, Quote, Tape


def test_strict_undercut_starts_ahead_of_the_opening_book():
    hour=10
    opening=Quote(hour*HOUR+60,100,101,500,50,0,None)
    bought=Quote((hour+1)*HOUR+60,99,100,500,50,1,99)
    tape=Tape({1:{hour:opening,hour+1:bought}})

    # Existing units offered at 100 cannot be ahead of a new 99 listing.  A
    # competition multiplier may model later relisting, but must not turn the
    # higher-priced opening book into an initial queue.
    assert clear_events(tape,1,hour,99,2,queue_multiple=10)==[(bought.ts,1)]


def test_same_price_post_keeps_the_opening_queue():
    hour=10
    opening=Quote(hour*HOUR+60,100,101,500,2,0,None)
    bought=Quote((hour+1)*HOUR+60,100,101,500,2,3,100)
    tape=Tape({1:{hour:opening,hour+1:bought}})

    assert clear_events(tape,1,hour,100,2,queue_multiple=1)==[(bought.ts,1)]


def test_later_lower_trade_does_not_fill_our_undercut():
    hour=10
    opening=Quote(hour*HOUR+60,100,101,500,50,0,None)
    undercut=Quote((hour+1)*HOUR+60,98,99,500,50,20,98)
    tape=Tape({1:{hour:opening,hour+1:undercut}})

    # Once the market trades strictly below our 99 ask, that interval cannot
    # be credited to our hypothetical listing.
    assert clear_events(tape,1,hour,99,2,queue_multiple=10)==[]


def test_complete_price_detail_recovers_only_confirmed_units_reaching_our_ask():
    hour=10
    opening=Quote(hour*HOUR+60,110,111,500,50,0,None)
    mixed=Quote(
        (hour+1)*HOUR+60,98,99,500,50,20,98,
        sure_trades=((98,15),(101,5)),
    )
    tape=Tape({1:{hour:opening,hour+1:mixed}})

    # The legacy low-price gate would reject the whole mixed interval. Exact
    # confirmed detail credits only the five units whose execution price
    # actually reached our 99-copper listing, never the 15 cheaper units.
    assert clear_events(tape,1,hour,99,2)==[(mixed.ts,5)]


def test_future_competition_is_opt_in_and_at_limit_additions_delay_fill():
    hour=10
    opening=Quote(hour*HOUR+60,100,101,500,50,0,None)
    bought=Quote((hour+1)*HOUR+60,99,100,500,50,3,99,added=2)
    tape=Tape({1:{hour:opening,hour+1:bought}})

    # Base semantics remain unchanged. In stress mode the matching closing
    # floor supports putting the aggregate additions into a future queue.
    assert clear_events(tape,1,hour,99,2)==[(bought.ts,3)]
    assert clear_events(
        tape,1,hour,99,2,future_competition_multiple=1
    )==[(bought.ts,1)]


def test_future_competition_does_not_assign_higher_floor_additions_to_our_price():
    hour=10
    opening=Quote(hour*HOUR+60,100,101,500,50,0,None)
    bought=Quote((hour+1)*HOUR+60,100,101,500,50,1,99,added=100)
    tape=Tape({1:{hour:opening,hour+1:bought}})

    assert clear_events(
        tape,1,hour,99,2,future_competition_multiple=2
    )==[(bought.ts,1)]


def test_future_competition_withholds_interval_when_closing_floor_is_below_us():
    hour=10
    opening=Quote(hour*HOUR+60,100,101,500,50,0,None)
    bought=Quote((hour+1)*HOUR+60,98,99,500,50,1,99,added=1)
    tape=Tape({1:{hour:opening,hour+1:bought}})

    # The base still credits the interval from its transaction floor. Stress
    # mode separately requires that the closing book did not undercut us.
    assert clear_events(tape,1,hour,99,2)==[(bought.ts,1)]
    assert clear_events(
        tape,1,hour,99,2,future_competition_multiple=2
    )==[]


def test_continuous_replay_preserves_one_copper_historical_undercut():
    cfg=config()
    cfg.update(forecast_lookback_days=7,forecast_min_days=5,
               max_input_market_share=1.)
    current=7*24
    outputs={}
    inputs={}
    for h in range(current+1):
        output_ask=100 if h==current else 40
        outputs[h]=Quote(h*HOUR+60,output_ask,output_ask+1,100,10,
                         0 if h%24==0 else 1,output_ask)
        inputs[h]=Quote(h*HOUR+60,10,11,100,100,20,10)
    session=Session(
        Tape({1:inputs,2:outputs}),cfg,
        {1:{"name":"Input","vendor":1},2:{"name":"Output","vendor":1}},
        [Recipe(2,"craft",{1:1},1,"test")],current,
    )

    forecasts=session.predict(session.specs[0])

    assert forecasts
    two_hour=next(row for row in forecasts if row.candidate.listing_hours==2)
    # Current 99 is one copper below 100.  On a historical 40 opening the
    # counterfactual must therefore post at 39, not round 99/100 * 40 back to
    # the same-price ask of 40 and inherit a fictitious queue.
    assert two_hour.candidate.fill_probability==1
