from dataclasses import replace

import pytest

from wowquant.backtest import Account, Lot, settle_carried_listing, settle_order
from wowquant.forecasts import Session, VERSION
from wowquant.forward import score_vintage
from wowquant.rolling import (
    frozen_delayed_craft_outcome,
    frozen_rolling_outcome,
    priced_event_receipts,
    rolling_gross_deposit_limit,
)
from wowquant.store import config
from wowquant.tape import HOUR, Quote, Tape


def _fixture(extra_cash=0):
    cfg=config()
    cfg.update(
        optimizer_horizon_hours=24,
        settlement_hours=1,
        rolling_cancel_mail_latency_hours=1,
        relist_reserve_cycles=1,
    )
    hour=48
    def q(offset,ask,sure=0,low=None):
        return Quote((hour+offset)*HOUR+60,ask,ask+1,1000,100,
                     sure,ask if low is None else low)
    rows={
        hour:q(0,100),
        # The lower closing ask cannot be used for this same interval.
        hour+1:q(1,90,10,100),
        # Cancellation at h+1 plus one-hour mail latency leaves this interval idle.
        hour+2:q(2,80,10,90),
        # Repost at the h+2 observable 80c ask, then fill at 79c.
        hour+3:q(3,80,10,79),
    }
    rows.update({hour+i:q(i,80,0,80) for i in range(4,25)})
    candidate={
        "key":"craft:2:test","strategy":"craft","item":2,
        "output":1,"cost":40,"deposit":1,"target":99,
        "listing_hours":24,
        "forecast":{
            "model":VERSION,
            "mode_id":"craft:2:test:p99:d24:n2:roll1h",
            "pricing_rule":"rolling_hourly_first_ask",
            "execution_mode":"continuous_hourly_rolling_first_ask",
            "rolling_first_ask":True,
            "modeled_competing_ask":100,
            "evaluated_lot_units":2,
            "indivisible_lot":True,
            "state_batches":2,
            "capital_turns_per_day":2,
            "input_daily_batches_priced":4,
            "rolling_cancel_mail_latency_hours":1,
            "state_additional_reprice_deposit_cash":extra_cash,
        },
    }
    return cfg,Tape({2:rows}),candidate,hour,rows[hour].ts


def test_variable_price_receipts_respect_unit_limit():
    events=[(1,2,99,99),(2,3,79,79)]
    assert priced_event_receipts(events,.05,4)==(4,pytest.approx(338))


def test_frozen_rolling_outcome_is_causal_and_prices_later_repost():
    cfg,tape,candidate,hour,decision_ts=_fixture()
    cfg["equity_gold"]=1

    outcome=frozen_rolling_outcome(
        tape,candidate,hour,decision_ts,cfg,vendor=1,
        queue_multiple=0,future_competition_multiple=1,
    )

    assert outcome is not None
    assert outcome["sold_units"]==2
    assert outcome["trace"]["cancellations"]==1
    assert outcome["trace"]["priced_events"]==[
        ((hour+3)*HOUR+60,2,79,79)
    ]
    assert outcome["fee_net_receipts"]==150
    assert outcome["one_cycle_pnl_copper"]==68
    assert outcome["one_cycle_pnl_per_batch_copper"]==34
    # A legacy rolling record without the explicit sequential-exact contract
    # fails closed to its opening lot instead of inferring a second lot from
    # aggregate hourly flow.
    assert outcome["capital_turns_per_day"]==1
    assert outcome["daily_sold_units"]==2
    assert outcome["daily_pnl_copper"]==68
    assert outcome["rolling_opening_cycle_exact"] is True
    assert outcome["rolling_sequential_recycling_exact"] is False


def test_exact_one_cycle_outcome_never_infers_a_second_lot():
    cfg,tape,candidate,hour,decision_ts=_fixture()
    candidate["forecast"].update(
        rolling_one_cycle_exact=True,
        rolling_production_eligible=True,
        rolling_repeat_cycles_modeled=False,
        capital_turns_per_day=1,
        input_daily_batches_priced=2,
    )

    outcome=frozen_rolling_outcome(
        tape,candidate,hour,decision_ts,cfg,vendor=1,
        queue_multiple=0,future_competition_multiple=1,
    )

    assert outcome["sold_units"]==2
    assert outcome["capital_turns_per_day"]==1
    assert outcome["daily_sold_units"]==2
    assert outcome["daily_pnl_copper"]==outcome["one_cycle_pnl_copper"]==68
    assert outcome["realized_daily_notional_turnover_copper"]==82
    assert outcome["rolling_one_cycle_exact"] is True
    assert outcome["rolling_daily_recycling_basis"]=="one_funded_opening_lot_only"


def test_frozen_rolling_outcome_obeys_frozen_deposit_cash():
    cfg,tape,candidate,hour,decision_ts=_fixture()
    cfg["relist_reserve_cycles"]=0
    assert rolling_gross_deposit_limit(candidate,cfg)==2

    outcome=frozen_rolling_outcome(
        tape,candidate,hour,decision_ts,cfg,vendor=1,
        queue_multiple=0,future_competition_multiple=1,
    )

    assert outcome["trace"]["deposit_cash_exhausted"] is True
    assert outcome["sold_units"]==0
    assert outcome["trace"]["gross_posting_deposits"]==2
    assert outcome["trace"]["lost_deposits"]==2


def test_rolling_double_competition_queues_same_price_future_additions():
    cfg,tape,candidate,hour,decision_ts=_fixture()
    tape.items[2][hour+3]=replace(
        tape.items[2][hour+3],ask=79,sure=3,low_trade=79,added=1
    )

    base=frozen_rolling_outcome(
        tape,candidate,hour,decision_ts,cfg,vendor=1,
        queue_multiple=0,future_competition_multiple=1,
    )
    stressed=frozen_rolling_outcome(
        tape,candidate,hour,decision_ts,cfg,vendor=1,
        queue_multiple=2,future_competition_multiple=2,
    )

    assert base["sold_units"]==2
    assert stressed["sold_units"]==1


def test_forward_scores_rolling_prices_and_deposit_losses_without_static_fallback():
    cfg,tape,candidate,hour,decision_ts=_fixture()
    cfg["equity_gold"]=1
    selected={**candidate,"batches":2,"fill_probability":1,
              "mean_pnl":34,"robust_pnl":20,"max_batches":1}
    report={
        "model":VERSION,"ts":decision_ts,"feed_ts":decision_ts,
        "config":cfg,"candidates":[selected],"plan":[selected],
    }

    rows,block=score_vintage(
        report,tape,tape,{2:{"vendor":1}},decision_ts+24*HOUR
    )

    assert len(rows)==1
    row=rows[0]
    assert row["rolling_first_ask"] is True
    assert row["actual_fill_fraction"]==1
    assert row["actual_proxy_pnl_copper"]==34
    assert row["rolling_deposit_cash_exhausted"] is False
    assert row["rolling_sequential_recycling_exact"] is False
    assert block["complete"]


def test_forward_exact_one_cycle_never_scores_recycled_turnover():
    cfg,tape,candidate,hour,decision_ts=_fixture()
    candidate["forecast"].update(
        rolling_one_cycle_exact=True,
        rolling_production_eligible=True,
        rolling_repeat_cycles_modeled=False,
        capital_turns_per_day=1,
        input_daily_batches_priced=2,
    )
    selected={**candidate,"batches":2,"fill_probability":1,
              "mean_pnl":34,"robust_pnl":20,"max_batches":1}
    report={
        "model":VERSION,"ts":decision_ts,"feed_ts":decision_ts,
        "config":cfg,"candidates":[selected],"plan":[selected],
    }

    rows,block=score_vintage(
        report,tape,tape,{2:{"vendor":1}},decision_ts+24*HOUR
    )

    assert rows[0]["predicted_capital_turns_per_day"]==1
    assert rows[0]["realized_capital_turns_per_day"]==1
    assert block["predicted_daily_notional_turnover_copper"]==82
    assert block["realized_daily_notional_turnover_copper"]==82
    assert block["turns_gated_actual_daily_pnl_copper"]==68


def test_forward_requires_complete_day_for_rolling_even_when_listing_is_short():
    cfg,tape,candidate,hour,decision_ts=_fixture()
    candidate["listing_hours"]=2
    missing=hour+10
    del tape.items[2][missing]
    selected={**candidate,"batches":2,"fill_probability":1,
              "mean_pnl":34,"robust_pnl":20,"max_batches":1}
    report={
        "model":VERSION,"ts":decision_ts,"feed_ts":decision_ts,
        "config":cfg,"candidates":[selected],"plan":[selected],
    }

    rows,block=score_vintage(
        report,tape,tape,{2:{"vendor":1}},decision_ts+24*HOUR
    )

    assert rows==[]
    assert block["complete"] is False


def _delayed_fixed_fixture():
    cfg,tape,candidate,hour,commit_ts=_fixture()
    tape.items[2][hour+2]=replace(tape.get(2,hour+2),ask=90,sure=1,low_trade=90)
    tape.items[2][hour+25]=Quote((hour+25)*HOUR+60,90,91,100,1,1,90)
    candidate["forecast"].update(
        craft_purchase_to_post_lag_hours=1,
        price_target=99,pricing_rule="one_copper_undercut",
        rolling_first_ask=False,execution_mode="continuous",
        capital_turns_per_day=1,input_daily_batches_priced=2,
    )
    return cfg,tape,candidate,hour,commit_ts


def test_delayed_fixed_craft_reprices_and_keeps_commit_clock():
    cfg,tape,candidate,hour,commit_ts=_delayed_fixed_fixture()
    outcome=frozen_delayed_craft_outcome(tape,candidate,hour,commit_ts,cfg,vendor=1)

    assert outcome["first_post_ts"]==commit_ts+HOUR
    assert outcome["commit_horizon_ts"]==commit_ts+24*HOUR
    assert outcome["expiry_ts"]==commit_ts+25*HOUR
    assert outcome["posted_target_copper"]==89
    assert outcome["sold_units"]==1
    assert outcome["fill_fraction"]==.5
    assert outcome["lost_deposits_copper"]==0
    assert outcome["locked_deposits_copper"]==1
    assert outcome["pnl_copper"]==44

    selected={**candidate,"batches":2,"max_batches":1,
              "fill_probability":.8,"mean_pnl":34,"robust_pnl":20}
    report={"model":VERSION,"ts":commit_ts,"feed_ts":commit_ts,
            "config":cfg,"candidates":[selected],"plan":[selected]}
    rows,block=score_vintage(report,tape,tape,{2:{"vendor":1}},commit_ts+24*HOUR)

    assert block["turns_validation_complete"]
    assert block["turns_gated_actual_daily_pnl_copper"]==44
    assert rows[0]["actual_fill_fraction"]==.5
    assert rows[0]["craft_purchase_to_post_lag_hours"]==1


def test_delayed_backtest_carries_the_active_deposit_and_later_fill_once():
    cfg,tape,candidate,hour,commit_ts=_delayed_fixed_fixture()
    session=Session(tape,cfg,{2:{"vendor":1}},[],hour)
    lot=Lot(2,2,40,"test",24,output=1)
    account=Account(918,{2:lot})
    order={"item":2,"qty":2,"hours":24,"price":99,"deposit":2,
           "input_cost":80,"action":"craft","output":1,"batch_cost":40,
           "forecast":candidate["forecast"]}

    settle_order(account,session,order,1)

    assert lot.qty==1
    assert account.refundable_listing_deposits==1
    assert account.nav(session,hour+24)==1044
    settle_carried_listing(account,session,lot,commit_ts+25*HOUR)
    settle_carried_listing(account,session,lot,commit_ts+25*HOUR)
    assert not account.inventory
    assert account.refundable_listing_deposits==0
    assert sum(amount for _,amount in account.mail)==170
    assert account.nav(session,hour+25)==1088


def test_backtest_charges_only_inputs_when_horizon_ends_before_a_delayed_post():
    cfg,tape,candidate,hour,_=_delayed_fixed_fixture()
    cfg["optimizer_horizon_hours"]=1
    session=Session(tape,cfg,{2:{"vendor":1}},[],hour)
    account=Account(918,{2:Lot(2,2,40,"test",24,output=1)})
    order={"item":2,"qty":2,"hours":24,"price":99,"deposit":2,
           "input_cost":80,"action":"craft","output":1,"batch_cost":40,
           "forecast":candidate["forecast"]}

    settle_order(account,session,order,1)

    assert account.cash==920
    assert account.inventory[2].qty==2
    assert account.log[-1]["posted"] is False
    assert account.log[-1]["expired_units"]==0
    assert account.log[-1]["deposit_lost"]==0
    assert account.log[-1]["turns_validation"]["realized_daily_notional_turnover_copper"]==80


def test_frozen_serial_craft_prices_first_lot_from_delayed_native_quote():
    cfg,tape,candidate,hour,commit_ts=_fixture()
    tape.items[2][hour+2]=replace(tape.get(2,hour+2),ask=90,low_trade=90)
    candidate["forecast"].update(
        craft_purchase_to_post_lag_hours=1,
        capital_turns_per_day=1,input_daily_batches_priced=2,
    )

    outcome=frozen_rolling_outcome(tape,candidate,hour,commit_ts,cfg,vendor=1)

    assert outcome["trace"]["priced_events"]==[(commit_ts+2*HOUR,2,89,89)]
    assert outcome["trace"]["cycle_summaries"][0]["first_post_ts"]==commit_ts+HOUR
    assert outcome["daily_fee_net_receipts"]==169


def test_backtest_settlement_uses_variable_fill_price_and_actual_repost_cash():
    cfg,tape,candidate,hour,_=_fixture()
    session=Session(tape,cfg,{2:{"name":"two","vendor":1}},[],hour)
    account=Account(
        918,
        {2:Lot(2,2,40,"test",24,forecast=dict(candidate["forecast"]),output=1)},
    )
    order={
        "item":2,"qty":2,"price":99,"hours":24,"deposit":2,
        "input_cost":80,"action":"craft","forecast_queue_multiple":0,
        "forecast_execution_mode":"continuous_hourly_rolling_first_ask",
        "forecast_capital_turns_per_day":2,
        "forecast_input_daily_batches_priced":4,
        "state_batches":2,"output":1,"batch_cost":40,
        "forecast":dict(candidate["forecast"]),
    }

    settle_order(account,session,order,1)

    log=account.log[-1]
    assert log["sold_units"]==2
    assert log["deposit_lost"]==2
    assert log["fills"][0]["execution_price"]==79
    assert log["mail_proceeds"]==152
    assert log["rolling_deposit_cash_shortfall"]==0
    assert log["turns_validation"]["rolling_sequential_recycling_exact"] is False
    assert account.cash==916
    assert 2 not in account.inventory
    account.collect((hour+4)*HOUR+60)
    assert account.cash==1068


def test_backtest_cannot_fill_after_repost_when_account_lacks_repost_cash():
    cfg,tape,candidate,hour,_=_fixture()
    session=Session(tape,cfg,{2:{"name":"two","vendor":1}},[],hour)
    account=Account(
        0,
        {2:Lot(2,2,40,"test",24,forecast=dict(candidate["forecast"]),output=1)},
    )
    order={
        "item":2,"qty":2,"price":99,"hours":24,"deposit":2,
        "input_cost":80,"action":"craft","forecast_queue_multiple":0,
        "state_batches":2,"output":1,"batch_cost":40,
        "forecast":dict(candidate["forecast"]),
    }

    settle_order(account,session,order,1)

    log=account.log[-1]
    assert log["sold_units"]==0
    assert log["rolling_deposit_cash_shortfall"]==2
    assert log["deposit_lost"]==2
    assert log["turns_validation"]["trace"]["deposit_cash_exhausted"] is True
    assert account.inventory[2].qty==2

