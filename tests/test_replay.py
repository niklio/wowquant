import math
from dataclasses import replace

import pytest

from wowquant.backtest import (Account, Lot, daily_step, evaluate, settle_order,
                               summarize_candidate_scores)
from wowquant.forecasts import (Forecast, Recipe, Session, buy_bound, catalog,
                                clear_events)
from wowquant.live import (diagnostic_common_crash_stress, shadow_portfolios,
                           unlisted_posting_reserve)
from wowquant.model import Candidate
from wowquant.report import diagnostic_net_sharpe_shadow_section
from wowquant.store import config, connect, jdump
from wowquant.strategy import decide, unresolved_posting_deposits, unresolved_postings
from wowquant.tape import FLOW, HOUR, Quote, Tape, parse_series, store_response


def experiment():
    cfg=config()
    hours=range(8*24+1)
    rows={1:{h:Quote(h*HOUR+60,40,45,2000,20,50,42) for h in hours},
          2:{h:Quote(h*HOUR+60,100,110,2000,20,100,101) for h in hours}}
    infos={i:{"name":str(i),"vendor":1} for i in rows}
    return cfg,Tape(rows),infos,[Recipe(2,"smelt",{1:1},1,"metal")]


def test_future_market_cannot_change_forecast_price_duration_or_allocation():
    cfg,tape,infos,specs=experiment()
    h=7*24
    poisoned=Tape({i:{k:(replace(q,ask=2,depth=0,sure=0,low_trade=1) if k>h else q)
                      for k,q in series.items()} for i,series in tape.items.items()})
    baseline=Session(tape,cfg,infos,specs,h)
    revised=Session(poisoned,cfg,infos,specs,h)
    original=decide(baseline,[],10000,10000)
    assert original[0] and original[0]==decide(revised,[],10000,10000)[0]
    assert baseline.price_forecast(2)==revised.price_forecast(2)
    assert original[0][0]["cash_required"]<=10000*(1-cfg["cash_reserve_fraction"])
    # Frozen forecasts are identical but later adverse prices/flows affect the actual replay.
    base_account,adverse_account=Account(10000),Account(10000)
    good=daily_step(base_account,baseline,"model",1)
    bad=daily_step(adverse_account,revised,"model",1)
    assert good["end_nav_gold"]>bad["end_nav_gold"]
    assert adverse_account.inventory and not base_account.inventory


def test_continuous_forecasts_use_fresh_undercuts_and_share_daily_capacity():
    cfg,tape,infos,specs=experiment()
    forecasts=Session(tape,cfg,infos,specs,7*24).forecasts
    assert forecasts
    for row in forecasts:
        f=row.candidate.forecast
        assert f['execution_mode'] in (
            'continuous','continuous_hourly_rolling_first_ask'
        )
        if f['execution_mode']=='continuous_hourly_rolling_first_ask':
            assert f['rolling_one_cycle_exact'] is True
            assert f['capital_turns_per_day']==1
        assert f['queue_multiple']>=f['microstructure']['queue_multiple_floor']
        assert f['microstructure']['status']=='insufficient'
        assert f['capital_turns_per_day']>=1
        assert f['per_cycle_batch_capacity']*f['capital_turns_per_day'] <= f['daily_batch_capacity']+1e-6
        for ingredient,units in row.candidate.inputs.items():
            assert (f['per_cycle_batch_capacity']*units*f['capital_turns_per_day']
                    <= f['daily_input_caps'][ingredient]+1e-6)


def test_completed_flow_windows_reject_nonadjacent_hourly_intervals():
    cfg=config()
    cfg['forecast_lookback_days']=1
    series={}
    for hour in range(25):
        stamp=(hour if hour%2==0 else hour+2)*HOUR+60
        series[hour]=Quote(stamp,100,101,1000,10,50,100)
    session=Session(Tape({1:series}),cfg,{1:{'name':'one','vendor':0}},[],24)
    assert session.past_windows(1)==[]


def test_candidate_ledger_scores_selected_ticket_in_daily_block():
    cfg,tape,infos,specs=experiment()
    session=Session(tape,cfg,infos,specs,7*24)
    day=daily_step(Account(10000),session,"model",1)
    price,baseline,fill,rows,block=evaluate(session,day["selected_forecasts"])
    selected=[row for row in rows if row["selected"]]

    assert price and baseline and fill
    assert len(selected)==1
    assert selected[0]["selected_batches"]==day["selected_forecasts"][0]["batches"]
    assert selected[0]["actual_proxy_pnl_copper"]>0
    assert block["complete"] and block["scored_selected_tickets"]==1
    score=summarize_candidate_scores(rows,[block])
    assert score["selected_outcomes"]==1
    assert score["complete_decision_blocks"]==1
    assert score["selected_actual_proxy_pnl_gold"]>0
    assert score["daily_actual_proxy_pnl_lower_95_gold"] is None


def test_shadow_portfolios_are_fixed_flat_research_plans():
    cfg,tape,infos,specs=experiment()
    expected_plan,expected_risk,_=decide(
        Session(tape,cfg,infos,specs,7*24),[],10000,10000,
        policy="core_only",sizing_cfg={**cfg,"existing_relist_reserve_gold":0},
    )
    shadow=shadow_portfolios(
        Session(tape,cfg,infos,specs,7*24),cfg,start_gold=1
    )

    assert shadow["research_only"] is True
    assert shadow["starting_gold"]==1
    assert shadow["policy"]=="core_only"
    assert shadow["plan"]
    assert shadow["spread_plan"]
    assert shadow["plan"]==expected_plan
    assert shadow["risk"]==expected_risk
    assert all(t["cash_required"]<=10000 for t in shadow["plan"]+shadow["spread_plan"])
    assert all("status" not in t for t in shadow["plan"]+shadow["spread_plan"])
    challenger=shadow["diagnostic_net_sharpe_challenger"]
    repeated=shadow_portfolios(
        Session(tape,cfg,infos,specs,7*24),cfg,start_gold=1
    )["diagnostic_net_sharpe_challenger"]
    assert challenger["portfolio_policy_id"]==repeated["portfolio_policy_id"]
    assert (challenger["portfolio_policy_config_sha256"]
            ==repeated["portfolio_policy_config_sha256"])
    assert challenger["portfolio_policy_id"] not in {
        shadow["portfolio_policy_id"],
        shadow["quoted_spread_portfolio_policy_id"],
    }
    assert challenger["official_metrics_inclusion"] is False
    assert challenger["risk"]["portfolio_target_role"]=="diagnostic"
    assert challenger["metrics"]["opening_cash_turnover_matches_allocator"] is True
    assert challenger["metrics"]["ratio_selection_adjusted"] is False
    crash=challenger["metrics"]["deterministic_common_crash_stress"]
    assert crash["research_only"] is True
    assert crash["existing_exposure_value_gold"]==0
    assert crash["joint_stress_pnl_gold"]==pytest.approx(
        crash["new_ticket_stress_pnl_gold"]
    )
    assert crash["joint_stress_loss_gold"]==pytest.approx(
        max(0,-crash["joint_stress_pnl_gold"])
    )
    assert challenger["forward_evidence"]["evidence_namespace"]==(
        challenger["portfolio_policy_id"]
    )
    assert challenger["forward_evidence"]["champion_evidence_inherited"] is False
    assert challenger["forward_evidence"]["status"]==(
        "collecting_policy_keyed_paired_evidence"
    )
    protocol=challenger["prospective_promotion_protocol"]
    assert protocol==challenger["portfolio_policy_config"][
        "prospective_promotion_protocol"
    ]
    assert protocol["interim_complete_days"]==21
    assert protocol["interim_can_promote"] is False
    assert protocol["promotion_checkpoints_complete_days"]==[42,84]
    assert protocol["continuous_peeking_allowed"] is False
    assert protocol["turnover_tie_breaker"][
        "can_override_inferior_sharpe"
    ] is False
    rendered="\n".join(diagnostic_net_sharpe_shadow_section({"shadow":shadow}))
    assert "official_metrics_inclusion=false" in rendered
    assert "Verified opening cash turnover" in rendered
    assert "Contingent modeled daily turnover" in rendered
    assert "Deterministic common-crash loss" in rendered
    assert "finite Monte Carlo tail" in rendered
    assert "not selection-adjusted" in rendered
    assert "collecting_policy_keyed_paired_evidence" in rendered
    assert "strictly non-promotional" in rendered
    assert "no continuous peeking" in rendered
    assert "9999 draws, seed 73129" in rendered
    assert "a statistical tie retains the Champion" in rendered
    assert "cannot override inferior Sharpe" in rendered


def test_diagnostic_common_crash_stress_is_joint_and_deterministic():
    plan=[
        {"stress_pnl":-10,"batches":2,
         "forecast":{"capital_turns_per_day":3}},
        {"stress_pnl":-5,"batches":4,
         "forecast":{"capital_turns_per_day":1}},
    ]
    holdings=[{"value":100},{"value":400}]

    stress=diagnostic_common_crash_stress(plan,holdings)

    assert stress["common_crash_probability"]==pytest.approx(.04)
    assert stress["new_ticket_stress_pnl_gold"]==pytest.approx(-.008)
    assert stress["existing_exposure_value_gold"]==pytest.approx(.05)
    assert stress["existing_exposure_stress_pnl_gold"]==pytest.approx(-.02)
    assert stress["joint_stress_pnl_gold"]==pytest.approx(-.028)
    assert stress["joint_stress_loss_gold"]==pytest.approx(.028)
    assert stress["monte_carlo_tail_statistic"] is False


def test_diagnostic_sharpe_shadow_uses_live_champion_decision_state():
    cfg,tape,infos,specs=experiment()
    session=Session(tape,cfg,infos,specs,7*24)
    holdings=[{"item":2,"cluster":"metal","value":4000,"qty":0}]
    champion_plan=[{
        "key":"craft:2:smelt","strategy":"craft","item":2,
        "target":99,"forecast":{"mode_id":"frozen-champion"},
    }]
    state={
        "cash":8000,
        "equity":12000,
        "holdings":holdings,
        "pending":set(),
        "champion_plan":champion_plan,
    }
    challenger_cfg={
        **cfg,
        "portfolio_objective":"net_sharpe",
        "portfolio_target_role":"diagnostic",
    }
    expected_plan,expected_risk,_=decide(
        session,holdings,8000,12000,set(),policy="core_only",
        sizing_cfg=challenger_cfg,
    )

    shadow=shadow_portfolios(
        session,cfg,start_gold=1,diagnostic_state=state
    )
    challenger=shadow["diagnostic_net_sharpe_challenger"]
    metrics=challenger["metrics"]

    assert shadow["starting_gold"]==1
    assert challenger["plan"]==expected_plan
    assert challenger["risk"]==expected_risk
    assert challenger["portfolio_policy_config"]["capital_basis"]==(
        "live_champion_decision_state"
    )
    assert challenger["portfolio_policy_config"]["existing_exposure_basis"]==(
        "same_holdings_and_pending_outputs_as_champion"
    )
    assert challenger["portfolio_policy_config"][
        "paired_champion_plan_basis"
    ]=="pre_ticket_core_plan_same_decision"
    assert challenger["paired_champion_plan"][0]["target"]==99
    champion_plan[0]["target"]=1
    assert challenger["paired_champion_plan"][0]["target"]==99
    assert metrics["decision_nav_gold"]==pytest.approx(1.2)
    assert metrics["decision_liquid_cash_gold"]==pytest.approx(.8)
    assert metrics["existing_exposure_rows"]==1
    assert metrics["verified_opening_cash_turnover_fraction"]==pytest.approx(
        metrics["verified_opening_cash_turnover_gold"]/1.2
    )
    changed_nav=shadow_portfolios(
        session,cfg,start_gold=1,
        diagnostic_state={**state,"cash":9000,"equity":13000},
    )["diagnostic_net_sharpe_challenger"]
    assert changed_nav["portfolio_policy_id"]==challenger["portfolio_policy_id"]
    changed_fee=shadow_portfolios(
        session,{**cfg,"faction_cut":cfg["faction_cut"]+.001},start_gold=1,
        diagnostic_state=state,
    )["diagnostic_net_sharpe_challenger"]
    assert changed_fee["portfolio_policy_id"]!=challenger["portfolio_policy_id"]
    assert challenger["portfolio_policy_config"]["forecast_model"]
    assert challenger["portfolio_policy_config"]["sizing_config"]["seed"]==(
        cfg["seed"]
    )
    rendered="\n".join(diagnostic_net_sharpe_shadow_section({"shadow":shadow}))
    assert "exact same decision-time NAV" in rendered


def test_partial_fill_funding_expiry_and_mail_settlement():
    cfg,tape,infos,_=experiment()
    h=100
    tape.items[2][h]=Quote(h*HOUR+60,100,110,500,4,0,None)
    tape.items[2][h+1]=Quote((h+1)*HOUR+60,100,110,500,4,6,100)
    tape.items[2][h+2]=Quote((h+2)*HOUR+60,50,55,500,4,100,50)
    s=Session(tape,cfg,infos,[],h)
    account=Account(1000-300-15,{2:Lot(2,5,60,"metal",2)})
    # At the same price the four opening units are ahead of us, so six later
    # purchases produce a two-unit partial fill.
    order={"item":2,"qty":5,"price":100,"hours":2,"deposit":15,"input_cost":300,"action":"craft"}
    settle_order(account,s,order,1)
    assert account.inventory[2].qty==3
    assert account.log[-1]["deposit_lost"]==9
    assert account.cash==685
    account.collect((h+2)*HOUR+59)
    assert account.cash==685
    account.collect((h+2)*HOUR+60)
    assert account.cash==685+math.floor(2*100*.95)+6
    assert account.mail==[]


def test_doubled_competition_replay_queues_price_supported_future_additions():
    cfg,tape,infos,_=experiment()
    h=100
    tape.items[2][h]=Quote(h*HOUR+60,100,110,500,4,0,None)
    tape.items[2][h+1]=Quote((h+1)*HOUR+60,99,100,500,4,3,99,added=2)
    session=Session(tape,cfg,infos,[],h)
    order={"item":2,"qty":3,"price":99,"hours":1,"deposit":3,
           "input_cost":180,"action":"craft","forecast_queue_multiple":2}
    base=Account(817,{2:Lot(2,3,60,"metal",2)})
    stressed=Account(817,{2:Lot(2,3,60,"metal",2)})

    settle_order(base,session,order,1)
    settle_order(stressed,session,order,2)

    assert base.log[-1]["sold_units"]==1
    assert stressed.log[-1]["sold_units"]==0
    assert base.log[-1]["future_competition_multiple"]==1
    assert stressed.log[-1]["future_competition_multiple"]==2


def test_replay_records_observed_repeat_turns_without_booking_them_into_nav():
    cfg,tape,infos,_=experiment()
    h=100
    session=Session(tape,cfg,infos,[],h)
    account=Account(918,{2:Lot(2,2,40,"metal",2)})
    order={
        "item":2,"qty":2,"price":99,"hours":2,"deposit":2,
        "input_cost":80,"action":"craft","forecast_queue_multiple":0,
        "forecast_execution_mode":"continuous",
        "forecast_capital_turns_per_day":3.5,
        "forecast_input_daily_batches_priced":8,
        "state_batches":2,"output":1,"batch_cost":40,
    }

    settle_order(account,session,order,1)

    measured=account.log[-1]["turns_validation"]
    assert measured is not None
    assert measured["capital_turns_per_day"]==4
    assert measured["predicted_daily_notional_turnover_copper"]==287
    assert measured["realized_daily_notional_turnover_copper"]==328
    assert measured["not_realized_in_account_nav"] is True


def test_carried_relative_discount_reprices_from_the_new_competing_ask(monkeypatch):
    cfg=config()
    cfg["cash_reserve_fraction"]=0
    cfg["relist_reserve_cycles"]=0
    h=5*24
    series={hour:Quote(hour*HOUR+60,100 if hour==h else 200,
                       110 if hour==h else 210,1000,100,0,
                       100 if hour==h else 200)
            for hour in range(h,h+49)}
    session=lambda hour:Session(
        Tape({1:series}),cfg,{1:{"name":"one","vendor":1}},[],hour
    )
    trade={
        "key":"craft:1:test", "strategy":"craft", "item":1,
        "name":"one", "cluster":"other", "recipe":"test", "output":1,
        "inputs":{2:1}, "input_prices":{2:79}, "input_caps":{2:1},
        "cost":79, "deposit":1, "target":80, "fill_probability":0,
        "sigma":.1, "history_n":5, "max_batches":1, "minutes":.01,
        "live_depth":True, "blockers":[], "mean_pnl":1, "robust_pnl":1,
        "pnl_sd":1, "stress_pnl":-1, "listing_hours":2,
        "forecast":{"queue_multiple":1,"pricing_rule":"relative_discount",
                    "price_ratio_to_competing_ask":.8},
        "batches":1, "quantity":1, "cash_required":80,
    }
    calls=iter([([trade],{},[]),([],{},[])])
    monkeypatch.setattr("wowquant.backtest.decide",lambda *args,**kwargs:next(calls))
    account=Account(1000)

    daily_step(account,session(h),"model",1)
    assert account.inventory[1].pricing_rule=="relative_discount"
    assert account.inventory[1].price_ratio_to_competing_ask==pytest.approx(.8)

    daily_step(account,session(h+24),"model",1)
    assert account.log[-1]["action"]=="repost"
    assert account.log[-1]["price"]==160


def test_each_repost_draws_on_the_same_opening_cash_reserve():
    cfg,tape,infos,_=experiment()
    cfg['cash_reserve_fraction']=.25
    cfg['relist_reserve_cycles']=0
    session=Session(tape,cfg,infos,[],7*24)
    account=Account(100,{1:Lot(1,60,30,"metal",2),2:Lot(2,60,50,"metal",2)})
    daily_step(account,session,"model",1)
    assert len(account.log)==2
    assert sum(t["deposit"] for t in account.log)==75


def test_replay_reserves_one_more_full_deposit_for_the_existing_book(monkeypatch):
    cfg,tape,infos,_=experiment()
    cfg["cash_reserve_fraction"]=0
    h=7*24
    captured={}

    def inspect_decision(session,holdings,cash,equity,pending,policy,sizing_cfg):
        captured.update(cash=cash,cfg=sizing_cfg)
        return [],{},[]

    monkeypatch.setattr("wowquant.backtest.decide",inspect_decision)
    account=Account(100,{1:Lot(1,10,30,"metal",2)})
    day=daily_step(account,Session(tape,cfg,infos,[],h),"model",1)

    # The current repost costs ten copper, then the same ten-copper deposit is
    # withheld from the new-ticket optimizer for one future cancel/relist.
    assert captured["cash"]==90
    assert captured["cfg"]["existing_relist_reserve_gold"]==pytest.approx(.001)
    assert day["decision_existing_relist_reserve_gold"]==pytest.approx(.001)


def test_replay_never_spends_the_last_full_deposit_on_the_current_post(monkeypatch):
    cfg,tape,infos,_=experiment()
    cfg["cash_reserve_fraction"]=0
    h=7*24
    monkeypatch.setattr("wowquant.backtest.decide",lambda *args,**kwargs:([],{},[]))

    underfunded=Account(10,{1:Lot(1,10,30,"metal",2)})
    daily_step(underfunded,Session(tape,cfg,infos,[],h),"model",1e9)
    assert not underfunded.log
    assert underfunded.cash==10

    funded=Account(20,{1:Lot(1,10,30,"metal",2)})
    for hour in range(h+1,h+25):
        tape.items[1][hour]=replace(tape.items[1][hour],sure=0)
    daily_step(funded,Session(tape,cfg,infos,[],h),"model",1e9)
    assert len(funded.log)==1
    assert funded.log[0]["deposit"]==10
    assert funded.cash==10


def test_scheduled_first_post_also_requires_a_distinct_relist_deposit(monkeypatch):
    cfg,tape,infos,_=experiment()
    cfg["cash_reserve_fraction"]=0
    h=7*24
    monkeypatch.setattr("wowquant.backtest.decide",lambda *args,**kwargs:([],{},[]))

    lot=lambda:Lot(1,10,30,"metal",2,post_hour=h,target=50,earmarked=10,
                   strategy="weekday_weekend")
    underfunded=Account(0,{1:lot()})
    daily_step(underfunded,Session(tape,cfg,infos,[],h),"model",1e9)
    assert not underfunded.log

    funded=Account(10,{1:lot()})
    daily_step(funded,Session(tape,cfg,infos,[],h),"model",1e9)
    assert len(funded.log)==1
    assert funded.cash==10


def test_replay_scheduled_lot_keeps_initial_and_relist_deposits_separate(monkeypatch):
    cfg,tape,infos,_=experiment()
    cfg["cash_reserve_fraction"]=0
    h=7*24
    captured={}

    def inspect_decision(session,holdings,cash,equity,pending,policy,sizing_cfg):
        captured.update(cash=cash,cfg=sizing_cfg)
        return [],{},[]

    monkeypatch.setattr("wowquant.backtest.decide",inspect_decision)
    lot=Lot(1,10,30,"metal",2,post_hour=h+24,target=50,earmarked=10,strategy="weekday_weekend")
    account=Account(90,{1:lot})
    daily_step(account,Session(tape,cfg,infos,[],h),"model",1)

    # Earmarked cash funds the scheduled first post.  A distinct, equal amount
    # stays in liquid cash for the first relist after that post expires.
    assert captured["cash"]==90
    assert account.earmarked==10
    assert captured["cfg"]["existing_relist_reserve_gold"]==pytest.approx(.001)


def test_unlisted_inventory_keeps_next_post_cash_without_double_counting_scheduled_lots():
    cfg,_,_,_=experiment()
    holdings=[{"item":1,"places":{"bags":10,"ah":5},"qty":15},
              {"item":2,"places":{"bank":3},"qty":3}]
    infos={1:{"vendor":100},2:{"vendor":200}}
    staged=[{"item":1,"held":4}]

    # Maximum configured deposit is the 24-hour rate: 60c and 120c per unit.
    # AH units are already covered by active deposits and four bag units by the
    # scheduled-lot reserve, leaving 6*60 + 3*120 copper here.
    assert unlisted_posting_reserve(holdings,infos,staged,cfg)==720


def test_no_credit_for_expiry_straddles_missing_intervals_or_low_trade():
    q=lambda t,sure=500,low=200:Quote(t,200,201,500,10,sure,low)
    tape=Tape({1:{10:q(10*HOUR+5),11:q(11*HOUR+10,low=150),12:q(12*HOUR+20),14:q(14*HOUR)}})
    assert clear_events(tape,1,10,199,2)==[]
    assert clear_events(tape,1,10,199,8)==[(12*HOUR+20,500)]


def test_unresolved_cash_and_concentration_each_prevent_a_new_buy():
    cfg,tape,infos,specs=experiment()
    # Production disables arbitrary sub-NAV concentration ceilings. Exercise
    # the still-configurable research safety switch explicitly here.
    cfg["max_item_equity_fraction"]=.1
    cfg["max_cluster_equity_fraction"]=.3
    session=Session(tape,cfg,infos,specs,7*24)
    assert not decide(session,[],10000,10000,{2})[0]
    assert not decide(session,[],5,10000)[0]
    holdings=[{"item":1,"value":4000,"qty":1,"cluster":"metal"}]
    assert not decide(session,holdings,10000,10000)[0]
    row=decide(session,holdings,10000,10000)[2][0]
    assert "group exposure limit" in row.forecast["allocation_checks"]
    assert row.robust_pnl>0


def test_profitable_fundable_duration_survives_rejected_alternative():
    cfg,tape,infos,specs=experiment()
    session=Session(tape,cfg,infos,specs,7*24)
    estimates={2:(2,.1),8:(10,7),24:(1,2)}
    alternatives=[]
    for row in session.forecasts:
        c=row.candidate
        profit,sd=estimates[c.listing_hours]
        alternatives.append(replace(row,candidate=replace(c,cost=100,robust_pnl=profit,pnl_sd=sd)))
    session.forecasts=alternatives
    plan,_,_=decide(session,[],10000,10000)
    # Duration is a joint portfolio choice. The deployment/turnover mandates
    # can select the larger 8-hour mode even though 2 hours has the better
    # standalone ratio; mutually exclusive variants must never be stacked.
    assert [t["listing_hours"] for t in plan]==[8]
    plan,_,report=decide(session,[],10000,10000,sizing_cfg={**cfg,"min_profit_gold":1})
    assert not plan
    assert "expected ticket profit below minimum" in report[0].forecast["allocation_checks"]


def test_flip_discovered_later_never_enters_past_universe():
    cfg,tape,infos,_=experiment()
    specs=[Recipe(2,None,{2:1},1,"metal",first_seen=8*24*HOUR)]
    assert Session(tape,cfg,infos,specs,7*24).forecasts==[]


def test_craft_enters_universe_at_first_known_account_snapshot(tmp_path):
    cfg,tape,infos,_=experiment()
    db=connect(tmp_path/"craft-discovery")
    for item in infos:
        db.execute("INSERT INTO items VALUES (?,?,?,?,?,?,?,?)",
                   (item,str(item),1,1,7,7,20,0))
    unknown={"crafts":{}}
    known={"crafts":{"2":{"smelt":{"known":{"Steve":True},
          "reagents":{"1":{"itemID":1,"count":1}},"qtyMin":1}}}}
    discovered=6*24*HOUR+30
    db.execute("INSERT INTO personal_history VALUES (?,?,?,?,?)",
               ("account","unknown",100,90,jdump(unknown)))
    db.execute("INSERT INTO personal_history VALUES (?,?,?,?,?)",
               ("account","known",discovered,discovered-1,jdump(known)))
    db.execute("INSERT INTO personal VALUES (?,?,?,?)",
               ("account",8*24*HOUR,8*24*HOUR-1,jdump(known)))

    specs=catalog(db,cfg)
    spec=next(s for s in specs if s.key=="smelt")
    assert spec.first_seen==discovered
    assert next(s for s in specs if s.item==2 and s.key is None).first_seen==discovered
    assert Session(tape,cfg,infos,[spec],5*24).predict(spec)==[]
    assert Session(tape,cfg,infos,[spec],7*24).predict(spec)


def test_craft_missing_from_retained_history_uses_current_snapshot(tmp_path):
    cfg,_,_,_=experiment()
    db=connect(tmp_path/"craft-fallback")
    db.execute("INSERT INTO items VALUES (?,?,?,?,?,?,?,?)",
               (2,"2",1,1,7,7,20,0))
    known={"crafts":{"2":{"smelt":{"known":{"Steve":True},
          "reagents":{"1":{"itemID":1,"count":1}},"qtyMin":1}}}}
    current=8*24*HOUR
    db.execute("INSERT INTO personal VALUES (?,?,?,?)",
               ("account",current,current-1,jdump(known)))
    spec=next(s for s in catalog(db,cfg) if s.key=="smelt")
    assert spec.first_seen==current


def test_discounted_tier_uses_known_market_sales_whole_lot_and_vendor_exit(tmp_path,monkeypatch):
    from dataclasses import asdict
    from wowquant.discounts import discounted_tier
    from wowquant.live import ticket_checks
    from wowquant.store import market_sales

    cfg=config()
    h=8*24
    ts=h*HOUR+60
    rows={k:Quote(k*HOUR+60,205,206,2000,20,300,200) for k in range(h+1)}
    rows[h]=replace(rows[h],ask=100,second=205,depth=2)
    sales={(1,h):(ts,ts+10,(.60,1000))}
    tape=Tape({1:rows},sales=sales)
    info={1:{"name":"Leather","vendor":75}}
    item=Recipe(1,None,{1:1},1,"leather",first_seen=ts+2)
    session=Session(tape,cfg,info,[item],h,ts+10)
    assert not discounted_tier(Session(tape,cfg,info,[item],h,ts+9),item)
    assert not discounted_tier(Session(tape,cfg,info,[item],h,ts+3*HOUR),item)
    assert market_sales({"sales_days_7d":5,"sell_rate_7d":-1,"sold_per_day_7d":100}) is None
    f=discounted_tier(session,item)[-1]
    c=f.candidate
    assert (c.output,c.max_batches,c.cost,c.target,c.deposit)==(2,1,200,199,90)
    assert f.fill_retention==pytest.approx(
        min(.6,c.forecast["microstructure"]["capacity_retention"]))
    assert c.fill_probability==pytest.approx(f.fill_retention)
    assert c.forecast["market_rate_pnl"]==pytest.approx(
        .6*178+.4*c.forecast["mean_no_fill_mark_pnl"])
    assert c.forecast["vendor_exit_on_expiry"] is False
    assert c.forecast["prior_price_signals"]==0
    # A competing tier or an owned floor unit invalidates a manual ticket.
    order={**asdict(c),"quantity":2,"batches":1}
    book={"tiers":{"1":{"qty":2,"price":100},"2":{"qty":6,"price":205}}}
    monkeypatch.setattr("wowquant.live.depth_book",lambda *args:book)
    db=connect(tmp_path/"market")
    def verify():
        ticket_checks(db,cfg,[order],ts+10,ts,[],[])
        return order["status"]
    assert verify()=="READY_FOR_MANUAL_REVIEW"
    book["tiers"]["2"]["price"]=150
    assert verify()=="CONDITIONAL_RESEARCH_ONLY"
    book["tiers"]["2"]["price"]=205
    book["tiers"]["1"]["own"]=1
    assert verify()=="CONDITIONAL_RESEARCH_ONLY"
    # Matching the prefix size and maximum unit price is insufficient if the
    # live mix shifts toward the expensive edge and exceeds modeled total cost.
    book["tiers"]["1"]["own"]=0
    book["tiers"]["1"]["price"]=105
    order["input_prices"][1]=105
    assert verify()=="CONDITIONAL_RESEARCH_ONLY"
    assert any("modeled total cost" in reason for reason in order["blockers"])
    # The old implementation hard-rejected anything below a 50% sell rate.
    # The new boundary is the actual fee/deposit/carry-mark mixture: 45% remains
    # positive here, while a sufficiently low 5% cannot cover even the
    # shortest listing's downside.
    tape.sales[1,h]=(ts,ts+10,(.45,1000))
    assert discounted_tier(session,item)
    tape.sales[1,h]=(ts,ts+10,(.05,1000))
    assert not discounted_tier(session,item)


def test_discount_prefix_curve_replaces_gap_size_and_listed_share_rules():
    from wowquant.discounts import tier_frontier_terms

    cfg=config()
    h=8*24
    ts=h*HOUR+60
    # The 120-unit floor is 12% of listings and the next ask is only 11%
    # higher.  Both violated the former 100-unit / 1%-listed / 12%-gap gates,
    # but exact fee-net economics support the complete prefix.
    rows={k:Quote(k*HOUR+60,100,111,1000,120,300,110)
          for k in range(h+1)}
    tape=Tape({1:rows})

    terms=tier_frontier_terms(tape,1,h,cfg)

    assert len(terms)==1
    assert terms[0]["lot"]==120
    assert terms[0]["entry_ceiling"]==100
    assert terms[0]["target"]==109
    assert terms[0]["full_receipt"]>terms[0]["cost"]


def test_discount_prefix_refuses_ambiguous_depth5_entry_cost():
    from wowquant.discounts import tier_frontier_terms

    cfg=config()
    h=8*24
    # With no full ladder and the second ask inside the five-percent band,
    # depth5 may mix several prices. Treating every unit as 100c would invent
    # an entry cost that the feed does not establish.
    rows={k:Quote(k*HOUR+60,100,104,1000,120,300,110)
          for k in range(h+1)}

    assert tier_frontier_terms(Tape({1:rows}),1,h,cfg)==[]


def test_discount_prefix_curve_can_sweep_multiple_exact_book_tiers():
    from wowquant.discounts import tier_frontier_terms

    cfg=config()
    h=8*24
    ts=h*HOUR+60
    rows={k:Quote(k*HOUR+60,100,105,1000,120,300,120)
          for k in range(h+1)}
    levels={(1,ts):[(ts+10,[(100,60,6),(105,60,6),(120,200,10)])]}
    tape=Tape({1:rows},levels=levels)

    terms=tier_frontier_terms(tape,1,h,cfg,ts+10)

    # Buying only the first tier cannot cover the 5% fee.  Buying both cheap
    # tiers exposes the 120c next ask and is profitable at 119c.
    assert [(row["lot"],row["cost"],row["entry_ceiling"],row["target"])
            for row in terms]==[(120,12300,105,119)]
    assert terms[0]["entry_curve_method"]=="complete visible ask ladder"


def test_discount_expiry_is_valued_at_vendor_and_settles_only_on_a_visit():
    cfg,tape,infos,_=experiment()
    h=5*24
    lot=Lot(1,2,10,"leather",8,vendor_after=h*HOUR+120)
    acct=Account(1000,{1:lot})
    first=daily_step(acct,Session(tape,cfg,infos,[],h),"model",1)
    assert first["vendor_exits"]==[] and 1 in acct.inventory
    assert acct.marked(Session(tape,cfg,infos,[],h),h)[0]["value"]==2
    second=daily_step(acct,Session(tape,cfg,infos,[],h+24),"model",1)
    assert second["vendor_exits"]==[{"item":1,"qty":2,"proceeds":2}]
    assert acct.cash==1002 and not acct.inventory


def test_discounted_book_prefix_is_carried_and_relisted_not_vendor_liquidated(monkeypatch):
    cfg=config()
    h=5*24
    series={hour:Quote(hour*HOUR+60,100,120,1000,100,0,100)
            for hour in range(h,h+25)}
    session=Session(Tape({1:series}),cfg,{1:{"name":"one","vendor":1}},[],h)
    trade={
        "key":"flip:1:undercut:2:100", "strategy":"flip", "item":1,
        "name":"one", "cluster":"other", "recipe":None, "output":2,
        "inputs":{1:2}, "input_prices":{1:100}, "input_caps":{1:2},
        "cost":200, "deposit":2, "target":119, "fill_probability":0,
        "sigma":.1, "history_n":5, "max_batches":1, "minutes":.01,
        "live_depth":True, "blockers":[], "mean_pnl":1, "robust_pnl":1,
        "pnl_sd":1, "stress_pnl":-80, "listing_hours":2,
        "forecast":{"signal":"discounted book prefix",
                    "vendor_exit_on_expiry":False, "queue_multiple":1,
                    "opening_consumed_units":2},
        "batches":1, "quantity":2, "cash_required":202,
    }
    monkeypatch.setattr("wowquant.backtest.decide",
                        lambda *args,**kwargs:([trade],{},[]))
    account=Account(1000)

    day=daily_step(account,session,"model",1)

    assert account.inventory[1].vendor_after is None
    assert account.entries[-1]["signal"]=="discounted book prefix"
    assert account.log[-1]["signal"]=="discounted book prefix"
    assert day["selected_forecasts"][0]["signal"]=="discounted book prefix"
    assert day["vendor_exits"]==[]


def test_discounted_book_prefix_backtest_scores_unsold_inventory_at_carry_mark():
    cfg=config()
    h=5*24
    series={hour:Quote(hour*HOUR+60,100,120,1000,100,0,100)
            for hour in range(h,h+25)}
    session=Session(Tape({1:series}),cfg,{1:{"name":"one","vendor":1}},[],h)
    candidate=Candidate(
        key="flip:1:undercut:2:40", strategy="flip", item=1, name="one",
        cluster="other", recipe=None, output=2, inputs={1:2},
        input_prices={1:40}, input_caps={1:2}, cost=80, deposit=2,
        target=99, fill_probability=0, sigma=.1, history_n=5,
        max_batches=1, minutes=.01, live_depth=True, blockers=[],
        mean_pnl=0, robust_pnl=0, pnl_sd=0, stress_pnl=-80,
        listing_hours=2,
        forecast={"signal":"discounted book prefix",
                  "vendor_exit_on_expiry":False, "evaluated_lot_units":2,
                  "queue_multiple":1, "opening_consumed_units":2,
                  "cash_profit_if_sold":100, "market_rate_pnl":1},
    )
    session.__dict__["forecasts"]=[Forecast(candidate,{},-80)]

    _,_,_,rows,_=evaluate(session)

    assert len(rows)==1
    # Basis is below the conservative realizable mark, so carrying the two
    # units loses only the expired 2c deposit. Vendor liquidation would lose 80c.
    assert rows[0]["actual_proxy_pnl_copper"]==-2


def test_tape_region_vintage_misaligned_curves_and_revisions(tmp_path):
    db=connect(tmp_path/"db")
    cfg=config()
    cfg["max_history_days"]=20
    ts=8*24*HOUR+60
    house={"key":"us-2-111","house":111,"region":"us","ruleset":2}
    s={"t":[ts*1000],"ask":[100],"ask2":[101],"listed":[2000],"depth5":[200],"sure":[10],"lo":[100]}
    data={"house":house,"item":{"id":1},"method":{"v":2,"since":0},"series":s}
    with pytest.raises(ValueError):
        parse_series({**data,"house":{**house,"region":"eu"}},cfg,1,ts+100)
    rows=parse_series(data,cfg,1,ts+100)
    assert store_response(db,cfg,FLOW,1,rows,"url",b"a",ts+100)==1
    assert store_response(db,cfg,FLOW,1,rows,"url",b"a",ts+101)==0
    db.execute("INSERT INTO snapshots VALUES (?,?,?,?,?)",(111,ts-1,ts+200,ts,"s"))
    db.execute("INSERT INTO prices VALUES (?,?,?,?)",(111,ts-1,1,jdump({"min_buyout":100,"quantity":2000,"buy_avg_20":100,"buy_avg_100":101})))
    assert not Tape.load(db,cfg,ts+99).items
    tape=Tape.load(db,cfg,ts+200)
    q=tape.get(1,ts//HOUR)
    assert buy_bound(q,cfg,tape.curves[1,ts],ts+199)==(105,20)
    assert buy_bound(q,cfg,tape.curves[1,ts],ts+200)==(100,20)
    assert buy_bound(q,cfg,(ts+200,100,999,100,100),ts+210)==(105,20)
    new=replace(q,sure=20)
    store_response(db,cfg,FLOW,1,[(1,new)],"url",b"b",ts+250)
    assert Tape.load(db,cfg,ts+200).get(1,ts//HOUR).sure==10
    assert Tape.load(db,cfg,ts+250).get(1,ts//HOUR).sure==20


def test_post_after_saved_auctions_is_unknown_until_a_later_scan(tmp_path):
    db=connect(tmp_path/"test");cfg=config()
    for t,kind,qty in [(99,"sale",100),(105,"deposit",110),(115,"deposit",15)]:
        db.execute("INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
                   (str(t),t,cfg["character"],kind,3860,qty,123,0,"recorded","{}"))
    assert unresolved_postings(db,cfg,100,110)=={3860:110}
    assert unresolved_posting_deposits(db,cfg,100,110)==123
    assert unresolved_posting_deposits(db,cfg,100,120)==246
    assert not unresolved_postings(db,cfg,120,125)
    assert unresolved_posting_deposits(db,cfg,120,125)==0
