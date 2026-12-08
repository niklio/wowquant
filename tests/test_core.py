import json
import math
import time
from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
from wowquant.lua_data import loads,array
from wowquant.store import config,connect,FIELDS,collect,jdump
from wowquant.model import price_bound,book_cost,correlation,historical,Candidate,allocate,simulate,depth_book
from wowquant.forecasts import (
    Forecast,
    OrdinaryEvidenceState,
    _circular_moving_block_indices,
    _ordinary_one_sided_probability,
    ordinary_discovery_control,
    ordinary_evidence_state,
    ordinary_family_max_t_probability,
    payoff_moments,
    repeat_cycle_scale,
)
from wowquant.performance import nav_performance,walk_forward

def test_safe_lua_unicode_and_sparse_arrays():
    d=loads('-- comment\nX={"é",nil,[7]=true,name="a\\n\\097", q=-1.2e3}')['X']
    assert d[1]=='é' and d[2] is None and d[7] is True
    assert d['name']=='a\na' and d['q']==-1200

@pytest.mark.parametrize('source',['X=os.execute("touch /tmp/no")','X={a=1,a=2}','X={1','X={1} function evil() end'])
def test_lua_rejects_code_corruption_duplicates(source):
    with pytest.raises(ValueError): loads(source)

@pytest.mark.parametrize("key,value",[
    ("microstructure_min_days",0),
    ("microstructure_min_days",2.5),
    ("microstructure_unknown_capacity_retention",0),
    ("microstructure_unknown_capacity_retention",1.01),
    ("microstructure_unknown_queue_multiple",-0.01),
    ("microstructure_unknown_queue_multiple",float("inf")),
    ("confirmed_trade_support_hours",0),
    ("confirmed_trade_support_hours",2.5),
])
def test_microstructure_config_rejects_unsafe_fallbacks(tmp_path,key,value):
    settings=config()
    settings[key]=value
    path=tmp_path/"config.json"
    path.write_text(json.dumps(settings))
    with pytest.raises(ValueError):
        config(path)


def test_config_allows_disabling_sub_nav_exposure_caps(tmp_path):
    settings=config()
    settings["max_item_equity_fraction"]=1
    settings["max_cluster_equity_fraction"]=1
    path=tmp_path/"config.json"
    path.write_text(json.dumps(settings))

    loaded=config(path)
    assert loaded["max_item_equity_fraction"]==1
    assert loaded["max_cluster_equity_fraction"]==1

    settings["max_item_equity_fraction"]=1.01
    path.write_text(json.dumps(settings))
    with pytest.raises(ValueError):
        config(path)


@pytest.mark.parametrize("value",[0,-1,1.5,True])
def test_exact_grouped_state_limit_must_be_positive_integer(tmp_path,value):
    settings=config()
    settings["exact_grouped_state_limit"]=value
    path=tmp_path/"config.json"
    path.write_text(json.dumps(settings))

    with pytest.raises(ValueError,match="exact_grouped_state_limit"):
        config(path)


def test_exact_grouped_state_limit_defaults_to_one_million(tmp_path):
    settings=config()
    settings.pop("exact_grouped_state_limit")
    path=tmp_path/"config.json"
    path.write_text(json.dumps(settings))

    assert config(path)["exact_grouped_state_limit"]==1_000_000


@pytest.mark.parametrize("value",[-1,1.5,True])
def test_acquisition_history_panel_limit_must_be_nonnegative_integer(
        tmp_path,value):
    settings=config()
    settings["history_acquisition_universe_limit"]=value
    path=tmp_path/"config.json"
    path.write_text(json.dumps(settings))
    with pytest.raises(ValueError,match="history_acquisition_universe_limit"):
        config(path)


@pytest.mark.parametrize("value",[-1,1.5,True])
def test_paired_feed_completion_limit_must_be_nonnegative_integer(
        tmp_path,value):
    settings=config()
    settings["paired_feed_completion_limit"]=value
    path=tmp_path/"config.json"
    path.write_text(json.dumps(settings))
    with pytest.raises(ValueError,match="paired_feed_completion_limit"):
        config(path)


@pytest.mark.parametrize("value",[0,-1,float("inf"),True])
def test_paired_feed_completion_expiry_must_be_positive_finite(
        tmp_path,value):
    settings=config()
    settings["paired_feed_completion_expiry_hours"]=value
    path=tmp_path/"config.json"
    path.write_text(json.dumps(settings))
    with pytest.raises(ValueError,match="paired_feed_completion_expiry_hours"):
        config(path)


def test_npc_vendor_verification_config_requires_complete_typed_evidence(tmp_path):
    settings=config()
    settings["npc_vendor_verifications"]={
        "4470":{
            "verified":True,"unit_cost_copper":38,"pack_units":1,
            "in_stock":True,"unlimited_stock":True,
            "available_units":None,"as_of":10_000,
        }
    }
    path=tmp_path/"config.json"
    path.write_text(json.dumps(settings))
    assert config(path)["npc_vendor_verifications"]["4470"]["verified"] is True

    settings["npc_vendor_verifications"]["4470"].pop("pack_units")
    path.write_text(json.dumps(settings))
    with pytest.raises(ValueError,match="pack_units"):
        config(path)

    settings=config()
    settings["npc_vendor_verification_max_age_hours"]=0
    path.write_text(json.dumps(settings))
    with pytest.raises(ValueError,match="verification_max_age_hours"):
        config(path)

def test_snapshot_bulk_bounds_do_not_impute_missing_depth():
    c=config(); p={'min_buyout':100,'quantity':10000,'buy_avg_20':120,'buy_avg_100':180}
    assert price_bound(p,c)==(185.4,100)
    p['buy_avg_100']=0
    assert price_bound(p,c)==pytest.approx((123.6,20))
    p['buy_avg_20']=0
    assert price_bound(p,c)==(103,1)
    p['buy_avg_20']=90
    assert price_bound(p,c) is None

def test_depth_own_stock_and_missing_depth():
    book={'tiers':{'1':{'price':100,'qty':10,'own':4},'2':{'price':200,'qty':4,'own':0}}}
    assert book_cost(book,8)==(1000,200)
    assert book_cost(book,11) is None

def test_strict_participation_in_thin_market():
    assert price_bound({'min_buyout':100,'quantity':50},config()) is None

def test_empty_book_has_zero_risk_not_an_error():
    matrix,base=simulate([],[],{},{},config())
    assert matrix.shape==(2048,0) and np.all(base==0)

def test_depth_wrong_market_stale_partial_future(tmp_path):
    db=connect(tmp_path/'d.sqlite');c=config();now=10000
    for i,ts,complete,house in [(1,1000,1,111),(2,9900,0,111),(3,9990,1,114),(4,10100,1,111)]:
        db.execute('INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)',(str(i),ts,ts,house,1,'commodity',complete,jdump({'tiers':{}})))
    assert depth_book(db,c,1,now) is None

def test_correlation_psd_and_shared_output():
    rs={1:{i:float(i%3) for i in range(20)},2:{i:float(-i%5) for i in range(20)},3:{i:float(i%2) for i in range(20)}}
    c=correlation([1,1,2,3],['x','x','x','y'],rs)
    assert np.linalg.eigvalsh(c).min()>=-1e-9
    assert c[0,1]>.999
    assert np.allclose(c.diagonal(),1)

def test_daily_history_no_current_day_no_gaps_no_future_observation(tmp_path):
    db=connect(tmp_path/'d.sqlite');cfg=config();now=30*86400+3600
    for day,price,observed in [(25,100,25*86400),(26,110,26*86400),(28,130,28*86400),(29,140,now+100),(30,150,30*86400)]:
        date=str(np.datetime64('1970-01-01')+np.timedelta64(day,'D'))
        ts=day*86400+23*3600 if day<30 else day*86400
        db.execute('INSERT INTO daily VALUES (?,?,?,?,?,?,?)',(111,date,1,ts,max(observed,ts),price,'{}'))
    returns,stats=historical(db,cfg,[1],now)
    assert stats[1]['n']==1
    assert list(returns[1].values())[0]==pytest.approx(.1)

def candidate(item=1,cluster='a',ingredient=90):
    return Candidate(str(item),'craft',item,str(item),cluster,'100',1,{ingredient:2},{ingredient:50},{ingredient:10},100,10,200,.5,.2,0,5,1,False,[],30,25,10,-20)

def test_stress_hac_error_and_correlated_repeat_cycle_scaling():
    mean,se,sd=payoff_moments({day:10 for day in range(8)},-90)
    assert mean==pytest.approx(6)
    assert se>0 and sd>0
    assert repeat_cycle_scale(4,0)==pytest.approx(2)
    assert repeat_cycle_scale(4,1)==pytest.approx(4)

def test_ordinary_duration_trials_receive_false_discovery_control():
    rows=[]
    for key,estimate,error in [('strong',100,1),('noise',1,10)]:
        for hours in (2,8,24):
            c=candidate(item=hours,ingredient=90+hours)
            c.key=key
            c.mean_pnl=estimate
            c.forecast={'forecast_se':error,'analog_days':12,
                        'cash_profit_if_sold':100}
            rows.append(Forecast(c,{day:estimate for day in range(12)},-20))
    ordinary_discovery_control(rows,.10)
    assert all(row.candidate.forecast['ordinary_fdr_pass'] for row in rows[:3])
    assert not any(row.candidate.forecast['ordinary_fdr_pass'] for row in rows[3:])

def test_nonactionable_families_do_not_dilute_fdr_and_cannot_pass():
    strong=[]
    for hours in (2,8,24):
        c=candidate(item=hours,ingredient=90+hours)
        c.key='actionable'
        c.mean_pnl=100
        c.forecast={'forecast_se':1,'analog_days':12,
                    'cash_profit_if_sold':100}
        strong.append(Forecast(c,{day:100 for day in range(12)},-20))
    ordinary_discovery_control(strong,.10)
    isolated_q=strong[0].candidate.forecast['ordinary_fdr_q']

    impossible=[]
    for family in range(100):
        for hours in (2,8,24):
            c=candidate(item=1000+family*3+hours,ingredient=5000+family)
            c.key=f'impossible-{family}'
            c.mean_pnl=100
            c.forecast={'forecast_se':1,'analog_days':12,
                        'cash_profit_if_sold':0}
            impossible.append(Forecast(c,{day:100 for day in range(12)},-20))
    combined=strong+impossible
    ordinary_discovery_control(combined,.10)

    assert strong[0].candidate.forecast['ordinary_fdr_q']==pytest.approx(isolated_q)
    assert all(row.candidate.forecast['ordinary_fdr_pass'] for row in strong)
    assert all(row.candidate.forecast['ordinary_fdr_q']==1 for row in impossible)
    assert not any(row.candidate.forecast['ordinary_fdr_pass'] for row in impossible)
    assert not any(row.candidate.forecast['ordinary_fdr_actionable'] for row in impossible)
    assert all('excluded' in row.candidate.forecast['ordinary_fdr_universe_reason']
               for row in impossible)


def test_ordinary_max_t_is_deterministic_order_invariant_and_dependence_aware():
    days=range(1,15)
    paths={day:.30+(-1)**day*.05 for day in days}
    first=ordinary_evidence_state(paths,-.50,.268,.04)
    second=ordinary_evidence_state(
        dict(reversed([(day,.9*value) for day,value in paths.items()])),
        -.45,.9*.268,.036,
    )
    raw=1.77e-4
    family_p,diagnostics=ordinary_family_max_t_probability(
        [first,second],raw,2,"deterministic-family"
    )
    reordered_p,reordered=ordinary_family_max_t_probability(
        [second,first],raw,2,"deterministic-family"
    )

    assert family_p == reordered_p
    assert diagnostics == reordered
    assert diagnostics["method"] == "paired_circular_moving_block_max_t"
    assert diagnostics["resamples"] == 9_999
    assert diagnostics["block_length"] == math.ceil(14**(1/3))
    assert family_p >= raw

    single_p,single=ordinary_family_max_t_probability(
        [first],raw,1,"duplicate-family"
    )
    duplicate_p,duplicates=ordinary_family_max_t_probability(
        [first]*100,raw,100,"duplicate-family"
    )
    assert duplicate_p == single_p
    assert duplicates["states_tested"] == 100
    assert duplicates["effective_states"] == 1
    assert duplicates["observed_max_t"] == single["observed_max_t"]
    assert duplicates["exceedances"] == single["exceedances"]
    assert duplicate_p < 100*raw


def test_ordinary_max_t_uses_common_contiguous_circular_day_blocks():
    draws=_circular_moving_block_indices(14,3,31,8675309)
    assert draws.shape == (31,14)
    assert np.array_equal(
        draws,_circular_moving_block_indices(14,3,31,8675309)
    )
    for draw in draws:
        for start in range(0,14,3):
            block=draw[start:min(start+3,14)]
            assert all((right-left)%14 == 1
                       for left,right in zip(block,block[1:]))


@pytest.mark.parametrize("states,reason",[
    (
        [OrdinaryEvidenceState(tuple(range(14)),tuple([1.]*14),-1.,1.,1.),
         OrdinaryEvidenceState(tuple(range(13)),tuple([1.]*13),-1.,1.,1.)],
        "misaligned_day_sets",
    ),
    (
        [OrdinaryEvidenceState(tuple(range(4)),tuple([1.]*4),-1.,1.,1.)]*2,
        "too_few_aligned_days",
    ),
    (
        [OrdinaryEvidenceState(tuple(range(14)),tuple([1.]*13+[math.nan]),-1.,1.,1.)]*2,
        "nonfinite_path_or_moment",
    ),
    (
        [OrdinaryEvidenceState(tuple(range(14)),tuple([1.]*14),-1.,1.,math.inf)]*2,
        "nonfinite_path_or_moment",
    ),
])
def test_ordinary_max_t_fails_closed_to_bonferroni(states,reason):
    family_p,diagnostics=ordinary_family_max_t_probability(
        states,.01,2,"malformed-family",resamples=63
    )
    assert family_p == pytest.approx(.02)
    assert diagnostics["method"] == "bonferroni_fail_closed"
    assert diagnostics["fallback_reason"] == reason
    assert diagnostics["resamples"] is None
    assert diagnostics["exceedances"] is None
    assert diagnostics["critical_value_95"] is None


def test_ordinary_max_t_null_calibration_is_conservative_for_correlated_states():
    rng=np.random.default_rng(20261129)
    rejections=0
    for family in range(128):
        common=rng.normal(size=24)
        states=[]
        raw=[]
        for index in range(8):
            stress=-.4-.05*index
            null_body_mean=-(.04/.96)*stress
            paths=null_body_mean+.9*common+.1*rng.normal(size=24)
            mean=.96*float(np.mean(paths))+.04*stress
            se=.20
            states.append(OrdinaryEvidenceState(
                tuple(range(24)),tuple(paths),stress,mean,se
            ))
            raw.append(_ordinary_one_sided_probability(mean,se,24))
        family_p,_=ordinary_family_max_t_probability(
            states,min(raw),len(states),f"null-{family}",resamples=255
        )
        rejections+=family_p <= .05
    # A deliberately loose fixed-seed binomial envelope catches grossly
    # anti-conservative centering without turning this into a stochastic test.
    assert rejections <= 14

def test_optimizer_shared_reagents_cash_existing_position():
    cfg=config();cfg.update(equity_gold=1,liquid_gold=.5,cash_reserve_fraction=.2,daily_volatility_target=.5,max_item_equity_fraction=1,max_cluster_equity_fraction=1,max_trades=2,min_profit_gold=.0001,minimum_daily_equity_turnover=0)
    cs=[candidate(1),candidate(2)]
    rng=np.random.default_rng(3);s=rng.normal(30,10,(500,2))
    plan,r=allocate(cs,s,np.zeros(500),[],cfg)
    assert plan
    assert sum(p['batches']*2 for p in plan)<=10
    assert sum(p['cash_required'] for p in plan)<=4000+1e-6
    blocked,_=allocate([candidate()],s[:,:1],np.zeros(500),[{'item':1,'cluster':'a','value':10000}],cfg)
    assert not blocked

def test_optimizer_charges_overhead_only_on_executed_tickets():
    cfg=config()
    cfg.update(equity_gold=1,liquid_gold=1,session_minutes=3,ticket_overhead_minutes=2,max_trades=2,
               minimum_daily_equity_turnover=0)
    scenarios=np.random.default_rng(11).normal(25,10,(100,2))
    plan,_=allocate([candidate(1),candidate(2)],scenarios,np.zeros(100),[],cfg)
    assert len(plan)==1 and plan[0]['batches']==1

def test_continuous_optimizer_has_no_human_ticket_or_session_cap():
    cfg=config()
    cfg.update(equity_gold=1,liquid_gold=1,cash_reserve_fraction=0,
               max_item_equity_fraction=1,max_cluster_equity_fraction=1,
               portfolio_objective='net_pnl',minimum_daily_equity_turnover=0)
    assert cfg['execution_mode']=='continuous'
    assert cfg['session_minutes'] is None and cfg['max_trades'] is None
    first=candidate(1,cluster='a',ingredient=90)
    second=candidate(2,cluster='b',ingredient=91)
    first.max_batches=second.max_batches=1
    scenarios=np.array([[30.,5.],[20.,4.],[25.,6.],[35.,3.]])
    plan,risk=allocate([first,second],scenarios,np.zeros(4),[],cfg)
    assert {row['item'] for row in plan}=={1,2}
    assert risk['method'].startswith('MILP maximizing')


def test_shared_craft_queue_counts_repeat_batches_across_recipes():
    cfg=config()
    cfg.update(equity_gold=1,liquid_gold=1,cash_reserve_fraction=0,
               max_item_equity_fraction=1,max_cluster_equity_fraction=1,
               portfolio_objective='net_pnl',minimum_daily_equity_turnover=0,
               craft_queue_minutes=10)
    first=candidate(1,ingredient=90)
    second=candidate(2,ingredient=91)
    flip=candidate(3,ingredient=92)
    flip.strategy,flip.recipe='flip',None
    for row in (first,second,flip):
        row.max_batches=1
        row.minutes=3
    first.forecast=second.forecast={'capital_turns_per_day':2}
    scenarios=np.array([[30.,25.,10.],[25.,20.,8.],[35.,30.,12.],[20.,15.,9.]])

    plan,risk=allocate([first,second,flip],scenarios,np.zeros(4),[],cfg)

    assert len(plan)==2 and any(row['item']==3 for row in plan)
    assert sum(row['craft_queue_minutes'] for row in plan)==pytest.approx(6)
    assert risk['craft_queue_minutes_used']==pytest.approx(6)
    assert risk['craft_queue_minutes_budget']==10

    cfg['craft_queue_minutes']=12
    plan,risk=allocate([first,second,flip],scenarios,np.zeros(4),[],cfg)
    assert {row['item'] for row in plan}=={1,2,3}
    assert risk['craft_queue_minutes_used']==pytest.approx(12)

def test_net_sharpe_objective_rejects_dilutive_positive_return_ticket():
    cfg=config()
    cfg.update(equity_gold=1,liquid_gold=1,cash_reserve_fraction=0,
               max_item_equity_fraction=1,max_cluster_equity_fraction=1,
               portfolio_objective='net_sharpe',minimum_daily_equity_turnover=.01,
               minimum_deployed_equity_fraction=0)
    first=candidate(1,cluster='a',ingredient=90)
    second=candidate(2,cluster='b',ingredient=91)
    first.max_batches=second.max_batches=1
    second.robust_pnl=30
    rng=np.random.default_rng(37)
    scenarios=np.column_stack((rng.normal(25,.5,500),rng.normal(30,80,500)))
    plan,risk=allocate([first,second],scenarios,np.zeros(500),[],cfg)
    assert [row['item'] for row in plan]==[1]
    assert risk['daily_capital_turnover_fraction']==pytest.approx(.011)
    assert 'modeled net Sharpe' in risk['method']

def test_net_sharpe_turnover_floor_requires_enough_high_turn_tickets():
    cfg=config()
    cfg.update(equity_gold=1,liquid_gold=1,cash_reserve_fraction=0,
               max_item_equity_fraction=1,max_cluster_equity_fraction=1,
               portfolio_objective='net_sharpe',minimum_daily_equity_turnover=.10)
    first=candidate(1,cluster='a',ingredient=90)
    second=candidate(2,cluster='b',ingredient=91)
    first.max_batches=second.max_batches=1
    first.forecast=second.forecast={'capital_turns_per_day':5}
    rng=np.random.default_rng(41)
    scenarios=np.column_stack((rng.normal(25,5,500),rng.normal(25,5,500)))
    plan,risk=allocate([first,second],scenarios,np.zeros(500),[],cfg)
    assert {row['item'] for row in plan}=={1,2}
    assert risk['daily_capital_turnover_fraction']==pytest.approx(.11)
    assert risk['daily_notional_turnover_gold']==pytest.approx(.11)
    assert risk['funding_weighted_capital_turns_per_day']==pytest.approx(5)

def test_turnover_floor_jointly_selects_one_high_turn_duration_per_output():
    cfg=config()
    cfg.update(equity_gold=1,liquid_gold=1,cash_reserve_fraction=0,
               max_item_equity_fraction=1,max_cluster_equity_fraction=1,
               portfolio_objective='net_sharpe',minimum_daily_equity_turnover=.20,
               minimum_deployed_equity_fraction=0)
    slow=candidate(1,cluster='a',ingredient=90)
    fast=candidate(1,cluster='a',ingredient=90)
    slow.listing_hours=24
    fast.listing_hours=8
    slow.max_batches=fast.max_batches=5
    slow.input_caps=fast.input_caps={90:1000}
    slow.forecast={'capital_turns_per_day':1,'daily_input_caps':{90:1000}}
    fast.forecast={'capital_turns_per_day':5,'daily_input_caps':{90:1000}}
    # The slow duration has the better standalone risk ratio. It cannot meet
    # the turnover floor, so joint duration/portfolio selection must expose
    # and choose the faster alternative without stacking both durations.
    rng=np.random.default_rng(43)
    scenarios=np.column_stack((rng.normal(25,.5,500),rng.normal(20,8,500)))

    plan,risk=allocate([slow,fast],scenarios,np.zeros(500),[],cfg)

    assert len(plan)==1
    assert plan[0]['listing_hours']==8
    assert plan[0]['batches']==5
    assert risk['daily_capital_turnover_fraction']==pytest.approx(.275)
    assert risk['daily_capital_turnover_capacity']==pytest.approx(.275)

def test_grouped_duration_milp_enforces_ticket_profit_before_turnover_capacity():
    cfg=config()
    cfg.update(equity_gold=1,liquid_gold=1,cash_reserve_fraction=0,
               max_item_equity_fraction=1,max_cluster_equity_fraction=1,
               portfolio_objective='net_sharpe',minimum_daily_equity_turnover=.20,
               minimum_deployed_equity_fraction=0,min_profit_gold=.01)
    slow=candidate(1,cluster='a',ingredient=90)
    fast=candidate(1,cluster='a',ingredient=90)
    slow.listing_hours,fast.listing_hours=24,8
    slow.max_batches=fast.max_batches=5
    slow.robust_pnl,fast.robust_pnl=25,10
    slow.input_caps=fast.input_caps={90:1000}
    slow.forecast={'capital_turns_per_day':1,'daily_input_caps':{90:1000}}
    fast.forecast={'capital_turns_per_day':5,'daily_input_caps':{90:1000}}
    rng=np.random.default_rng(47)
    scenarios=np.column_stack((rng.normal(25,2,500),rng.normal(10,2,500)))

    plan,risk=allocate([slow,fast],scenarios,np.zeros(500),[],cfg)

    assert len(plan)==1 and plan[0]['listing_hours']==24
    assert plan[0]['batches']==5
    assert risk['daily_capital_turnover_capacity']==pytest.approx(.055)
    assert risk['daily_capital_turnover_target_feasible'] is False

def test_capital_utilization_funds_dilutive_positive_ticket():
    cfg=config()
    cfg.update(equity_gold=1,liquid_gold=1,cash_reserve_fraction=0,
               max_item_equity_fraction=1,max_cluster_equity_fraction=1,
               portfolio_objective='net_sharpe',minimum_daily_equity_turnover=0,
               minimum_deployed_equity_fraction=.022)
    first=candidate(1,cluster='a',ingredient=90)
    second=candidate(2,cluster='b',ingredient=91)
    first.max_batches=second.max_batches=1
    rng=np.random.default_rng(137)
    scenarios=np.column_stack((rng.normal(25,.5,500),rng.normal(25,80,500)))

    plan,risk=allocate([first,second],scenarios,np.zeros(500),[],cfg)

    assert {row['item'] for row in plan}=={1,2}
    assert risk['deployed_capital_gold']==pytest.approx(.022)
    assert risk['capital_utilization_fraction']==pytest.approx(.022)
    assert risk['capital_utilization_target_met'] is True

def test_existing_nonliquid_capital_counts_toward_utilization():
    cfg=config()
    cfg.update(equity_gold=1,liquid_gold=.5,cash_reserve_fraction=0,
               max_item_equity_fraction=1,max_cluster_equity_fraction=1,
               portfolio_objective='net_sharpe',minimum_daily_equity_turnover=0,
               minimum_deployed_equity_fraction=.51)
    row=candidate(1,cluster='a',ingredient=90)
    row.max_batches=1
    scenarios=np.random.default_rng(139).normal(25,5,(500,1))
    holdings=[{'item':99,'cluster':'held','value':5000}]

    plan,risk=allocate([row],scenarios,np.zeros(500),holdings,cfg)

    assert len(plan)==1
    assert risk['existing_deployed_capital_gold']==pytest.approx(.5)
    assert risk['deployed_capital_gold']==pytest.approx(.511)
    assert risk['capital_utilization_fraction']==pytest.approx(.511)
    assert risk['idle_cash_gold']==pytest.approx(.489)

def test_infeasible_utilization_uses_exact_capacity_and_reports_shortfall():
    cfg=config()
    cfg.update(equity_gold=1,liquid_gold=1,cash_reserve_fraction=0,
               max_item_equity_fraction=1,max_cluster_equity_fraction=1,
               portfolio_objective='net_sharpe',minimum_daily_equity_turnover=0,
               minimum_deployed_equity_fraction=1)
    row=candidate(1,cluster='a',ingredient=90)
    row.max_batches=1
    scenarios=np.random.default_rng(149).normal(25,5,(500,1))

    plan,risk=allocate([row],scenarios,np.zeros(500),[],cfg)

    assert len(plan)==1
    assert risk['capital_utilization_target']==1
    assert risk['capital_utilization_capacity']==pytest.approx(.011)
    assert risk['capital_utilization_fraction']==pytest.approx(.011)
    assert risk['capital_utilization_target_met'] is False
    assert risk['idle_cash_gold']==pytest.approx(.989)

def test_deployment_and_turnover_are_separate_portfolio_measures():
    cfg=config()
    cfg.update(equity_gold=1,liquid_gold=1,cash_reserve_fraction=0,
               max_item_equity_fraction=1,max_cluster_equity_fraction=1,
               portfolio_objective='net_sharpe',minimum_daily_equity_turnover=0,
               minimum_deployed_equity_fraction=.011)
    row=candidate(1,cluster='a',ingredient=90)
    row.max_batches=1
    row.forecast={'capital_turns_per_day':5}
    scenarios=np.random.default_rng(151).normal(25,5,(500,1))

    plan,risk=allocate([row],scenarios,np.zeros(500),[],cfg)

    assert len(plan)==1
    assert risk['capital_utilization_fraction']==pytest.approx(.011)
    assert risk['daily_capital_turnover_fraction']==pytest.approx(.055)
    assert risk['funding_weighted_capital_turns_per_day']==pytest.approx(5)

def test_full_book_relist_reserve_reduces_integer_deployment_capacity():
    cfg=config()
    cfg.update(equity_gold=1,liquid_gold=.023,cash_reserve_fraction=0,
               max_item_equity_fraction=1,max_cluster_equity_fraction=1,
               portfolio_objective='net_sharpe',minimum_daily_equity_turnover=0,
               minimum_deployed_equity_fraction=1,existing_relist_reserve_gold=0)
    row=candidate(1,cluster='a',ingredient=90)
    row.max_batches=2
    scenarios=np.random.default_rng(157).normal(25,5,(500,1))

    without,without_risk=allocate([row],scenarios,np.zeros(500),[],
                                  {**cfg,'relist_reserve_cycles':0})
    with_relist,risk=allocate([row],scenarios,np.zeros(500),[],
                              {**cfg,'relist_reserve_cycles':1})

    assert without[0]['batches']==2
    assert with_relist[0]['batches']==1
    assert without_risk['planned_relist_reserve_gold']==0
    assert risk['planned_relist_reserve_gold']==pytest.approx(.001)
    assert risk['total_relist_reserve_gold']==pytest.approx(.001)
    assert risk['new_book_deployment_ratio']==pytest.approx(11/12)
    assert risk['total_book_operating_deployment_ratio']==pytest.approx(
        risk['deployed_capital_gold']/(risk['deployed_capital_gold']+.001))
    assert risk['cash_on_hand_after_deployment_gold']==pytest.approx(.012)
    assert risk['discretionary_idle_cash_gold']==pytest.approx(.011)

def test_zero_deposit_position_needs_no_relist_reserve():
    cfg=config()
    cfg.update(equity_gold=1,liquid_gold=.0205,cash_reserve_fraction=0,
               max_item_equity_fraction=1,max_cluster_equity_fraction=1,
               portfolio_objective='net_sharpe',minimum_daily_equity_turnover=0,
               minimum_deployed_equity_fraction=1,relist_reserve_cycles=1,
               existing_relist_reserve_gold=0)
    row=candidate(1,cluster='a',ingredient=90)
    row.deposit=0
    row.max_batches=2
    scenarios=np.random.default_rng(163).normal(25,5,(500,1))

    plan,risk=allocate([row],scenarios,np.zeros(500),[],cfg)

    assert plan[0]['batches']==2
    assert risk['planned_relist_reserve_gold']==0
    assert risk['total_relist_reserve_gold']==0
    assert risk['cash_on_hand_after_deployment_gold']==pytest.approx(.0005)
    assert risk['discretionary_idle_cash_gold']==pytest.approx(.0005)

def test_existing_active_relist_reserve_reduces_cash_without_counting_as_deployed():
    cfg=config()
    cfg.update(equity_gold=1,liquid_gold=.025,cash_reserve_fraction=0,
               max_item_equity_fraction=1,max_cluster_equity_fraction=1,
               portfolio_objective='net_sharpe',minimum_daily_equity_turnover=0,
               minimum_deployed_equity_fraction=1,relist_reserve_cycles=1,
               existing_relist_reserve_gold=.005)
    row=candidate(1,cluster='a',ingredient=90)
    row.max_batches=2
    scenarios=np.random.default_rng(167).normal(25,5,(500,1))

    plan,risk=allocate([row],scenarios,np.zeros(500),[],cfg)

    assert plan[0]['batches']==1
    assert risk['existing_relist_reserve_gold']==pytest.approx(.005)
    assert risk['planned_relist_reserve_gold']==pytest.approx(.001)
    assert risk['total_relist_reserve_gold']==pytest.approx(.006)
    assert risk['existing_deployed_capital_gold']==pytest.approx(.975)
    assert risk['deployed_capital_gold']==pytest.approx(.986)
    assert risk['cash_on_hand_after_deployment_gold']==pytest.approx(.014)
    assert risk['discretionary_idle_cash_gold']==pytest.approx(.008)


def test_reprice_deposit_cash_binds_liquidity_without_inflating_economics():
    cfg=config()
    cfg.update(equity_gold=1,liquid_gold=.012,cash_reserve_fraction=0,
               max_item_equity_fraction=1,max_cluster_equity_fraction=1,
               portfolio_objective='net_sharpe',minimum_daily_equity_turnover=0,
               minimum_deployed_equity_fraction=0,joint_target_attainment=False,
               relist_reserve_cycles=1,existing_relist_reserve_gold=0)
    row=candidate(1,cluster='a',ingredient=90)
    row.max_batches=1
    row.forecast={'indivisible_lot':True,'state_batches':1,
                  'capital_turns_per_day':1}
    scenarios=np.random.default_rng(169).normal(25,5,(500,1))

    without_extra,without_extra_risk=allocate(
        [row],scenarios,np.zeros(500),[],cfg
    )
    assert without_extra

    row.forecast['state_additional_reprice_deposit_cash']=100
    blocked,_=allocate([row],scenarios,np.zeros(500),[],cfg)
    assert blocked==[]

    plan,risk=allocate([row],scenarios,np.zeros(500),[],
                       {**cfg,'liquid_gold':.022})

    assert len(plan)==1
    assert plan[0]['cash_required']==pytest.approx(110)
    assert plan[0]['relist_reserve']==pytest.approx(10)
    assert plan[0]['additional_reprice_deposit_cash']==pytest.approx(100)
    assert plan[0]['operational_reserve']==pytest.approx(110)
    assert plan[0]['cash_required_with_relist_reserve']==pytest.approx(220)
    assert risk['new_deployed_capital_gold']==pytest.approx(.011)
    assert risk['daily_notional_turnover_gold']==pytest.approx(.011)
    assert risk['robust_expected_new_pnl_gold']==pytest.approx(.0025)
    assert risk['daily_notional_turnover_gold']==pytest.approx(
        without_extra_risk['daily_notional_turnover_gold']
    )
    assert risk['robust_expected_new_pnl_gold']==pytest.approx(
        without_extra_risk['robust_expected_new_pnl_gold']
    )
    assert risk['total_book_sd_gold']==pytest.approx(
        without_extra_risk['total_book_sd_gold']
    )
    assert risk['planned_relist_reserve_gold']==pytest.approx(.001)
    assert risk['planned_additional_reprice_deposit_cash_gold']==pytest.approx(.01)
    assert risk['planned_operational_reserve_gold']==pytest.approx(.011)
    assert risk['total_relist_reserve_gold']==pytest.approx(.001)
    assert risk['total_operational_reserve_gold']==pytest.approx(.011)
    assert risk['new_operating_funding_gold']==pytest.approx(.022)
    assert risk['cash_required_with_relist_reserve_gold']==pytest.approx(.022)
    assert risk['cash_required_with_operational_reserve_gold']==pytest.approx(.022)
    assert risk['cash_on_hand_after_deployment_gold']==pytest.approx(.011)
    assert risk['discretionary_idle_cash_gold']==0


@pytest.mark.parametrize(('value','indivisible'),[
    (-1,True),(float('inf'),True),(float('nan'),True),(True,True),(1,False),
])
def test_reprice_deposit_cash_contract_fails_closed(value,indivisible):
    cfg=config()
    cfg.update(equity_gold=1,liquid_gold=1,cash_reserve_fraction=0,
               max_item_equity_fraction=1,max_cluster_equity_fraction=1,
               portfolio_objective='net_pnl',minimum_daily_equity_turnover=0,
               minimum_deployed_equity_fraction=0,joint_target_attainment=False)
    row=candidate(1,cluster='a',ingredient=90)
    row.max_batches=1
    row.forecast={'state_additional_reprice_deposit_cash':value}
    if indivisible:
        row.forecast.update(indivisible_lot=True,state_batches=1)
    scenarios=np.random.default_rng(173).normal(25,5,(50,1))

    with pytest.raises(ValueError,match='state_additional_reprice_deposit_cash'):
        allocate([row],scenarios,np.zeros(50),[],cfg)

def test_repeated_cycles_share_daily_reagent_replenishment():
    cfg=config()
    cfg.update(equity_gold=1,liquid_gold=1,cash_reserve_fraction=0,
               max_item_equity_fraction=1,max_cluster_equity_fraction=1,
               portfolio_objective='net_pnl',minimum_daily_equity_turnover=0)
    first=candidate(1,cluster='a',ingredient=90)
    second=candidate(2,cluster='b',ingredient=90)
    first.max_batches=second.max_batches=1
    first.forecast=second.forecast={
        'capital_turns_per_day':3,
        'daily_input_caps':{90:6},
    }
    scenarios=np.array([[30.,25.],[25.,20.],[35.,30.],[20.,15.]])
    plan,risk=allocate([first,second],scenarios,np.zeros(4),[],cfg)

    assert len(plan)==1
    demand=sum(row['batches']*row['inputs'][90]*row['capital_turns_per_day'] for row in plan)
    assert demand<=6
    assert risk['daily_input_demand']==[{'item':90,'units':6.0,'capacity':6.0,'utilization':1.0}]

def test_no_free_unsold_inventory_and_deposit_not_double_charged():
    cfg=config();c=candidate();c.fill_probability=0;cfg['model_uncertainty_haircut']=0
    matrix,_=simulate([c],[],{1:{'sigma':0}}, {},cfg)
    # no sale: ordinary scenario carries 75% of net sell mark and forfeits deposit
    ordinary=200*.75*.95-10-100
    assert np.max(matrix[:,0])==pytest.approx(ordinary)
    c.fill_probability=1
    matrix,_=simulate([c],[],{1:{'sigma':0}}, {},cfg)
    # sold: only 5% commission; the refundable deposit is not an expense
    assert np.max(matrix[:,0])==pytest.approx(200*.95-100)

def test_performance_does_not_label_cashflows_sharpe(tmp_path):
    db=connect(tmp_path/'d.sqlite');p=nav_performance(db)
    assert p['realized_daily_sharpe'] is None
    for i,nav in enumerate([10000,11000,12100]):
        db.execute('INSERT INTO marks VALUES (?,?,?,?,?,?,?,?)',(f'2026-01-{i+1:02}',i,nav,0,0,0,1000 if i==1 else 0,'test'))
    p=nav_performance(db,min_days=2)
    assert p['mean_daily_return']==pytest.approx(.05)
    assert walk_forward(db,config(),time.time())['status']=='insufficient_history'

def make_feed(path,ts,written=None):
    fields=','.join('"'+f+'"' for f in FIELDS)
    values=','.join(str(x) for x in [100,1000,20,110,120,500,110,7,120,7,60,0,0,105,120,110,95,0,0])
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text('ForeverProfiteerServerData={format=1,written='+str(written or ts)+',fields={'+fields+'},houses={[111]={snapshot='+str(ts)+',items={[1]={'+values+'}}}}}')

def test_collector_deduplicates_snapshots_but_preserves_identical_ledger_events(tmp_path):
    cfg=config();cfg['wow_root']=str(tmp_path/'wow');cfg['account']='test'
    feed=Path(cfg['wow_root'])/'Interface/AddOns/ForeverProfiteer_Data/Data.lua'
    make_feed(feed,100000)
    personal=Path(cfg['wow_root'])/'WTF/Account/test/SavedVariables/ForeverProfiteer.lua'
    personal.parent.mkdir(parents=True)
    tx='{t=99999,char="Steve-?",type="buy",itemID=1,qty=2,amount=200}'
    personal.write_text('ForeverProfiteerDB={ledger={tx={'+tx+','+tx+'}}}')
    db=connect(tmp_path/'d.sqlite')
    assert collect(db,cfg,100010)['new_prices']==1
    make_feed(feed,100000,100020)
    second=collect(db,cfg,100030)
    assert second['new_prices']==0 and second['ledger_added']==0
    assert db.execute('select count(*) from ledger').fetchone()[0]==2
    personal.write_text('ForeverProfiteerDB={ledger={tx={'+tx.replace('amount=200','amount=300')+','+tx+'}}}')
    collect(db,cfg,100040)
    assert db.execute('select count(*) from ledger').fetchone()[0]==2
    assert db.execute('select sum(amount) from ledger').fetchone()[0]==500


def test_collector_normalizes_passive_personal_auction_journal(tmp_path):
    cfg=config();cfg['wow_root']=str(tmp_path/'wow');cfg['account']='test'
    feed=Path(cfg['wow_root'])/'Interface/AddOns/ForeverProfiteer_Data/Data.lua'
    make_feed(feed,100000)
    capture=Path(cfg['wow_root'])/'WTF/Account/test/SavedVariables/WowQuantCapture.lua'
    capture.parent.mkdir(parents=True)
    capture.write_text('''WowQuantDB={version=2,auctionEvents={{epoch=90000,seq=1,
      at=99999,kind="appeared",character="Steve",realm="Test",house=111,
      auctionID=77,item=2836,quantity=10,unitPrice=125}}}''')
    db=connect(tmp_path/'d.sqlite')

    first=collect(db,cfg,100010)
    second=collect(db,cfg,100020)

    assert first['auction_events_added']==1
    assert second['auction_events_added']==0
    row=db.execute('SELECT * FROM personal_auction_events').fetchone()
    assert row['event_ts']==99999 and row['observed_at']==100010
    assert row['auction_id']==77 and row['item']==2836
    status=json.loads(db.execute(
        "SELECT value FROM meta WHERE key='capture_status'"
    ).fetchone()[0])
    assert status['version']==2 and status['auction_events']==1


def test_collection_commit_requires_the_same_inputs_and_committed_evidence(tmp_path):
    from wowquant.store import matching_collection_commit

    cfg = config()
    cfg.update(wow_root=str(tmp_path / "wow"), account="test", collect_houses=[111])
    feed = Path(cfg["wow_root"]) / "Interface/AddOns/ForeverProfiteer_Data/Data.lua"
    make_feed(feed, 100000)
    capture = Path(cfg["wow_root"]) / "WTF/Account/test/SavedVariables/WowQuantCapture.lua"
    capture.parent.mkdir(parents=True)
    capture.write_text("WowQuantDB={version=2}")
    db = connect(tmp_path / "collector.sqlite")

    counts = collect(db, cfg, 100010)
    assert matching_collection_commit(db, cfg) == counts
    assert matching_collection_commit(db, {**cfg, "character": "Someone-?"}) is None
    capture.write_text("WowQuantDB={version=3}")
    assert matching_collection_commit(db, cfg) is None
    counts = collect(db, cfg, 100020)
    assert matching_collection_commit(db, cfg) == counts
    with db:
        db.execute("DELETE FROM personal WHERE source='capture'")
    assert matching_collection_commit(db, cfg) is None
    counts = collect(db, cfg, 100030)
    assert matching_collection_commit(db, cfg) == counts
    with db:
        db.execute("DELETE FROM snapshots")
    assert matching_collection_commit(db, cfg) is None


def test_collection_commit_declines_a_save_that_changed_while_reading(tmp_path, monkeypatch):
    from wowquant import store

    cfg = config()
    cfg.update(wow_root=str(tmp_path / "wow"), account="test", collect_houses=[111])
    feed = Path(cfg["wow_root"]) / "Interface/AddOns/ForeverProfiteer_Data/Data.lua"
    make_feed(feed, 100000)
    capture = Path(cfg["wow_root"]) / "WTF/Account/test/SavedVariables/WowQuantCapture.lua"
    capture.parent.mkdir(parents=True)
    capture.write_text("WowQuantDB={version=2}")
    db = connect(tmp_path / "collector.sqlite")
    load = store.load

    def changed_during_read(path):
        data = load(path)
        if path == capture:
            capture.write_text("WowQuantDB={version=3}")
        return data

    with monkeypatch.context() as staged:
        staged.setattr(store, "load", changed_during_read)
        collect(db, cfg, 100010)
    assert store.matching_collection_commit(db, cfg) is None
    counts = collect(db, cfg, 100020)
    assert store.matching_collection_commit(db, cfg) == counts


def test_collector_reuses_only_the_identical_ingested_market_feed(tmp_path, monkeypatch):
    from wowquant import store

    cfg = config()
    cfg.update(wow_root=str(tmp_path / "wow"), account="test", collect_houses=[111])
    feed = Path(cfg["wow_root"]) / "Interface/AddOns/ForeverProfiteer_Data/Data.lua"
    make_feed(feed, 100000)
    capture = Path(cfg["wow_root"]) / "WTF/Account/test/SavedVariables/WowQuantCapture.lua"
    capture.parent.mkdir(parents=True)
    capture.write_text("WowQuantDB={version=2}")
    db = connect(tmp_path / "d.sqlite")
    decode = store.loads
    parses = []

    def tracked_load(source):
        parses.append(source)
        return decode(source)

    monkeypatch.setattr(store, "loads", tracked_load)
    assert collect(db, cfg, 100010)["new_prices"] == 1
    capture.write_text("WowQuantDB={version=2,money=100}")
    unchanged = collect(db, cfg, 100020)
    assert unchanged["new_prices"] == 0 and unchanged["personal_changed"] == 1
    assert len(parses) == 1
    with db:
        db.execute("DELETE FROM prices")
        db.execute("DELETE FROM snapshots")
    assert collect(db, cfg, 100030)["new_prices"] == 1
    assert len(parses) == 2
    cfg["collect_houses"] = [111, 222]
    assert collect(db, cfg, 100040)["new_prices"] == 0
    assert len(parses) == 3
    make_feed(feed, 100050)
    assert collect(db, cfg, 100060)["new_prices"] == 1
    assert len(parses) == 4


def test_corrupt_feed_does_not_advance_collection(tmp_path):
    cfg=config();cfg['wow_root']=str(tmp_path/'wow');cfg['account']='test'
    feed=Path(cfg['wow_root'])/'Interface/AddOns/ForeverProfiteer_Data/Data.lua'
    make_feed(feed,100000);db=connect(tmp_path/'d.sqlite');collect(db,cfg,100010)
    feed.write_text('ForeverProfiteerServerData={format=1')
    with pytest.raises(ValueError):collect(db,cfg,100020)
    assert db.execute('select count(*) from snapshots').fetchone()[0]==1
