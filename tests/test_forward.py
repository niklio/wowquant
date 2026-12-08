import wowquant.forward as forward
from wowquant.forecasts import VERSION
from wowquant.forward import (alpha_evidence, daily_vintages, model_generation,
                              policy_daily_vintages, prospective,
                              score_policy_vintage, score_vintage,
                              scores_by_model, scores_by_policy_id, summarize)
from wowquant.store import config, connect, jdump
from wowquant.tape import BOOK, FLOW, HOUR, Quote, Tape


def test_daily_vintage_is_first_qualifying_stored_report_per_utc_day(tmp_path):
    db = connect(tmp_path / "forward-vintages")
    reports = [
        (100, {"model":"daily-auction-market-sales-5", "marker":"old"}),
        (200, {"model":"daily-auction-market-sales-6", "ts":10*24*HOUR, "marker":"fallback"}),
        (300, {"model":"daily-auction-market-sales-6", "marker":"first-shadow",
               "shadow":{"research_only":True, "plan":[], "spread_plan":[]}}),
        (400, {"model":"daily-auction-market-sales-6", "marker":"later-shadow",
               "shadow":{"research_only":True, "plan":[], "spread_plan":[]}}),
        (500, {"model":"daily-auction-market-sales-7", "marker":"v7-shadow",
               "shadow":{"research_only":True, "plan":[], "spread_plan":[]}}),
        (24*HOUR+100, {"model":"daily-auction-market-sales-7", "marker":"next"}),
    ]
    for ts, payload in reports:
        db.execute("INSERT INTO reports VALUES (?,?,?)", (ts, str(ts), jdump(payload)))

    chosen = daily_vintages(db)

    assert [row["marker"] for row in chosen] == ["first-shadow", "v7-shadow", "next"]
    assert [row["ts"] for row in chosen] == [300, 500, 24*HOUR+100]


def test_active_continuous_model_is_a_strictly_parsed_daily_vintage(tmp_path):
    assert model_generation(VERSION) is not None
    assert model_generation("daily-auction-market-sales-6") == 6
    for malformed in (
        None,
        "auction-market-sales-7",
        "continuous-auction-market-sales-",
        "continuous-auction-market-sales-07",
        "continuous-auction-market-sales-7-extra",
        "weekly-auction-market-sales-7",
    ):
        assert model_generation(malformed) is None

    db = connect(tmp_path / "continuous-forward-vintage")
    report = {"model":VERSION, "marker":"active-continuous"}
    db.execute("INSERT INTO reports VALUES (?,?,?)", (100, "active", jdump(report)))

    chosen = daily_vintages(db)

    assert len(chosen) == 1
    assert chosen[0]["model"] == VERSION
    assert chosen[0]["marker"] == "active-continuous"


def test_policy_vintage_clock_starts_at_first_report_with_exact_policy(tmp_path):
    db=connect(tmp_path/"policy-vintages")

    def payload(model,policy_id=None,marker=None):
        report={"model":model,"marker":marker}
        if policy_id:
            report["shadow"]={
                "research_only":True,
                "diagnostic_net_sharpe_challenger":{
                    "research_only":True,
                    "immutable":True,
                    "official_metrics_inclusion":False,
                    "portfolio_policy_id":policy_id,
                    "portfolio_policy_config":{"forecast_model":model},
                    "paired_champion_plan":[],
                    "plan":[],
                    "forward_evidence":{"evidence_namespace":policy_id},
                },
            }
        return report

    reports=[
        (100,payload(VERSION,marker="pre-policy")),
        (200,payload(VERSION,"policy-a","first-a")),
        (300,payload(VERSION,"policy-a","later-a")),
        (400,payload(VERSION,"policy-b","first-b")),
        (24*HOUR+100,payload(VERSION,"policy-a","next-a")),
    ]
    for ts,report in reports:
        db.execute("INSERT INTO reports VALUES (?,?,?)",
                   (ts,str(ts),jdump(report)))

    chosen=policy_daily_vintages(db)

    assert [row["marker"] for row in chosen]==[
        "first-a","first-b","next-a",
    ]
    assert all(row["marker"]!="pre-policy" for row in chosen)


def test_targeted_decision_opening_matches_full_tape_revision_order(tmp_path):
    db=connect(tmp_path/"targeted-opening")
    cfg=config()
    hour=100
    base=hour*HOUR
    decision=base+180
    item=123

    def point(provider,ts,observed,ask,stored_item=item):
        payload=jdump({
            "ts":ts,"ask":ask,"second":ask+1,"listed":10,"depth":5,
        })
        db.execute(
            "INSERT INTO history_points VALUES (?,?,?,?,?,?,?,?,?)",
            (provider,cfg.get("region","us"),cfg["house"],stored_item,ts,
             observed,f"{provider}-{ts}-{observed}",ask,payload),
        )

    # At an identical timestamp hourly flow is authoritative over overview.
    point(BOOK,base+10,decision-40,110)
    point(FLOW,base+10,decision-30,105)
    # A later timestamp in the same hour replaces both.
    point(FLOW,base+20,decision-20,100)
    # A causally later correction and an unrelated item must not enter.
    point(FLOW,base+30,decision+1,1)
    point(FLOW,base+25,decision-10,2,stored_item=999)
    report={
        "config":cfg,"ts":decision,"feed_ts":base+20,
        "candidates":[{"item":item}],"plan":[],
    }

    targeted=forward._decision_opening_tape(db,report)
    full=Tape.load(db,cfg,decision)

    assert targeted.get(item,hour)==full.get(item,hour)
    assert targeted.get(item,hour).ask==100
    assert targeted.get(999,hour) is None


def test_prospective_reuses_identical_outcome_tape(monkeypatch,tmp_path):
    db=connect(tmp_path/"cached-outcome")
    cfg=config()
    reports=[
        {"model":"daily-auction-market-sales-6","ts":100,"feed_ts":0,
         "config":{**cfg,"min_profit_gold":.01},"candidates":[],"plan":[]},
        {"model":"daily-auction-market-sales-7","ts":200,"feed_ts":0,
         "config":{**cfg,"min_profit_gold":.02},"candidates":[],"plan":[]},
    ]
    calls=[]

    def fake_load(cls,connection,tape_cfg,asof):
        calls.append((asof,tape_cfg["house"]))
        return Tape({})

    monkeypatch.setattr(forward,"daily_vintages",lambda connection:reports)
    monkeypatch.setattr(Tape,"load",classmethod(fake_load))

    result=prospective(db,now=30*HOUR)

    assert len(result["decision_blocks"])==2
    assert calls==[(30*HOUR,cfg["house"])]


def test_live_prospective_model_subset_matches_full_ledger(tmp_path):
    db = connect(tmp_path / "live-alpha")
    cfg = config()
    active_stamp = 39 * HOUR
    other_model = "daily-auction-market-sales-6"
    for stamp, model in ((active_stamp, VERSION), (HOUR, other_model)):
        payload = {"model": model, "feed_ts": stamp, "config": cfg}
        db.execute("INSERT INTO reports VALUES (?,?,?)", (stamp, str(stamp), jdump(payload)))

    outcome = (cfg, Tape({}))
    full = prospective(db, now=48 * HOUR, shared_outcome_tape=outcome)
    live = prospective(db, now=48 * HOUR, shared_outcome_tape=outcome, model=VERSION)

    assert set(full["scores_by_model"]) == {VERSION, other_model}
    assert live["scores_by_model"] == {VERSION: full["scores_by_model"][VERSION]}
    assert live["alpha_evidence_by_model"] == {VERSION: full["alpha_evidence_by_model"][VERSION]}
    assert live["decision_blocks"] == [
        row for row in full["decision_blocks"] if row["model"] == VERSION
    ]


def test_forward_outcome_waits_one_day_and_keeps_frozen_shadow_prediction():
    cfg = config()
    hour = 2*24
    opening_ts = hour*HOUR+60
    decision_ts = opening_ts+120
    quote = lambda h, sure=0, low=99: Quote(h*HOUR+60, 100, 101, 200, 2, sure, low)
    series = {hour:quote(hour), hour+1:quote(hour+1,10), hour+2:quote(hour+2,10),
              hour+24:quote(hour+24)}
    tape = Tape({2:series})
    candidate = {
        "key":"craft:2:smelt", "strategy":"craft", "item":2,
        "output":1, "cost":40, "deposit":1, "target":99,
        "fill_probability":.25, "mean_pnl":12.5, "robust_pnl":8.0,
        "max_batches":2, "listing_hours":2,
        "forecast":{"model":VERSION, "evaluated_lot_units":2},
    }
    selected = {**candidate, "batches":2}
    report = {
        "model":VERSION, "ts":decision_ts,
        "feed_ts":opening_ts, "config":cfg, "candidates":[], "plan":[],
        "shadow":{"research_only":True, "plan":[selected], "spread_plan":[]},
    }
    infos = {2:{"vendor":1}}

    rows, pending = score_vintage(report, tape, tape, infos, decision_ts+24*HOUR-1)
    assert rows == [] and not pending["matured"] and not pending["complete"]

    rows, block = score_vintage(report, tape, tape, infos, decision_ts+24*HOUR)
    assert len(rows) == 1
    assert rows[0]["selected"] and rows[0]["selected_batches"] == 2
    assert rows[0]["predicted_mean_pnl_copper"] == 12.5
    assert rows[0]["predicted_fill_fraction"] == .25
    assert rows[0]["actual_fill_fraction"] == 1
    assert rows[0]["actual_proxy_pnl_copper"] == 54
    assert rows[0]["double_queue_actual_proxy_pnl_copper"] == 54
    assert block["matured"] and block["complete"]
    assert block["actual_proxy_pnl_copper"] == 108
    assert block["double_queue_actual_proxy_pnl_copper"] == 108
    result = summarize(rows, [block])
    assert result["complete_decision_blocks"] == 1
    assert result["selected_actual_proxy_pnl_gold"] == .0108


def test_policy_forward_scores_paired_plans_on_same_nav_without_promotion():
    cfg={**config(),"equity_gold":1.0}
    model="daily-auction-market-sales-6"
    hour=2*24
    opening_ts=hour*HOUR+60
    decision_ts=opening_ts+120
    quote=lambda h,sure=0,low=99: Quote(
        h*HOUR+60,100,101,200,2,sure,low
    )
    tape=Tape({2:{
        hour:quote(hour),hour+1:quote(hour+1,10),
        hour+2:quote(hour+2,10),hour+24:quote(hour+24),
    }})
    candidate={
        "key":"craft:2:smelt","strategy":"craft","item":2,
        "output":1,"cost":40,"deposit":1,"target":99,
        "fill_probability":.25,"mean_pnl":12.5,"robust_pnl":8.,
        "max_batches":2,"listing_hours":2,
        "forecast":{"model":model,"evaluated_lot_units":2},
    }
    champion={**candidate,"batches":1,"cash_required":41}
    live_target_mutated_champion={**champion,"target":50}
    challenger_plan={**candidate,"batches":2,"cash_required":82}
    policy_id="research-diagnostic-net-sharpe-v1-test"
    report={
        "model":model,"ts":decision_ts,"feed_ts":opening_ts,
        "config":cfg,"candidates":[candidate],
        "plan":[live_target_mutated_champion],
        "shadow":{
            "research_only":True,
            "diagnostic_net_sharpe_challenger":{
                "research_only":True,"immutable":True,
                "official_metrics_inclusion":False,
                "portfolio_policy_id":policy_id,
                "portfolio_policy_config":{"forecast_model":model},
                "paired_champion_plan":[champion],
                "plan":[challenger_plan],
                "metrics":{"decision_nav_gold":1.0},
                "forward_evidence":{"evidence_namespace":policy_id},
            },
        },
    }

    rows,block=score_policy_vintage(
        report,tape,tape,{2:{"vendor":1}},decision_ts+24*HOUR
    )

    assert block["complete"]
    assert block["same_live_nav"]
    assert block["champion_active"] and block["challenger_active"]
    assert block["champion_actual_proxy_pnl_copper"]==54
    assert block["challenger_actual_proxy_pnl_copper"]==108
    assert block["champion_daily_return"]==54/10000
    assert block["challenger_daily_return"]==108/10000
    assert block["paired_daily_return_difference"]==54/10000
    assert block["automatic_promotion"] is False
    assert block["return_scope"]=="new_decision_tickets_only"
    assert block["inherited_holdings_pnl_in_scored_return"] is False
    assert {row["portfolio_role"] for row in rows}=={
        "champion","challenger",
    }


def test_policy_evidence_namespaces_never_pool_or_auto_promote():
    def block(policy_id,champion,challenger,day):
        return {
            "portfolio_policy_id":policy_id,"decision_ts":day,
            "matured":True,"complete":True,"same_live_nav":True,
            "champion_active":True,"challenger_active":True,
            "champion_daily_return":champion,
            "challenger_daily_return":challenger,
            "paired_daily_return_difference":challenger-champion,
        }

    blocks=[
        block("policy-a",.01,.02,1),block("policy-a",-.01,.00,2),
        block("policy-b",.03,.01,3),block("policy-b",-.02,-.01,4),
    ]
    scores=scores_by_policy_id(blocks)

    assert set(scores)=={"policy-a","policy-b"}
    assert scores["policy-a"]["complete_paired_blocks"]==2
    assert scores["policy-b"]["complete_paired_blocks"]==2
    assert scores["policy-a"]["automatic_promotion"] is False
    assert scores["policy-a"]["prospective_validated"] is False
    assert scores["policy-a"]["return_scope"]=="new_decision_tickets_only"
    assert (scores["policy-a"]["inherited_holdings_pnl_in_scored_return"]
            is False)
    assert (scores["policy-a"]["challenger_oos_daily_sharpe_point_estimate"]
            !=scores["policy-b"]["challenger_oos_daily_sharpe_point_estimate"])


def test_forward_scores_only_selected_joint_price_lot_mode_and_normalizes_lot():
    cfg = config()
    hour = 2*24
    opening_ts = hour*HOUR+60
    decision_ts = opening_ts+120
    quote = lambda h, sure=0, low=99: Quote(
        h*HOUR+60, 100, 101, 200, 2, sure, low
    )
    tape = Tape({2:{
        hour:quote(hour),
        hour+1:quote(hour+1,10),
        hour+2:quote(hour+2,10),
        hour+24:quote(hour+24),
    }})

    def mode(target):
        mode_id=f"craft:2:smelt:p{target}:d2:n2"
        return {
            "key":"craft:2:smelt", "strategy":"craft", "item":2,
            "output":1, "cost":40, "deposit":1, "target":target,
            "fill_probability":.5, "mean_pnl":12.5, "robust_pnl":8.,
            # One indivisible optimizer decision represents two physical
            # recipe batches. Forward scoring must not divide by this 1.
            "max_batches":1, "listing_hours":2,
            "forecast":{
                "model":VERSION,
                "mode_id":mode_id,
                "indivisible_lot":True,
                "state_batches":2,
                "evaluated_lot_units":2,
            },
        }

    high=mode(99)
    selected={**mode(90),"batches":2}
    report={
        "model":VERSION,"ts":decision_ts,"feed_ts":opening_ts,
        "config":cfg,"candidates":[high,mode(90)],"plan":[],
        "shadow":{"research_only":True,"plan":[selected],"spread_plan":[]},
    }

    rows,block=score_vintage(
        report,tape,tape,{2:{"vendor":1}},decision_ts+24*HOUR
    )

    assert len(rows)==2
    chosen=[row for row in rows if row["selected"]]
    assert len(chosen)==1
    assert chosen[0]["mode_id"]==selected["forecast"]["mode_id"]
    assert chosen[0]["actual_proxy_pnl_copper"]==45.5
    assert chosen[0]["selected_batches"]==2
    assert block["scored_selected_tickets"]==1
    assert block["complete"]
    assert block["actual_proxy_pnl_copper"]==91


def test_forward_discounted_prefix_carries_unsold_inventory_instead_of_vendoring():
    cfg = config()
    hour = 2*24
    opening_ts = hour*HOUR+60
    decision_ts = opening_ts+120
    quote = lambda h: Quote(h*HOUR+60, 100, 120, 1000, 100, 0, 100)
    tape = Tape({2:{h:quote(h) for h in range(hour, hour+25)}})
    candidate = {
        "key":"flip:2:undercut:2:40", "strategy":"flip", "item":2,
        "output":2, "cost":80, "deposit":2, "target":99,
        "fill_probability":0, "mean_pnl":0, "robust_pnl":0,
        "max_batches":1, "listing_hours":2,
        "forecast":{"model":VERSION, "evaluated_lot_units":2,
                    "signal":"discounted book prefix",
                    "vendor_exit_on_expiry":False,
                    "opening_consumed_units":2},
        "batches":1,
    }
    report = {
        "model":VERSION, "ts":decision_ts, "feed_ts":opening_ts,
        "config":cfg, "candidates":[candidate], "plan":[candidate],
    }

    rows, block = score_vintage(
        report, tape, tape, {2:{"vendor":1}}, decision_ts+24*HOUR
    )

    assert block["complete"]
    assert len(rows)==1
    assert rows[0]["actual_fill_fraction"]==0
    assert rows[0]["actual_proxy_pnl_copper"]==-2
    assert rows[0]["double_queue_actual_proxy_pnl_copper"]==-2


def test_forward_turns_gate_uses_observed_settlement_flow_not_forecast_multiplier():
    cfg=config()
    cfg["equity_gold"]=1
    cfg["minimum_daily_equity_turnover"]=.03
    hour=2*24
    opening_ts=hour*HOUR+60
    quote=lambda h,sure=2: Quote(h*HOUR+60,100,101,200,2,sure,99)
    tape=Tape({2:{
        h:quote(h,0 if h in (hour,hour+24) else 2)
        for h in range(hour,hour+25)
    }})
    candidate={
        "key":"craft:2:smelt","strategy":"craft","item":2,
        "output":1,"cost":40,"deposit":1,"target":99,
        "fill_probability":1,"mean_pnl":12.5,"robust_pnl":8.,
        "max_batches":1,"listing_hours":2,
        "forecast":{
            "model":VERSION,
            "mode_id":"craft:2:smelt:p99:d2:n2",
            "execution_mode":"continuous",
            "indivisible_lot":True,
            "state_batches":2,
            "evaluated_lot_units":2,
            "capital_turns_per_day":3.5,
            # The frozen buy curve, not a hoped-for infinite refill, caps the
            # observed release-speed estimate at four lots for this day.
            "input_daily_batches_priced":8,
        },
        "batches":2,
    }
    report={
        "model":VERSION,"ts":opening_ts,"feed_ts":opening_ts,
        "config":cfg,"candidates":[candidate],"plan":[candidate],
    }

    rows,block=score_vintage(
        report,tape,tape,{2:{"vendor":1}},opening_ts+24*HOUR
    )

    assert len(rows)==1
    row=rows[0]
    assert row["turns_validation_available"]
    assert row["predicted_capital_turns_per_day"]==3.5
    assert row["realized_capital_turns_per_day"]==4
    assert row["first_listing_sold_units_for_turns"]==2
    assert row["full_day_price_compatible_units_for_turns"]==46
    assert row["turns_gated_actual_daily_pnl_copper"]==216
    assert block["turns_validation_complete"]
    assert block["turns_gated_actual_daily_pnl_copper"]==432
    assert block["predicted_daily_notional_turnover_copper"]==287
    assert block["realized_daily_notional_turnover_copper"]==328
    assert abs(block["turnover_target_ratio"]-328/300)<1e-12


def test_model_generations_have_independent_evidence_clocks():
    def block(model, day):
        return {"model":model, "decision_ts":day, "matured":True, "complete":True,
                "predicted_mean_pnl_copper":100, "predicted_robust_pnl_copper":80,
                "actual_proxy_pnl_copper":100, "double_queue_actual_proxy_pnl_copper":90,
                "incremental_vs_spread_copper":50}
    blocks = [block("daily-auction-market-sales-6", day) for day in range(21)]
    blocks.extend([
        block("daily-auction-market-sales-7", 22),
        block("continuous-auction-market-sales-7", 23),
    ])

    scores = scores_by_model([], blocks)

    assert scores["daily-auction-market-sales-6"]["complete_decision_blocks"] == 21
    assert scores["daily-auction-market-sales-7"]["complete_decision_blocks"] == 1
    assert scores["continuous-auction-market-sales-7"]["complete_decision_blocks"] == 1
    assert alpha_evidence("daily-auction-market-sales-6", scores["daily-auction-market-sales-6"])["passed"]
    assert not alpha_evidence("daily-auction-market-sales-7", scores["daily-auction-market-sales-7"])["passed"]
    assert not alpha_evidence("continuous-auction-market-sales-7", scores["continuous-auction-market-sales-7"])["passed"]

def test_account_refresh_does_not_open_a_second_forward_vintage(tmp_path):
    db=connect(tmp_path/"account-only-forecast")
    def report(marker):
        return {"model":VERSION,"marker":marker,
                "shadow":{"research_only":True,"plan":[],"spread_plan":[]}}
    warm=report("account refresh")
    warm.update(account_revalidation=True,market_fit_origin_at=100)
    db.execute("INSERT INTO reports VALUES (?,?,?)",(200,"warm",jdump(warm)))
    db.execute("INSERT INTO account_only_report_vintages VALUES (?,?)",(200,100))
    db.execute("INSERT INTO reports VALUES (?,?,?)",(300,"new public",jdump(report("new public fit"))))
    reports=daily_vintages(db,model=VERSION)
    assert [row["marker"] for row in reports]==["new public fit"]
    db.execute("DELETE FROM reports WHERE ts=200")
    assert db.execute("SELECT 1 FROM account_only_report_vintages WHERE ts=200").fetchone() is None
