import json
import subprocess
import sys
from collections import Counter

import pytest

import wowquant.acquisition as acquisition
from wowquant.forecasts import Forecast, Recipe
from wowquant.model import Candidate


def _forecast(key, mean, cash_profit=10, ordinary_q=.321):
    candidate=Candidate(
        key,"craft",int(key.rsplit(":",1)[-1]),key,"test","spell",1,
        {90:1},{90:1},{90:100},1,1,10,.5,.2,20,1,.05,False,[],
        mean,mean-1,2,-2,listing_hours=8,
        forecast={
            "forecast_se":1.,"analog_days":20,
            "cash_profit_if_sold":cash_profit,
            "ordinary_trial_id":"p10:d8",
            "ordinary_price_duration_trials_tested":1,
            "ordinary_price_duration_min_p_tested":1.,
            "ordinary_price_duration_lot_hypotheses_tested":1,
            "ordinary_price_duration_lot_min_p_tested":1.,
            "ordinary_fdr_q":ordinary_q,
            "state_batches":1,"state_total_funding":2,
            "state_daily_turnover":4,"daily_robust_pnl":mean-1,
            "daily_mean_pnl":mean,"capital_turns_per_day":2,
            "state_output_units":1,"mode_id":key+":mode",
        },
    )
    return Forecast(candidate,{1:mean},-2)


def test_unknown_recipe_specs_excludes_known_unsellable_and_invalid():
    account={"crafts":{
        "1":{"known":{"qtyMin":1,"known":{"Steve":True},"prof":"Cooking",
                       "reagents":{"1":{"itemID":10,"count":1}}}},
        "2":{"unknown":{"qtyMin":2,"known":{},"prof":"First Aid",
                           "reagents":{"1":{"itemID":11,"count":3}}}},
        "3":{"bound":{"qtyMin":1,"known":{},"prof":"Cooking",
                         "reagents":{"1":{"itemID":12,"count":1}}}},
        "4":{"bad":{"qtyMin":0,"known":{},"prof":"Cooking","reagents":{}}},
    }}
    infos={
        1:{"name":"Known","class":0,"subclass":5,"bind_type":0},
        2:{"name":"Unknown","class":0,"subclass":7,"bind_type":0},
        3:{"name":"Bound","class":0,"subclass":5,"bind_type":1},
        4:{"name":"Bad","class":0,"subclass":5,"bind_type":0},
    }

    specs,metadata,excluded=acquisition.unknown_recipe_specs(
        account,infos,"Steve",123
    )

    assert specs == [Recipe(2,"unknown",{11:3},2,"cloth-and-bandages",123)]
    assert metadata[2,"unknown"]["profession"] == "First Aid"
    assert metadata[2,"unknown"]["learning_cost"] is None
    assert excluded == {
        "known_recipe":1,"unsellable_or_unknown_output":1,
        "invalid_recipe_formula":1,
    }


def test_character_profession_snapshot_prefers_exact_character_and_validates():
    account={"charProfs":{
        "Steve-Realm":{"164":{
            "name":"Blacksmithing","skill":185,"maxSkill":225,
            "scannedAt":123,
        }},
        "Steve-Other":{"185":{
            "name":"Cooking","skill":50,"maxSkill":75,"scannedAt":124,
        }},
    }}

    result=acquisition.character_profession_snapshot(account,"Steve-Realm")

    assert result=={"blacksmithing":{
        "id":164,"name":"Blacksmithing","skill":185,"max_skill":225,
        "observed_at":123,
    }}
    assert acquisition.character_profession_snapshot(account,"Steve-?")=={}


def test_acquisition_by_is_separate_from_production_fields():
    strong=_forecast("craft:1:1",10)
    noise=_forecast("craft:2:2",0)
    original={row.candidate.key:row.candidate.forecast["ordinary_fdr_q"]
              for row in (strong,noise)}

    acquisition.acquisition_discovery_control([strong,noise],.10)

    assert strong.candidate.forecast["acquisition_fdr_pass"] is True
    assert strong.candidate.forecast["acquisition_fdr_q"] < .10
    assert noise.candidate.forecast["acquisition_fdr_pass"] is False
    assert noise.candidate.forecast["acquisition_fdr_q"] == 1
    assert {row.candidate.key:row.candidate.forecast["ordinary_fdr_q"]
            for row in (strong,noise)} == original


def test_nonactionable_acquisition_family_does_not_dilute_by_q_value():
    alone=_forecast("craft:1:1",6)
    acquisition.acquisition_discovery_control([alone],.10)
    q_alone=alone.candidate.forecast["acquisition_fdr_q"]
    strong=_forecast("craft:1:1",6)
    impossible=_forecast("craft:2:2",20,cash_profit=0)

    acquisition.acquisition_discovery_control([strong,impossible],.10)

    assert strong.candidate.forecast["acquisition_fdr_q"] == pytest.approx(q_alone)
    assert impossible.candidate.forecast["acquisition_fdr_q"] == 1
    assert impossible.candidate.forecast["acquisition_fdr_actionable"] is False


def test_acquisition_correction_charges_all_adaptive_lot_hypotheses():
    row=_forecast("craft:1:1",2)
    row.candidate.forecast.update(
        ordinary_price_duration_trials_tested=30,
        ordinary_price_duration_min_p_tested=.001,
        ordinary_price_duration_lot_hypotheses_tested=100,
        ordinary_price_duration_lot_min_p_tested=.0001,
    )

    acquisition.acquisition_discovery_control([row],.10)

    detail=row.candidate.forecast
    assert detail["acquisition_trials_tested"]==30
    assert detail["acquisition_hypotheses_tested"]==100
    assert detail["acquisition_family_p"]==pytest.approx(.01)


def test_rows_are_blocked_and_use_only_acquisition_evidence():
    row=_forecast("craft:7:7",8)
    acquisition.acquisition_discovery_control([row],.10)

    result=acquisition.acquisition_rows(
        [row],{(7,"spell"):{"profession":"Cooking"}},1.
    )

    assert len(result)==1
    exported=result[0]
    assert exported["execution_status"] == "BLOCKED"
    assert exported["execution_authorized"] is False
    assert exported["research_only"] is True
    assert acquisition.BLOCKERS == exported["blockers"]
    assert "unknown_recipe" in exported["blockers"]
    assert "ordinary_fdr_q" not in exported
    assert exported["funding_gold"] <= exported["funding_ceiling_gold"]


def test_rows_separate_market_upper_bound_from_verified_operation_capacity():
    row=_forecast("craft:7:7",8)
    acquisition.acquisition_discovery_control([row],.10)
    metadata={(7,"spell"):{
        "profession":"Cooking",
        "operation_profile":{
            "operational_cycle_hours":4.,
            "facility":"Verified kitchen",
            "cooldown_hours":0.,
            "verified_at":123,
            "source":"https://example.invalid/evidence",
        },
    }}

    exported=acquisition.acquisition_rows([row],metadata,1.)[0]

    assert exported["market_capital_turns_per_day"]==2
    assert exported["market_cycle_hours"]==12
    assert exported["market_daily_turnover_gold"]==pytest.approx(.0004)
    assert exported["operational_capital_turns_per_day"]==pytest.approx(1.5)
    assert exported["operational_daily_turnover_gold"]==pytest.approx(.0003)
    assert exported["operational_capacity_status"]=="VERIFIED"
    assert "operational_prerequisites_missing" not in exported["blockers"]


def test_displayed_mode_respects_current_equity_cash_ceiling():
    high=_forecast("craft:7:7",8)
    low=_forecast("craft:7:7",7)
    high.candidate.forecast.update(
        mode_id="high",state_total_funding=400000,
        state_daily_turnover=500000,
    )
    low.candidate.forecast.update(
        mode_id="low",state_total_funding=100000,
        state_daily_turnover=200000,
    )
    acquisition.acquisition_discovery_control([high,low],.10)

    rows=acquisition.acquisition_rows(
        [high,low],{(7,"spell"):{"profession":"Cooking"}},32.738,
    )

    assert len(rows)==1
    assert rows[0]["mode_id"] == "low"
    assert rows[0]["funding_gold"] == 10
    assert rows[0]["daily_turnover_gold"] == 20
    assert rows[0]["funding_gold"] <= rows[0]["funding_ceiling_gold"]


def test_displayed_mode_requires_production_absolute_price_support():
    unsupported=_forecast("craft:7:7",8)
    supported=_forecast("craft:7:7",7)
    unsupported.candidate.forecast.update(
        mode_id="unsupported",state_daily_turnover=500000,
        current_target_has_confirmed_trade_support=False,
        absolute_confirmed_price_support_days=0,
        absolute_confirmed_price_support_required_days=5,
    )
    supported.candidate.forecast.update(
        mode_id="supported",state_daily_turnover=200000,
        current_target_has_confirmed_trade_support=True,
        absolute_confirmed_price_support_days=5,
        absolute_confirmed_price_support_required_days=5,
    )
    acquisition.acquisition_discovery_control(
        [unsupported,supported],.10
    )

    rows=acquisition.acquisition_rows(
        [unsupported,supported],
        {(7,"spell"):{"profession":"Cooking"}},32.738,
    )

    assert len(rows)==1
    assert rows[0]["mode_id"]=="supported"
    assert rows[0]["current_target_has_confirmed_trade_support"] is True
    assert rows[0]["absolute_confirmed_price_support_days"]==5


def test_unsupported_only_family_cannot_enter_acquisition_fdr_universe():
    row=_forecast("craft:7:7",8)
    row.candidate.forecast[
        "current_target_has_confirmed_trade_support"
    ]=False

    acquisition.acquisition_discovery_control([row],.10)

    assert row.candidate.forecast["acquisition_fdr_actionable"] is False
    assert row.candidate.forecast["acquisition_fdr_q"]==1


def test_recorded_funding_ceiling_uses_lesser_of_cash_and_risk_equity():
    class DB:
        def execute(self,*args):
            class Cursor:
                @staticmethod
                def fetchone():
                    return {
                        "ts":99,
                        "payload":json.dumps({
                            "balance_sheet":{"cash":300000,"risk_equity":327380.68}
                        }),
                    }
            return Cursor()

    ceiling=acquisition.recorded_funding_ceiling(DB(),{},100)

    assert ceiling == {
        "gold":30.,
        "source":"latest stored production balance: min(character cash, risk equity)",
        "as_of":99,
        "available":True,
    }


def test_research_caps_unknown_universe_before_predict(monkeypatch):
    specs=[Recipe(i,str(i),{90:1},1,"test",1) for i in range(600)]
    metadata={(row.item,row.key):{"profession":"Test"} for row in specs}
    seen=[]

    class FakeSession:
        def __init__(self,tape,cfg,infos,chosen,hour,now):
            seen.extend(chosen)
            self.exclusions=Counter()
        def predict(self,spec):
            return []

    class FakeTape:
        portfolio_hour=1
        items=()
        def get(self,item,hour):
            return None

    class FakeDB:
        def execute(self,*args):
            class Cursor:
                @staticmethod
                def fetchone():
                    return {"observed_at":1}
            return Cursor()

    monkeypatch.setattr(acquisition,"item_map",lambda db:{})
    monkeypatch.setattr(acquisition,"saved",lambda db:{})
    monkeypatch.setattr(acquisition,"unknown_recipe_specs",
                        lambda *args:(specs,metadata,{}))
    monkeypatch.setattr(acquisition.Tape,"load",lambda *args:FakeTape())
    monkeypatch.setattr(acquisition,"Session",FakeSession)
    monkeypatch.setattr(acquisition,"recorded_funding_ceiling",lambda *args:{
        "gold":32.738,"source":"test","as_of":1,"available":True,
    })
    cfg={"character":"Steve-Realm","ordinary_forecast_fdr":.1}

    result=acquisition.research(FakeDB(),cfg,now=3600,max_recipes=512)

    assert len(seen)==512
    assert [row.item for row in seen] == list(range(512))
    assert result["universe"]["unknown_tradable_recipes"] == 600
    assert result["universe"]["evaluated_recipes"] == 512
    assert result["universe"]["truncated"] is True
    assert result["production_allocator_invoked"] is False
    assert "plan" not in result
    with pytest.raises(ValueError,match="between 1 and 512"):
        acquisition.research(FakeDB(),cfg,now=3600,max_recipes=513)


def test_research_adaptively_expands_every_fee_net_feasible_family(monkeypatch):
    specs=[
        Recipe(1,"1",{90:1},1,"test",1),
        Recipe(2,"2",{90:1},1,"test",1),
    ]
    metadata={(row.item,row.key):{"profession":"Test"} for row in specs}
    sessions=[]

    class FakeSession:
        def __init__(self,tape,cfg,infos,chosen,hour,now):
            self.adaptive=cfg["price_frontier_adaptive_breakpoints"]
            self.chosen=list(chosen)
            self.exclusions=Counter()
            sessions.append(self)
        def predict(self,spec):
            row=_forecast(f"craft:{spec.item}:{spec.key}",8,
                          cash_profit=10 if spec.item==1 else 0)
            row.candidate.recipe=spec.key
            if self.adaptive:
                row.candidate.forecast.update(
                    ordinary_price_duration_trials_tested=30,
                    ordinary_price_duration_min_p_tested=.001,
                    ordinary_price_duration_lot_hypotheses_tested=100,
                    ordinary_price_duration_lot_min_p_tested=.0001,
                    price_frontier_pre_signature_target_count=10,
                    price_frontier_signature_representatives=4,
                    price_frontier_causal_breakpoints=9,
                )
            return [row]

    class FakeTape:
        portfolio_hour=1
        items=()
        def get(self,item,hour):
            return None

    class FakeDB:
        def execute(self,*args):
            class Cursor:
                @staticmethod
                def fetchone():
                    return {"observed_at":1}
            return Cursor()

    monkeypatch.setattr(acquisition,"item_map",lambda db:{})
    monkeypatch.setattr(acquisition,"saved",lambda db:{})
    monkeypatch.setattr(acquisition,"unknown_recipe_specs",
                        lambda *args:(specs,metadata,{}))
    monkeypatch.setattr(acquisition.Tape,"load",lambda *args:FakeTape())
    monkeypatch.setattr(acquisition,"Session",FakeSession)
    monkeypatch.setattr(acquisition,"recorded_funding_ceiling",lambda *args:{
        "gold":32.738,"source":"test","as_of":1,"available":True,
    })
    cfg={"character":"Steve-Realm","ordinary_forecast_fdr":.1}

    result=acquisition.research(FakeDB(),cfg,now=3600,max_recipes=2)

    assert [session.adaptive for session in sessions]==[False,True]
    assert [spec.item for spec in sessions[1].chosen]==[1]
    search=result["adaptive_price_search"]
    assert search["eligible_recipes"]==1
    assert search["evaluated_recipes"]==1
    assert search["pre_signature_targets_tested"]==10
    assert search["signature_representatives_evaluated"]==4
    assert search["price_duration_lot_hypotheses_tested"]==100
    assert result["candidates"][0]["adaptive_price_frontier"] is True
    assert result["candidates"][0]["acquisition_hypotheses_tested"]==100


def test_writer_emits_safe_json_and_markdown(tmp_path):
    result={
        "schema":"recipe-acquisition-research-1","production_model":"test-1",
        "ts":1,"feed_ts":1,"research_only":True,
        "execution_authorized":False,"production_allocator_invoked":False,
        "production_fdr_universe_modified":False,"method":"test",
        "missing_metadata":list(acquisition.MISSING_METADATA),
        "individual_funding_ceiling_gold":32.738,
        "individual_funding_ceiling_source":"test balance",
        "individual_funding_ceiling_as_of":1,
        "individual_funding_ceiling_available":True,
        "information_priority_queue":{
            "production_turnover_gap_gold_per_day":5.,
            "queue":[{
                "priority_rank":1,"sleeve":"near_fdr_recipe_acquisition",
                "item":1,"name":"Test","turnover_information_opportunity_gold_per_day":2.,
                "marginal_turnover_information_gain_proxy_gold_per_day":1.8,
                "marginal_information_priority_score":2.1,
                "next_action":"collect one paired day",
                "capital_probe_ready":False,
            }],
        },
        "universe":{
            "unknown_tradable_recipes":1,"evaluated_recipes":1,
            "universe_limit":512,"truncated":False,"forecast_modes":1,
            "acquisition_actionable_families_tested":1,
            "positive_recipe_families":1,"acquisition_fdr_pass_families":1,
            "pre_forecast_exclusions":{},"forecast_exclusions":{},
        },
        "candidates":[{
            "item":1,"name":"Test","spell":"2","profession":"Cooking",
            "target_copper":10,"listing_hours":8,"funding_gold":1.,
            "daily_turnover_gold":2.,"robust_daily_pnl_gold":.5,
            "funding_ceiling_gold":32.738,"individually_fundable":True,
            "acquisition_fdr_q":.01,"acquisition_fdr_pass":True,
            "execution_status":"BLOCKED","blockers":list(acquisition.BLOCKERS),
        }],
    }

    markdown,jason=acquisition.write_acquisition(result,tmp_path)

    payload=json.loads(jason.read_text())
    body=markdown.read_text()
    assert payload["research_only"] is True and "plan" not in payload
    assert "Research only" in body and "do not buy" in body
    assert "Learning cost: unknown" in body
    assert "Skill requirement: unknown" in body
    assert "Learning location or source: unknown" in body
    assert "operational prerequisites: unknown" in body
    assert "BLOCKED: unknown_recipe" in body
    assert "Cross-sleeve evidence queue" in body
    assert "collect one paired day" in body


def test_cli_exposes_acquisition_subcommand():
    completed=subprocess.run(
        [sys.executable,"-m","wowquant","acquisition","--help"],
        check=True,capture_output=True,text=True,
    )
    assert "usage:" in completed.stdout and "acquisition" in completed.stdout
