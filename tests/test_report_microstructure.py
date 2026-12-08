import csv
import io

from wowquant.report import (
    _microstructure_fields, _microstructure_label, merchant_resale_csv,
    merchant_resale_section, tickets,
)


def _forecast():
    return {
        "microstructure": {
            "status": "complete",
            "regime": "competitive_replenishment",
            "capacity_retention": .55,
            "queue_multiple_floor": 1.5,
        },
        "queue_multiple": 1.75,
        "opening_queue_units": 0,
    }


def test_microstructure_report_fields_use_the_forecast_queue_assumption():
    fields=_microstructure_fields(_forecast())

    assert fields=={
        "flow_regime": "competitive_replenishment",
        "microstructure_status": "complete",
        "capacity_retention": .55,
        "queue_multiple": 1.75,
        "opening_queue_units": 0,
    }
    assert _microstructure_label(_forecast())=="competitive replenishment / 55% / 0u open (1.8× at-price)"
    assert _microstructure_label({})=="—"


def test_ticket_explains_anonymous_flow_regime_without_claiming_identity():
    trade={
        "strategy": "craft",
        "name": "Potion",
        "batches": 1,
        "quantity": 2,
        "listing_hours": 2,
        "target": 100,
        "cash_required": 90,
        "expected_pnl": 10,
        "inputs": {1: 2},
        "input_prices": {1: 40},
        "forecast": _forecast(),
        "status": "READY",
        "blockers": [],
    }

    body="\n".join(tickets([trade],lambda _: "later"))

    assert "Order-book flow regime **competitive replenishment**" in body
    assert "anonymous aggregate-behavior proxy, not a trader identity" in body
    assert "retains 55% of evidenced capacity" in body
    assert "strict undercut starts ahead of the current book" in body
    assert "1.8× competition factor" in body


def test_discounted_prefix_ticket_requires_exact_sweep_and_explains_carry():
    trade={
        "strategy":"flip", "item":1, "name":"Ore", "batches":1,
        "quantity":120, "listing_hours":8, "target":119,
        "cash_required":12360, "expected_pnl":500, "inputs":{1:120},
        "input_prices":{1:105}, "cost":12300, "stress_pnl":-4000,
        "forecast":{
            "signal":"discounted book prefix", "included_price_levels":2,
            "entry_price_ceiling":105, "entry_cost":12300,
            "cash_profit_if_sold":1266, "mean_no_fill_mark_pnl":-60,
            "prior_price_signals":3, "prior_price_signal_wins":2,
            "prior_price_signal_net":400,
        },
        "status":"READY", "blockers":[],
    }

    body="\n".join(tickets([trade],lambda _: "later"))

    assert "Buy exactly 120 units across 2 complete visible price levels" in body
    assert "Proceed only while that exact prefix is still available" in body
    assert "keep the unsold units as inventory and relist from the fresh book" in body
    assert "does not assume merchant liquidation" in body
    assert "mean no-fill marked P&L" in body


def test_ticket_labels_vendor_input_and_manual_verification():
    trade={
        "strategy":"craft", "item":2, "name":"Kit", "batches":2,
        "quantity":2, "listing_hours":24, "target":100,
        "cash_required":82, "expected_pnl":10, "inputs":{1:1},
        "input_names":{1:"Simple Wood"}, "input_prices":{1:38},
        "cost":38,
        "forecast":{
            "vendor_input_sources":{1:{"merchant":"general supplies merchant"}},
            "input_capacity_method":"source-aware exact input-cost frontier",
            "input_curve_methods":{1:"replenishable NPC vendor"},
            "input_daily_batches_priced":2,
        },
        "status":"BLOCKED", "blockers":["confirm NPC price"],
    }

    body="\n".join(tickets([trade],lambda _: "later"))

    assert "NPC: general supplies merchant (verify price/stock in game)" in body
    assert "replenishable NPC vendor" in body
    assert "not auction-book depth" in body


def test_merchant_resale_report_is_residual_research_and_exports_rejections():
    result={"capacity":{
        "research_only":True,
        "official_alpha_inclusion":False,
        "official_sharpe_inclusion":False,
        "official_deployment_inclusion":False,
        "official_turnover_inclusion":False,
        "residual_cash_copper":1000,
        "optional_mail_increment_copper":0,
        "diagnostics":[{
            "item":5140,"name":"Flash Powder","research_status":"REJECTED",
            "rejection_stage":"market_evidence",
            "rejection_reasons":["market-flow window has 5/16 required intervals"],
            "current_ask":65,"current_target":64,
            "current_fee_net_gain_per_unit":35,
            "sale_evidence":{"window_coverage":[24,24,5],
                             "price_floor_observations":28},
        }],
        "wallet":{"funding":0,"planned_relist_reserve":0,"plan":[],
                  "test_net":0},
        "after_mail":{"funding":0,"plan":[]},
        "full_fill_ceiling":{
            "classification":"non_executable_full_fill_ceiling",
            "units":0,"funding_copper":0,"full_fill_profit_copper":0,
            "official_turnover_inclusion":False,
        },
        "blockers":["refresh wallet"],
    }}

    body="\n".join(merchant_resale_section(result,lambda _ts:"later"))
    exported=list(csv.DictReader(io.StringIO(merchant_resale_csv(result))))

    assert "NPC → auction-house resale research" in body
    assert "post-production discretionary idle cash" in body
    assert "zero to official alpha, Sharpe, deployment, turnover" in body
    assert "non-executable full-fill ceiling" in body
    assert "5/16 required intervals" in body
    assert len(exported)==1
    assert exported[0]["strategy"]=="npc_to_ah_resale_research"
    assert exported[0]["research_status"]=="REJECTED"
    assert exported[0]["official_turnover_inclusion"]=="False"
