"""Apply the replayed policy to recorded character capital and current public quotes."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import math
import time
from zoneinfo import ZoneInfo

from .balance import addon_balance
from .capacity import capacity_report
from .crowding import CROWD, HOLD, vendor_exclusions
from .craft_execution import execution_contract, opening_stock_plan
from .exploration import exploration_frontier
from .forecasts import DURATIONS, VERSION, Session, catalog, unit_deposit
from .jit_input_shadow import chronological_jit_input_shadow
from .model import book_cost, depth_book, inventory, vals
from .opening_size import resize_craft_openings
from .personal_telemetry import telemetry_summary
from .rolling import is_rolling_forecast
from .sharpe_protocol import prospective_sharpe_protocol
from .store import item_map, market, saved
from .strategy import decide, unresolved_posting_deposits, unresolved_postings
from .seasonality import RULES, WEEK, in_window, scheduled_positions
from .tape import FLOW, HOUR, Tape
from .upstream import UPSTREAM
from .vendor_arbitrage import (
    official_portfolio_integration,
    report as vendor_arbitrage_report,
)
from .vendor_inputs import npc_vendor_verification
from .working_inventory import WORKING_INVENTORY, attach_working_inventory


SHADOW_GOLD = 10

# Stable settings that can change the ordinary forecast opportunity set,
# portfolio constraints, modeled P&L or risk ranking.  Dynamic account state
# (NAV, cash, holdings, deposits and learned observations) is deliberately
# absent: it is an input to each daily policy decision, not a new policy.
DIAGNOSTIC_SHARPE_POLICY_CONFIG_KEYS = (
    "buy_buffer",
    "capital_release_quantile",
    "cash_reserve_fraction",
    "cold_start_daily_volatility",
    "confirmed_trade_support_hours",
    "craft_purchase_to_post_lag_hours",
    "daily_volatility_target",
    "default_deposit_rate_24h",
    "exact_grouped_state_limit",
    "execution_mode",
    "confirmed_trade_price_cap_enabled",
    "craft_to_vendor_carry_enabled",
    "craft_to_vendor_depth_fraction",
    "craft_to_vendor_max_slots",
    "cvar_velocity_penalty_lambda",
    "deployment_preserving_4h_regret_enabled",
    "faction_cut",
    "forecast_lookback_days",
    "forecast_min_days",
    "four_hour_regret_enabled",
    "four_hour_regret_lookback_days",
    "four_hour_regret_rolling_reprice",
    "four_hour_regret_staged_posting",
    "four_hour_regret_unsold_vendor_salvage",
    "fresh_undercut_queue_multiple",
    "house",
    "inventory_exclusions",
    "max_candidate_4h_regret_ratio",
    "max_cluster_equity_fraction",
    "max_depth_age_minutes",
    "max_drawdown_stop",
    "max_history_days",
    "max_input_market_share",
    "max_item_equity_fraction",
    "max_portfolio_4h_regret_ratio",
    "max_trades",
    "mean_return_shrinkage_observations",
    "microstructure_min_days",
    "microstructure_unknown_capacity_retention",
    "microstructure_unknown_queue_multiple",
    "min_deployment_retention_fraction",
    "min_profit_gold",
    "min_robust_roi",
    "minimum_daily_volatility",
    "minimum_history_days",
    "minimum_signal_evaluations",
    "model_uncertainty_haircut",
    "neutral_cut",
    "optimizer_horizon_hours",
    "ordinary_forecast_fdr",
    "portfolio_target_role",
    "price_discount_grid",
    "price_frontier_adaptive_breakpoints",
    "price_frontier_adaptive_research_enabled",
    "price_frontier_enabled",
    "price_frontier_max_evaluated_lots",
    "price_frontier_max_lot_states",
    "price_frontier_max_states_per_item",
    "region",
    "regret_horizon_hours",
    "relist_reserve_cycles",
    "repeat_cycle_correlation",
    "rolling_cancel_mail_latency_hours",
    "rolling_first_ask_enabled",
    "rolling_first_ask_production_enabled",
    "scenarios",
    "seed",
    "sell_buffer",
    "session_minutes",
    "settlement_hours",
    "strategies",
    "target_portfolio_4h_regret_ratio",
    "thin_lot_min_sell_rate",
    "ticket_overhead_minutes",
    "timezone",
    "tsm_enabled",
    "working_inventory_enabled",
)


def continuous_live_target(trade, live_ask):
    """Map a modeled continuous-auction price rule onto the live book.

    A one-copper mode is a queue-position rule and therefore remains a fixed
    tick undercut when the market moves.  A deeper price mode is an economic
    discount and must preserve its modeled ratio to the competing ask.  In
    both cases the result is capped at one copper below the live ask whenever
    that is possible, so a selected relative discount can never accidentally
    lose its opening priority.

    Older stored candidates have no explicit pricing rule.  Preserve their
    historical behavior (one copper below the live ask) rather than inferring
    a possibly unintended discount from a stale target.
    """
    forecast=trade.get("forecast",{})
    ask=max(1,int(math.floor(float(live_ask))))
    first_ask=max(1,ask-1)
    rule=forecast.get("pricing_rule")
    if (rule=="confirmed_trade_anchor"
            or (rule=="rolling_hourly_first_ask"
                and forecast.get("rolling_absolute_target_cap") is True)):
        anchor=forecast.get(
            "confirmed_trade_anchor_target",trade.get("target")
        )
        try:
            anchor=int(math.floor(float(anchor)))
        except (TypeError,ValueError):
            return first_ask
        return max(1,min(first_ask,anchor))
    if rule!="relative_discount":
        return first_ask

    ratio=forecast.get("price_ratio_to_competing_ask")
    if ratio is None:
        # Compatibility with research candidates produced while the joint
        # frontier was being introduced.
        ratio=forecast.get("target_price_ratio",forecast.get("price_ratio"))
    if ratio is None:
        modeled_ask=forecast.get(
            "modeled_competing_ask",forecast.get("modeled_ask",forecast.get("ask"))
        )
        modeled_target=forecast.get("modeled_target",trade.get("target"))
        if modeled_ask and modeled_target is not None:
            ratio=float(modeled_target)/float(modeled_ask)
    try:
        ratio=float(ratio)
    except (TypeError,ValueError):
        return first_ask
    if not math.isfinite(ratio) or ratio<=0:
        return first_ask
    relative=max(1,int(math.floor(ask*ratio)))
    return min(first_ask,relative)


def prospective_alpha_control(evidence,plan,equity,cfg):
    """Annotate prospective evidence without sizing or blocking execution."""
    evidence=dict(evidence)
    requested=sum(max(0.,float(trade.get(
        "cash_required_with_relist_reserve",trade.get("cash_required",0)
    ))) for trade in plan if trade.get("strategy")!=WORKING_INVENTORY)
    passed=bool(evidence.get("passed"))
    monitored=bool(cfg.get("require_prospective_alpha",False))
    evidence.update(
        execution_risk_policy=("validated" if passed else
                               "unvalidated_monitoring" if monitored else
                               "prospective_monitoring_disabled"),
        proposed_new_funding_gold=requested/10000,
        prospective_evidence_is_execution_blocker=False,
    )
    for trade in plan:
        trade.setdefault("forecast",{})["prospective_validation_status"]=(
            "working_inventory_research_only"
            if trade.get("strategy")==WORKING_INVENTORY else
            "validated" if passed else "unvalidated_monitoring"
        )
    return evidence,[]


def unlisted_posting_reserve(holdings, infos, staged, cfg):
    """Reserve the next deposit for non-AH inventory counted in strategy NAV.

    Returned ordinary lots otherwise disappear from the active-auction deposit
    total before they are reposted.  Tracked scheduled lots are excluded here:
    their first-post earmark and later relist reserve are handled separately.
    With no known next duration, use the largest configured duration deposit.
    """
    scheduled=defaultdict(int)
    for lot in staged:
        scheduled[lot["item"]]+=int(lot.get("held",0))
    cycles=float(cfg.get("relist_reserve_cycles",1))
    reserve=0
    for holding in holdings:
        off_ah=sum(int(qty) for place,qty in holding.get("places",{}).items() if place!="ah")
        qty=max(0,off_ah-scheduled[holding["item"]])
        if not qty:
            continue
        vendor=infos.get(holding["item"],{}).get("vendor") or 0
        reserve+=cycles*qty*max(unit_deposit(vendor,hours,cfg) for hours in DURATIONS)
    return reserve


def diagnostic_common_crash_stress(plan, holdings):
    """Return a deterministic economic stress for one diagnostic policy.

    New tickets use the same per-batch no-fill stress economics carried by the
    allocator plan, including exact pooled-input cost corrections, repeated
    once per modeled capital turn. Existing decision-time exposure receives
    the same simultaneous 40% mark shock used by ``strategy.risk_paths``.

    This is intentionally an uncentered economic loss, unlike the centered
    existing-inventory paths used to estimate covariance. It is also not a
    Monte Carlo quantile, so a lucky draw count cannot dilute the disclosed
    joint crash loss.
    """
    new_ticket_pnl_copper=sum(
        float(row.get("stress_pnl",0))
        *max(0,int(row.get("batches",0) or 0))
        *max(0.,float((row.get("forecast") or {}).get(
            "capital_turns_per_day",row.get("capital_turns_per_day",1)
        ) or 0))
        for row in plan
    )
    existing_value_copper=sum(
        float(row.get("value",0) or 0) for row in holdings
    )
    existing_pnl_copper=-.40*existing_value_copper
    joint_pnl_copper=new_ticket_pnl_copper+existing_pnl_copper
    return {
        "research_only":True,
        "common_crash_probability":.04,
        "new_ticket_stress_pnl_gold":new_ticket_pnl_copper/10000,
        "existing_exposure_value_gold":existing_value_copper/10000,
        "existing_exposure_stress_pnl_gold":existing_pnl_copper/10000,
        "joint_stress_pnl_gold":joint_pnl_copper/10000,
        "joint_stress_loss_gold":max(0.,-joint_pnl_copper)/10000,
        "existing_exposure_shock_fraction":-.40,
        "new_ticket_scope":(
            "selected lots under the allocator's no-fill stress, including "
            "modeled repeated turns and exact pooled-input cost corrections"
        ),
        "existing_exposure_scope":(
            "all decision-time risk holdings under a simultaneous uncentered "
            "40% mark decline"
        ),
        "monte_carlo_tail_statistic":False,
    }


def diagnostic_sizing_config(cfg):
    return {**cfg, "portfolio_objective":"net_sharpe", "portfolio_target_role":"diagnostic"}


def compare_flat_portfolios(session, cfg, start_gold):
    capital = start_gold * 10000
    research_cfg = {**cfg, "existing_relist_reserve_gold":0}
    model, risk, _ = decide(session, [], capital, capital, policy="core_only", sizing_cfg=research_cfg)
    spread, _, _ = decide(session, [], capital, capital, policy="gross", sizing_cfg=research_cfg)
    return model, spread, risk


def size_report_portfolios(session, cfg, holdings, cash, equity, pending, receivables, workers,
                           alpha_check, *, cached_flat=None):
    """Solve independent policies from one completed, shared market fit."""
    # Establish the cached market fit on the main thread before the sizing
    # threads read it. Worker forecasts share the same deterministic trial set.
    session.forecasts
    with ThreadPoolExecutor(max_workers=min(5, workers)) as pool:
        primary = pool.submit(
            decide, session, holdings, cash, equity, pending,
            include_working_inventory_sources=True,
        )
        flat=(pool.submit(compare_flat_portfolios,session,cfg,SHADOW_GOLD)
              if cached_flat is None else None)
        challenger = pool.submit(
            decide, session, holdings, cash, equity, pending, policy="core_only",
            sizing_cfg=diagnostic_sizing_config(cfg),
        )
        floor = pool.submit(
            decide, session, holdings, cash, equity, pending,
            sizing_cfg={**cfg, "min_profit_gold":.01},
        )
        after_mail = pool.submit(
            decide, session, holdings, cash+receivables, equity, pending,
            include_working_inventory_sources=True,
        ) if receivables is not None else None
        # Keep SQLite operations on the caller's thread while pure portfolio
        # solves run against the immutable market fit.
        evidence = alpha_check()
        return (
            primary.result(), flat.result() if flat else deepcopy(cached_flat),
            challenger.result(), floor.result(),
            after_mail.result() if after_mail else None, evidence,
        )


def size_official_portfolios(session,cfg,holdings,cash,equity,pending,receivables,workers,
                             alpha_check,*,cached_flat=None):
    """Size production and settlement alternatives while research comparisons run separately."""
    with ThreadPoolExecutor(max_workers=min(3,workers)) as pool:
        primary=pool.submit(decide,session,holdings,cash,equity,pending,
                            include_working_inventory_sources=True)
        floor=pool.submit(decide,session,holdings,cash,equity,pending,
                          sizing_cfg={**cfg,"min_profit_gold":.01})
        after_mail=pool.submit(decide,session,holdings,cash+receivables,equity,pending,
                               include_working_inventory_sources=True) if receivables is not None else None
        evidence=alpha_check()
        return (
            primary.result(),None,None,floor.result(),after_mail.result() if after_mail else None,evidence,
        )


def shadow_portfolios(session, cfg, start_gold=SHADOW_GOLD,
                      diagnostic_state=None, *, sized=None):
    """Freeze research plans that can never become execution recommendations.

    The long-running core/spread benchmarks remain independent flat accounts.
    When supplied, ``diagnostic_state`` gives the Sharpe challenger the exact
    Champion NAV, wallet, exposure and pending-output opportunity set needed
    for a paired policy comparison.
    """
    capital=start_gold*10000
    research_cfg={**cfg,"existing_relist_reserve_gold":0}
    model,spread,risk=(sized[0] if sized is not None
                       else compare_flat_portfolios(session,cfg,start_gold))
    if diagnostic_state is None:
        challenger_cash=capital
        challenger_equity=capital
        challenger_holdings=[]
        challenger_pending={}
        paired_champion_plan=deepcopy(model)
        challenger_capital_basis="flat_shadow_account"
    else:
        challenger_cash=max(0.,float(diagnostic_state["cash"]))
        challenger_equity=max(0.,float(diagnostic_state["equity"]))
        challenger_holdings=list(diagnostic_state.get("holdings") or [])
        challenger_pending=set(diagnostic_state.get("pending") or ())
        paired_champion_plan=deepcopy(
            diagnostic_state.get("champion_plan") or []
        )
        challenger_capital_basis="live_champion_decision_state"
    policy_sizing_config={
        key:cfg[key] for key in DIAGNOSTIC_SHARPE_POLICY_CONFIG_KEYS
        if key in cfg
    }
    promotion_protocol=prospective_sharpe_protocol()
    challenger_policy={
        "schema":"wowquant-portfolio-policy-v1",
        "forecast_model":VERSION,
        "policy":"core_only",
        "portfolio_objective":"net_sharpe",
        "portfolio_target_role":"diagnostic",
        "capital_basis":challenger_capital_basis,
        "existing_exposure_basis":(
            "same_holdings_and_pending_outputs_as_champion"
            if diagnostic_state is not None else "none"
        ),
        "paired_champion_plan_basis":(
            "pre_ticket_core_plan_same_decision"
            if diagnostic_state is not None else "flat_core_shadow_plan"
        ),
        "operating_reserve_basis":(
            "same_as_champion" if diagnostic_state is not None else "zero"
        ),
        "reported_deployment_target":float(
            cfg.get("minimum_deployed_equity_fraction",0)
        ),
        "reported_daily_turnover_target":float(
            cfg.get("minimum_daily_equity_turnover",0)
        ),
        "deployment_floor":0.,
        "daily_turnover_floor":0.,
        "turnover_is_selection_gate":False,
        "selection_rule":"highest_modeled_net_mean_sd_candidate",
        "sizing_config":policy_sizing_config,
        # Experiment governance is part of the immutable policy hash.  A
        # checkpoint, alpha-spending or eligibility change must therefore
        # start a fresh evidence namespace instead of reinterpreting old days.
        "prospective_promotion_protocol":promotion_protocol,
    }
    serialized=json.dumps(
        challenger_policy,sort_keys=True,separators=(",",":"),
        allow_nan=False,
    ).encode()
    config_hash=hashlib.sha256(serialized).hexdigest()
    portfolio_policy_id=(
        f"research-diagnostic-net-sharpe-v1-{config_hash[:16]}"
    )
    if sized is not None:
        challenger_plan,challenger_risk,_=sized[1]
    else:
        challenger_plan,challenger_risk,_=decide(
            session,challenger_holdings,challenger_cash,challenger_equity,
            challenger_pending,policy="core_only",
            sizing_cfg=diagnostic_sizing_config(
                cfg if diagnostic_state is not None else research_cfg
            ),
        )
    opening_cash_gold=sum(
        max(0.,float(row.get("cash_required",0)))
        for row in challenger_plan
    )/10000
    risk_opening_cash_gold=float(
        challenger_risk.get("cash_required_gold",opening_cash_gold)
    )
    common_crash_stress=diagnostic_common_crash_stress(
        challenger_plan,challenger_holdings
    )
    challenger={
        "research_only":True,
        "immutable":True,
        "portfolio_policy_id":portfolio_policy_id,
        "portfolio_policy_config_sha256":config_hash,
        "portfolio_policy_config":challenger_policy,
        "official_metrics_inclusion":False,
        # This deep-frozen baseline is captured before ticket_checks maps the
        # executable plan onto a later live output book.  The paired policy
        # experiment therefore compares both selectors on the same modeled
        # opening tape instead of mixing two different execution-price maps.
        "paired_champion_plan":paired_champion_plan,
        "plan":challenger_plan,
        "risk":challenger_risk,
        "metrics":{
            "decision_nav_gold":challenger_equity/10000,
            "decision_liquid_cash_gold":challenger_cash/10000,
            "existing_exposure_rows":len(challenger_holdings),
            "pending_output_families":len(challenger_pending),
            "capital_deployment_gold":challenger_risk.get(
                "deployed_capital_gold",0
            ),
            "capital_deployment_fraction":challenger_risk.get(
                "capital_utilization_fraction",0
            ),
            "new_capital_deployment_gold":challenger_risk.get(
                "new_deployed_capital_gold",0
            ),
            "verified_opening_cash_turnover_gold":opening_cash_gold,
            "verified_opening_cash_turnover_fraction":(
                opening_cash_gold/(challenger_equity/10000)
                if challenger_equity else None
            ),
            "opening_cash_turnover_matches_allocator":math.isclose(
                opening_cash_gold,risk_opening_cash_gold,
                rel_tol=0.,abs_tol=1e-9,
            ),
            "contingent_daily_turnover_gold":challenger_risk.get(
                "daily_notional_turnover_gold",0
            ),
            "contingent_daily_turnover_fraction":challenger_risk.get(
                "daily_capital_turnover_fraction",0
            ),
            "robust_modeled_alpha_gold_per_day":challenger_risk.get(
                "robust_expected_new_pnl_gold",0
            ),
            "modeled_sd_gold_per_day":challenger_risk.get(
                "total_book_sd_gold"
            ),
            "modeled_cvar95_gold_per_day":challenger_risk.get(
                "total_book_cvar95_gold"
            ),
            "deterministic_common_crash_stress":common_crash_stress,
            "in_sample_unadjusted_modeled_ratio":challenger_risk.get(
                "daily_model_sharpe"
            ),
            "ratio_selection_adjusted":False,
            "global_ratio_optimum_proven":bool(
                challenger_risk.get("alpha_efficient_capacity_exact",False)
            ),
            "allocator_method":challenger_risk.get("method"),
        },
        "warning":(
            "The modeled ratio is an in-sample, unadjusted selection statistic; "
            "it is not selection-adjusted or prospective evidence."
        ),
        "prospective_promotion_protocol":promotion_protocol,
        "forward_evidence":{
            "evidence_namespace":portfolio_policy_id,
            "champion_evidence_inherited":False,
            "status":"collecting_policy_keyed_paired_evidence",
            "blocker":(
                "The separate policy-keyed scorer starts with this immutable "
                "policy report and needs matured complete paired days; it "
                "inherits no Champion, model-generation or legacy 10g-shadow "
                "evidence and cannot promote automatically."
            ),
        },
    }
    return {"research_only":True,"starting_gold":start_gold,"policy":"core_only",
            "portfolio_policy_id":f"{VERSION}:core-only-shadow",
            "quoted_spread_portfolio_policy_id":f"{VERSION}:quoted-spread-shadow",
            "plan":model,"spread_plan":spread,"risk":risk,
            "diagnostic_net_sharpe_challenger":challenger}


def vendor_input_source(trade,item):
    """Return exported NPC-input evidence for either live or JSON key types."""
    sources=(trade.get("forecast") or {}).get("vendor_input_sources") or {}
    source=sources.get(item,sources.get(str(item)))
    return source if isinstance(source,dict) else None


def exploration_cash_priority_blockers(vendor_arbitrage):
    """Serialize two isolated sleeves that otherwise reuse the same wallet.

    A READY direct-vendor sweep is deterministic and immediately precedes the
    loss-bearing information probes.  Probe rows remain visible, but cannot be
    authorized until the sweep finishes and the wallet is refreshed.
    """
    checklist=(vendor_arbitrage or {}).get("live_execution_checklist") or {}
    if checklist.get("execution_status")=="READY":
        return [
            "complete the READY AH-to-NPC vendor sweep and refresh the wallet "
            "before funding exploration probes"
        ]
    return []


def ticket_checks(db,cfg,plan,now,snapshot,balance_reasons,holdings,craft_opening=None):
    from .quest_items import protected_items, trade_uses_protected_item

    protected = protected_items(db, cfg)
    market_plan = []
    for trade in plan:
        if trade_uses_protected_item(trade, protected):
            trade["execution_status"] = "BLOCKED"
            trade["status"] = "CONDITIONAL_RESEARCH_ONLY"
            trade["live_depth"] = False
            trade["blockers"] = ["item is protected for questing"]
        else:
            market_plan.append(trade)
    plan = market_plan
    demand=defaultdict(int)
    vendor_demand=defaultdict(int)
    ceilings={}
    shared_cost_ceilings={}
    net_craft_rows={row["ticket_key"]:row for row in (craft_opening or {}).get("tickets",[])}
    netted_items=set()

    def is_netted(trade):
        return craft_opening is not None and trade["strategy"]=="craft"

    def need_to_buy(trade,item,units):
        if is_netted(trade):
            return net_craft_rows.get(trade["key"],{}).get("purchase_inputs",{}).get(item,0)
        return units*trade["batches"]

    for trade in plan:
        if trade.get("strategy")==WORKING_INVENTORY:
            continue
        priced_batches=max(
            int(trade.get("batches",0) or 0),
            int((trade.get("forecast") or {}).get(
                "input_daily_batches_priced",trade.get("batches",0)
            ) or 0),
        )
        for i,qty in trade["inputs"].items():
            opening_units=need_to_buy(trade,i,qty)
            if not opening_units:
                continue
            if is_netted(trade):
                netted_items.add(i)
            if vendor_input_source(trade,i):
                vendor_demand[i]+=opening_units if is_netted(trade) else qty*priced_batches
            else:
                demand[i]+=opening_units
                ceilings[i]=min(
                    ceilings.get(i,math.inf),trade["input_prices"][i]
                )
        if is_netted(trade):
            continue
        for i,cost in trade.get("forecast",{}).get(
                "shared_input_total_cost_ceilings",{}).items():
            item=int(i)
            value=float(cost)
            if item not in shared_cost_ceilings:
                # Ordinary rows repeat one identical opening-portfolio total.
                shared_cost_ceilings[item]=value
    required=set(demand)|{t["item"] for t in plan}
    for t in plan:
        if t["strategy"] in (CROWD,UPSTREAM):
            required.update(t["forecast"]["trigger_inputs"])
            required.add(t["forecast"]["trigger_output"])
    books={i:depth_book(db,cfg,i,now) for i in required}
    names=item_map(db) if plan else {}
    for trade in plan:
        trade["input_names"]={i:names.get(i,{}).get("name",str(i)) for i in trade["inputs"]}
        checks=list(balance_reasons)
        if trade.get("strategy")==WORKING_INVENTORY:
            checks.append(
                "working-inventory buffer is research-only and not authorized for funding"
            )
        rolling=is_rolling_forecast(trade.get("forecast") or {})
        rolling_support=trade.get("forecast",{}).get(
            "absolute_confirmed_price_support_days"
        )
        rolling_required=trade.get("forecast",{}).get(
            "absolute_confirmed_price_support_required_days"
        )
        rolling_turns=trade.get("forecast",{}).get("capital_turns_per_day")
        exact_rolling_replay=(
            rolling
            and trade.get("forecast",{}).get("rolling_production_eligible") is True
            and isinstance(rolling_turns,(int,float))
            and not isinstance(rolling_turns,bool)
            and math.isfinite(float(rolling_turns))
            and rolling_turns>=1
            and int(rolling_turns)==rolling_turns
            and (
                (rolling_turns==1
                 and trade.get("forecast",{}).get(
                     "rolling_one_cycle_exact"
                 ) is True)
                or
                (rolling_turns>1
                 and trade.get("forecast",{}).get(
                     "rolling_sequential_recycling_exact"
                 ) is True
                 and trade.get("forecast",{}).get(
                     "rolling_repeat_cycles_modeled"
                 ) is True)
            )
            and trade.get("forecast",{}).get(
                "current_target_has_confirmed_trade_support"
            ) is True
            and isinstance(rolling_support,(int,float))
            and not isinstance(rolling_support,bool)
            and isinstance(rolling_required,(int,float))
            and not isinstance(rolling_required,bool)
            and rolling_support>=rolling_required>=1
        )
        if rolling and not exact_rolling_replay:
            checks.append(
                "rolling first-ask policy lacks an exact supported serial replay"
            )
        live_input_cost=0.0
        live_inputs_complete=True
        pooled_ordinary=(
            trade.get("forecast",{}).get("shared_input_pooling")
            =="exact ordered aggregate ladder"
        )
        trigger_complete=True
        if trade["strategy"] in RULES and not in_window(trade["strategy"],now//HOUR,ZoneInfo(cfg["timezone"])):
            checks.append("the calendar entry window has closed")
        if trade["strategy"] in (CROWD,UPSTREAM):
            f=trade["forecast"]
            if now//HOUR-f["trigger_hour"]>=HOLD:
                checks.append("the spread-opening entry window has closed")
            basket=[book_cost(books[i],n) if books[i] else None for i,n in f["trigger_inputs"].items()]
            output=book_cost(books[f["trigger_output"]],1) if books[f["trigger_output"]] else None
            trigger_complete=bool(output and all(basket))
            if not trigger_complete:
                checks.append("refresh the crafted output and every ingredient to verify the triggering spread")
            elif output[0]*f["trigger_yield"]*(1-cfg["faction_cut"]) < (1+cfg.get("crowding_roi",.5))*sum(p[0] for p in basket):
                checks.append("fresh recipe spread has closed")
        if now-snapshot>cfg["max_feed_age_hours"]*HOUR:
            checks.append("refresh the public market snapshot")
        if any(h["stale"] for h in holdings):
            checks.append("refresh saved personal inventory")
        for i in trade["inputs"]:
            if is_netted(trade) and not need_to_buy(trade,i,trade["inputs"][i]):
                continue
            vendor_source=vendor_input_source(trade,i)
            if vendor_source:
                verify_qty=need_to_buy(trade,i,trade["inputs"][i]) if is_netted(trade) else vendor_demand[i]
                verification=npc_vendor_verification(
                    cfg,i,vendor_source,verify_qty,now
                )
                trade.setdefault("forecast",{}).setdefault(
                    "vendor_input_verification",{}
                )[i]=verification
                merchant=vendor_source.get("merchant","recorded NPC vendor")
                checks.extend(
                    f"NPC vendor {merchant}: {reason}"
                    for reason in verification["blockers"]
                )
                if not pooled_ordinary and not is_netted(trade):
                    own_need=trade["inputs"][i]*trade["batches"]
                    live_input_cost+=(
                        float(vendor_source["modeled_unit_cost_copper"])
                        *own_need/trade["batches"]
                    )
                continue
            if is_netted(trade):
                # One claim opens at a time and re-nets against the physical
                # bags. A blocked sibling therefore cannot reserve the live
                # ask prefix or impose its tighter price on this opening.
                verify_qty=need_to_buy(trade,i,trade["inputs"][i])
                allowed=verify_qty*trade["input_prices"][i]
            elif trade.get("strategy")==WORKING_INVENTORY:
                # Keep the unfunded buffer's residual-ladder check available
                # as a diagnostic, but never let its hypothetical quantity or
                # combined ceiling alter an ordinary execution ticket.
                prefix=(trade.get("forecast",{}).get(
                    "ordinary_input_prefix_units",{}
                ) or {})
                ordinary_prefix=int(prefix.get(
                    i,prefix.get(str(i),demand[i])
                ))
                verify_qty=(ordinary_prefix
                            +trade["inputs"][i]*trade["batches"])
                combined=trade.get("forecast",{}).get(
                    "shared_input_total_cost_ceilings",{}
                )
                allowed=float(combined.get(
                    i,combined.get(str(i),verify_qty*trade["input_prices"][i])
                ))
            else:
                verify_qty=demand[i]
                default_ceiling=verify_qty*ceilings[i]
                allowed=(default_ceiling if i in netted_items else
                         shared_cost_ceilings.get(i,default_ceiling))
            quote=book_cost(books.get(i),verify_qty) if books.get(i) else None
            if not quote or quote[0]>allowed+1e-6:
                checks.append(f"verify {verify_qty} × {trade['input_names'][i]} within the buy ceiling")
            if is_netted(trade):
                live_inputs_complete &= quote is not None
            elif not pooled_ordinary:
                own_need=trade["inputs"][i]*trade["batches"]
                own_quote=(book_cost(books.get(i),own_need)
                           if books.get(i) else None)
                if own_quote:
                    live_input_cost+=own_quote[0]/trade["batches"]
                else:
                    live_inputs_complete=False
            elif not books.get(i):
                live_inputs_complete=False
        if (pooled_ordinary or is_netted(trade)) and live_inputs_complete:
            # Per-recipe sweeps restart at the cheap prefix and would undo the
            # portfolio correction.  The selected row already contains its
            # exact allocated aggregate daily basis; keep that conservative
            # basis after verifying the fresh full-plan quote above.
            live_input_cost=float(trade["cost"])
        output=books.get(trade["item"])
        other=[t["price"] for t in vals(output.get("tiers")) if t.get("price",0)>0
               and t.get("qty",0)>t.get("own",0) and not t.get("bidOnly")] if output else []
        if trade["strategy"]==WORKING_INVENTORY:
            if not other:
                checks.append("refresh the crafted output book before funding its raw-material buffer")
            else:
                live_ask=min(other)
                live_target=max(1,live_ask-1)
                minimum=int(trade["forecast"]["minimum_fee_net_output_price"])
                trade["forecast"]["live_competing_ask"]=live_ask
                trade["forecast"]["live_target"]=live_target
                if live_target<minimum:
                    checks.append("live output price no longer covers the buffer's stress-adjusted input basis")
        elif trade["forecast"].get("signal") in ("isolated undercut","discounted book prefix"):
            ceiling=trade["input_prices"][trade["item"]]
            tiers=[t for t in vals(output.get("tiers")) if t.get("price",0)>0 and not t.get("bidOnly")] if output else []
            cheap=[t for t in tiers if t["price"]<=ceiling]
            units=sum(t.get("qty",0)-t.get("own",0) for t in cheap)
            remaining=[t["price"] for t in tiers
                       if t["price"]>ceiling and t.get("qty",0)-t.get("own",0)>0]
            entry=book_cost(output,trade["quantity"]) if output else None
            entry_budget=trade["cost"]*trade["batches"]
            valid=(units==trade["quantity"] and not any(t.get("own",0) for t in cheap)
                   and entry and entry[0]<=entry_budget+1e-6
                   and remaining and min(remaining)>trade["target"])
            if not valid:
                checks.append("confirm the exact discounted prefix within its modeled total cost and the next ask above the resale price")
                trigger_complete=False
        elif not other:
            checks.append("refresh output depth and confirm competing asks")
        elif (trade["forecast"].get("execution_mode") in (
                "continuous","continuous_hourly_rolling_first_ask"
              ) and trade["strategy"] in ("craft","flip")):
            modeled_target=trade["forecast"].get("modeled_target",trade["target"])
            live_ask=min(other)
            live_target=continuous_live_target(trade,live_ask)
            trade["forecast"]["modeled_target"]=modeled_target
            trade["forecast"]["live_competing_ask"]=live_ask
            trade["forecast"]["live_target"]=live_target
            trade["forecast"]["live_price_ratio_to_competing_ask"]=(
                live_target/live_ask if live_ask else None
            )
            if rolling:
                trade["forecast"]["rolling_live_opening_target_verified"]=True
                trade["forecast"]["rolling_live_sequential_economics_exact"]=(
                    exact_rolling_replay
                    and trade["forecast"].get(
                        "rolling_sequential_recycling_exact"
                    ) is True
                )
                trade["forecast"]["rolling_live_one_cycle_economics_exact"]=(
                    exact_rolling_replay and rolling_turns==1
                )
            trade["target"]=live_target
            if live_inputs_complete:
                turns=float(trade["forecast"].get("capital_turns_per_day",1))
                fill=float(trade.get("fill_probability",0))
                modeled_net=math.floor(trade["output"]*modeled_target*(1-cfg["faction_cut"]))
                live_net=math.floor(trade["output"]*live_target*(1-cfg["faction_cut"]))
                basis_saving=trade["cost"]-live_input_cost
                price_delta=live_net-modeled_net
                craft_lag=trade["forecast"].get("craft_purchase_to_post_lag_hours",0)
                if trade["strategy"]=="craft" and craft_lag>0:
                    # Keep the delayed fit's fill paths as the entry baseline.
                    # A fresher ask does not refit them. Charge downside at
                    # full exposure and require a refit to credit any upside.
                    proceeds_adjustment=min(0,price_delta)
                    trade["forecast"]["live_craft_entry_proceeds_adjustment_copper"]=(
                        proceeds_adjustment
                    )
                    trade["forecast"]["live_craft_entry_reprice_basis"]=(
                        "adverse_full_output_proceeds_change_relative_to_delayed_fit"
                    )
                else:
                    proceeds_adjustment=fill*price_delta
                live_cycle=trade["robust_pnl"]+basis_saving+proceeds_adjustment
                live_daily=float(trade["forecast"].get("daily_robust_pnl",trade["robust_pnl"])) \
                           +turns*(basis_saving+proceeds_adjustment)
                trade["forecast"]["live_input_cost"]=live_input_cost
                trade["forecast"]["live_cash_profit_if_sold"]=live_net-live_input_cost
                trade["forecast"]["live_cycle_robust_pnl"]=live_cycle
                trade["forecast"]["live_daily_robust_pnl"]=live_daily
                trade["expected_pnl"]=live_cycle*trade["batches"]
                trade["expected_daily_pnl"]=live_daily*trade["batches"]
                minimum=trade["forecast"].get("minimum_fee_net_output_price")
                if (live_input_cost<=0 or live_net<=live_input_cost or live_daily<=0
                        or (minimum is not None and live_target<float(minimum))
                        or live_daily/live_input_cost<cfg["min_robust_roi"]):
                    checks.append("live optimized ask is below the fee-adjusted risk hurdle")
        trade["live_depth"]=(
            trigger_complete and bool(other)
            and all(
                ((trade.get("forecast",{}).get(
                    "vendor_input_verification",{}
                  ).get(i,trade.get("forecast",{}).get(
                    "vendor_input_verification",{}
                  ).get(str(i),{})).get("verified") is True)
                 if vendor_input_source(trade,i) else bool(books.get(i)))
                for i in trade["inputs"]
                if not is_netted(trade) or need_to_buy(trade,i,trade["inputs"][i])
            )
        )
        trade["blockers"]=checks
        trade["status"]="CONDITIONAL_RESEARCH_ONLY" if checks else "READY_FOR_MANUAL_REVIEW"
        trade["execution_status"]="BLOCKED" if checks else "READY"


def decision(db,cfg,now=None,*,forecast_workers=1,prepared=None,defer_shadow=None):
    now=int(now or time.time())
    cfg=dict(cfg)
    price_ts,prices=market(db,cfg["house"],now)
    infos=item_map(db)
    holdings,warnings=inventory(db,cfg,prices,infos,now)
    balance=addon_balance(db,cfg,holdings,now) if cfg.get("capital_mode")=="addon" else None
    unresolved={}
    if balance:
        arrived_mail_cash=max(0,int(balance.get("arrived_mailbox_cash",0)))
        effective_liquid=balance["cash"]+arrived_mail_cash
        cfg["liquid_gold"]=effective_liquid/10000
        cfg["wallet_cash_gold"]=balance["cash"]/10000
        cfg["arrived_mailbox_cash_gold"]=arrived_mail_cash/10000
        cfg["equity_gold"]=balance["risk_equity"]/10000
        cfg["capital_as_of"]=datetime.fromtimestamp(balance["cash_at"],ZoneInfo(cfg["timezone"])).isoformat()
        unresolved=unresolved_postings(db,cfg,balance["auction_at"],now)
        warnings+=balance["blocking_reasons"]
    account_data=saved(db)
    cfg["learned_deposit_rates"]=account_data.get("depositRates",{})
    cfg["crowding_vendor_items"]=vendor_exclusions(account_data)
    session=prepared.restore(db,cfg,infos,now) if prepared is not None else None
    reused_market=session is not None
    if session is None:
        tape_options={}
        if prepared is not None:
            tape_options.update(quote_panel=prepared.quotes,auxiliary_tape=prepared.auxiliary)
        tape=Tape.load(db,cfg,now,**tape_options) if cfg.get("history_enabled",True) else Tape({})
        specs=catalog(db,cfg)
        prior_items={s.item for s in specs}|{i for s in specs for i in s.inputs}
        if cfg.get("tsm_enabled",False):
            from .tsm import latest_priors
            external_priors=latest_priors(db,prior_items,now)
        else:
            external_priors={}
        # A single refreshed item's history can arrive before the new market-wide overview.
        # Use the timestamp of the complete cross-section for a portfolio-wide decision.
        hour=tape.portfolio_hour if tape.portfolio_hour is not None else now//HOUR
        session=Session(tape,cfg,infos,specs,hour,now,external_priors=external_priors,
                        forecast_workers=forecast_workers)
        if prepared is not None:
            prepared.remember(db,session,now)
    else:
        tape,specs,hour=session.tape,session.specs,session.hour
        external_priors=session.external_priors
    snapshot=max((q.ts for i in tape.items if (q:=tape.get(i,hour))),default=0)
    staged=scheduled_positions(db,now,(WEEK,CROWD,UPSTREAM))
    earmarked=sum(lot["held"]*lot["deposit"] for lot in staged)
    relist_cycles=float(cfg.get("relist_reserve_cycles",1))
    active_deposits=(
        balance.get("active_relist_deposit_basis",balance["refundable_deposits"])
        if balance else 0
    )
    unresolved_deposits=(unresolved_posting_deposits(
        db,cfg,balance["auction_at"],now
    ) if balance else 0)
    active_relist_reserve=relist_cycles*(active_deposits+unresolved_deposits)
    staged_relist_reserve=relist_cycles*earmarked
    unlisted_reserve=unlisted_posting_reserve(holdings,infos,staged,cfg)
    cfg.update(
        staged_initial_posting_earmark_gold=earmarked/10000,
        active_book_relist_reserve_gold=active_relist_reserve/10000,
        staged_book_relist_reserve_gold=staged_relist_reserve/10000,
        unresolved_book_deposits_gold=unresolved_deposits/10000,
        unresolved_book_relist_reserve_gold=relist_cycles*unresolved_deposits/10000,
        unlisted_book_posting_reserve_gold=unlisted_reserve/10000,
        existing_relist_reserve_gold=(active_relist_reserve+staged_relist_reserve+unlisted_reserve)/10000,
    )
    wallet_cash=cfg["liquid_gold"]*10000
    required_operating_cash=earmarked+active_relist_reserve+staged_relist_reserve+unlisted_reserve
    cfg["operational_reserve_shortfall_gold"]=max(0,required_operating_cash-wallet_cash)/10000
    cash,equity=max(0,cfg["liquid_gold"]*10000-earmarked),cfg["equity_gold"]*10000
    extra=max(0,equity-cash-sum(h["value"] for h in holdings)) if not balance else 0
    risk_holdings=holdings+([{"item":-1,"cluster":"unreconciled","value":extra,"qty":0}] if extra else [])
    # Known active auctions already consume item/group room and daily capacity
    # through holdings. Only unresolved or scheduled positions block another
    # cycle outright; continuous execution may add alongside known exposure.
    pending=set(unresolved)|{lot["item"] for lot in staged}
    counted=defaultdict(float)
    for h in holdings:
        counted[h["item"]]+=h["qty"]
    for lot in staged:
        units=lot["held"]+lot["posted"]
        missing=max(0,units-counted[lot["item"]])
        counted[lot["item"]]=max(0,counted[lot["item"]]-units)
        if missing:
            risk_holdings.append({"item":lot["item"],"cluster":lot["cluster"],"value":lot["basis"]*missing,"qty":missing})
    def alpha_check():
        evidence={"model":VERSION,"passed":False,"required_complete_blocks":21,
                  "complete_decision_blocks":0}
        if cfg.get("require_prospective_alpha",False):
            from .forward import prospective
            shared_outcome_tape=(cfg,tape) if cfg.get("history_enabled",True) else None
            forward=prospective(db,now,shared_outcome_tape=shared_outcome_tape,model=VERSION)
            score=forward.get("scores_by_model",{}).get(VERSION,{})
            evidence.update(forward.get("alpha_evidence_by_model",{}).get(VERSION,{}))
            evidence["complete_decision_blocks"]=score.get("complete_decision_blocks",0)
        return evidence

    pending_mail_cash=(
        max(0,balance["receivables"]-max(0,int(balance.get("arrived_mailbox_cash",0))))
        if balance else None
    )
    defer_comparison=reused_market and defer_shadow is not None and forecast_workers>1
    if forecast_workers>1:
        sizing_arguments=(session,cfg,risk_holdings,cash,equity,pending,
                          pending_mail_cash,forecast_workers,alpha_check)
        compute=size_official_portfolios if defer_comparison else size_report_portfolios
        if prepared is None:
            sized=compute(*sizing_arguments)
        else:
            sized=prepared.allocate(compute,*sizing_arguments)
        primary,flat,challenger,floor,after_mail,alpha_evidence=sized
        plan,risk,forecasts=primary
    else:
        flat=challenger=floor=after_mail=None
        alpha_evidence=alpha_check()
        plan,risk,forecasts=decide(
            session,risk_holdings,cash,equity,pending,
            include_working_inventory_sources=True,
        )
    # Freeze the official core selector before ticket checks translate its
    # modeled target onto a later live output book.  The paired Sharpe
    # experiment must compare selectors on one common opening-price basis.
    champion_policy_plan=deepcopy(plan)
    if cfg.get("working_inventory_enabled",True):
        plan,risk=attach_working_inventory(session,plan,risk,cash,equity)
    else:
        risk={k:v for k,v in risk.items() if k!="_working_inventory_sources"}
    # Research-only replacement-input coverage.  The helper is pure with
    # respect to plan/risk and is intentionally kept outside those official
    # objects so sparse historical ladder collection cannot resize the plan.
    jit_input_shadow=chronological_jit_input_shadow(tape,plan,risk)
    diagnostic_state={
        "holdings":risk_holdings,"cash":cash,"equity":equity,
        "pending":pending,"champion_plan":champion_policy_plan,
    }
    if defer_comparison:
        shadow={}
        defer_shadow(now,session,cfg,diagnostic_state)
    else:
        shadow=shadow_portfolios(
            session,cfg,diagnostic_state=diagnostic_state,
            sized=(flat,challenger) if flat is not None else None,
        )
    floor_plan,_,_=(floor if floor is not None else decide(
        session,risk_holdings,cash,equity,pending,
        sizing_cfg={**cfg,"min_profit_gold":.01},
    ))
    floor_check={"minimum_gold":.01,"selected":[{"name":t["name"],"quantity":t["quantity"]} for t in floor_plan]}
    alpha_evidence,alpha_checks=prospective_alpha_control(
        alpha_evidence,plan,equity,cfg
    )
    balance_checks=[*(balance["blocking_reasons"] if balance else []),*alpha_checks]
    if balance and balance.get("unbounded_estimated_deposit_rows",balance.get("estimated_deposit_rows",0)):
        balance_checks.append("refresh My Auctions with exact active-deposit amounts")
    elif balance and balance.get("estimated_deposit_rows",0):
        warnings.append(
            f"{balance['estimated_deposit_rows']} auction row(s) have estimated deposits; "
            f"credited 0c in refundable equity and reserved "
            f"{balance.get('estimated_active_deposit_reserve_upper_bound',0)}c upper bound for relist"
        )
    if unresolved:
        balance_checks.append("refresh My Auctions after post-snapshot deposit activity")
    if cfg["operational_reserve_shortfall_gold"]>0:
        balance_checks.append("character cash is below the required posting and cancel/relist reserve")
    if balance and any(lot["last_event"]>min(balance["cash_at"] or 0,balance["auction_at"] or 0) for lot in staged):
        balance_checks.append("refresh wallet and owned auctions after the recorded trade")
    if not balance and str(cfg.get("capital_as_of",""))[:10]!=datetime.fromtimestamp(now,ZoneInfo(cfg["timezone"])).date().isoformat():
        balance_checks=["refresh the manual capital record"]
    craft_opening=opening_stock_plan(db,cfg,plan,now,pending,staged)
    if not balance_checks and resize_craft_openings(db,cfg,plan,craft_opening,now,cash=cash if balance else None):
        craft_opening=opening_stock_plan(db,cfg,plan,now,pending,staged)
    ticket_checks(db,cfg,plan,now,snapshot,balance_checks,holdings,craft_opening)
    craft_contract=execution_contract(db,cfg,plan,craft_opening,now,cash if balance else None)
    checkable_crafts=[row for row in craft_contract["tickets"] if row["status"]=="CHECK_REQUIRED"]
    risk["live_checkable_craft_count"]=len(checkable_crafts)
    risk["live_checkable_craft_quoted_input_copper"]=sum(row["quoted_new_input_cash_copper"]
                                                        for row in checkable_crafts)
    for trade in plan:
        if trade["strategy"]==UPSTREAM:
            trade["blockers"].append("upstream craft funding requires an inventory-netted execution contract")
            trade["execution_status"]="BLOCKED"
            trade["status"]="CONDITIONAL_RESEARCH_ONLY"
    inventory_reviews=None
    if cfg.get("craft_purchase_to_post_lag_hours",0)>0:
        from .owned_inventory import owned_inventory_reviews
        inventory_reviews=owned_inventory_reviews(
            db,session,holdings,now,pending=pending,staged=staged,
            cash_copper=cash if balance else None,
            balance_blockers=(balance["blocking_reasons"] if balance else
                              ["refresh and reconcile owned stock and wallet"]),
        )
    residual_research_cash=max(0,int(math.floor(
        float(risk.get("discretionary_idle_cash_gold",0))*10000+1e-9
    )))
    vendor_arbitrage=None
    if cfg.get("vendor_arbitrage_enabled",True):
        vendor_balance_checks=(list(balance.get("blocking_reasons",[]))
                               if balance else list(balance_checks))
        official_production_turnover_copper=max(0,int(math.floor(
            float(risk.get("daily_notional_turnover_gold",0))*10000+1e-9
        )))
        vendor_arbitrage=vendor_arbitrage_report(
            db,cfg,tape,infos,prices,hour,now,residual_research_cash,
            max(0,int(math.floor(equity+1e-9))),vendor_balance_checks,
            production_turnover_copper=official_production_turnover_copper,
            daily_equity_turnover_target=cfg.get(
                "minimum_daily_equity_turnover",3.0
            ),
            craft_specs=[s for s in specs if s.strategy=="craft"],
        )
    # This is an execution-isolated research sleeve. It consumes the frozen
    # production result only to derive a one-day downside budget and remaining
    # wallet funding; it never contributes candidates, q-values, allocation,
    # deployment, turnover, Sharpe, or official alpha back to that result.
    # A READY deterministic vendor sweep has explicit first priority so both
    # sleeves can never authorize the same residual wallet concurrently.
    probe_wallet_cash=residual_research_cash if balance else None
    probe_balance_checks=[
        *balance_checks,*exploration_cash_priority_blockers(vendor_arbitrage)
    ]
    exploration_probes=exploration_frontier(
        session,risk,db=db,now=now,balance_checks=probe_balance_checks,
        wallet_cash_copper=probe_wallet_cash,holdings=holdings,
        production_plan=[
            trade for trade in plan
            if trade.get("strategy")!=WORKING_INVENTORY
        ],
        unresolved_outputs=unresolved,scheduled_outputs=staged,
    )
    collected=None
    if balance:
        available=cash+pending_mail_cash
        conditional,conditional_risk,_=(after_mail if after_mail is not None else decide(
            session,risk_holdings,available,equity,pending,
            include_working_inventory_sources=True,
        ))
        if cfg.get("working_inventory_enabled",True):
            conditional,conditional_risk=attach_working_inventory(
                session,conditional,conditional_risk,available,equity
            )
        else:
            conditional_risk={k:v for k,v in conditional_risk.items() if k!="_working_inventory_sources"}
        _,conditional_alpha_checks=prospective_alpha_control(
            alpha_evidence,conditional,equity,cfg
        )
        ticket_checks(db,cfg,conditional,now,snapshot,
                      ["hypothetical cash after collection",*balance_checks,*conditional_alpha_checks],holdings)
        for trade in conditional:
            if trade["strategy"] in ("craft",UPSTREAM):
                trade["execution_status"]="BLOCKED"
                trade["status"]="CONDITIONAL_RESEARCH_ONLY"
        collected={"hypothetical_cash_gold":available/10000,
                   "deployment_budget_gold":conditional_risk.get("cash_budget_gold",0),
                   "plan":conditional,"risk":conditional_risk}
    value=defaultdict(float)
    for h in risk_holdings:
        value[h["cluster"]]+=h["value"]
    risk["existing_group_exposures"]=[{"group":g,"gold":v/10000,"equity_fraction":v/equity if equity else 0,
        "limit_fraction":cfg["max_cluster_equity_fraction"],"over_limit":v>cfg["max_cluster_equity_fraction"]*equity}
        for g,v in sorted(value.items(),key=lambda x:-x[1])]
    relevant={h["item"] for h in holdings}|{c.item for c in forecasts}|{i for c in forecasts for i in c.inputs}
    item_stats={}
    for i in sorted(relevant):
        p=session.price_forecast(i)
        if p:
            n=p["days"]
            item_stats[i]={**p,"name":infos.get(i,{}).get("name",str(i)),"n":n,"data_weight":n/(n+cfg["mean_return_shrinkage_observations"])}
    stored=dict(db.execute("""SELECT count(*) versions,count(distinct item) items,min(ts) first_ts,max(ts) last_ts,
                       max(observed_at) last_retrieved FROM history_points WHERE provider=? AND region=? AND house=? AND observed_at<=?""",
                       (FLOW,cfg.get("region","us"),cfg["house"],now)).fetchone())
    nobs=[p["n"] for p in item_stats.values() if p["n"]]
    capacity=None
    if cfg["faction"]=="Alliance" and "flip" in cfg["strategies"]:
        checks=balance_checks+([ "refresh saved personal inventory" ] if any(h["stale"] for h in holdings) else [])
        # The merchant-resale sleeve is a research-only residual allocation.
        # `discretionary_idle_cash_gold` is already net of ordinary funding and
        # every operating/relist reserve; capacity_report must not subtract
        # those deposits a second time.
        residual_cash=max(0,int(math.floor(
            float(risk.get("discretionary_idle_cash_gold",0))*10000+1e-9
        )))
        capacity=capacity_report(
            session,risk_holdings,pending,residual_cash,
            balance["receivables"] if balance else 0,equity,checks,
            db=db,now=now,
        )
    history={"provider":"Auction House / Blizzard Battle.net API","market":f"{cfg.get('region','us')}-{cfg['house']}",
             "stored":stored,"relevant_items":len(relevant),"items_with_daily_returns":len(nobs),
             "daily_return_count_range":[min(nobs,default=0),max(nobs,default=0)],"items":item_stats,
             "signal_eligible_items":sum(v["method"]=="shrunken reversion" for v in item_stats.values())}
    prior_times=[scope["updated_at"] for row in external_priors.values()
                 for scope in (row.get("realm"),row.get("region")) if scope]
    history["tsm_prior"]={"research_only":True,"items":len(external_priors),
                          "realm_items":sum("realm" in row for row in external_priors.values()),
                          "region_items":sum("region" in row for row in external_priors.values()),
                          "latest_event_at":max(prior_times,default=None)}
    personal_auction_telemetry=telemetry_summary(db,cfg,now)
    if vendor_arbitrage is not None:
        risk,integration=official_portfolio_integration(
            risk,vendor_arbitrage,max(0,int(math.floor(equity+1e-9)))
        )
        vendor_arbitrage["official_integration"]=integration
        included=integration["included"]
        target_plan=vendor_arbitrage["live_execution_checklist"].get(
            "turnover_target_plan",{}
        )
        target_plan["official_metrics_inclusion"]=included
        vendor_arbitrage.update(
            official_portfolio_inclusion=included,
            official_sharpe_inclusion=included,
            official_deployment_inclusion=included,
            official_turnover_inclusion=included,
            reason=(
                "Exact live target is conditionally included after every gate passed."
                if included else
                "Exact live target is excluded because its READY gate did not pass."
            ),
        )
    # The exact cycle trace is needed only on selected plan rows by the JIT
    # sidecar above.  Do not duplicate it across the one-row-per-family
    # candidate diagnostics serialized into latest.json.
    serialized_candidates=[]
    for candidate in forecasts:
        row=asdict(candidate)
        row.get("forecast",{}).pop("rolling_cycle_summaries_by_path",None)
        serialized_candidates.append(row)
    lineage={"market_fit_origin_at":session.decision_time,"account_revalidation":True} if reused_market else {}
    if defer_comparison:
        lineage["portfolio_shadow_status"]="queued"
    return {**lineage,"model":VERSION,"ts":now,"feed_ts":snapshot,"inventory_price_ts":price_ts,"config":cfg,"balance_sheet":balance,
            "inventory":holdings,"unresolved_postings":[{"item":i,"name":infos.get(i,{}).get("name",str(i)),"qty":q} for i,q in unresolved.items()],
            "warnings":warnings,"history_days":max(nobs,default=0),"history":history,"plan":plan,"risk":risk,
            "alpha_evidence":alpha_evidence,
            "personal_auction_telemetry":personal_auction_telemetry,
            "owned_inventory_reviews":inventory_reviews,
            "execution_contract":craft_contract,
            "chronological_jit_input_shadow":jit_input_shadow,
            "exploration_probes":exploration_probes,
            "vendor_arbitrage":vendor_arbitrage,
            "after_mail":collected,"capacity":capacity,"one_silver_floor":floor_check,"shadow":shadow,
            "candidates":serialized_candidates,
            "calendar":session.calendar.diagnostics,"scheduled_exits":staged,"earmarked_deposits":earmarked,
            "crowding_signals":session.crowding.signals,
            "crowding_study":session.spreads.report_data(hour) if CROWD in cfg["strategies"] else None,
            "upstream_signals":session.upstream.signals,
            "upstream_study":session.spreads.upstream.report_data(hour,now) if UPSTREAM in cfg["strategies"] else None,
            "rejected_counts":dict(session.exclusions),"coverage":{"priced_items":len(prices),"known_items":len(infos),
            "universe_strategies":sum(s.strategy in cfg["strategies"] for s in specs)
                 +sum(s.strategy=="flip" for s in specs)*len(session.calendar.diagnostics)
                 +sum(s.key is not None for s in specs)*int(CROWD in cfg["strategies"])
                 +(sum(map(len,session.spreads.upstream.links.values())) if UPSTREAM in cfg["strategies"] else 0),
            "evaluated_strategies":len(forecasts)}}
