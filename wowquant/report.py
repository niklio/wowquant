"""Write the current portfolio decision and the evidence behind its forecasts."""
import csv
import hashlib
import io
import json
import math
import os
import shlex
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .performance import ledger_summary, nav_performance
from .crowding import CROWD
from .upstream import UPSTREAM
from .seasonality import LABELS, SCHEDULE, WEEK
from .store import ROOT, jdump
from .tape import HOUR
from .working_inventory import WORKING_INVENTORY


def gold(copper):
    return f"{copper/10000:.4f}g"


def coins(value):
    copper = abs(round(value))
    g, remainder = divmod(copper, 10000)
    s, c = divmod(remainder, 100)
    amount = " ".join(f"{n}{unit}" for n,unit in ((g,"g"),(s,"s"),(c,"c")) if n)
    return ("−" if value < 0 and copper else "") + (amount or "0c")


def clean(value):
    return str(value).replace("|","/").replace("\n"," ")


PUBLIC_VENDOR_SCAN_LABEL="NON_EXECUTABLE_PUBLIC_SCAN"
PUBLIC_VENDOR_TARGET_LABEL="NON_EXECUTABLE_PUBLIC_TURNOVER_TARGET_DIAGNOSTIC"
CRAFT_EXECUTION_SCHEMA="wowquant.craft_execution.v1"


def _craft_execution_contract(result):
    """Keep contract publication fail-closed and tied to one report snapshot."""
    supplied=result.get("execution_contract")
    config=result.get("config",{})
    report_ts=result.get("ts")
    identity={"schema":CRAFT_EXECUTION_SCHEMA,"report_ts":report_ts,
              "character":config.get("character"),"house":config.get("house")}
    valid=(isinstance(supplied,dict)
           and all(supplied.get(key)==value for key,value in identity.items())
           and isinstance(supplied.get("tickets"),list)
           and supplied.get("status") in {"BLOCKED","CHECK_REQUIRED"})
    if valid and supplied["status"]=="CHECK_REQUIRED":
        observed_at=supplied.get("inventory_observed_at")
        fingerprint=supplied.get("inventory_fingerprint")
        keys=[ticket.get("ticket_key") if isinstance(ticket,dict) else None
              for ticket in supplied["tickets"]]
        valid=(type(observed_at) is int and type(report_ts) is int
               and 0<observed_at<=report_ts and isinstance(fingerprint,str)
               and bool(fingerprint) and all(isinstance(key,str) and key for key in keys)
               and len(keys)==len(set(keys)))
    if not valid:
        return {**identity,"status":"BLOCKED","inventory_observed_at":None,
                "inventory_fingerprint":None,"tickets":[],
                "blockers":["regenerate the inventory-netted craft execution contract"]}
    return supplied


def _craft_proposals(contract):
    if contract["status"]!="CHECK_REQUIRED":
        return {}
    proposals={}
    for ticket in contract["tickets"]:
        unfilled=ticket.get("unfilled_target_output_units",0)
        if (ticket.get("status")!="CHECK_REQUIRED"
                or any(type(ticket.get(key)) is not int or ticket[key]<0
                       for key in ("item","target_output_units","owned_output_units",
                                   "craft_batches","craft_output_units"))
                or type(unfilled) is not int or unfilled<0
                or not isinstance(ticket.get("ingredients"),list)
                or not isinstance(ticket.get("purchases"),list)):
            continue
        expected={}
        ingredient_ids=set()
        malformed=False
        for row in ticket["ingredients"]:
            if (not isinstance(row,dict)
                    or any(type(row.get(key)) is not int or row[key]<0
                           for key in ("item","gross_requirement","reserve_from_bags",
                                       "net_buy_quantity"))
                    or row["item"]<1 or row["item"] in ingredient_ids
                    or (row["reserve_from_bags"]+row["net_buy_quantity"]
                        >row["gross_requirement"])):
                malformed=True
                break
            if "craft_requirement" in row:
                required=row["craft_requirement"]
                if (type(required) is not int
                        or required!=row["reserve_from_bags"]+row["net_buy_quantity"]
                        or not 0<=required<=row["gross_requirement"]):
                    malformed=True
                    break
            ingredient_ids.add(row["item"])
            if row["net_buy_quantity"]:
                expected[row["item"]]=row["net_buy_quantity"]
        buys={}
        for row in ticket["purchases"]:
            if (not isinstance(row,dict) or type(row.get("item")) is not int
                    or type(row.get("quantity")) is not int or row["quantity"]<1
                    or any(type(row.get(key)) not in (int,float) or row[key]<=0
                           or not math.isfinite(row[key])
                           for key in ("maximum_unit_price_copper","maximum_total_cost_copper"))
                    or row["item"] in buys):
                malformed=True
                break
            buys[row["item"]]=row["quantity"]
        if (not malformed and buys==expected
                and 0<ticket["item"] and 0<ticket["target_output_units"]
                and ticket["owned_output_units"]+ticket["craft_output_units"]+unfilled
                    ==ticket["target_output_units"]):
            proposals[ticket["ticket_key"]]=ticket
    return proposals


def _legacy_craft_trade(trade, proposals, *, conditional=False):
    """Retain forecast inputs for analysis while closing the legacy buy path."""
    if trade.get("strategy") not in {"craft",UPSTREAM}:
        return trade
    proposal=proposals.get(trade.get("key")) if not conditional else None
    if proposal and proposal["item"]!=trade.get("item"):
        proposal=None
    reason=("collect mail, refresh bags and wallet, and regenerate the craft contract"
            if conditional else
            "claim the matching inventory-netted craft ticket before any purchase"
            if proposal else "refresh and regenerate an inventory-netted craft ticket")
    return {**trade,"status":"CONDITIONAL_RESEARCH_ONLY",
            "execution_status":"USE_EXECUTION_CONTRACT" if proposal else "BLOCKED",
            "blockers":list(dict.fromkeys([*trade.get("blockers",[]),reason]))}


def owned_inventory_section(result):
    """Display inventory decisions outside the new-funding trade sheet."""
    review=result.get("owned_inventory_reviews")
    if review is None:
        return []
    lines=[
        "## Gold and inventory already committed", "",
        "Confirm the quantity, auction ID where present, current book and "
        "wallet in game before acting on a review. These rows cover material "
        "we already own. Compare finishing a craft with the value of its "
        "reagents, and compare finished-stock actions by net recovery and "
        "time to spendable gold. Record historical cost in P&L.", "",
    ]
    for key,heading in (("raw_materials","Reagents before crafting"),
                        ("finished_stock","Finished stock")):
        rows=review.get(key,[])
        lines.extend([f"### {heading}", ""])
        if not rows:
            lines.extend(["No matching owned lots in the current capture.", ""])
            continue
        for row in rows:
            action=row.get("recommended_action") or {}
            status=str(row.get("status","BLOCKED"))
            location=str(row.get("location","unknown"))
            auction=f" · auction `{row['auction_id']}`" if row.get("auction_id") else ""
            recipe=f" · {clean(row['output_name'])} recipe" if row.get("output_name") else ""
            lines.extend([
                f"**{clean(row.get('name',row.get('item','item')))}** · "
                f"{row.get('quantity',0)} units · {clean(location)}{auction}{recipe} · **{status}**",
                "",
            ])
            if action:
                label=clean(action.get("action","review")).replace("_"," ")
                target=action.get("target_copper")
                hours=action.get("listing_hours")
                price=f" at {coins(target)} each" if target is not None else ""
                duration=f" for {hours}h" if hours is not None else ""
                qty=action.get("quantity",row.get("quantity",0))
                value=action.get("robust_value_copper")
                release=action.get("mean_cash_release_hours")
                estimate=f" Estimated conservative recovery {coins(value)}." if value is not None else ""
                timing=(f" Mean capital occupancy {release:.1f}h within the 24h window."
                        if release is not None else "")
                lines.extend([f"Review **{label}** for {qty} units{price}{duration}.{estimate}{timing}", ""])
                gain=action.get("paired_craft_minus_resale_copper")
                if gain is not None:
                    lines.extend([f"Conservative craft-minus-reagent-resale value {coins(gain)}.", ""])
                new_cash=action.get("maximum_new_cash_copper",action.get("new_deposit_copper"))
                forfeited=action.get("definite_forfeited_deposit_copper",0)
                if new_cash or forfeited:
                    lines.extend([f"New cash needed {coins(new_cash or 0)}. "
                                  f"Existing deposit forfeited {coins(forfeited)}.", ""])
            for blocker in row.get("blockers",[]):
                lines.append(f"- {clean(blocker)}")
            if row.get("blockers"):
                lines.append("")
    return lines


def diagnostic_net_sharpe_shadow_section(result):
    """Render the isolated no-mandate maximum modeled-ratio challenger."""
    challenger=((result.get("shadow") or {}).get(
        "diagnostic_net_sharpe_challenger"
    ) or {})
    if not challenger:
        return []
    metrics=challenger.get("metrics") or {}
    policy=challenger.get("portfolio_policy_config") or {}
    protocol=challenger.get("prospective_promotion_protocol") or {}
    bootstrap=protocol.get("bootstrap_specification") or {}
    crash=metrics.get("deterministic_common_crash_stress") or {}
    ratio=metrics.get("in_sample_unadjusted_modeled_ratio")
    ratio_text=("unavailable" if ratio is None else f"{float(ratio):.6f}")
    live_basis=(policy.get("capital_basis")=="live_champion_decision_state")
    basis_text=(
        "The challenger uses the exact same decision-time NAV, liquid wallet, "
        "existing exposures, pending outputs and operating-reserve accounting "
        "as the Champion. Its paired Champion baseline is deep-frozen before "
        "execution ticket checks can remap targets onto a later live book, so "
        "both selectors are scored on one modeled opening-price basis."
        if live_basis else
        "This fallback challenger uses the independent flat shadow account."
    )
    verified=("verified against the selected ticket sum"
              if metrics.get("opening_cash_turnover_matches_allocator") else
              "NOT VERIFIED against the allocator total")
    forward_evidence=challenger.get("forward_evidence") or {}
    forward_status=forward_evidence.get("status","unavailable")
    blocker=forward_evidence.get("blocker")
    return [
        "## Diagnostic net-Sharpe shadow challenger","",
        f"Immutable policy `{challenger.get('portfolio_policy_id')}` "
        f"(config SHA-256 `{challenger.get('portfolio_policy_config_sha256')}`). "
        "This is a research-only challenger with "
        f"`official_metrics_inclusion={str(bool(challenger.get('official_metrics_inclusion'))).lower()}`; "
        "it cannot resize or replace the incumbent policy.","",
        f"The displayed mandates remain **{policy.get('reported_deployment_target',0):.1%} deployment** "
        f"and **{policy.get('reported_daily_turnover_target',0):.2f}x/day turnover**, "
        "but both effective floors are **0**. Turnover is reported and never "
        "used as a selection gate; the challenger selects the highest modeled "
        "net mean/SD candidate found subject to ordinary cash, depth, concentration, "
        "integer-lot and risk constraints.","",basis_text,"",
        "| Frozen challenger metric | Value |","|---|---:|",
        f"| Decision NAV | {metrics.get('decision_nav_gold',0):.6f}g |",
        f"| Decision liquid cash | {metrics.get('decision_liquid_cash_gold',0):.6f}g |",
        f"| Total deployment after selection | {metrics.get('capital_deployment_gold',0):.6f}g "
        f"({metrics.get('capital_deployment_fraction',0):.4%} NAV) |",
        f"| New deployment selected | {metrics.get('new_capital_deployment_gold',0):.6f}g |",
        f"| Verified opening cash turnover | {metrics.get('verified_opening_cash_turnover_gold',0):.6f}g "
        f"({metrics.get('verified_opening_cash_turnover_fraction',0):.4f}x NAV; {verified}) |",
        f"| Contingent modeled daily turnover | {metrics.get('contingent_daily_turnover_gold',0):.6f}g "
        f"({metrics.get('contingent_daily_turnover_fraction',0):.4f}x NAV/day) |",
        f"| Robust modeled alpha | {metrics.get('robust_modeled_alpha_gold_per_day',0):.6f}g/day |",
        f"| Modeled SD | {metrics.get('modeled_sd_gold_per_day',0):.6f}g/day |",
        f"| Modeled CVaR95 | {metrics.get('modeled_cvar95_gold_per_day',0):.6f}g/day |",
        f"| Deterministic common-crash loss | {crash.get('joint_stress_loss_gold',0):.6f}g |",
        f"| \u2514 selected-ticket stress P&L | {crash.get('new_ticket_stress_pnl_gold',0):.6f}g |",
        f"| \u2514 existing-exposure stress P&L | {crash.get('existing_exposure_stress_pnl_gold',0):.6f}g |",
        f"| In-sample unadjusted modeled ratio | {ratio_text} |","",
        ("The deterministic common-crash row applies the allocator's no-fill "
         "stress to every selected modeled turn and a simultaneous uncentered "
         "40% mark decline to all existing decision-time risk holdings. It is "
         "shown separately because CVaR95 is estimated from a finite Monte "
         "Carlo tail whose realized 4% crash count can be noisy."),"",
        ("The exact grouped search proves this is the global integer ratio optimum."
         if metrics.get("global_ratio_optimum_proven") else
         "The grouped state space exceeded the exact-enumeration limit, so this "
         "is the best exactly revalidated candidate found by the disclosed "
         "frontier heuristic, not a claimed global optimum."),"",
        f"**Warning:** {challenger.get('warning')}","",
        f"Forward evidence is isolated under the policy ID with status "
        f"`{forward_status}`: {blocker}","",
        (f"Prospective governance is precommitted: day "
         f"{protocol.get('interim_complete_days')} is strictly non-promotional; "
         f"promotion is evaluated only at exact complete-day checkpoints "
         f"{protocol.get('promotion_checkpoints_complete_days')}, with no "
         "continuous peeking. The paired circular moving-block bootstrap uses "
         f"{bootstrap.get('resamples')} draws, seed {bootstrap.get('seed')} "
         f"and block rule `{bootstrap.get('block_length_rule')}`."),"",
        ("The paired out-of-sample Sharpe comparison is primary. Both policies "
         f"must reach active-day minima "
         f"{protocol.get('minimum_active_days_by_checkpoint')} and have finite, "
         "nonzero return and difference variance. With the single current "
         "Challenger, a statistical tie retains the Champion. Verified cash "
         "turnover has no floor and may rank only multiple Challengers that "
         "have already passed every Sharpe promotion gate; it cannot override "
         "inferior Sharpe."),"",
    ]


def chronological_jit_input_shadow_section(result):
    """Render the non-sizing replacement-input evidence sidecar."""
    shadow=result.get("chronological_jit_input_shadow") or {}
    if not shadow:
        return []
    portfolio=shadow.get("portfolio") or {}
    nominal=portfolio.get("nominal") or {}
    stress=portfolio.get("one_hour_lag_stress") or {}
    ledger=shadow.get("ledger") or {}
    floor=ledger.get("official_funded_one_turn_floor") or {}
    upper=ledger.get("contingent_v29_multi_turn_upper_bound") or {}
    def percent(value):
        return "unavailable" if value is None else f"{float(value):.1%}"
    lines=[
        "## Chronological JIT input shadow","",
        "This sidecar is **research-only** and has zero official-metric inclusion. "
        "It asks whether each modeled replacement rolling lot could source a "
        "complete point-in-time input basket after the prior sale settled. "
        "Missing full ladders are coverage gaps, not economic failures.","",
        f"Exact opening-funded one-turn decomposition: **{floor.get('deployment_gold',0):.4f}g deployed**, "
        f"**{floor.get('daily_cash_funding_turnover_gold',0):.4f}g/day** cash-funding turnover, "
        f"and **{floor.get('robust_expected_pnl_gold',0):.4f}g/day** additive robust alpha. "
        "Its covariance and tail risk are intentionally not inferred.","",
        f"Selected plan's contingent rolling upper bound: **{upper.get('daily_cash_funding_turnover_gold',0):.4f}g/day** "
        f"turnover and **{upper.get('robust_expected_pnl_gold',0):.4f}g/day** robust alpha.","",
        f"Nominal complete-ladder coverage: **{nominal.get('covered_requests',0)}/{nominal.get('requests',0)} "
        f"({percent(nominal.get('coverage_rate'))})**; conditional economic pass rate "
        f"**{percent(nominal.get('conditional_economic_pass_rate'))}**. "
        f"One-hour worse-of-window coverage: **{stress.get('covered_requests',0)}/{stress.get('requests',0)} "
        f"({percent(stress.get('coverage_rate'))})**; conditional pass rate "
        f"**{percent(stress.get('conditional_economic_pass_rate'))}**.","",
        "The one-hour result is a slippage stress using later data, not a causal "
        "decision rule. Public tiers also lack per-auction stack partitions, so "
        "no supported shadow row is an executable instruction.","",
    ]
    sleeves=shadow.get("by_sleeve") or {}
    if sleeves:
        lines += [
            "| Rolling sleeve | Nominal coverage | Nominal pass / covered | 1h-stress coverage | 1h pass / covered |",
            "|---|---:|---:|---:|---:|",
        ]
        for item,row in sorted(sleeves.items(),key=lambda pair:pair[1].get("name",pair[0])):
            n=row.get("nominal") or {}
            s=row.get("one_hour_lag_stress") or {}
            lines.append(
                f"| {clean(row.get('name',item))} | {n.get('covered_requests',0)}/{n.get('requests',0)} | "
                f"{n.get('supported_requests',0)}/{n.get('covered_requests',0)} | "
                f"{s.get('covered_requests',0)}/{s.get('requests',0)} | "
                f"{s.get('supported_requests',0)}/{s.get('covered_requests',0)} |"
            )
        lines.append("")
    return lines


def _vendor_arbitrage_public_scan_rows(result):
    """Rank public rows for manual addon capture, never for execution.

    One addon capture is needed per displayed auction, so gross edge per
    auction is the first-pass value of a manual click.  Total edge and ROI
    break ties.  A separate spend rank preserves the view of aggregate public
    purchase-turnover capacity without treating it as account-safe capacity.
    """
    public=(result.get("vendor_arbitrage") or {}).get(
        "market_book_upper_bound",{}
    )
    rows=[]
    for source in public.get("rows") or []:
        spend=source.get("purchase_cost_copper",0)
        edge=source.get("gross_profit_copper",0)
        auctions=source.get("auction_count",0)
        if not isinstance(spend,(int,float)) or spend<=0:
            continue
        if not isinstance(edge,(int,float)) or edge<=0:
            continue
        profit_per_auction=(
            edge/auctions
            if isinstance(auctions,(int,float)) and auctions>0 else None
        )
        rows.append({
            **source,
            "units":source.get("quantity",0),
            "roi":edge/spend,
            "profit_per_auction_copper":profit_per_auction,
            "classification":PUBLIC_VENDOR_SCAN_LABEL,
            "execution_status":PUBLIC_VENDOR_SCAN_LABEL,
        })

    turnover_order=sorted(
        rows,
        key=lambda row:(
            -row["purchase_cost_copper"],
            -row["gross_profit_copper"],
            row.get("item",0),
        ),
    )
    turnover_rank={id(row):rank for rank,row in enumerate(turnover_order,1)}
    rows.sort(key=lambda row:(
        -(row["profit_per_auction_copper"]
          if row["profit_per_auction_copper"] is not None else -1),
        -row["gross_profit_copper"],
        -row["roi"],
        row.get("item",0),
    ))
    for rank,row in enumerate(rows,1):
        row["manual_capture_rank"]=rank
        row["aggregate_turnover_rank"]=turnover_rank[id(row)]
    return rows


def vendor_arbitrage_public_scan_csv(result):
    """Dedicated non-executable queue for collecting fresh addon books."""
    stream=io.StringIO(newline="")
    fields=[
        "strategy","classification","execution_status",
        "manual_capture_rank","aggregate_turnover_rank","item","name",
        "units","auction_count","minimum_ask_copper","maximum_ask_copper",
        "vendor_price_copper","purchase_cost_copper",
        "vendor_proceeds_copper","gross_profit_copper","roi",
        "profit_per_auction_copper","book_ts","observed_at",
        "official_metrics_inclusion","execution_caveat",
    ]
    writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
    writer.writeheader()
    caveat=(
        "public aggregate only; verify own/account safety, item variant, "
        "unique auction IDs, indivisible stacks, and observed service rate"
    )
    for row in _vendor_arbitrage_public_scan_rows(result):
        writer.writerow({
            **row,
            "strategy":"vendor_arbitrage_public_scan",
            "official_metrics_inclusion":False,
            "execution_caveat":caveat,
        })
    return stream.getvalue()


def vendor_arbitrage_turnover_target_csv(result):
    """Export the live target plan and isolated public target diagnostic."""
    stream=io.StringIO(newline="")
    fields=[
        "strategy","source","classification","execution_status",
        "execution_eligible","official_metrics_inclusion",
        "daily_equity_turnover_target","equity_copper",
        "official_production_turnover_copper","total_target_turnover_copper",
        "remaining_vendor_turnover_copper","target_met",
        "minimum_operational_actions","minimum_proven","action_rank",
        "item","name","kind","auction_id","quantity",
        "displayed_auction_count","unit_price_copper","minimum_ask_copper",
        "maximum_ask_copper","vendor_price_copper","purchase_cost_copper",
        "vendor_proceeds_copper","gross_profit_copper",
        "cumulative_target_turnover_copper","starting_cash_copper",
        "ending_cash_copper","required_daily_operational_capacity_copper",
        "observed_daily_operational_capacity_copper","exact_cash_recycling",
        "caveat","blockers",
    ]
    writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
    writer.writeheader()
    sleeve=result.get("vendor_arbitrage") or {}
    target=sleeve.get("turnover_target") or {}
    public_book=sleeve.get("market_book_upper_bound") or {}
    atom=public_book.get("auction_atom_target_diagnostic") or {}
    atom_caveat="; ".join(atom.get("caveats") or [])
    for row in atom.get("selected_auction_atoms") or []:
        writer.writerow({
            **target,**row,
            "strategy":"vendor_arbitrage_turnover_target",
            "source":"public_anonymous_auction_atom_diagnostic",
            "classification":atom.get("classification"),
            "execution_status":"NON_EXECUTABLE",
            "execution_eligible":False,
            "official_metrics_inclusion":False,
            "target_met":atom.get(
                "target_met_by_anonymous_atom_book",False
            ),
            "minimum_operational_actions":atom.get(
                "minimum_anonymous_auction_count"
            ),
            "minimum_proven":atom.get(
                "minimum_anonymous_auction_count_proven",False
            ),
            "action_rank":row.get("target_atom_rank"),
            "displayed_auction_count":1,
            "starting_cash_copper":atom.get("starting_cash_copper"),
            "ending_cash_copper":atom.get("ending_cash_copper"),
            "exact_cash_recycling":atom.get("exact_cash_recycling",False),
            "caveat":atom_caveat,"blockers":atom_caveat,
        })
    public=public_book.get(
        "turnover_target_diagnostic"
    ) or {}
    public_caveat="; ".join(public.get("caveats") or [])
    for row in public.get("selected_item_blocks") or []:
        writer.writerow({
            **target,**row,
            "strategy":"vendor_arbitrage_turnover_target",
            "source":"public_aggregate_diagnostic",
            "classification":public.get("classification",PUBLIC_VENDOR_TARGET_LABEL),
            "execution_status":"NON_EXECUTABLE",
            "execution_eligible":False,
            "official_metrics_inclusion":False,
            "target_met":public.get("target_met_by_displayed_book",False),
            "minimum_operational_actions":public.get(
                "minimum_displayed_auction_count"
            ),
            "minimum_proven":public.get(
                "minimum_proven_for_whole_item_aggregate_blocks",False
            ),
            "action_rank":row.get("target_block_rank"),
            "displayed_auction_count":row.get("auction_count"),
            "starting_cash_copper":public.get("starting_cash_copper"),
            "ending_cash_copper":public.get("ending_cash_copper"),
            "exact_cash_recycling":public.get("exact_cash_recycling",False),
            "caveat":public_caveat,
            "blockers":public_caveat,
        })
    live=(sleeve.get("live_execution_checklist") or {}).get(
        "turnover_target_plan"
    ) or {}
    live_blockers="; ".join(live.get("blockers") or [])
    for row in live.get("selected_tiers") or []:
        writer.writerow({
            **target,**row,
            "strategy":"vendor_arbitrage_turnover_target",
            "source":"verified_live_addon_book",
            "classification":live.get("classification"),
            "execution_status":live.get("execution_status","BLOCKED"),
            "execution_eligible":live.get("execution_eligible",False),
            "official_metrics_inclusion":live.get(
                "official_metrics_inclusion",False
            ),
            "target_met":live.get("target_met_by_current_book",False),
            "minimum_operational_actions":live.get("minimum_purchase_actions"),
            "minimum_proven":live.get("minimum_purchase_actions_proven",False),
            "action_rank":row.get("target_action_rank"),
            "displayed_auction_count":row.get("auction_count"),
            "starting_cash_copper":live.get("starting_cash_copper"),
            "ending_cash_copper":live.get("ending_cash_copper"),
            "required_daily_operational_capacity_copper":live.get(
                "required_daily_operational_capacity_copper"
            ),
            "observed_daily_operational_capacity_copper":live.get(
                "observed_daily_operational_capacity_copper"
            ),
            "exact_cash_recycling":live.get("exact_cash_recycling",False),
            "caveat":live.get("caveat"),
            "blockers":live_blockers,
        })
    return stream.getvalue()


def vendor_arbitrage_section(result,stamp):
    """Render the deterministic sleeve and its strict conditional accounting."""
    sleeve=result.get("vendor_arbitrage")
    if not sleeve:
        return []
    public=sleeve["market_book_upper_bound"]
    upper=public["book_upper_bound"]
    limited=public["cash_constrained_sequence"]
    live=sleeve["live_execution_checklist"]
    live_sequence=live["sequence"]
    operations=live["operational_throughput"]
    public_scan=_vendor_arbitrage_public_scan_rows(result)
    target=sleeve.get("turnover_target") or {}
    public_target=public.get("turnover_target_diagnostic") or {}
    atom_target=public.get("auction_atom_target_diagnostic") or {}
    live_target=live.get("turnover_target_plan") or {}
    integration=sleeve.get("official_integration") or {}
    included=integration.get("included") is True
    lines=[
        "## Direct AH → NPC vendor arbitrage","",
        (("The exact READY target is conditionally included in official metrics: "
          f"{gold(integration.get('official_turnover_copper',0))} turnover, "
          f"{gold(integration.get('peak_simultaneous_cash_deployment_copper',0))} peak simultaneous deployment, and "
          f"{gold(integration.get('deterministic_if_purchased_gross_pnl_copper',0))} gross P&L deterministic if purchased. "
          "This is residual-cash accounting, not a joint global reoptimization.")
         if included else
         "This deterministic exit is reported separately from auction-resale forecasts. "
         "It contributes **zero** to official deployment, turnover, modeled Sharpe and mandate attainment until the exact live target plan is READY."),"",
        f"Point-in-time public market-book upper bound: **{upper['units']:,} units** across "
        f"**{public['opportunity_items']} items**, {gold(upper['gross_purchase_turnover_copper'])} of exact purchase turnover and "
        f"**{gold(upper['deterministic_gross_profit_copper'])} deterministic gross vendor profit**. "
        f"The least starting cash that can sequentially recycle through that entire displayed book is "
        f"{gold(public['minimum_starting_cash_for_full_sweep_copper'])}.","",
        f"Using only the ordinary book's discretionary idle cash ({gold(limited['starting_cash_copper'])}), "
        f"the exact one-unit-at-a-time sequence can process {limited['units']:,} units and "
        f"{gold(limited['gross_purchase_turnover_copper'])} before the displayed opportunity is exhausted, "
        f"for {gold(limited['deterministic_gross_profit_copper'])} gross profit. Vendor exit fee and deposit are both 0c.","",
        "The public number is not an execution instruction. Aggregate public levels do not prove own- or same-account-auction safety, item/variant identity, unique auction IDs, stack indivisibility, or a repeatable daily purchase→mail→vendor service rate. "
        "Only full ladders aligned to the decision's portfolio hour qualify; overview quantities and later books do not size it.","",
    ]
    if target:
        lines += [
            "### Daily NAV-turnover target bridge","",
            f"The daily target is **{target.get('daily_equity_turnover_target',0):.2f}× NAV**, or "
            f"{gold(target.get('total_target_turnover_copper',0))}. Official production contributes "
            f"{gold(target.get('official_production_turnover_copper',0))}; the remaining vendor bridge is "
            f"**{gold(target.get('remaining_vendor_turnover_copper',0))}**. Vendor rows remain outside official metrics unless the exact live target plan is READY.","",
        ]
        if public_target:
            minimum=public_target.get("minimum_displayed_auction_count")
            minimum_text=(f"{minimum:,}" if minimum is not None
                          else "not provable with current cash/book")
            lines += [
                f"**{PUBLIC_VENDOR_TARGET_LABEL}**: the public whole-item aggregate-block diagnostic "
                f"{'reaches' if public_target.get('target_met_by_displayed_book') else 'does not reach'} the bridge with "
                f"{gold(public_target.get('gross_purchase_turnover_copper',0))} spend and "
                f"{gold(public_target.get('deterministic_gross_profit_copper',0))} gross profit. Its minimum displayed-auction count is "
                f"**{minimum_text}** under the aggregate-block assumption.","",
                "This is non-executable: the aggregate ladder alone does not contain per-auction stack partitions, unique auction IDs, ownership, or exact variants. It contributes zero to official turnover, deployment, P&L, Sharpe, or mandate attainment.","",
            ]
        if atom_target.get("feed_available"):
            minimum=atom_target.get("minimum_anonymous_auction_count")
            if minimum is not None:
                workload_text=(
                    f"reduces the workload estimate to **{minimum:,} auctions**"
                )
            elif atom_target.get("target_met_by_anonymous_atom_book"):
                workload_text=(
                    "reaches the bridge (**minimum auction count not proven within search budget**)"
                )
            else:
                workload_text="does not reach the bridge (**not reached**)"
            lines += [
                f"**{atom_target.get('classification')}**: the separate bounded Forever AH atom snapshot preserves exact anonymous stack sizes and {workload_text}, with "
                f"{gold(atom_target.get('gross_purchase_turnover_copper',0))} exact cash-recycled spend and "
                f"{gold(atom_target.get('deterministic_gross_profit_copper',0))} gross profit.","",
                "This refinement remains non-executable. The provider supplies anonymous stack multiplicities but no ownership/account flag, unique auction ID, or exact variant, so every row stays outside the live checklist and official metrics.","",
            ]
        if live_target:
            actions=live_target.get("minimum_purchase_actions")
            if actions is not None:
                action_text=f"{actions:,}"
            elif live_target.get("target_met_by_current_book"):
                action_text="not proven within search budget"
            else:
                action_text="unavailable"
            lines += [
                f"Verified-live target plan status **{live_target.get('execution_status','BLOCKED')}**: "
                f"minimum exact purchase actions **{action_text}**, exact cash-recycled spend "
                f"{gold(live_target.get('gross_purchase_turnover_copper',0))}, and gross profit "
                f"{gold(live_target.get('deterministic_gross_profit_copper',0))}. "
                f"Observed daily operational capacity is "
                f"{(gold(live_target['observed_daily_operational_capacity_copper']) if live_target.get('observed_daily_operational_capacity_copper') is not None else 'unavailable')}.","",
            ]
    if public_scan:
        lines += [
            "### Manual addon-book capture queue","",
            "These are **NON_EXECUTABLE_PUBLIC_SCAN** collection priorities, ranked first by public gross edge per displayed auction/click, then total edge and ROI. "
            "The separate aggregate-turnover rank orders displayed spend. Neither rank enters the live checklist or official turnover, deployment, Sharpe, or mandate attainment.","",
            "| Capture rank | Public item | Units / auctions | Spend | Gross edge | Edge / auction | ROI | Aggregate-turnover rank |",
            "|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
        for row in public_scan[:10]:
            lines.append(
                f"| {row['manual_capture_rank']} | {clean(row['name'])} | "
                f"{row['units']:,} / {row['auction_count']:,} | "
                f"{gold(row['purchase_cost_copper'])} | "
                f"{gold(row['gross_profit_copper'])} | "
                f"{coins(row['profit_per_auction_copper'])} | "
                f"{row['roi']:.2%} | {row['aggregate_turnover_rank']} |"
            )
        lines.append("")
    if public["rows"]:
        lines += [
            "| Public exact book item | Units below vendor | Exact spend | NPC proceeds | Gross profit | Book time |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for row in public["rows"]:
            lines.append(
                f"| {clean(row['name'])} | {row['quantity']:,} | {gold(row['purchase_cost_copper'])} | "
                f"{gold(row['vendor_proceeds_copper'])} | {gold(row['gross_profit_copper'])} | {stamp(row['book_ts'])} |"
            )
        lines.append("")
    lines += [
        f"Live addon checklist status **{live['execution_status']}**: {live_sequence['units']:,} non-owned, buyout-only units in "
        f"{live['opportunity_items']} complete fresh item books; exact spend {gold(live_sequence['gross_purchase_turnover_copper'])}, "
        f"NPC proceeds {gold(live_sequence['vendor_proceeds_copper'])}, gross profit {gold(live_sequence['deterministic_gross_profit_copper'])}.","",
    ]
    if live["rows"]:
        lines += [
            "| Live verified item | Units | Exact spend | NPC proceeds | Gross profit |",
            "|---|---:|---:|---:|---:|",
        ]
        for row in live["rows"]:
            lines.append(
                f"| {clean(row['name'])} | {row['quantity']:,} | {gold(row['purchase_cost_copper'])} | "
                f"{gold(row['vendor_proceeds_copper'])} | {gold(row['gross_profit_copper'])} |"
            )
        lines.append("")
    if operations["verified"]:
        lines += [
            f"Observed operational turnover is {gold(operations['daily_turnover_copper'])}/day "
            f"from {operations['matched_cycles']} matched cycles (buyer-mail p75 "
            f"{operations['buyer_mail_p75_minutes']:.1f} minutes; AH/vendor service p75 "
            f"{operations['ah_vendor_service_p75_minutes']:.1f} minutes). This is observed throughput, not a book-capacity multiplier.","",
        ]
    else:
        lines += [
            "Operational daily turnover: **unavailable**. Buyer delivery and AH→vendor→AH service time have not been prospectively measured, so no cycles/day or Sharpe is inferred.","",
        ]
    blockers=live.get("blockers") or []
    if blockers:
        lines += ["Execution blockers:",""]
        lines.extend(f"- {clean(blocker)}" for blocker in blockers)
        lines.append("")
    return lines


def merchant_resale_section(result,stamp):
    """Render replenishable NPC-to-AH research without official attribution."""
    sleeve=result.get("capacity")
    if not sleeve:
        return []
    diagnostics=sleeve.get("diagnostics") or []
    wallet=sleeve.get("wallet") or {}
    after_mail=sleeve.get("after_mail") or {}
    ceiling=sleeve.get("full_fill_ceiling") or {}
    plan=wallet.get("plan") or []
    plan_by_item={row.get("item"):row for row in plan}
    lines=[
        "## NPC → auction-house resale research","",
        "This replenishable-merchant sleeve is **research-only**. It is sized only from post-production discretionary idle cash and contributes zero to official alpha, Sharpe, deployment, turnover, or mandate attainment until it is integrated into the main paired-scenario allocator and prospectively validated.","",
        f"Residual cash after the selected production book and its operating reserve is "
        f"**{gold(sleeve.get('residual_cash_copper',0))}**. The separate after-mail sensitivity adds "
        f"{gold(sleeve.get('optional_mail_increment_copper',0))}; neither view subtracts already reserved production deposits a second time.","",
        f"The current robust research allocation uses **{gold(wallet.get('funding',0))}** of opening funding "
        f"plus **{gold(wallet.get('planned_relist_reserve',0))}** of its own relist reserve across "
        f"{len(plan)} SKU(s). Its five-visit replay net is {gold(wallet.get('test_net',0))}; "
        "that replay result is not an official forecast or realized return.","",
    ]
    if ceiling:
        lines += [
            f"Separately, the non-executable full-fill ceiling is **{ceiling.get('units',0):,} units**, "
            f"{gold(ceiling.get('funding_copper',0))} of one-cycle funding and "
            f"{gold(ceiling.get('full_fill_profit_copper',0))} of fee-net profit if every retained-flow unit fills. "
            "It is a scenario bound—not expected P&L, executable daily throughput, or official turnover.","",
        ]
    if diagnostics:
        lines += [
            "| Merchant SKU | Current ask / fee-net gain | Flow coverage | Retained / robust capacity | Research result | Live precheck |",
            "|---|---:|---:|---:|---|---|",
        ]
        for row in diagnostics:
            evidence=row.get("sale_evidence") or {}
            coverage="/".join(str(value) for value in evidence.get("window_coverage",[])) or "—"
            current_ask=row.get("current_ask")
            gain=row.get("current_fee_net_gain_per_unit")
            ask=(f"{coins(current_ask)} / {coins(gain) if gain is not None else 'unavailable'}"
                 if current_ask is not None else "unavailable")
            retained=row.get("retained_capacity")
            robust=row.get("capacity")
            capacity_text=(
                f"{retained:,} / {robust:,}u"
                if isinstance(retained,int) and isinstance(robust,int) else
                f"{retained:,} / 0u" if isinstance(retained,int) else "—"
            )
            reasons="; ".join(row.get("rejection_reasons") or [])
            research=row.get("research_status","REJECTED")
            if reasons:
                research+=f": {clean(reasons)}"
            live=plan_by_item.get(row.get("item"))
            if live:
                live_text=live.get("execution_status","BLOCKED")
                live_reasons="; ".join(live.get("blockers") or [])
                if live_reasons:
                    live_text+=f": {clean(live_reasons)}"
            else:
                live_text="not sized from residual cash"
            lines.append(
                f"| {clean(row.get('name',row.get('item')))} | {ask} | {coverage} | "
                f"{capacity_text} | {research} | {live_text} |"
            )
        lines.append("")
    blockers=sleeve.get("blockers") or []
    if blockers:
        lines += ["Global execution blockers:",""]
        lines.extend(f"- {clean(blocker)}" for blocker in blockers)
        lines.append("")
    lines += [
        "Any future manual-readiness label requires a fresh item-specific merchant price/pack/stock observation and a complete fresh addon output book that excludes both current-character and same-account auctions. Even then, the row remains research-only until personal post→fill→mail cycles validate the modeled throughput.","",
    ]
    return lines


def merchant_resale_csv(result):
    """Dedicated research export; never part of the production trade sheet."""
    stream=io.StringIO(newline="")
    fields=[
        "strategy","item","name","research_status","rejection_stage",
        "rejection_reasons","current_ask_copper","current_target_copper",
        "current_fee_net_gain_per_unit_copper","window_coverage",
        "price_floor_observations","unadjusted_capacity_units",
        "retained_capacity_units","robust_capacity_units",
        "marginal_capacity_cutoff_units","residual_cash_copper",
        "research_plan_quantity","research_plan_funding_copper",
        "research_plan_relist_reserve_copper","test_net_copper",
        "test_stress_copper","execution_status","execution_blockers",
        "official_alpha_inclusion","official_sharpe_inclusion",
        "official_deployment_inclusion","official_turnover_inclusion",
    ]
    writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
    writer.writeheader()
    sleeve=result.get("capacity") or {}
    plan_by_item={
        row.get("item"):row for row in (sleeve.get("wallet") or {}).get("plan",[])
    }
    for row in sleeve.get("diagnostics") or []:
        plan=plan_by_item.get(row.get("item"),{})
        evidence=row.get("sale_evidence") or {}
        writer.writerow({
            "strategy":"npc_to_ah_resale_research",
            "item":row.get("item"),"name":row.get("name"),
            "research_status":row.get("research_status"),
            "rejection_stage":row.get("rejection_stage"),
            "rejection_reasons":"; ".join(row.get("rejection_reasons") or []),
            "current_ask_copper":row.get("current_ask"),
            "current_target_copper":row.get("current_target"),
            "current_fee_net_gain_per_unit_copper":row.get(
                "current_fee_net_gain_per_unit"
            ),
            "window_coverage":"/".join(
                str(value) for value in evidence.get("window_coverage",[])
            ),
            "price_floor_observations":evidence.get("price_floor_observations"),
            "unadjusted_capacity_units":row.get("unadjusted_capacity"),
            "retained_capacity_units":row.get("retained_capacity"),
            "robust_capacity_units":row.get("capacity"),
            "marginal_capacity_cutoff_units":row.get(
                "marginal_capacity_cutoff_units"
            ),
            "residual_cash_copper":sleeve.get("residual_cash_copper"),
            "research_plan_quantity":plan.get("qty"),
            "research_plan_funding_copper":plan.get("funding"),
            "research_plan_relist_reserve_copper":plan.get("relist_reserve"),
            "test_net_copper":(plan.get("test") or {}).get("net"),
            "test_stress_copper":(plan.get("stress") or {}).get("net"),
            "execution_status":plan.get("execution_status","BLOCKED"),
            "execution_blockers":"; ".join(plan.get("blockers") or []),
            "official_alpha_inclusion":False,
            "official_sharpe_inclusion":False,
            "official_deployment_inclusion":False,
            "official_turnover_inclusion":False,
        })
    return stream.getvalue()


def exploration_probe_section(result):
    """Render experiments without presenting them as portfolio tickets."""
    sleeve=result.get("exploration_probes")
    if not sleeve:
        return []
    public=sleeve.get("public_frontier") or []
    live=sleeve.get("live_frontier") or []
    summary=sleeve.get("live_frontier_summary") or {}
    public_summary=sleeve.get("public_frontier_summary") or {}
    public_selected=sum(
        bool(row.get("selected_public_research_frontier")) for row in public
    )
    lines=[
        "## Known-craft one-lot exploration probes","",
        "These rows are **information experiments, not alpha claims or production trades**. "
        "They are excluded from the production forecast family and FDR, allocator, official "
        "Sharpe/deployment/turnover metrics, production plan, and `trade_sheet.csv`.","",
        f"The selected production book's robust 24-hour alpha supplies a guaranteed-loss budget of "
        f"**{gold(sleeve.get('information_risk_budget_copper',0))}**; no NAV percentage is used. "
        f"The public research frontier found {sleeve.get('unique_output_candidates',0)} zero-confirmed-flow "
        f"known-craft outputs and selected {public_selected} by an exact 0/1 information knapsack, with "
        f"{gold(public_summary.get('selected_guaranteed_downside_copper',0))} total expiry-and-NPC-salvage downside.","",
        "Profiteer sale rate and inferred units/day rank which unanswered personal-fill questions are most useful. "
        "They are not house capacity, fill evidence, or repeated capital turns.","",
        f"Live experiment status **{summary.get('status','not_checked')}**: "
        f"{summary.get('selected',0)} one-lot probes selected, "
        f"{gold(summary.get('selected_funding_copper',0))} exact funding and "
        f"{gold(summary.get('selected_guaranteed_downside_copper',0))} guaranteed downside "
        f"against the {gold(sleeve.get('information_risk_budget_copper',0))} budget.","",
    ]
    blockers=summary.get("global_blockers") or []
    if blockers:
        lines += ["Global live blockers:",""]
        lines.extend(f"- {clean(blocker)}" for blocker in blockers)
        lines.append("")
    rows=live or public
    if rows:
        lines += [
            "| Experiment output | Public demand | One-lot funding | Full-sale gain¹ | Guaranteed downside² | Selected | Live status / blockers |",
            "|---|---:|---:|---:|---:|---|---|",
        ]
        for row in rows:
            selected=(row.get("selected_for_manual_probe")
                      if live else row.get("selected_public_research_frontier"))
            demand=(f"{row.get('profiteer_sell_rate',0):.0%} / "
                    f"{row.get('profiteer_units_per_day',0):,.1f}u/day")
            status=row.get("execution_status","BLOCKED")
            row_blockers="; ".join(row.get("blockers") or [])
            detail=status+(f": {clean(row_blockers)}" if row_blockers else "")
            lines.append(
                f"| {clean(row.get('name',row.get('item')))} | {demand} | "
                f"{gold(row.get('funding_required_copper',0))} | "
                f"{gold(row.get('full_sale_net_gain_copper',0))} | "
                f"{gold(row.get('guaranteed_downside_copper',0))} | "
                f"{'yes' if selected else 'no'} | {detail} |"
            )
        lines.append("")
    lines += [
        "¹ Fee-net receipt less exact one-lot input cost; it is a full-sale scenario, not expected P&L. "
        "² Exact input cost plus a lost 24-hour deposit less NPC salvage if nothing sells.","",
        "A probe can be ready only after fresh complete addon books for its output and every input, a fresh wallet, "
        "sufficient post-production cash, and zero same-output inventory, production, unresolved, or scheduled exposure all pass. "
        "Record any manual experiment with `--strategy exploration_probe` and this report timestamp so later same-item personal lifecycle telemetry can be evaluated.","",
    ]
    return lines


def exploration_probe_csv(result):
    """Dedicated machine-readable experiment sheet, never a trade sheet."""
    stream=io.StringIO(newline="")
    fields=[
        "frontier","strategy","research_only","alpha_claim",
        "production_plan_member","item","name","recipe","batches",
        "output_quantity","listing_hours","profiteer_sell_rate",
        "profiteer_units_per_day","complete_confirmed_days",
        "confirmed_sure_units","ingredients_json",
        "modeled_competing_ask_copper","modeled_target_copper",
        "live_competing_ask_copper","live_target_copper",
        "input_cost_copper","fee_net_full_sale_receipt_copper",
        "full_sale_net_gain_copper","posting_deposit_copper",
        "npc_salvage_copper","funding_required_copper",
        "guaranteed_downside_copper","information_risk_budget_copper",
        "selected","execution_status","blockers","lifecycle_status",
        "logged_probe_actions","personal_lifecycle_events",
    ]
    writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
    writer.writeheader()
    probes=result.get("exploration_probes") or {}
    rows=probes.get("live_frontier") or probes.get("public_frontier") or []
    live=bool(probes.get("live_frontier"))
    for probe in rows:
        evidence=probe.get("lifecycle_evidence") or {}
        writer.writerow({
            **probe,
            "frontier":"live_exact" if live else "public_nomination",
            "production_plan_member":False,
            "information_risk_budget_copper":probes.get(
                "information_risk_budget_copper",0
            ),
            "ingredients_json":json.dumps(
                probe.get("ingredients") or [],separators=(",",":"),
                ensure_ascii=False,
            ),
            "selected":(
                probe.get("selected_for_manual_probe") if live else
                probe.get("selected_public_research_frontier")
            ),
            "blockers":"; ".join(probe.get("blockers") or []),
            "lifecycle_status":evidence.get("status"),
            "logged_probe_actions":evidence.get("logged_actions",0),
            "personal_lifecycle_events":evidence.get(
                "personal_lifecycle_events",0
            ),
        })
    return stream.getvalue()


def _microstructure_fields(forecast):
    """Flatten anonymous order-book diagnostics for reports and exports."""
    profile=forecast.get("microstructure") or {}
    if not profile:
        return None
    regime=str(profile.get("regime","mixed_or_unknown"))
    retention=float(profile.get("capacity_retention",1))
    queue=float(forecast.get("queue_multiple",profile.get("queue_multiple_floor",1)))
    opening=forecast.get("opening_queue_units")
    return {"flow_regime":regime,
            "microstructure_status":str(profile.get("status","unknown")),
            "capacity_retention":retention,
            "queue_multiple":queue,
            "opening_queue_units":int(opening) if opening is not None else None}


def _microstructure_label(forecast):
    fields=_microstructure_fields(forecast)
    if not fields:
        return "—"
    regime=fields["flow_regime"].replace("_"," ")
    queue=(f"{fields['opening_queue_units']}u open ({fields['queue_multiple']:.2g}× at-price)"
           if fields["opening_queue_units"] is not None else
           f"{fields['queue_multiple']:.2g}× competition")
    return f"{regime} / {fields['capacity_retention']:.0%} / {queue}"


def _impact_label(forecast):
    """Compact item-specific execution-capacity diagnostic."""
    if forecast.get("lot_size_frontier"):
        selected=forecast.get("per_cycle_batch_capacity")
        compatible=forecast.get("output_price_compatible_units_per_day")
        output=(f"{selected}b selected / {compatible:,.0f}u compatible"
                if compatible is not None else f"{selected}b selected")
        if forecast.get("input_capacity_method"):
            return (f"{output}; input curve {forecast.get('input_visible_batch_capacity',0)}b, "
                    f"{forecast.get('input_daily_batches_priced',0)}b/day priced")
        return output
    if forecast.get("output_impact_frontier"):
        return (f"{forecast.get('evaluated_lot_units',0)}u selected / "
                f"{forecast.get('maximum_empirical_lot_units',0)}u empirical max")
    return "—"


def _evidence_label(forecast):
    """Expose the soft multiple-testing haircut used in actual sizing."""
    q=forecast.get("ordinary_fdr_q")
    weight=forecast.get("ordinary_evidence_weight")
    if not isinstance(q,(int,float)) or not isinstance(weight,(int,float)):
        return "—"
    return f"{q:.3f} / {weight:.3f}"


def _pricing_fields(forecast, target=None):
    """Return a stable description of the selected live/forecast price rule."""
    rule=forecast.get("pricing_rule")
    ask=forecast.get("live_competing_ask",forecast.get(
        "modeled_competing_ask",forecast.get("ask")
    ))
    price=forecast.get("live_target",target)
    ratio=forecast.get("live_price_ratio_to_competing_ask",forecast.get(
        "price_ratio_to_competing_ask"
    ))
    if ratio is None and isinstance(ask,(int,float)) and ask>0 and isinstance(price,(int,float)):
        ratio=float(price)/float(ask)
    discount=(1-float(ratio)) if isinstance(ratio,(int,float)) and math.isfinite(ratio) else None
    return {"pricing_rule":rule,"competing_ask":ask,"price_ratio":ratio,
            "price_discount":discount}


def _pricing_label(forecast, target=None):
    fields=_pricing_fields(forecast,target)
    if fields["pricing_rule"]=="relative_discount" and fields["price_discount"] is not None:
        return f"{fields['price_discount']:.1%} below competing ask"
    if fields["pricing_rule"]=="one_copper_undercut":
        return "one-copper undercut"
    if fields["pricing_rule"]=="confirmed_trade_anchor":
        return "confirmed absolute-price anchor"
    if fields["pricing_rule"]=="rolling_hourly_first_ask":
        return "hourly rolling first ask"
    return ""


def _vendor_input_source(forecast,item):
    sources=(forecast or {}).get("vendor_input_sources") or {}
    source=sources.get(item,sources.get(str(item)))
    return source if isinstance(source,dict) else None


def publish(path,body):
    with tempfile.NamedTemporaryFile("w",dir=path.parent,delete=False) as file:
        file.write(body)
        temp=Path(file.name)
    os.replace(temp,path)


def tickets(plan,stamp,*,craft_proposals=None,report_ts=None):
    lines=[]
    craft_proposals=craft_proposals or {}
    for original in plan:
        is_craft=original["strategy"] in {"craft",UPSTREAM}
        proposal=craft_proposals.get(original.get("key")) if is_craft else None
        if proposal and proposal["item"]!=original.get("item"):
            proposal=None
        t=_legacy_craft_trade(original,craft_proposals) if is_craft else original
        if t["strategy"]==WORKING_INVENTORY:
            f=t["forecast"]
            lines.extend([
                f"**{clean(t['name'])}** · working inventory · {t['batches']} future craft batches","",
                "**Research only: do not buy these materials.** This hypothetical raw-material buffer is "
                "excluded from executable deployment, cash use, Sharpe, turnover and mandate attainment. "
                f"Continue posting only the ordinary {f.get('ordinary_post_batches',0)}-batch / "
                f"{f.get('ordinary_post_units',0)}-unit tranche from the separate "
                f"{f.get('ordinary_post_listing_hours',t.get('listing_hours',0))}h live ticket. "
                f"When this buffer is later drawn down, its liquidation forecast uses "
                f"{f.get('source_listing_hours',t.get('listing_hours',0))}h listings. "
                f"Hypothetical buffer funding is {coins(t['cash_required'])}; it does not consume executable cash "
                "or the protected next-listing reserve.","",
                "| Raw material | Units | Maximum unit price |","|---|---:|---:|",
            ])
            for i,n in t["inputs"].items():
                lines.append(f"| {t.get('input_names',{}).get(i,i)} | {n*t['batches']} | {coins(t['input_prices'][i])} |")
            lines.extend([
                "",
                f"The residual full-ladder frontier selected {t['batches']} batches. "
                f"Median-flow liquidation is {f['liquidation_days_p50']:.1f} days; "
                f"lower-quartile-flow liquidation is {f['liquidation_days_p25']:.1f} days. "
                f"Stress-adjusted eventual P&L is {coins(f['robust_eventual_pnl_total'])}; "
                f"its p50-amortized value is {coins(t['expected_daily_pnl'])}/day, and "
                f"modeled one-day raw-inventory CVaR95 is {coins(f['daily_mark_cvar95'])}. "
                "The cumulative crash state is sized over the slower lower-quartile liquidation horizon.","",
                "This is inventory warehousing, not extra output liquidity or extra daily turnover. "
                "Its capacity comes from the residual input ladder and the existing output lot's empirical liquidation path, not a NAV percentage.","",
                f"Execution status **{t.get('execution_status',t['status'])}**.","",
            ])
            lines.extend(f"- {reason[0].upper()}{reason[1:]}" for reason in t["blockers"] if reason)
            if t["blockers"]:
                lines.append("")
            continue
        scheduled=t["forecast"].get("scheduled_post_hour",t["forecast"].get("entry_hour",0))>t["forecast"].get("entry_hour",0)
        timing=("Hold the units in bags. Post at "+stamp(t["forecast"]["scheduled_post_hour"]*HOUR)
                if scheduled else "Post during this visit")
        payoff=(f"Expected profit over the whole holding period is about {coins(t['forecast']['trade_robust_pnl']*t['batches'])}. "
                if scheduled else "")
        price_rule=_pricing_label(t["forecast"],t.get("target"))
        price=("one copper below the fresh lowest competing ask, with a 1c floor"
               if t["forecast"].get("exit_rule")=="next_ask" else
               coins(t["target"])+" each"+(f" ({price_rule})" if price_rule else ""))
        daily=t.get("expected_daily_pnl",t["expected_pnl"])
        turns=t.get("capital_turns_per_day",t["forecast"].get("capital_turns_per_day",1))
        cadence=(f"Expected net profit for this execution is about {coins(t['expected_pnl'])}; "
                 f"the modeled 24-hour run-rate is {coins(daily)} across up to {turns:.1f} capital turns."
                 if t["forecast"].get("execution_mode")=="continuous" else
                 f"Expected economic profit per day of capital committed is about {coins(t['expected_pnl'])}.")
        reprice_cash=float(t.get("additional_reprice_deposit_cash",0))
        reprice_note=(
            f" Reserve another {coins(reprice_cash)} as intraday posting-deposit cash for the modeled reprices; "
            "lost deposits are already charged in forecast P&L."
            if reprice_cash else ""
        )
        posting=(
            f"The entry forecast uses a {t['listing_hours']}h listing with a reference price of {price}. "
            "Refresh the output book and review the finished lot before posting."
            if is_craft else f"{timing} for {t['listing_hours']} hours at {price}."
        )
        modeled="modeled " if is_craft else ""
        lines.extend([f"**{clean(t['name'])}** · {t['strategy']} · {modeled}{t['batches']} batches / {t['quantity']} units","",
                      f"{posting} "
                      f"{'Modeled funding' if is_craft else 'Funding'} including the deposit is {coins(t['cash_required'])}. "
                      f"Keep {coins(t.get('relist_reserve',0))} liquid for the next listing deposit after a cancellation or expiry. "
                      f"{reprice_note} "
                      f"{payoff}{cadence}",""])
        if proposal:
            lines.extend([
                f"Inventory-netted proposal · **{proposal['owned_output_units']} already finished** to list "
                f"and **{proposal['craft_output_units']} units** from {proposal['craft_batches']} new craft batches.","",
                "| Ingredient | Gross forecast requirement | Reserve from bags | Net purchase proposed |",
                "|---|---:|---:|---:|",
            ])
            for row in proposal["ingredients"]:
                lines.append(f"| {clean(row.get('name',row['item']))} | {row['gross_requirement']} | "
                             f"{row['reserve_from_bags']} | {row['net_buy_quantity']} |")
            unfilled=proposal.get("unfilled_target_output_units",0)
            if unfilled:
                remainder="target unit stays" if unfilled==1 else "target units stay"
                lines.extend(["", f"**{unfilled} {remainder} unfilled** to keep the new craft to whole batches."])
            if not proposal["purchases"]:
                lines.extend(["", "**No ingredient purchases proposed.**"])
            cash=proposal.get("new_input_cash_copper")
            quote=proposal.get("quoted_new_input_cash_copper",cash)
            deposit=proposal.get("post_deposit_copper")
            if (type(cash) in (int,float) and math.isfinite(cash)
                    and type(quote) in (int,float) and math.isfinite(quote)
                    and type(deposit) in (int,float) and math.isfinite(deposit)):
                lines.extend(["",f"Current net ingredient quote **{coins(quote)}** with a purchase cap of **{coins(cash)}**. "
                              f"Set aside **{coins(deposit)}** for the posting deposit."])
            sizing=(t.get("forecast") or {}).get("live_opening_sizing")
            if sizing:
                lines.extend(["",f"Live depth supports **{sizing['opening_craft_batches']}** new craft batches "
                              f"from the original **{sizing['modeled_opening_craft_batches']}** batch proposal."])
            if report_ts is not None:
                lines.extend(["", "Verify current bags and claim the ticket before executing. "
                              f"`./wowq craft-claim --report-ts {report_ts} "
                              f"--ticket {shlex.quote(proposal['ticket_key'])}`", ""])
        elif is_craft:
            lines.extend(["**Craft funding is blocked until a current inventory-netted ticket can be claimed.**", ""])
        if not is_craft:
            lines.extend(["| Input | Units | Source | Maximum average price |",
                          "|---|---:|---|---:|"])
        for i,n in t["inputs"].items():
            source=_vendor_input_source(t.get("forecast"),i)
            source_text=(
                f"NPC: {clean(source.get('merchant','recorded vendor'))} "
                "(verify price/stock in game)"
                if source else "Auction house"
            )
            if not is_craft:
                lines.append(f"| {t.get('input_names',{}).get(i,i)} | {n*t['batches']} | "
                             f"{source_text} | {coins(t['input_prices'][i])} |")
            elif source:
                lines.append(f"Model input source for {clean(t.get('input_names',{}).get(i,i))} · {source_text}.")
        f=t["forecast"]
        craft_lag=f.get("craft_purchase_to_post_lag_hours",0)
        if craft_lag:
            lag_label=f"{craft_lag:.2f}h" if isinstance(craft_lag,float) else f"{craft_lag}h"
            timing_bits=[]
            if f.get("craft_first_post_lag_hours") is not None and f.get("craft_final_post_lag_hours") is not None:
                timing_bits.append(
                    f"first ~{float(f['craft_first_post_lag_hours']):.2f}h, "
                    f"final ~{float(f['craft_final_post_lag_hours']):.2f}h"
                )
            if f.get("craft_cast_time_seconds") is not None:
                timing_bits.append(f"{float(f['craft_cast_time_seconds']):g}s/cast")
            extra=f" ({'; '.join(timing_bits)})" if timing_bits else ""
            lines.extend([
                "",
                f"Craft forecast uses a {lag_label} quantity-weighted purchase-to-post lag{extra} on the "
                "hourly tape. The 24-hour clock starts when materials are funded. "
                "Recheck the output book before crafting any committed materials "
                "and use the owned-stock review for the actual post.",
            ])
        release_h=t.get("expected_cash_release_hours",f.get("expected_cash_release_hours"))
        pnl_per_ch=t.get("robust_pnl_per_copper_hour",f.get("robust_pnl_per_copper_hour"))
        if (isinstance(release_h,(int,float)) and not isinstance(release_h,bool)
                and math.isfinite(float(release_h)) and float(release_h)>0):
            rate_text=(
                f"; modeled robust net P&L per locked copper-hour **{float(pnl_per_ch):.6f}**"
                if isinstance(pnl_per_ch,(int,float)) and not isinstance(pnl_per_ch,bool)
                and math.isfinite(float(pnl_per_ch)) else ""
            )
            lines.extend([
                "",
                f"Ex-ante spendable cash-release estimate **{float(release_h):.2f}h** "
                f"(including sell time, settlement, and conservative unsold-carry delay){rate_text}.",
            ])
        flow=_microstructure_fields(f)
        if flow:
            regime=flow["flow_regime"].replace("_"," ")
            if flow["opening_queue_units"]==0:
                priority=("The strict undercut starts ahead of the current book; the "
                          f"{flow['queue_multiple']:.2g}× competition factor applies only to units priced at or below our ask.")
                if f.get("pricing_rule")=="relative_discount":
                    priority+=(" The deeper discount was selected for later-undercut survival and "
                               "price-compatible flow, not for a better initial queue rank.")
                elif f.get("pricing_rule")=="confirmed_trade_anchor":
                    priority+=(
                        " The fixed copper target is the highest price with "
                        f"confirmed executions on at least "
                        f"{f.get('absolute_confirmed_price_support_required_days',0)} "
                        "independent prior days; it does not scale with an "
                        "unsupported opening-ask spike."
                    )
            elif flow["opening_queue_units"] is not None:
                priority=(f"The price-aware opening queue contains {flow['opening_queue_units']} units after the "
                          f"{flow['queue_multiple']:.2g}× competition factor.")
            else:
                priority=f"The modeled same-price competition factor is {flow['queue_multiple']:.2g}×."
            lines.extend(["",f"Order-book flow regime **{regime}** (an anonymous aggregate-behavior proxy, not a trader identity): "
                          f"the forecast retains {flow['capacity_retention']:.0%} of evidenced capacity. {priority}"])
        if "market_sell_rate_7d" in f:
            lines.extend(["",f"Profiteer estimates {f['market_sell_rate_7d']:.0%} of resolved listings sold "
                          f"and {f['market_units_per_day_7d']:,.0f} units sold per day on this AH over the last week."])
        if isinstance(f.get("ordinary_fdr_q"),(int,float)):
            hypotheses=f.get("ordinary_price_duration_lot_hypotheses",f.get(
                "ordinary_price_duration_trials",f.get(
                    "ordinary_price_duration_hypotheses",f.get(
                        "ordinary_family_hypotheses"
                    )
                )
            ))
            method=f.get("ordinary_family_p_method")
            if (method=="paired_circular_moving_block_max_t"
                    and isinstance(hypotheses,(int,float)) and hypotheses>0):
                selection=(
                    f" The paired circular-block max-statistic covers "
                    f"{int(hypotheses)} pre-compression production states "
                    f"({int(f.get('ordinary_family_max_t_effective_states',hypotheses))} "
                    "exactly distinct statistics) with "
                    f"{int(f.get('ordinary_family_max_t_resamples',0)):,} "
                    f"deterministic resamples and block length "
                    f"{int(f.get('ordinary_family_max_t_block_length',0))}."
                )
            elif (method=="bonferroni_fail_closed"
                    and isinstance(hypotheses,(int,float)) and hypotheses>0):
                selection=(
                    f" The family correction covers {int(hypotheses)} "
                    "price-duration-lot states with fail-closed Bonferroni "
                    f"because {f.get('ordinary_family_max_t_fallback_reason','evidence was incomplete')}."
                )
            else:
                selection=""
            lines.extend(["",f"Multiple-testing evidence: BY q-value **{f['ordinary_fdr_q']:.3f}**; "
                          f"the sizing alpha weight is **{f.get('ordinary_evidence_weight',0):.3f}**. "
                          "The `1-q` weight is a transparent monotone haircut, not the probability that the trade is profitable."
                          +selection])
        if f.get("lot_size_frontier"):
            quantiles=f.get("output_price_compatible_units_quantiles",{})
            cutoff=f.get("marginal_capacity_cutoff_batches")
            next_row=next((row for row in f["lot_size_frontier"]
                           if row["batches"]==cutoff),None)
            cutoff_method=f.get("marginal_capacity_cutoff_method","next integer lot")
            next_text=(f" The {cutoff_method} changed robust daily P&L by "
                       f"{next_row['marginal_robust_daily_total']:+.2f}c."
                       if next_row is not None else "")
            selected_lot=int(f.get("per_cycle_batch_capacity",0))
            evaluated=int(f.get("frontier_evaluated_batches",len(f["lot_size_frontier"])))
            method=f.get("lot_frontier_evaluation_method","complete integer curve")
            lines.extend(["",f"Impact sizing replayed {evaluated} lots using a {method}. "
                          f"This portfolio mode uses {selected_lot} {'batch' if selected_lot==1 else 'batches'} per posting; "
                          f"stress-compatible daily clear flow was {quantiles.get('p25',0):,.0f} / "
                          f"{quantiles.get('p50',0):,.0f} / {quantiles.get('p75',0):,.0f} units at the "
                          f"25th / 50th / 75th percentiles.{next_text}"])
        if f.get("input_capacity_method"):
            methods=sorted(set(f.get("input_curve_methods",{}).values()))
            method_text=", ".join(methods) or f["input_capacity_method"]
            selected_row=next((row for row in f.get("lot_size_frontier",[])
                               if row["batches"]==f.get("per_cycle_batch_capacity")),{})
            vendor_note=(
                " The NPC curve is a replenishable sourced-cost ceiling, not "
                "auction-book depth; the ticket remains blocked until its "
                "price and stock are checked in game."
                if f.get("vendor_input_sources") else
                f" The curve contains {f.get('input_visible_batch_capacity',0)} visible batches."
            )
            lines.extend(["",f"Entry sourcing used **{method_text}** and consumed its cost basis once across modeled turns."
                          f"{vendor_note} The selected lot prices "
                          f"{f.get('input_daily_batches_priced',0)} batches of daily throughput "
                          f"at an average ingredient cost of {coins(selected_row.get('input_cost_per_batch',t['cost']))} per batch."])
        if f.get("signal")=="isolated undercut":
            lines.extend(["",f"Buy the entire discounted tier only while the next ask is above {price}. "
                          f"A full sale nets {coins(f['cash_profit_if_sold'])}. "
                          f"If it expires, sell the returned lot to a merchant on the next visit. Net P&L would be {coins(f['vendor_exit_pnl'])} including the lost deposit.",
                          "",f"At this daily session hour, {f['prior_price_signals']} earlier price patterns met the same book and trailing trade-price rules. "
                          f"The {t['listing_hours']}-hour fill simulation showed {f['prior_price_signal_wins']} profitable lots "
                          f"and {coins(f['prior_price_signal_net'])} total P&L. This price-pattern check omits historical Profiteer demand filters."])
        elif f.get("signal")=="discounted book prefix":
            level_count=int(f.get("included_price_levels",1))
            lines.extend([
                "",
                f"Buy exactly {t['quantity']} units across {level_count} complete visible "
                f"{'price level' if level_count==1 else 'price levels'}, paying no more than "
                f"{coins(f.get('entry_price_ceiling',t['input_prices'].get(t['item'],0)))} for any unit "
                f"and {coins(f.get('entry_cost',t['cost'])*t['batches'])} in total. "
                f"Proceed only while that exact prefix is still available and the next remaining ask stays above {price}.",
                "",
                f"A full sale nets {coins(f['cash_profit_if_sold']*t['batches'])}. If the listing expires, "
                "keep the unsold units as inventory and relist from the fresh book; this forecast does not assume merchant liquidation. "
                f"The mean no-fill marked P&L is {coins(f.get('mean_no_fill_mark_pnl',0)*t['batches'])}, "
                f"including the lost deposit, and the explicit crash stress is {coins(t.get('stress_pnl',0)*t['batches'])}.",
                "",
                f"At this daily session hour, {f.get('prior_price_signals',0)} earlier price patterns met the same book and trailing trade-price rules. "
                f"The {t['listing_hours']}-hour replay showed {f.get('prior_price_signal_wins',0)} profitable lots "
                f"and {coins(f.get('prior_price_signal_net',0))} total marked P&L. This price-pattern check omits historical Profiteer demand filters."
            ])
        lines.extend(["",f"Execution status **{t.get('execution_status',t['status'])}**.",""])
        lines.extend(f"- {reason[0].upper()}{reason[1:]}" for reason in t["blockers"] if reason)
        if t["blockers"]:
            lines.append("")
    return lines


def write_crowding(study,directory):
    zone=ZoneInfo(study["timezone"])
    def stamp(h):
        return datetime.fromtimestamp(h*HOUR,zone).strftime("%b %d %H:%M %Z")
    def pct(d,k):
        return format(d[k],"+.1%") if k in d else "—"
    summary=study["summary"]
    lines=["# Craft spreads and next-day reagent demand","",
           f"US faction house {study['market']}. Market hour {stamp(study['hour'])}. The study covers {study['recipe_count']} known recipes and "
           f"{summary['dates']} local dates with a qualifying opening.","",
           f"A new event crosses {study['threshold']:.0%} quoted return on the complete material basket after the faction fee. "
           "The opening and preceding hourly snapshots must both contain every leg. The highest-cost eligible trade-good input is chosen at the opening. "
           "Each recipe and reagent may enter once per 32 hours. Simultaneous signals on one reagent use the widest spread.","",
           "## Price and supply after the opening","",
           "| Elapsed | Complete events | Finished ask | Finished units listed | Reagent ask | Whole input basket | Output fell and reagent rose |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for hours,d in summary["horizons"].items():
        lines.append(f"| {hours}h | {d['n']} | {pct(d,'output')} | {pct(d,'supply')} | {pct(d,'input')} | {pct(d,'basket')} | {d['output_down_input_up']:.0%} |")
    lines+=["","The changes above are medians. Listing counts include existing and newly posted goods. The public archive cannot attribute them to particular crafters or addon users."]
    if summary.get("raw_flow_pairs"):
        lines+=["",f"Confirmed raw purchases in the six hours after opening exceeded the preceding six hours in "
                f"{summary['raw_volume_increased']:.0%} of {summary['raw_flow_pairs']} complete comparisons."]
    lines+=["","## Buying the reagent","",
        "The event study buys the reagent at the opening, then posts it for eight hours at the next day's competing ask less one copper, with a 1c floor. "
        "The lot is capped at ten units, available near-ask depth, 1% of listings and 1% of trailing confirmed volume for the sale window. "
        "The model charges the faction fee and lost deposits, models partial fills behind competing depth, and marks unsold stock at hour 32. "
        "The separate funded replay enters during the player's once-daily visit while the original spread is still open.","",
        "| Trigger | Openings | Costed trades | Median net return | Mean net return | Profitable | Matched pairs | Median paired advantage (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    series={float(t):v for t,v in study["sensitivity"].items()};series[study["threshold"]]=summary
    for threshold,d in sorted(series.items()):
        lines.append(f"| {threshold:.0%} | {d['events']} | {d['priced']} | {pct(d,'median_net')} | {pct(d,'mean_net')} | "
                     f"{format(d['positive_fraction'],'.1%') if d.get('priced') else '—'} | {d['paired']} | "
                     f"{format(100*d['median_excess_net'],'+.1f') if d['paired'] else '—'} |")
    if summary.get("paired"):
        lines+=["",f"On {summary['paired']} matched trades spanning {summary['paired_dates']} entry dates, the event median was "
                f"{summary['paired_event_net']:+.1%} and the quiet-entry median was {summary['paired_control_net']:+.1%}. "
                f"The median of the individual differences was {100*summary['median_excess_net']:+.1f} percentage points. "
                "The control buys the same quantity of the same item at the same local hour on an earlier quiet date. "
                "Its entry price relative to the preceding 24-hour median must match within a 1.15 ratio. "
                "Controls can recur and recipes share market days."]
    if "omit_one_date_mean_range" in summary:
        lo,hi=summary["omit_one_date_mean_range"]
        lines+=["",f"Removing each entry date in turn puts the mean net return between {lo:+.1%} and {hi:+.1%} at the main threshold."]
    if summary.get("paired_paths"):
        lines+=["",f"Across {summary['paired_paths']} matched pairs with finished-item observations, the median event-minus-quiet "
                f"difference in the finished ask change was {100*summary['excess_output_24h']:+.1f} percentage points. "
                f"The difference in the growth of listed units was {100*summary['excess_supply_24h']:+.1f} percentage points."]
    lines+=["","| Larger contributor to the opening | Completed 24h comparisons | Median reagent ask change | Median net trade |",
            "|---|---:|---:|---:|"]
    for name,d in study["drivers"].items():
        h=d["horizons"].get("24",{})
        lines.append(f"| {name} | {h.get('n',0)} | {pct(h,'input')} | {pct(d,'median_net')} |")
    lines+=["","## The two observed cases","",
            "These timelines start at the previous local day's highest observed spread. Selecting that peak uses hindsight. "
            "Scheduled portfolio entries use only fresh crossings observed by the session."]
    for ex in study["examples"]:
        ingredients=ex["ingredients"]
        lines+=["",f"### {ex['name']}","",
                "Recipe inputs are "+", ".join(f"{v['qty']} × {v['name']}" for v in ingredients.values())+
                f". The archive has {ex['observed_hours']} complete recipe snapshots that day.","",
                "| Observation | Snapshot hour | Finished ask | Listed units | Craft ROI | "+" | ".join(v["name"] for v in ingredients.values())+" |",
                "|---|---|---:|---:|---:|"+"---:|"*len(ingredients)]
        for p in ex["points"]:
            lines.append(f"| {p['label']} | {stamp(p['hour'])} | {coins(p['ask'])} | {p['listed']:,} | {p['roi']:+.1%} | "
                         +" | ".join(coins(p["inputs"][i]) for i in ingredients)+" |")
        all_events=ex["all_openings"]
        if all_events["priced"]:
            lines+=["",f"Across the full archive, the rule detected {all_events['events']} distinct openings attributed to this recipe. "
                    f"The {all_events['priced']} with modeled reagent trades returned a median {all_events['median_net']:+.1%} after costs."]
    lines+=["","The spread uses contemporaneous direct AH asks and minimum recipe yield. Forever Profiteer can also use vendor purchases, "
            "bulk costs, other price sources and a cap on the sell valuation. The historical rankings displayed to individual players are unobserved. "
            "The archive and today's recipe universe are retrospective. [Market data definitions](https://auctionhouse.tk.gg/data/)","",
            "See [the event-level data](crowding.json) and [the daily portfolio replay](backtest.md).",""]
    publish(directory/"crowding.md","\n".join(lines))
    publish(directory/"crowding.json",json.dumps(study,indent=2,allow_nan=False)+"\n")


def write_upstream(study, directory):
    zone=ZoneInfo(study["timezone"])
    def stamp(h):
        return datetime.fromtimestamp(h*HOUR,zone).strftime("%b %d %H:%M %Z")
    def timing_rows(summary):
        lines=["| Post intermediate | Costed openings | Mean net ROI | Median net ROI | Profitable | Average sold | Matched quiet trades | Median advantage (pp) |",
               "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for delay,label in (("0","During buying visit"),("24","Next daily visit")):
            d=summary["timings"][delay]
            net=[format(d[k],"+.1%") if k in d else "—" for k in ("mean_roi","median_roi")]
            win=[format(d[k],".1%") if k in d else "—" for k in ("profitable","mean_fill")]
            edge=format(d["median_excess"]*100,"+.1f") if d["pairs"] else "—"
            lines.append(" | ".join(["| "+label,str(d["trades"]),*net,*win,str(d["pairs"]),edge+" |"]))
        if summary["both_timings"]:
            lines+=["",f"On the same {summary['both_timings']} openings with both exits observed, waiting until tomorrow changed net return "
                    f"by a median {100*summary['median_delay_advantage']:+.1f} percentage points."]
        for d, label in (("0","immediate"),("24","next-day")):
            t=summary["timings"][d]
            if t["pairs"]:
                lines+=["",f"For {t['pairs']} matched {label} listings, the event median was {t['median_paired_roi']:+.1%} "
                        f"and the quiet median was {t['median_quiet_roi']:+.1%}. The average fraction sold changed "
                        f"by {100*t['mean_fill_difference']:+.1f} percentage points."]
        return lines
    first=stamp(study["first_hour"]) if study["first_hour"] is not None else "unavailable"
    lines=["# Crafting the inputs to a crowded recipe","",
           f"Faction auction house {study['house']}. First observed qualifying opening {first}. Latest market hour {stamp(study['hour'])}.","",
           f"The character knows {study['known_links']} direct links that produce {study['intermediates']} distinct intermediates. "
           f"The downstream trigger is a crossing above {study['threshold']:.0%} return on materials after commission. "
           f"The archive has {study['route_openings']} recipe-link openings. Pooling each intermediate once per 32 hours leaves "
           f"{study['pooled']['openings']} observations before liquidity and completeness filters.","",
           "## Historical results","",*timing_rows(study["pooled"]),"",
           "Both variants buy the upstream recipe's own materials, craft immediately and list the output for eight hours. "
           "The sale price undercuts the competing ask at posting time by one copper, subject to a 1c floor. "
           "The depth-based purchase ceiling, faction commission, competing listings, recorded purchases and forfeited deposits enter the results. "
           "Unsold units are marked at expiry using a discounted exit value capped at cost. The funded replay carries remaining units into later visits.","",
           "Each quiet control makes the same recipe and quantity at the same local hour on an earlier day. "
           "The downstream spread must be at most half the trigger and have had no fresh crossing in the preceding day. "
           "The intermediate's own price-to-material-cost ratio must match within a factor of 1.15. "
           "Controls are selected using entry prices and historical availability. Multiple links can share a market date or quiet control.",""]
    if all(t["trades"] for t in study["pooled"]["timings"].values()):
        now,later=(study["pooled"]["timings"][d]["easy_execution_median"] for d in ("0","24"))
        lines+=["With every raw unit purchased at the cheapest ask and first place in the posting queue, "
                f"median net returns are {now:+.1%} for immediate posting and {later:+.1%} for the next visit. "
                "This sensitivity still needs observed purchases at the posted price.",""]
    positive=study["positive_conversion"]
    lines+=["## When the intermediate already shows a profit","",
            "This subset requires the quoted immediate sale proceeds after commission to exceed the intermediate's own "
            "depth-based material cost before entering either posting rule.","",*timing_rows(positive),""]
    for case in study["cases"]:
        lines+=[f"## {case['parent']} demand for {case['name']}","",
                f"One downstream craft uses {case['parent_units']} × {case['name']}. To produce {case['yield']} × {case['name']}, buy "
                +", ".join(f"{m['units']} × {m['name']}" for m in case["materials"])+".","",
                f"The route has {case['summary']['openings']} separately detected crossings. Its own case history includes openings attributed to another parent in the pooled analysis.","",
                *timing_rows(case["summary"])]
        for key,label in (("latest","Latest snapshot"),("previous_peak","Previous day's highest observed downstream spread")):
            q=case[key]
            if not q:
                continue
            amounts=", ".join(f"{m['name']} at {coins(q['inputs'].get(m['item'],q['inputs'].get(str(m['item']))))}" for m in case["materials"])
            quote_time=datetime.fromtimestamp(q.get("snapshot_ts",q["hour"]*HOUR),zone).strftime("%b %d %H:%M %Z")
            lines+=["",f"**{label}** at {quote_time}. Downstream return {q['downstream_return']:+.1%}. "
                    f"{amounts}. {case['name']} ask {coins(q['intermediate_ask'])}. One batch bought at those asks and sold in full "
                    f"at {coins(q['limit'])} per unit would earn {coins(q['quoted_net_if_sold'])} after commission. "
                    f"The daily signal was classified as {q['trigger_kind']}."]
            if key=="previous_peak" and q["timings"]:
                outcomes=", ".join(f"{'immediate' if d=='0' else 'next-day'} listing {v['roi']:+.1%} net, {v['sold']} units sold"
                                   for d,v in q["timings"].items())
                lines+=[f"The simulated {q['batches']}-batch order used {coins(q['batch_cost'])} per batch ({outcomes}). "
                        "The peak is selected in hindsight. The portfolio uses only spreads observable at each visit."]
            if key=="latest" and "batch_cost" in q:
                lines+=[f"For the {q['batches']}-batch reference lot the purchase ceiling is {coins(q['batch_cost'])} per batch."]
                if "visible_lot_cost" in q:
                    lines+=[f"Visible public asks priced the complete raw lot at {coins(q['visible_lot_cost'])}. "
                            f"Full sale of the resulting units at the displayed limit would net {coins(q['visible_lot_net_if_sold'])} "
                            "after materials and commission. The in-game books determine manual execution eligibility."]
        lines.append("")
    lines+=["The spread is reconstructed from synchronized public asks and minimum recipe yields. Actual addon rankings and personal fills are unobserved. "
            "The model uses today's known, tradable recipes. [Public feed definitions](https://auctionhouse.tk.gg/data/)","",
            "See [the individual openings](upstream.json) and [the funded daily replay](backtest.md).",""]
    publish(directory/"upstream.md","\n".join(lines))
    publish(directory/"upstream.json",json.dumps(study,indent=2,allow_nan=False)+"\n")


def write_report(db,result,directory=None):
    directory=Path(directory or ROOT/"reports")
    directory.mkdir(parents=True,exist_ok=True)
    cfg=result["config"]
    def stamp(ts):
        return datetime.fromtimestamp(ts,ZoneInfo(cfg["timezone"])).strftime("%b %d, %I:%M %p %Z") if ts else "unavailable"
    result["performance"]=nav_performance(db)
    result["ledger"]=ledger_summary(db)
    contract=_craft_execution_contract(result)
    proposals=_craft_proposals(contract)
    contract={**contract,"status":"CHECK_REQUIRED" if proposals else "BLOCKED",
              "tickets":[ticket if ticket.get("ticket_key") in proposals else
                         {**ticket,"status":"BLOCKED","purchases":[]}
                         for ticket in contract["tickets"] if isinstance(ticket,dict)]}
    result["execution_contract"]=contract
    result["plan"]=[_legacy_craft_trade(t,proposals) for t in result["plan"]]
    if result.get("after_mail"):
        scenario=result["after_mail"]
        result["after_mail"]={**scenario,"plan":[_legacy_craft_trade(t,{},conditional=True)
                                                for t in scenario["plan"]]}
    risk,plan=result["risk"],result["plan"]
    execution_plan=[
        t for t in plan if t.get("strategy")!=WORKING_INVENTORY
    ]
    research_buffers=[
        t for t in plan if t.get("strategy")==WORKING_INVENTORY
    ]
    ready=sum(t.get("execution_status")=="READY" for t in execution_plan)
    reach=result["coverage"]
    if ready:
        headline=f"**{ready} trades ready for execution.** The model allocated {len(execution_plan)} trades on the recorded wallet."
    elif proposals:
        headline="**Craft funding requires an execution claim.**"
    elif execution_plan:
        noun="trade" if len(execution_plan)==1 else "trades"
        headline=f"**New funding on hold.** The model sized {len(execution_plan)} conditional {noun}. The required wallet or live price checks are open."
    else:
        headline="**New funding on hold.** The portfolio model allocated zero trades on the recorded wallet."
    title="Continuous auction decision" if cfg.get("execution_mode")=="continuous" else "Daily auction decision"
    lines=[f"# {title}","",
           headline,"",
           f"Market snapshot {stamp(result['feed_ts'])}. Inventory marks {stamp(result['inventory_price_ts'])}. "
           f"Decision generated {stamp(result['ts'])}. Model `{result['model']}`.","",
           f"The model produced a tradable-size P&L forecast for {reach['evaluated_strategies']} of {reach['universe_strategies']} "
           "item and strategy combinations. The universe includes calendar entries outside their trading window. "
           f"{risk['positive_before_portfolio_limits']} cleared the net return hurdle before portfolio constraints. "
           f"{risk['qualified_strategies']} also passed the model's funding, inventory and allocation checks. "
           "Fresh live-book and wallet checks still gate any proposed ticket.",""]
    if result.get("account_revalidation"):
        lines.extend([
            f"Market fit from {stamp(result['market_fit_origin_at'])}. "
            "This report revalidates the current wallet, inventory, and execution checks.",
            "The portfolio comparison publishes separately under the same decision timestamp.",
            "",
        ])
    if "live_checkable_craft_count" in risk:
        lines.extend([
            f"Current checks cover **{risk['live_checkable_craft_count']}** individual craft openings "
            f"with **{coins(risk['live_checkable_craft_quoted_input_copper'])}** in quoted new inputs. "
            "Portfolio funding is modeled. Actual spend is recorded after each confirmed fill.",
            "",
        ])
    lines.extend([
        "For new crafts, use [execution_plan.json](execution_plan.json) to find the current proposal. "
        "Purchase quantities come from a successful `craft-claim` against that report and the current bags. "
        "After the action, capture updated bags and wallet before releasing the claim.","",
    ])
    lines.extend(tickets(execution_plan,stamp,craft_proposals=proposals,report_ts=result["ts"])
                 if execution_plan else [risk.get("reason","No affordable allocation."),""])
    lines.extend(owned_inventory_section(result))
    if research_buffers:
        lines.extend([
            "## Unfunded working-inventory research","",
            "These rows are hypothetical residual-ladder diagnostics, not execution tickets. "
            "They are excluded from executable cash, deployment, turnover, Sharpe, live order aggregation and the trade sheet.","",
        ])
        lines.extend(tickets(research_buffers,stamp))
    floor=result.get("one_silver_floor")
    if floor:
        orders=", ".join(f"{t['quantity']} × {clean(t['name'])}" for t in floor["selected"]) or "zero orders"
        lines.extend([f"With a 1-silver minimum expected profit per ticket, the same wallet and forecasts select {orders}. "
                      f"The active minimum is {cfg['min_profit_gold']*100:.3g} silver.",""])
    shadow=result.get("shadow")
    if shadow:
        lines.extend([f"The research-only flat {shadow['starting_gold']:g}g shadow account froze "
                      f"{len(shadow['plan'])} model ticket(s) and {len(shadow['spread_plan'])} quoted-spread benchmark ticket(s) "
                      "for prospective scoring. These shadow orders never enter the execution sheet.",""])
    lines.extend(diagnostic_net_sharpe_shadow_section(result))
    lines.extend(chronological_jit_input_shadow_section(result))
    lines.extend(vendor_arbitrage_section(result,stamp))
    lines.extend(merchant_resale_section(result,stamp))
    lines.extend(exploration_probe_section(result))
    b=result["balance_sheet"]
    if b:
        lines.extend(["## Recorded capital","",
                      "| Component | Amount | Last observation |","|---|---:|---|",
                      f"| Character cash | {gold(b['cash'])} | {stamp(b['cash_at'])} |",
                      f"| Sale receivables / mailbox | {gold(b['receivables'])} | {stamp(b['receivables_at'])} |",
                      f"| Unsold auctions at listed prices | {gold(b['active_gross'])} | {stamp(b['auction_at'])} |",
                      f"| Locked active-auction deposits (refunded on sale; lost on cancel/expiry) | {gold(b['refundable_deposits'])} | {stamp(b['auction_at'])} |",
                      f"| Auction items at discounted exit marks | {gold(b['auction_mark'])} | Saved quantities |",
                      f"| Other sellable stock | {gold(b['other_inventory_mark'])} | Saved quantities |",
                      f"| Equity used for sizing | {gold(b['risk_equity'])} | Mixed observation times |","",
                      b["receivables_source"]+".",""])
    for p in result["unresolved_postings"]:
        lines.extend([f"**Unresolved posting** — {p['qty']} × {clean(p['name'])} posted after the last owned-auction scan. "
                      "New purchases of this output are blocked pending reconciliation. Its value is uncertain and excluded from the displayed equity.",""])
    scenario=result.get("after_mail")
    if scenario:
        lines.extend(["## After collecting all recorded receivables","",
                      f"Conditional wallet {scenario['hypothetical_cash_gold']:.4f}g. "
                      f"Deployable after reserve {scenario['deployment_budget_gold']:.4f}g.",""])
        lines.extend(tickets(scenario["plan"],stamp) if scenario["plan"] else [scenario["risk"]["reason"],""])
    if result.get("calendar"):
        lines+=["## Calendar strategies","",f"Calendar windows use {cfg['timezone']}. The reference observation is the most recent eligible entry hour. "
                "Each completed night or week contributes one observation per item.","",
                "| Strategy | Entry window now | Reference session | Most completed cycles / minimum | Items tested | Positive paired premiums | After multiple testing | After costs and return hurdle |",
                "|---|---|---|---:|---:|---:|---:|---:|"]
        for rule,d in result["calendar"].items():
            lines.append(f"| {LABELS[rule]} | {'open' if d['active'] else 'closed'} | {stamp(d.get('reference_hour',0)*HOUR)} | "
                         f"{d['max_cycles']} / {d['minimum_cycles']} | {d['tested']} | {d['positive_premiums']} | "
                         f"{d['corrected_signals']} | {d['net_positive']} |")
        for rule,d in result["calendar"].items():
            lines+=["",f"**{LABELS[rule]}.** {SCHEDULE[rule]}"]
            for s in d["screened"]:
                timing=(f" {s['daytime_share']:.0%} of modeled sold units cleared wholly inside the daytime window."
                        if s.get("daytime_share") is not None else "")
                lines.append(f"- {clean(s['name'])} at the reference hour. Buy ceiling {coins(s['cost'])}, sell limit {coins(s['target'])}, "
                             f"modeled sale fraction {s['fraction']:.0%} for {s['lot']} units, expected holding-period P&L {s['trade_pnl']:+.1f}c per unit.{timing}")
        lines+=["","Unfilled inventory, fees, deposits and measured market depth enter the portfolio decision. "
                "The replay compares the combined portfolio, the original strategies and each calendar strategy trading alone.",""]
    study=result.get("crowding_study")
    if study:
        write_crowding(study,directory)
        signals=result["crowding_signals"]
        lines+=["## Craft spreads and reagent demand","",
                f"The recipe spread trigger is {study['threshold']:.0%}. Open signals this session total {len(signals)}. "
                f"The portfolio allocated {sum(t['strategy']==CROWD for t in plan)} reagent-demand purchases. "
                "[Historical outcomes and both case studies](crowding.md)",""]
        proposed_crafts={t["item"] for t in plan if t["strategy"]=="craft"}
        for s in signals:
            flag=" The portfolio also proposes crafting this output during the current spread." if s["output"] in proposed_crafts else ""
            lines.append(f"- {s['name']} from {s['recipe_name']}. Quoted return on materials {s['spread']:.0%}, "
                         f"{s['age_hours']} hours since opening, {s['prior_pairs']} prior matched trades. {s['status'].capitalize()}.{flag}")
        if signals: lines.append("")
    upstream=result.get("upstream_study")
    if upstream:
        write_upstream(upstream,directory)
        lines+=["## Crafting downstream ingredients","",
                f"Active recipe links {len(result['upstream_signals'])}. Upstream crafting tickets allocated "
                f"{sum(t['strategy']==UPSTREAM for t in plan)}. [Historical returns and the Green Iron Boots case](upstream.md)",""]
        for signal in result["upstream_signals"]:
            timings=", ".join(f"{'post now' if d=='0' else 'post tomorrow'} ({v['matched']} matched, {v['status']})"
                              for d,v in signal["timings"].items())
            detail=timings or signal.get("status","")
            lines.append(f"- Craft {signal['name']} for {signal['parent_name']}. Downstream return {signal['trigger_roi']:.0%}, {signal['kind']}. "
                         +detail[:1].upper()+detail[1:]+".")
        if result["upstream_signals"]:
            lines.append("")
        result={**result,"upstream_study":{k:v for k,v in upstream.items() if k!="events"}}
    if any(t["forecast"].get("scheduled_post_hour",0)>t["forecast"].get("entry_hour",0) for t in plan+(scenario or {}).get("plan",[])):
        lines += [f"Record any actual deferred-sale purchase against decision {result['ts']} to track its exit.",""]
    if result.get("scheduled_exits"):
        lines+=["## Confirmed positions awaiting scheduled sales","",
                f"Cash earmarked for upcoming deposits is {coins(result['earmarked_deposits'])}.","",
                "| Item | In bags | Posted | Scheduled 8h listing | Price per unit | Action |","|---|---:|---:|---|---:|---|"]
        for lot in result["scheduled_exits"]:
            hours=result["ts"]//HOUR-lot["post_hour"]
            action="Await sale confirmation" if not lot["held"] else ("Hold in bags" if hours<0 else "Review live book and post" if hours<=2 else "Reprice overdue units at this session")
            limit="Fresh competing ask less 1c (minimum 1c)" if lot["exit_rule"]=="next_ask" else coins(lot["price"])
            lines.append(f"| {clean(lot['name'])} | {lot['held']:g} | {lot['posted']:g} | {stamp(lot['post_hour']*HOUR)} | {limit} | {action} |")
        lines.append("")
    lines.extend(["## Forecasts","",
        "Prices and economic profit are in copper per unit and per recipe batch respectively. "
        "The estimated sale fraction applies to the stated per-cycle lot across earlier market windows. "
        "Post price, tomorrow’s predicted minimum ask, and profit after costs are separate estimates. "
        "Flow regime / retained capacity / opening queue summarizes anonymous aggregate book and trade behavior; a strict undercut starts ahead of higher-priced opening units. It does not identify addon users or individual traders.","",
        "| Item | Method | Ask now | Ask in 24h | Input cost ceiling | Post price / hours | Turns/day | Evidence q / alpha weight | Flow regime / retained capacity / opening queue | Impact capacity | Profiteer sell rate / units per day | Modeled sale fraction / lot | Historical cycles | Net P&L cycle / 24h¹ | Portfolio checks |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---|"])
    ranked=sorted(result["candidates"],key=lambda c:-c["forecast"].get("daily_robust_pnl",c["robust_pnl"])/c["cost"])
    watch=ranked[:8]
    for c in ranked:
        if c["item"]==3860 and c["strategy"]=="craft" and c not in watch:
            watch.append(c)
    for c in watch:
        f=c["forecast"]
        demand=(f"{f['market_sell_rate_7d']:.0%} / {f['market_units_per_day_7d']:,.0f}"
                if "market_sell_rate_7d" in f else "—")
        turns=f.get("capital_turns_per_day",1)
        daily=f.get("daily_robust_pnl",c["robust_pnl"])
        price_rule=_pricing_label(f,c.get("target"))
        post_price=(f"{c['target']} ({price_rule})" if price_rule else str(c["target"]))
        lines.append(f"| {clean(c['name'])} | {f.get('signal',c['strategy'])} | {f['ask']} | {f['next_ask']:.1f} | {c['cost']:.0f} | "
                     f"{post_price} / {c['listing_hours']}h | {turns:.1f} | {_evidence_label(f)} | {_microstructure_label(f)} | {_impact_label(f)} | {demand} | {c['fill_probability']:.0%} / {f['evaluated_lot_units']} | "
                     f"{f['analog_days']} | {c['robust_pnl']:+.1f} / {daily:+.1f} | {', '.join(f['allocation_checks']) or 'eligible'} |")
    adaptive=[]
    for candidate in result["candidates"]:
        forecast=candidate.get("forecast") or {}
        witness=forecast.get(
            "adaptive_price_research_equity_feasible_turnover_witness"
        ) or forecast.get("adaptive_price_research_max_positive_turnover")
        if witness:
            adaptive.append((candidate,witness,forecast))
    if adaptive:
        candidate,witness,forecast=max(
            adaptive,key=lambda row:row[1].get("daily_turnover_copper",0)
        )
        lines.extend([
            "",
            f"Exact adaptive-price research diagnostic: {clean(candidate['name'])} "
            f"at {coins(witness['target'])} supports {coins(witness['daily_turnover_copper'])} "
            f"modeled daily funding throughput with {coins(witness['robust_daily_pnl_copper'])} "
            f"robust P&L across {forecast.get('adaptive_price_research_lot_hypotheses_tested',0):,} "
            "searched price-duration-lot states. It is excluded from production "
            "sizing because applying that post-hoc search to the current sample "
            "would change the family evidence correction; the predeclared grid "
            f"continues to drive funded alpha until prospective {result['model']} evidence matures.",
            "",
        ])
    rolling=[]
    for candidate in result["candidates"]:
        witness=(candidate.get("forecast") or {}).get(
            "rolling_first_ask_research_opening_cycle_witness"
        )
        if witness:
            rolling.append((candidate,witness))
    if rolling:
        candidate,witness=max(
            rolling,key=lambda row:row[1].get("daily_turnover_copper",0)
        )
        research_only=bool((candidate.get("forecast") or {}).get(
            "rolling_first_ask_research_only",False
        ))
        sequential=bool((candidate.get("forecast") or {}).get(
            "rolling_first_ask_sequential_enabled",False
        ))
        lines.extend([
            "",
            ("Research-only hourly rolling-first-ask serial frontier: "
             if research_only else
             "Hourly rolling-first-ask serial frontier: ")
            +f"{clean(candidate['name'])} "
            f"supports a causal daily witness of {coins(witness['daily_turnover_copper'])} "
            f"funding throughput with {coins(witness['robust_daily_pnl_copper'])} "
            "robust modeled P&L. It uses only prior observable hourly asks, "
            "charges cancel/repost deposits, separates item-return from sale-"
            "settlement latency, and does not use same-interval lookahead. "
            +( "Replacement lots consume the cumulative input ladder once and "
               "must be funded by settled prior proceeds. " if sequential else
               "Only the opening lot is credited. ")
            +"This witness is still subject to the "
            "combined static-plus-rolling family correction and allocation "
            "checks. "
            +("It is not fundable under the current high-Sharpe production "
              "configuration." if research_only else ""),
            "",
        ])
    model_ratio=risk.get("daily_model_sharpe")
    ratio_text=f"{model_ratio:.2f}" if model_ratio is not None else "unavailable"
    turnover=risk.get("daily_capital_turnover_fraction",0)
    turnover_gold=risk.get("daily_notional_turnover_gold",0)
    target=risk.get("daily_capital_turnover_target",cfg.get("minimum_daily_equity_turnover",0))
    capacity=risk.get("daily_capital_turnover_capacity",turnover)
    capacity_is_lower_bound=risk.get(
        "daily_capital_turnover_capacity_is_lower_bound",False
    )
    capacity_deployment=risk.get("daily_turnover_capacity_deployment_fraction")
    capacity_alpha=risk.get("daily_turnover_capacity_robust_pnl_gold")
    utilization=risk.get("capital_utilization_fraction",0)
    utilization_target=risk.get("capital_utilization_target",cfg.get("minimum_deployed_equity_fraction",0))
    utilization_capacity=risk.get("capital_utilization_capacity",utilization)
    utilization_capacity_is_lower_bound=risk.get(
        "capital_utilization_capacity_is_lower_bound",False
    )
    deployed=risk.get("deployed_capital_gold",0)
    idle_cash=risk.get("idle_cash_gold",0)
    total_relist_reserve=risk.get("total_relist_reserve_gold",0)
    existing_relist_reserve=risk.get("existing_relist_reserve_gold",0)
    planned_relist_reserve=risk.get("planned_relist_reserve_gold",0)
    planned_reprice_deposit_cash=risk.get(
        "planned_additional_reprice_deposit_cash_gold",0
    )
    planned_operational_reserve=risk.get(
        "planned_operational_reserve_gold",
        planned_relist_reserve+planned_reprice_deposit_cash,
    )
    total_operational_reserve=risk.get(
        "total_operational_reserve_gold",
        total_relist_reserve+planned_reprice_deposit_cash,
    )
    active_relist_reserve=cfg.get("active_book_relist_reserve_gold",existing_relist_reserve)
    staged_relist_reserve=cfg.get("staged_book_relist_reserve_gold",0)
    unresolved_relist_reserve=cfg.get("unresolved_book_relist_reserve_gold",0)
    unlisted_posting_reserve=cfg.get("unlisted_book_posting_reserve_gold",0)
    discretionary_idle=risk.get("discretionary_idle_cash_gold",idle_cash-total_operational_reserve)
    reserve_shortfall=risk.get(
        "operational_reserve_shortfall_gold",
        risk.get("relist_reserve_shortfall_gold",0),
    )
    new_deployed=risk.get("new_deployed_capital_gold",risk.get("cash_required_gold",0))
    new_operating_cash=new_deployed+planned_operational_reserve
    deployment_ratio=risk.get("new_book_deployment_ratio")
    if deployment_ratio is None and new_operating_cash:
        deployment_ratio=new_deployed/new_operating_cash
    whole_book_ratio=risk.get("total_book_operating_deployment_ratio")
    shortfall=risk.get("capital_utilization_shortfall_gold",0)
    joint_attainment=risk.get("mandate_target_attainment",risk.get(
        "joint_target_attainment",risk.get(
        "joint_target_attainment_fraction",risk.get(
            "joint_target_attainment_ratio"
        )
    )))
    sharpe_fallback=risk.get("sharpe_indifference_fallback_active",False)
    maximum_sharpe=risk.get("maximum_modeled_sharpe")
    maximum_sharpe_se=risk.get("maximum_modeled_sharpe_standard_error")
    maximum_sharpe_lower=risk.get(
        "maximum_modeled_sharpe_one_se_lower_bound"
    )
    maximum_sharpe_upper=risk.get(
        "maximum_modeled_sharpe_one_se_upper_bound"
    )
    maximum_sharpe_days=risk.get("maximum_modeled_sharpe_effective_days")
    maximum_sharpe_deployment=risk.get(
        "maximum_sharpe_capital_utilization_fraction"
    )
    maximum_sharpe_turnover=risk.get(
        "maximum_sharpe_daily_capital_turnover_fraction"
    )
    selected_joint=risk.get("sharpe_indifference_selected_joint_attainment")
    selected_sharpe_se=risk.get("selected_modeled_sharpe_standard_error")
    selected_sharpe_lower=risk.get(
        "selected_modeled_sharpe_one_se_lower_bound"
    )
    selected_sharpe_upper=risk.get(
        "selected_modeled_sharpe_one_se_upper_bound"
    )
    selected_sharpe_days=risk.get("selected_modeled_sharpe_effective_days")
    selected_band_selection_adjusted=risk.get(
        "modeled_ratio_band_selection_adjusted",False
    )
    prospective_validated=risk.get("prospective_validated",False)
    lines.extend(["","¹ Continuous candidates show one execution cycle and the modeled 24-hour run-rate after fees, deposits, settlement delay and uncertainty. "
                  "Unrealized inventory gains above input cost receive zero credit.","",
                  "Next-day ask forecasts use price persistence or a move toward the trailing median when earlier forecast errors support it. "
                  "Profiteer estimates the seven-day share of resolved listings that sold and units sold per day for this faction AH. "
                  "The modeled sale fraction uses historical trades at the proposed price, competing depth, lot size and posting duration.","",
                  "## Portfolio risk","",
                  *([f"The allocator reserved **{risk.get('craft_queue_minutes_used',0.):.1f} of "
                     f"{risk['craft_queue_minutes_budget']:.1f} cast minutes** over the planning horizon, "
                     "including modeled repeat lots. Live quote checks can reduce the opening lots.",""]
                    if risk.get("craft_queue_minutes_budget") is not None else []),
                  f"Estimated daily book standard deviation **{risk['total_book_sd_gold']:.3f}g**. "
                  f"Mean modeled loss in the worst 5% of scenarios **{risk['total_book_cvar95_gold']:.3f}g**. "
                  f"Expected incremental P&L after the uncertainty allowance **{risk['robust_expected_new_pnl_gold']:.4f}g**.","",
                  f"Modeled daily mean/SD ratio **{ratio_text}**; this is not realized Sharpe. "
                  f"Decision-time committed capital **{deployed:.3f}g ({utilization:.1%} of equity)** against a "
                  f"{utilization_target:.0%} utilization target. "
                  +("Supported feasible integer-capacity lower bound is "
                    if utilization_capacity_is_lower_bound else
                    "Supported exact grouped-universe integer capacity is ")
                  +f"{utilization_capacity:.1%}; "
                  f"cash on hand after deployment is **{idle_cash:.3f}g** and the target shortfall is **{shortfall:.3f}g**.","",
                  ((f"Selected in-sample analytic mean/SD one-SE band "
                    f"**[{selected_sharpe_lower:.3f}, {selected_sharpe_upper:.3f}]** "
                    f"from **{int(selected_sharpe_days)} paired days**. It is "
                    f"{'selection-adjusted' if selected_band_selection_adjusted else 'not selection-adjusted'} "
                    f"and {'prospectively validated' if prospective_validated else 'not prospectively validated'}; "
                    "its positivity is an allocator guard, not evidence of realized Sharpe.")
                   if all(isinstance(value,(int,float)) and math.isfinite(value)
                          for value in (selected_sharpe_lower,
                                        selected_sharpe_upper,
                                        selected_sharpe_days)) else
                   "No selected in-sample analytic ratio band is available."),"",
                  f"Operational posting-deposit reserve **{total_operational_reserve:.4f}g** "
                  f"({existing_relist_reserve:.4f}g existing book + {planned_relist_reserve:.4f}g proposed next-listing reserve "
                  f"+ {planned_reprice_deposit_cash:.4f}g additional intraday reprice cash). "
                  f"Discretionary idle cash after that reserve is **{discretionary_idle:.3f}g**."
                  + (f" Reserve shortfall is **{reserve_shortfall:.4f}g**." if reserve_shortfall else ""),"",
                  f"Existing-book reserve detail: {active_relist_reserve:.4f}g active auctions "
                  f"(including {unresolved_relist_reserve:.4f}g for post-snapshot deposits) + "
                  f"{staged_relist_reserve:.4f}g tracked staged lots + "
                  f"{unlisted_posting_reserve:.4f}g non-AH inventory awaiting its next post. "
                  f"Initial staged-post earmarks are separate at {cfg.get('staged_initial_posting_earmark_gold',0):.4f}g.","",
                  ((f"For the proposed book, **{deployment_ratio:.1%}** of assigned operating cash is deployed and "
                    f"**{1-deployment_ratio:.1%}** remains liquid for listing and repricing deposits. "
                    "This ratio is derived from the selected auctions' deposits, not fixed as a percentage of NAV.")
                   if deployment_ratio is not None else
                   "No new book is selected, so there is no proposed-book deployment/relist ratio."),"",
                  ((f"Across the existing and proposed book, excluding genuinely idle cash, the operating mix is "
                    f"**{whole_book_ratio:.1%} deployed / {1-whole_book_ratio:.1%} protected liquidity**.")
                   if whole_book_ratio is not None else
                   "There is no funded book from which to calculate an operating deployment mix."),"",
                  "Cancelling does not make the item immediately reusable: the cancelled item must return by mail, and the old deposit is not treated as spendable. "
                  "The reserve guarantees replacement-deposit cash once the item can be posted again; it does not remove that delivery lag.","",
                  f"Gross daily funding turnover **{turnover_gold:.3f}g ({turnover:.1%} of equity)** against a "
                  f"{target:.0%} flow target; "
                  +("the retained feasible turnover-capacity lower bound is "
                    if capacity_is_lower_bound else
                    "the exact grouped-universe turnover capacity is ")
                  +f"{capacity:.1%}. "
                  "Turnover and simultaneous capital utilization are different quantities.","",
                  "| Current exposure | Marked value | Equity fraction | Limit for additions |","|---|---:|---:|---:|"])
    if (isinstance(capacity_deployment,(int,float))
            and math.isfinite(capacity_deployment)
            and isinstance(capacity_alpha,(int,float))
            and math.isfinite(capacity_alpha)):
        lines[-2:-2]=[
            f"The retained turnover-capacity witness deploys {capacity_deployment:.1%} of equity and "
            f"retains **{capacity_alpha:.4f}g/day** of exact pooled-cost robust alpha. "
            +( "It is a feasible lower bound, not a global speed ceiling."
               if capacity_is_lower_bound else
               "It is exact only within the enumerated grouped universe."),""
        ]
    if isinstance(joint_attainment,(int,float)) and math.isfinite(joint_attainment):
        lines[-2:-2]=[
            f"Joint deployment/turnover target attainment **{joint_attainment:.1%}**. "
            "This is the smaller of actual deployment / requested deployment and actual daily turnover / requested turnover; "
            "it is measured against the mandates themselves, not capacity-clipped goals.",""
        ]
    if (sharpe_fallback and risk.get("sharpe_indifference_exact")
            and all(isinstance(value,(int,float)) and math.isfinite(value)
                    for value in (
                        maximum_sharpe,maximum_sharpe_se,maximum_sharpe_lower,
                        maximum_sharpe_upper,maximum_sharpe_days,
                        maximum_sharpe_deployment,
                        maximum_sharpe_turnover,model_ratio,selected_joint,
                        selected_sharpe_se,selected_sharpe_lower,
                        selected_sharpe_upper,selected_sharpe_days,
                    ))):
        lines[-2:-2]=[
            f"Sharpe-first infeasible-mandate selector: exact maximum modeled ratio "
            f"**{maximum_sharpe:.3f}** with in-sample analytic SE **{maximum_sharpe_se:.3f}** "
            f"and non-selection-adjusted one-SE band **[{maximum_sharpe_lower:.3f}, {maximum_sharpe_upper:.3f}]** "
            f"from **{int(maximum_sharpe_days)} real paired days**. Its book deploys "
            f"{maximum_sharpe_deployment:.1%} of equity and turns {maximum_sharpe_turnover:.1%}/day. "
            f"That maximum is an in-sample diagnostic, not the selected book's eligibility benchmark. "
            f"The selected book has ratio **{model_ratio:.3f}**, own in-sample analytic SE "
            f"**{selected_sharpe_se:.3f}**, and own non-selection-adjusted one-SE band "
            f"**[{selected_sharpe_lower:.3f}, {selected_sharpe_upper:.3f}]** from "
            f"**{int(selected_sharpe_days)} real paired days**. It "
            f"deploys {utilization:.1%}, turns {turnover:.1%}/day and reaches "
            f"{selected_joint:.1%} max-min mandate attainment. Eligibility requires "
            "the selected portfolio's own analytic lower band to be positive, "
            "but that guard is not prospective Sharpe validation.",
            f"Selection method: {risk.get('sharpe_indifference_method')}.",""
        ]
    elif sharpe_fallback:
        lines[-2:-2]=[
            "Sharpe-first infeasible-mandate fallback is active, but the exact "
            "compact grouped enumeration was unavailable. No infeasible capacity "
            f"equality was imposed. Method status: {risk.get('sharpe_indifference_method')}.",""
        ]
    if risk.get("working_inventory_research_funding_gold"):
        lines[-2:-2]=[
            f"Research-only working-inventory capacity is **{risk['working_inventory_research_funding_gold']:.3f}g** across "
            f"**{risk.get('working_inventory_research_buffer_count',1)}** hypothetical raw-material buffers. "
            "It is unfunded and excluded from official deployment, cash use, Sharpe, turnover and mandate attainment. "
            f"The slowest median / lower-quartile liquidation estimates are "
            f"{risk['working_inventory_research_liquidation_days_p50']:.1f} / "
            f"{risk['working_inventory_research_liquidation_days_p25']:.1f} days. "
            f"Its separately labeled p50-amortized robust value is "
            f"{risk['working_inventory_research_amortized_robust_pnl_gold']:.4f}g/day. "
            f"Hypothetical raw-material mark CVaR95 is "
            f"{risk['working_inventory_research_daily_mark_cvar95_gold']:.3f}g.",""
        ]
        concentration=risk.get("working_inventory_research_concentration",{})
        if concentration:
            if concentration.get("unavoidable_single_opportunity"):
                note=("Working-inventory concentration is unavoidable at this snapshot: only one "
                      "evidence-weighted, stress-positive residual-ladder frontier qualifies.")
            else:
                note=(f"Largest working-inventory buffer is "
                      f"{concentration.get('largest_buffer_funding_fraction',0):.1%} of buffer funding; "
                      f"{concentration.get('selected_buffers',0)} of "
                      f"{concentration.get('initial_robust_positive_opportunities',0)} initially positive "
                      "frontiers remain selected after sequential shared-depth repricing.")
            lines[-2:-2]=[note,""]
    for e in risk["existing_group_exposures"]:
        lines.append(f"| {e['group']} | {e['gold']:.3f}g | {e['equity_fraction']:.1%} | {e['limit_fraction']:.0%} |")
    lines+=["","## Held inventory","","| Item | Units | Total mark | Oldest observation |","|---|---:|---:|---|"]
    for h in sorted(result["inventory"],key=lambda x:-x["value"]):
        lines.append(f"| {clean(h['name'])} | {h['qty']} | {gold(h['value'])} | {stamp(h['oldest'])} |")
    history=result["history"]
    store=history["stored"]
    alpha=result.get("alpha_evidence",{})
    tsm=history.get("tsm_prior",{})
    alpha_progress=(
        f"({alpha.get('complete_decision_blocks',0)}/"
        f"{alpha.get('required_complete_blocks',21)} complete daily blocks)"
    )
    if alpha.get("passed"):
        alpha_summary=(f"Prospective alpha evidence for `{result['model']}`: **PASS** {alpha_progress}. "
                       "This evidence is monitoring only; wallet, live-book and market-capacity checks still apply.")
    elif alpha.get("execution_risk_policy")=="unvalidated_monitoring":
        proposed=alpha.get("proposed_new_funding_gold",0)
        alpha_summary=(f"Prospective alpha evidence for `{result['model']}`: **NOT YET PASSED** {alpha_progress}. "
                       f"The proposed book uses **{proposed:.4f}g** of operating funding. "
                       "Prospective evidence is reported but does not size or block execution; wallet, live-book and market-capacity checks do.")
    else:
        alpha_summary=(f"Prospective alpha monitoring for `{result['model']}`: **DISABLED** {alpha_progress}. "
                       "It does not size or block execution.")
    lines+=["","## Evidence","",
            alpha_summary,"",
            f"{store['items']} items have {store['versions']:,} archived hourly quote/flow versions. "
            f"{history['items_with_daily_returns']} of {history['relevant_items']} relevant assets have daily returns. "
            f"Latest market-flow retrieval {stamp(store['last_retrieved'])}. Forever AH supplies supplementary price history. "
            "[Auction House market data](https://auctionhouse.tk.gg/data/) · [Forever AH](https://forever-ah.com/api/)","",
            f"TradeSkillMaster point-in-time priors cover {tsm.get('realm_items',0)} realm items and "
            f"{tsm.get('region_items',0)} region items. They are research-only and do not expand house-111 flow capacity. "
            "[TSM public pricing data](https://tradeskillmaster.com/public-data)","",
            "Study the daily portfolio replay, cash and spread-ranking benchmarks, forecast errors and queue sensitivity in [the backtest](backtest.md). "
            "The replay uses reconstructed public market data, point-in-time recipe discovery where retained account snapshots permit it, and a flat opening account.","",
            f"Reconciled personal NAV marks {result['performance']['daily_marks']}. "
            f"Realized strategy daily Sharpe {result['performance']['realized_daily_sharpe'] if result['performance']['realized_daily_sharpe'] is not None else 'unavailable'}.",""]
    personal=result.get("personal_auction_telemetry") or {}
    if personal:
        status=personal.get("status","unavailable")
        lines += [
            "### Personal auction lifecycle telemetry","",
            f"Status **{status}**; {personal.get('events',0)} causally available events, "
            f"{personal.get('identified_lifecycles',0)} identified create-to-terminal lifecycles, "
            f"{personal.get('seller_mail_settlements',0)} seller-mail settlements and "
            f"{personal.get('candidate_repost_sequences',0)} candidate same-item repost sequences. "
            f"Buyer-side capture has {personal.get('buyer_purchase_success_signals',0)} purchase-success signals "
            f"({personal.get('identified_buyer_purchase_signals',0)} item-identified) and "
            f"{personal.get('buyer_mail_arrivals',0)} first-observed buyer invoices.","",
            "This passive evidence is research-only. It does not authorize production or validate repeated capital turns "
            "until enough causally matched post, fill, settlement and repost cycles have accumulated.","",
        ]
    lines.extend(f"- {w}" for w in result["warnings"])
    lines+=["","Keep mailbox, wallet, owned auctions, ingredient depth and output depth current while the executor is running. "
            "Execute only tickets whose live wallet and price checks pass; rerun immediately when capital settles or either book changes.",""]
    publish(directory/"latest.md","\n".join(lines))
    publish(directory/"latest.json",json.dumps(result,indent=2,allow_nan=False)+"\n")
    stream=io.StringIO(newline="")
    fields=["key","strategy","item","name","recipe","batches","quantity","listing_hours","cash_required","relist_reserve","additional_reprice_deposit_cash","operational_reserve","cash_required_with_relist_reserve","target","exit_pricing",
            "pricing_rule","competing_ask_copper","price_ratio_to_competing_ask","price_discount_fraction",
            "expected_pnl","expected_daily_pnl","capital_turns_per_day","post_at_local","holding_days","holding_period_pnl_copper",
            "deposit_budget_copper","flow_regime","microstructure_status","capacity_retention","queue_multiple","opening_queue_units",
            "capacity_method","selected_capacity_batches","price_compatible_units_per_day","marginal_capacity_cutoff_batches","impact_frontier_points",
            "input_capacity_method","input_visible_batch_capacity","input_daily_batch_capacity","input_daily_batches_priced","input_exact_daily_cost_copper",
            "execution_status","status","blockers","craft_purchase_to_post_lag_hours",
            "report_ts","forecast_batches","forecast_quantity","craft_contract_status",
            "owned_output_units","craft_output_units","unfilled_target_output_units","net_purchase_units",
            "craft_first_post_lag_hours","craft_weighted_post_lag_hours","craft_final_post_lag_hours",
            "craft_cast_time_seconds","expected_cash_release_hours","locked_copper_hours",
            "robust_pnl_per_copper_hour"]
    writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
    writer.writeheader()
    for trade in execution_plan:
        f=trade["forecast"]
        flow=_microstructure_fields(f) or {}
        pricing=_pricing_fields(f,trade.get("target"))
        is_craft=trade.get("strategy") in {"craft",UPSTREAM}
        proposal=proposals.get(trade.get("key")) if is_craft else None
        legacy={"batches":None,"quantity":None} if is_craft else {}
        if proposal and proposal["item"]!=trade.get("item"):
            proposal=None
        if f.get("scheduled_post_hour",0)>f.get("entry_hour",0):
            post=stamp(f["scheduled_post_hour"]*HOUR)
        elif f.get("craft_purchase_to_post_lag_hours",0)>0:
            post="Refresh after craft and check owned-stock review"
        else:
            post="During buying visit"
        writer.writerow({**trade,**legacy,"post_at_local":post,"exit_pricing":f.get("exit_rule","fixed"),"holding_days":f.get("holding_days",1),
                         "report_ts":result["ts"],
                         "forecast_batches":trade.get("batches"),
                         "forecast_quantity":trade.get("quantity"),
                         "craft_contract_status":proposal["status"] if proposal else "BLOCKED" if is_craft else None,
                         "owned_output_units":proposal["owned_output_units"] if proposal else None,
                         "craft_output_units":proposal["craft_output_units"] if proposal else None,
                         "unfilled_target_output_units":proposal.get("unfilled_target_output_units",0) if proposal else None,
                         "net_purchase_units":sum(row["quantity"] for row in proposal["purchases"]) if proposal else None,
                         "pricing_rule":pricing["pricing_rule"],
                         "competing_ask_copper":pricing["competing_ask"],
                         "price_ratio_to_competing_ask":pricing["price_ratio"],
                         "price_discount_fraction":pricing["price_discount"],
                         "holding_period_pnl_copper":f.get("trade_robust_pnl",trade["robust_pnl"])*trade["batches"],
                         "deposit_budget_copper":trade["deposit"]*trade["batches"],
                         "capacity_method":f.get("output_capacity_method",f.get("capacity_method")),
                         "selected_capacity_batches":f.get("per_cycle_batch_capacity",trade.get("max_batches")),
                         "price_compatible_units_per_day":f.get("output_price_compatible_units_per_day"),
                         "marginal_capacity_cutoff_batches":f.get("marginal_capacity_cutoff_batches"),
                         "impact_frontier_points":len(f.get("lot_size_frontier",f.get("output_impact_frontier",[]))),
                         "input_capacity_method":f.get("input_capacity_method"),
                         "input_visible_batch_capacity":f.get("input_visible_batch_capacity"),
                         "input_daily_batch_capacity":f.get("input_daily_batch_capacity"),
                         "input_daily_batches_priced":f.get("input_daily_batches_priced"),
                         "input_exact_daily_cost_copper":f.get("input_exact_daily_cost"),
                         "craft_purchase_to_post_lag_hours":f.get("craft_purchase_to_post_lag_hours"),
                         "craft_first_post_lag_hours":f.get("craft_first_post_lag_hours"),
                         "craft_weighted_post_lag_hours":f.get("craft_weighted_post_lag_hours"),
                         "craft_final_post_lag_hours":f.get("craft_final_post_lag_hours"),
                         "craft_cast_time_seconds":f.get("craft_cast_time_seconds"),
                         "expected_cash_release_hours":trade.get(
                             "expected_cash_release_hours",f.get("expected_cash_release_hours")
                         ),
                         "locked_copper_hours":trade.get(
                             "locked_copper_hours",f.get("state_locked_copper_hours")
                         ),
                         "robust_pnl_per_copper_hour":trade.get(
                             "robust_pnl_per_copper_hour",f.get("robust_pnl_per_copper_hour")
                         ),
                         **flow})
    publish(directory/"trade_sheet.csv",stream.getvalue())
    # Replenishable NPC-to-AH resale remains a residual-cash research sleeve.
    # Its diagnostics are intentionally separate from the production sheet.
    publish(directory/"npc_merchant_resale_research.csv",merchant_resale_csv(result))
    # Exploration experiments have a deliberately separate sheet.  Never add
    # these rows to `execution_plan` or the production trade sheet above.
    publish(directory/"exploration_probes.csv",exploration_probe_csv(result))
    vendor_stream=io.StringIO(newline="")
    vendor_fields=[
        "strategy","item","name","kind","auction_id","book_ts","observed_at",
        "unit_price_copper","quantity","vendor_price_copper","purchase_cost_copper",
        "vendor_proceeds_copper","gross_profit_copper","ah_fee_copper",
        "deposit_copper","execution_status","blockers",
    ]
    vendor_writer=csv.DictWriter(
        vendor_stream,fieldnames=vendor_fields,extrasaction="ignore"
    )
    vendor_writer.writeheader()
    vendor=(result.get("vendor_arbitrage") or {}).get(
        "live_execution_checklist",{}
    )
    vendor_status=vendor.get("execution_status","BLOCKED")
    vendor_blockers="; ".join(vendor.get("blockers",[]))
    for tier in vendor.get("sequence",{}).get("selected_tiers",[]):
        vendor_writer.writerow({
            **tier,"strategy":"vendor_arbitrage",
            "execution_status":vendor_status,"blockers":vendor_blockers,
        })
    publish(directory/"vendor_arbitrage_checklist.csv",vendor_stream.getvalue())
    # Public aggregate rows are data-collection leads only.  They are kept in
    # their own non-executable queue and never enter the live checklist above.
    publish(
        directory/"vendor_arbitrage_public_scan_queue.csv",
        vendor_arbitrage_public_scan_csv(result),
    )
    # The target bridge keeps verified live actions and public-only aggregate
    # diagnostics in one auditable export with explicit classification fields.
    # Public rows remain NON_EXECUTABLE and are never copied to production.
    publish(
        directory/"vendor_arbitrage_turnover_target.csv",
        vendor_arbitrage_turnover_target_csv(result),
    )
    data=jdump(result)
    with db:
        db.execute("INSERT OR REPLACE INTO reports VALUES (?,?,?)",(result["ts"],hashlib.sha256(data.encode()).hexdigest(),data))
        db.execute("DELETE FROM account_only_report_vintages WHERE ts=?", (result["ts"],))
        if result.get("account_revalidation"):
            db.execute("INSERT INTO account_only_report_vintages VALUES (?,?)",
                       (result["ts"],result["market_fit_origin_at"]))
    vendor_carry=(result.get("vendor_arbitrage") or {}).get("craft_to_vendor_carry")
    if vendor_carry is not None and isinstance(contract, dict):
        contract = {**contract, "vendor_carry": vendor_carry}
    publish(directory/"execution_plan.json",json.dumps(contract,indent=2,allow_nan=False)+"\n")
    return directory/"latest.md"
