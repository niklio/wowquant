"""Execution-isolated one-lot experiments for known-craft liquidity blind spots.

This module deliberately does not create :class:`~wowquant.model.Candidate`
objects or production trades.  It identifies known outputs for which the
public, point-in-time recipe spread is positive and Profiteer reports demand,
but every complete conservative daily window contains zero confirmed
(``sure``) purchases.  Such rows are questions worth testing, not alpha.

The public frontier is only a research nomination.  A nomination can become a
manual experiment only after the addon's complete input and output books,
wallet, inventory, and ordinary production book are checked again.  The live
frontier then reprices one exact recipe lot and constrains its guaranteed
expiry-and-vendor-salvage downside to the selected production book's robust
one-day alpha.  No NAV percentage is used as an information-risk budget.
"""
from __future__ import annotations

from collections import Counter
import json
import math

from .forecasts import craft_input_curve, curve_average_price, unit_deposit
from .information_priority import known_probe_information_metrics
from .model import book_cost, depth_book


PROBE_STRATEGY = "exploration_probe"
PROBE_DURATION_HOURS = 24
EXCLUDED_FROM_PRODUCTION = (
    "production forecast family and FDR",
    "portfolio allocator",
    "official alpha, Sharpe, deployment, and turnover metrics",
    "production plan and trade_sheet.csv",
)


def _copper_ceil(value):
    """Conservative integer cash charge for a numeric copper amount."""
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0):
        return None
    return int(math.ceil(value-1e-12))


def _salvage_floor(value):
    """Never overstate the copper guaranteed by an NPC exit."""
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0):
        return 0
    return int(math.floor(value+1e-12))


def _risk_budget_copper(production_risk):
    """One-day information-loss budget backed by robust production alpha."""
    raw=(production_risk or {}).get("robust_expected_new_pnl_gold", 0)
    if (isinstance(raw, bool) or not isinstance(raw, (int, float))
            or not math.isfinite(raw)):
        return 0
    return max(0, int(math.floor(float(raw)*10_000+1e-9)))


def _information_value(row):
    """Predeclared demand-weighted funding throughput, not expected P&L.

    Profiteer's units/day is an inferred faction-wide demand statistic rather
    than confirmed house flow.  Weighting one-lot funding throughput by its
    reported sale rate ranks where a personal one-lot outcome is most useful;
    it never becomes capacity or an alpha estimate.
    """
    return (float(row["profiteer_sell_rate"])
            *float(row["profiteer_inferred_lots_per_day"])
            *int(row["funding_required_copper"]))


def _stable_key(row):
    return (int(row["item"]), str(row.get("recipe") or ""))


def select_information_knapsack(rows, budget_copper,
                                loss_key="guaranteed_downside_copper"):
    """Exact deterministic 0/1 frontier under a copper downside budget.

    The objective is the predeclared information-priority score.  It is not
    profit, capacity, or a forecast.  At an objective tie, the smaller total
    guaranteed loss wins, followed by the stable item/recipe ordering.
    """
    if type(budget_copper) is not int or budget_copper < 0:
        raise ValueError("Information-risk budget must be nonnegative copper")
    ordered=sorted(rows,key=_stable_key)
    for row in ordered:
        loss=row.get(loss_key)
        value=row.get("information_priority_score")
        if (type(loss) is not int or loss < 0
                or isinstance(value,bool) or not isinstance(value,(int,float))
                or not math.isfinite(value) or value < 0):
            raise ValueError("Invalid information-frontier row")

    # used_loss -> (objective, tuple(row indexes)).  Keeping the best state at
    # every exact copper loss is sufficient for a one-dimensional 0/1 problem.
    states={0:(0.0,())}
    for index,row in enumerate(ordered):
        loss=int(row[loss_key])
        value=float(row["information_priority_score"])
        updated=dict(states)
        for used,(score,chosen) in states.items():
            new_used=used+loss
            if new_used>budget_copper:
                continue
            proposal=(score+value,chosen+(index,))
            existing=updated.get(new_used)
            if (existing is None or proposal[0]>existing[0]+1e-9
                    or (abs(proposal[0]-existing[0])<=1e-9
                        and proposal[1]<existing[1])):
                updated[new_used]=proposal
        states=updated

    best_loss=0
    best_score,best_chosen=states[0]
    for used,(score,chosen) in states.items():
        if (score>best_score+1e-9
                or (abs(score-best_score)<=1e-9 and used<best_loss)
                or (abs(score-best_score)<=1e-9 and used==best_loss
                    and chosen<best_chosen)):
            best_loss,best_score,best_chosen=used,score,chosen
    selected={_stable_key(ordered[index]) for index in best_chosen}
    return selected,{
        "method":"exact 0/1 information knapsack",
        "objective":"Profiteer sale-rate-weighted inferred one-lot funding throughput",
        "objective_is_alpha":False,
        "budget_copper":budget_copper,
        "selected_guaranteed_downside_copper":best_loss,
        "selected_information_priority_score":best_score,
    }


def _collapse_recipes_by_output(rows):
    """Use at most one minimal recipe lot for each output-liquidity question."""
    grouped={}
    for row in rows:
        item=int(row["item"])
        current=grouped.get(item)
        rank=(int(row["guaranteed_downside_copper"]),
              int(row["funding_required_copper"]),
              -int(row["full_sale_net_gain_copper"]),
              str(row.get("recipe") or ""))
        if current is None or rank<current[0]:
            grouped[item]=(rank,row)
    return [grouped[item][1] for item in sorted(grouped)]


def public_probe_candidates(session):
    """Return causal public nominations; never execution-authorized rows."""
    cfg=session.cfg
    decision_time=session.decision_time
    rows=[]
    for spec in session.specs:
        if spec.key is None or spec.strategy!="craft":
            continue
        q=session.tape.get(spec.item,session.hour)
        asof=decision_time or (q.ts if q else None)
        if (not q or q.ask<=0 or q.depth<=0 or asof is None
                or asof<spec.first_seen):
            continue
        windows=session.past_windows(spec.item)
        if (len(windows)<cfg.get("forecast_min_days",5)
                or any(float(confirmed)>0 for _,confirmed in windows)):
            continue
        sales=session.market_sales(spec.item)
        if not sales:
            continue
        sell_rate,units_per_day=map(float,sales)
        inferred_lots=units_per_day/spec.output if spec.output else 0
        minimum_lots=float(cfg.get(
            "exploration_probe_min_inferred_lots_per_day",1
        ))
        if sell_rate<=0 or inferred_lots<minimum_lots:
            continue

        ingredient_rows=[]
        cost=0
        valid=True
        for item,units in sorted(spec.inputs.items()):
            observed=session.tape.get(item,session.hour)
            curve=craft_input_curve(
                session.tape,item,observed,asof,cfg,spec.strategy
            )
            if (not curve or (curve.get("source_kind")!="npc_vendor"
                              and (not observed or observed.ts!=q.ts))):
                valid=False
                break
            priced=curve_average_price(curve,int(units))
            if not priced:
                valid=False
                break
            average,total=priced
            charge=_copper_ceil(total)
            if charge is None:
                valid=False
                break
            cost+=charge
            ingredient_rows.append({
                "item":int(item),"quantity":int(units),
                "modeled_average_copper":int(average),
                "modeled_total_copper":charge,
                "public_curve_method":curve["method"],
                "public_source_kind":curve.get("source_kind","auction_house"),
            })
        if not valid:
            continue

        target=max(1,int(math.floor(q.ask))-1)
        receipt=math.floor(spec.output*target*(1-cfg["faction_cut"]))
        gain=receipt-cost
        if gain<=0:
            continue
        info=session.infos.get(spec.item,{})
        vendor=_salvage_floor(info.get("vendor",0) or 0)
        deposit=unit_deposit(vendor,PROBE_DURATION_HOURS,cfg)*spec.output
        salvage=vendor*spec.output
        funding=cost+deposit
        downside=max(0,funding-salvage)
        row={
            "strategy":PROBE_STRATEGY,
            "research_only":True,
            "alpha_claim":False,
            "item":int(spec.item),
            "name":info.get("name",str(spec.item)),
            "recipe":str(spec.key),
            "cluster":spec.cluster,
            "batches":1,
            "output_quantity":int(spec.output),
            "listing_hours":PROBE_DURATION_HOURS,
            "ingredients":ingredient_rows,
            "modeled_competing_ask_copper":int(math.floor(q.ask)),
            "modeled_target_copper":target,
            "input_cost_copper":cost,
            "fee_net_full_sale_receipt_copper":receipt,
            "full_sale_net_gain_copper":gain,
            "posting_deposit_copper":deposit,
            "npc_salvage_copper":salvage,
            "funding_required_copper":funding,
            "guaranteed_downside_copper":downside,
            "guaranteed_downside_definition":(
                "exact one-lot input cost + lost 24h deposit - NPC output salvage"
            ),
            "complete_confirmed_days":len(windows),
            "confirmed_sure_units":sum(float(value) for _,value in windows),
            "profiteer_sell_rate":sell_rate,
            "profiteer_units_per_day":units_per_day,
            "profiteer_inferred_lots_per_day":inferred_lots,
            "profiteer_is_capacity":False,
            "evidence_question":(
                "Can one personally posted minimal recipe lot fill and settle?"
            ),
        }
        row["information_priority_score"]=_information_value(row)
        marginal=known_probe_information_metrics(row)
        if marginal is not None:
            row.update(marginal)
        rows.append(row)
    return rows


def _output_exposure(item, holdings, production_plan, unresolved_outputs,
                     scheduled_outputs):
    reasons=[]
    if any(int(row.get("item",-1))==item and float(row.get("qty",0) or 0)>0
           for row in holdings or []):
        reasons.append("same output is already held or posted")
    if any(int(row.get("item",-1))==item for row in production_plan or []):
        reasons.append("same output is in the selected production book")
    unresolved=set()
    source=unresolved_outputs or ()
    if isinstance(source,dict):
        source=source.keys()
    for value in source:
        if isinstance(value,dict):
            value=value.get("item")
        try:
            unresolved.add(int(value))
        except (TypeError,ValueError):
            pass
    if item in unresolved:
        reasons.append("same output has unresolved posting activity")
    if any(int(row.get("item",-1))==item for row in scheduled_outputs or []):
        reasons.append("same output has a scheduled position")
    return reasons


def _live_reprice(db,cfg,row,now):
    """Reprice exactly one lot from fresh complete addon books."""
    priced={**row}
    blockers=[]
    output_book=depth_book(db,cfg,row["item"],now)
    raw_tiers=(output_book or {}).get("tiers") or {}
    output_tiers=(raw_tiers.values() if isinstance(raw_tiers,dict)
                  else raw_tiers if isinstance(raw_tiers,list) else [])
    own_output_units=sum(
        max(0,int(tier.get("own",0) or 0))
        for tier in output_tiers if isinstance(tier,dict)
    )
    output_quote=book_cost(output_book,1) if output_book else None
    if not output_quote:
        blockers.append("refresh the addon's complete output order book")
    inputs=[]
    cost=0
    for ingredient in row["ingredients"]:
        item=int(ingredient["item"])
        quantity=int(ingredient["quantity"])
        book=depth_book(db,cfg,item,now)
        quote=book_cost(book,quantity) if book else None
        detail={**ingredient,"live_book_complete":bool(quote)}
        if not quote:
            blockers.append(
                f"refresh the addon's complete input order book for item {item}"
            )
        else:
            total,worst=quote
            charge=_copper_ceil(total)
            if charge is None:
                blockers.append(f"invalid live input book for item {item}")
            else:
                cost+=charge
                detail.update(
                    live_total_copper=charge,
                    live_worst_unit_price_copper=int(math.ceil(worst)),
                )
        inputs.append(detail)
    priced["ingredients"]=inputs
    priced["live_books_exact"]=not blockers
    if blockers:
        priced["live_blockers"]=blockers
        return priced

    ask=int(math.floor(output_quote[1]))
    target=max(1,ask-1)
    quantity=int(row["output_quantity"])
    receipt=math.floor(quantity*target*(1-cfg["faction_cut"]))
    gain=receipt-cost
    deposit=int(row["posting_deposit_copper"])
    salvage=int(row["npc_salvage_copper"])
    funding=cost+deposit
    downside=max(0,funding-salvage)
    priced.update(
        live_competing_ask_copper=ask,
        live_target_copper=target,
        input_cost_copper=cost,
        fee_net_full_sale_receipt_copper=receipt,
        full_sale_net_gain_copper=gain,
        funding_required_copper=funding,
        guaranteed_downside_copper=downside,
        live_blockers=[],
    )
    priced["information_priority_score"]=_information_value(priced)
    if own_output_units:
        priced["live_blockers"].append(
            "same output already appears in the fresh addon order book"
        )
    if gain<=0:
        priced["live_blockers"].append(
            "fresh fee-net full-sale economics are not positive"
        )
    return priced


def probe_lifecycle_evidence(db,cfg,item,asof):
    """Expose a bounded same-item evidence window without claiming a match.

    The execution log currently has no auction ID, so even a later same-item,
    same-price owned-auction event could belong to unrelated inventory.  Keep
    those rows as explicitly ambiguous candidates until a future action schema
    records the auction ID; never count them as matched fill evidence.
    """
    actions=list(db.execute(
        """SELECT ts,report_ts,side,qty,unit_price,fee,deposit,note
           FROM executions WHERE strategy=? AND item=? AND ts<=? ORDER BY ts,id""",
        (PROBE_STRATEGY,int(item),int(asof)),
    ))
    if not actions:
        return {
            "status":"no_logged_probe_execution",
            "logged_actions":0,
            "personal_lifecycle_events":0,
            "validation_authorized":False,
            "note":(
                "Log any manual experiment with --strategy exploration_probe "
                "and the probe report timestamp before using later evidence."
            ),
        }
    identified=[row for row in actions
                if type(row["report_ts"]) is int
                and 0<int(row["report_ts"])<=int(row["ts"])]
    if not identified:
        return {
            "status":"unmatched_actions_missing_report_timestamp",
            "logged_actions":len(actions),
            "personal_lifecycle_events":0,
            "candidate_personal_lifecycle_events":0,
            "validation_authorized":False,
            "note":(
                "Probe actions without --report-ts cannot be causally scoped "
                "to one nominated experiment."
            ),
        }
    report_ts=max(int(row["report_ts"]) for row in identified)
    cohort=[row for row in identified if int(row["report_ts"])==report_ts]
    posts=[row for row in cohort
           if row["side"]=="post" and float(row["qty"] or 0)>0]
    if not posts:
        return {
            "status":"awaiting_logged_probe_post",
            "report_timestamps":[report_ts],
            "logged_actions":len(cohort),
            "personal_lifecycle_events":0,
            "candidate_personal_lifecycle_events":0,
            "validation_authorized":False,
            "note":(
                "Only a logged post starts the bounded owned-auction evidence window."
            ),
        }
    start=min(int(row["ts"]) for row in posts)
    window_seconds=float(cfg.get(
        "exploration_probe_evidence_window_hours",48
    ))*3600
    end=min(int(asof),int(math.floor(start+window_seconds)))
    identity=cfg["character"].split("-",1)
    character=identity[0]
    realm=identity[1] if len(identity)>1 and identity[1]!="?" else None
    clause=" AND realm=?" if realm else ""
    params=[character,cfg["house"]]
    if realm:
        params.append(realm)
    params.extend([int(item),start,end,int(asof)])
    events=list(db.execute(
        """SELECT event_ts,observed_at,kind,auction_id,quantity,unit_price,payload
           FROM personal_auction_events
           WHERE character=? AND house=?"""+clause+""" AND item=?
             AND event_ts>=? AND event_ts<=? AND observed_at<=?
           ORDER BY event_ts,seq,observed_at""",
        params,
    ))
    counts=Counter(row["kind"] for row in events)
    candidate_terminal=sum(counts[k] for k in (
        "sold_status","disappeared","disappeared_after_cancel"
    ))
    candidate_decreased=0
    for event in events:
        if event["kind"]=="quantity_decrease":
            candidate_decreased+=int(
                json.loads(event["payload"]).get("units",0) or 0
            )
    return {
        "status":(
            "ambiguous_same_item_events" if events else
            "collecting_bounded_window"
        ),
        "first_logged_action_at":start,
        "evidence_window_ends_at":end,
        "report_timestamps":[report_ts],
        "logged_actions":len(cohort),
        "logged_sides":dict(sorted(Counter(
            row["side"] for row in cohort
        ).items())),
        "posted_units":sum(float(row["qty"]) for row in posts),
        "personal_lifecycle_events":0,
        "matched_lifecycle_events":0,
        "quantity_decrease_units":0,
        "terminal_signals":0,
        "candidate_personal_lifecycle_events":len(events),
        "candidate_event_counts":dict(sorted(counts.items())),
        "candidate_quantity_decrease_units":candidate_decreased,
        "candidate_terminal_signals":candidate_terminal,
        "matching_status":"ambiguous_without_logged_auction_id",
        "validation_authorized":False,
        "note":(
            "Events are bounded to the latest report/post window but remain "
            "unmatched because execution actions do not record auction IDs."
        ),
    }


def exploration_frontier(session, production_risk, *, db=None, now=None,
                         balance_checks=(), wallet_cash_copper=None,
                         holdings=(), production_plan=(),
                         unresolved_outputs=(), scheduled_outputs=()):
    """Build the isolated public and, when possible, exact live frontiers."""
    budget=_risk_budget_copper(production_risk)
    all_public=public_probe_candidates(session)
    public=_collapse_recipes_by_output(all_public)
    for row in public:
        row["information_priority_score"]=_information_value(row)
    public_selected,public_knapsack=select_information_knapsack(public,budget)
    public_rows=[]
    for source in public:
        row={**source}
        row["selected_public_research_frontier"]=_stable_key(row) in public_selected
        row["execution_status"]="BLOCKED"
        row["blockers"]=[
            "public nomination only; exact fresh addon books and wallet not yet checked"
        ]
        public_rows.append(row)

    result={
        "strategy":PROBE_STRATEGY,
        "research_only":True,
        "experiments_not_alpha_claims":True,
        "production_authorized":False,
        "excluded_from_production":list(EXCLUDED_FROM_PRODUCTION),
        "budget_source":(
            "selected production book robust expected new P&L over its 24h horizon"
        ),
        "information_risk_budget_copper":budget,
        "information_risk_budget_gold":budget/10_000,
        "known_recipe_candidates":len(all_public),
        "unique_output_candidates":len(public),
        "public_frontier":public_rows,
        "public_frontier_summary":public_knapsack,
        "live_frontier":[],
        "live_frontier_summary":{
            "status":"not_checked",
            "selected":0,
            "selected_guaranteed_downside_copper":0,
            "selected_funding_copper":0,
        },
        "note":(
            "These are one-lot information experiments for a confirmed-flow "
            "blind spot. Profiteer demand ranks questions; it is not deployment "
            "capacity, personal fill evidence, or forecast alpha."
        ),
    }
    if db is None or now is None:
        return result

    repriced=[]
    for public_row in all_public:
        row=_live_reprice(db,session.cfg,public_row,int(now))
        marginal=known_probe_information_metrics(row)
        if marginal is not None:
            row.update(marginal)
        row["live_blockers"].extend(_output_exposure(
            int(row["item"]),holdings,production_plan,unresolved_outputs,
            scheduled_outputs,
        ))
        if any(h.get("stale") for h in holdings or []):
            row["live_blockers"].append("refresh saved personal inventory")
        row["lifecycle_evidence"]=probe_lifecycle_evidence(
            db,session.cfg,row["item"],int(now)
        )
        repriced.append(row)

    # A different recipe can be cheaper on exact live books.  Collapse only
    # complete, economically positive, exposure-free alternatives here.
    live_eligible=[row for row in repriced if not row["live_blockers"]]
    live_eligible=_collapse_recipes_by_output(live_eligible)
    for row in live_eligible:
        row["information_priority_score"]=_information_value(row)
    selected,live_knapsack=select_information_knapsack(live_eligible,budget)
    selected_rows=[row for row in live_eligible if _stable_key(row) in selected]
    selected_funding=sum(row["funding_required_copper"] for row in selected_rows)
    global_blockers=list(dict.fromkeys(str(reason) for reason in balance_checks
                                       if reason))
    if (wallet_cash_copper is None or isinstance(wallet_cash_copper,bool)
            or not isinstance(wallet_cash_copper,(int,float))
            or not math.isfinite(wallet_cash_copper)
            or wallet_cash_copper<0):
        global_blockers.append("fresh wallet funding availability was not verified")
    elif selected_funding>math.floor(wallet_cash_copper+1e-9):
        global_blockers.append(
            "fresh wallet does not cover the selected probes after production reserves"
        )

    chosen_by_item={row["item"]:_stable_key(row) for row in selected_rows}
    live_rows=[]
    for source in sorted(repriced,key=_stable_key):
        row={**source}
        key=_stable_key(row)
        chosen=key in selected
        alternate=(row["item"] in chosen_by_item
                   and chosen_by_item[row["item"]]!=key)
        blockers=list(dict.fromkeys(row.pop("live_blockers",[])))
        if chosen:
            blockers.extend(global_blockers)
        elif alternate:
            blockers.append("a lower-downside recipe for this output was selected")
        elif not blockers:
            blockers.append("not selected by the exact information-risk frontier")
        row["selected_for_manual_probe"]=chosen
        row["blockers"]=list(dict.fromkeys(blockers))
        row["execution_status"]=(
            "READY_FOR_MANUAL_EXPERIMENT"
            if chosen and not row["blockers"] else "BLOCKED"
        )
        live_rows.append(row)

    selected_downside=sum(row["guaranteed_downside_copper"]
                          for row in selected_rows)
    if selected_downside>budget:
        raise AssertionError("Exploration downside exceeds production-alpha budget")
    result["live_frontier"]=live_rows
    result["live_frontier_summary"]={
        **live_knapsack,
        "status":"ready_for_manual_experiment" if selected_rows and not global_blockers
                 else "blocked",
        "eligible_candidates":len(live_eligible),
        "selected":len(selected_rows),
        "selected_guaranteed_downside_copper":selected_downside,
        "selected_guaranteed_downside_gold":selected_downside/10_000,
        "selected_funding_copper":selected_funding,
        "selected_funding_gold":selected_funding/10_000,
        "wallet_cash_available_copper":wallet_cash_copper,
        "global_blockers":global_blockers,
        "risk_budget_respected":selected_downside<=budget,
    }
    return result
