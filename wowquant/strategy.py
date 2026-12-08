"""Portfolio decisions shared by the decision sheet and chronological replay."""
from collections import defaultdict
from dataclasses import asdict, replace
import math

import numpy as np

from .forecasts import comparable, repeat_cycle_scale
from .rolling import is_rolling_forecast
from .crowding import CROWD
from .upstream import BENCHMARKS, MARGIN_BENCHMARKS, UPSTREAM
from .model import allocate, additional_reprice_deposit_cash
from .seasonality import RULES


def unresolved_postings(db, cfg, auction_at, now):
    if not auction_at:
        return {}
    # Deposit invoices can arrive seconds after a saved My Auctions snapshot.
    # Keep them visible without pretending the outcome or increasing spendable NAV.
    from .character_identity import query_ledger_rows
    res, rows = query_ledger_rows(
        db, cfg, after_ts=auction_at, until_ts=now,
        kinds=("deposit",), positive_item=True,
    )
    if not res.valid:
        return {}
    totals = defaultdict(int)
    for row in rows:
        totals[int(row["item"])] += int(row["qty"])
    return dict(totals)


def unresolved_posting_deposits(db, cfg, auction_at, now):
    """Return deposits paid after the last owned-auction snapshot.

    Those deposits have left the wallet but are not yet present in the saved
    active-auction total.  An equal amount therefore still needs to be held for
    each protected future relist cycle until My Auctions is reconciled.
    """
    if not auction_at:
        return 0
    from .character_identity import query_ledger_rows
    res, rows = query_ledger_rows(
        db, cfg, after_ts=auction_at, until_ts=now,
        kinds=("deposit",), positive_amount=True,
    )
    if not res.valid:
        return 0
    return int(sum(row["amount"] for row in rows))


def risk_paths(session, forecasts, holdings):
    cfg,tape=session.cfg,session.tape
    days=[day for day in session.days if any(day in f.paths for f in forecasts)
          or any(comparable(tape,h["item"],day) for h in holdings)]
    size=cfg["scenarios"]
    rng=np.random.default_rng(cfg["seed"])
    draw=rng.choice(days or [session.hour-24],size)
    crash=rng.random(size)<.04
    base=np.zeros(size)
    common=rng.standard_normal(size)
    sectors={g:rng.standard_normal(size) for g in sorted({h["cluster"] for h in holdings})}
    for h in sorted(holdings,key=lambda x:x["item"]):
        item=h["item"]
        returns={d:np.clip(tape.price(item,d+24).ask/tape.price(item,d).ask-1,-.8,1)
                 for d in days if comparable(tape,item,d)}
        n=len(returns)
        weight=n/(n+cfg["mean_return_shrinkage_observations"])
        prior=cfg["cold_start_daily_volatility"]*(.5*common+math.sqrt(.4)*sectors[h["cluster"]]
                                                  +math.sqrt(.35)*rng.standard_normal(size))
        past=np.array([returns.get(d,0.0) for d in draw])
        body=math.sqrt(weight)*past+math.sqrt(1-weight)*prior
        base+=h["value"]*np.where(crash,-.4,body)
    base-=base.mean()
    weeks=sorted({week for f in forecasts for week in f.execution_residuals})
    sampled_weeks=rng.choice(weeks,size) if weeks else []
    matrix=np.empty((size,len(forecasts)))
    competition=rng.random(size) if any(f.fill_retention<1 for f in forecasts) else None
    for idx,f in enumerate(forecasts):
        pnl=np.array([f.paths.get(d,f.downside) for d in draw])
        if f.fill_retention<1:
            pnl=np.where(competition<f.fill_retention,pnl,f.downside)
        if f.execution_residuals:
            missing=min(f.execution_residuals.values())
            pnl=pnl+np.array([f.execution_residuals.get(w,missing) for w in sampled_weeks])
        turns=float(f.candidate.forecast.get("capital_turns_per_day",1))
        if turns>1:
            correlation=float(f.candidate.forecast.get(
                "repeat_cycle_correlation",cfg.get("repeat_cycle_correlation",1)))
            # Repeated cycles experience the same daily demand, price and
            # competition regime.  Only evidence can move this correlation
            # below the conservative default of one.
            center=float(np.mean(pnl))
            pnl=center*turns+(pnl-center)*repeat_cycle_scale(turns,correlation)
        # The stress mixture and repeat-cycle correlation describe a bad daily
        # regime, so its downside must scale with the same projected turns.
        # Treating only one cycle as stressed would reintroduce a mechanical
        # high-turn Sharpe benefit through the tail path.
        matrix[:,idx]=np.where(crash,f.downside*turns,pnl)
    return matrix,base


def daily_robust(candidate):
    turns=float((candidate.forecast or {}).get("capital_turns_per_day",1))
    return float(candidate.robust_pnl*turns)


def daily_sd(candidate):
    turns=float((candidate.forecast or {}).get("capital_turns_per_day",1))
    correlation=float((candidate.forecast or {}).get("repeat_cycle_correlation",1))
    return float(candidate.pnl_sd*repeat_cycle_scale(turns,correlation))


def state_batches(candidate):
    """Physical recipe batches represented by one allocator decision."""
    detail=candidate.forecast or {}
    if not detail.get("indivisible_lot",False):
        return 1
    batches=detail.get("state_batches",1)
    if (isinstance(batches,bool) or not isinstance(batches,(int,float))
            or not math.isfinite(batches) or int(batches)!=batches or batches<1):
        return 1
    return int(batches)


def mode_identity(candidate):
    """Stable identity for one price/duration/lot policy state."""
    detail=candidate.forecast or {}
    mode=detail.get("mode_id")
    if mode is not None:
        return (candidate.key,candidate.item,candidate.strategy,str(mode))
    return (candidate.key,candidate.item,candidate.strategy,
            candidate.listing_hours,candidate.target,state_batches(candidate))


def mode_identity_from_row(row):
    """Dictionary counterpart of :func:`mode_identity` for selected plans."""
    detail=row.get("forecast") or {}
    mode=detail.get("mode_id")
    if mode is not None:
        return (row.get("key"),row.get("item"),row.get("strategy"),str(mode))
    batches=(detail.get("state_batches",1)
             if detail.get("indivisible_lot",False) else 1)
    return (row.get("key"),row.get("item"),row.get("strategy"),
            row.get("listing_hours"),row.get("target"),batches)


def duration_score(f):
    c=f.candidate
    pnl=daily_robust(c)
    if pnl <= 0:
        return (False,pnl)
    return (True,pnl/max(daily_sd(c),1))


def exposure(holdings):
    item_value,group_value,quantities=defaultdict(float),defaultdict(float),defaultdict(int)
    for h in holdings:
        item_value[h["item"]]+=h["value"]
        group_value[h["cluster"]]+=h["value"]
        quantities[h["item"]]+=h.get("qty",0)
    return item_value,group_value,quantities


def gross_benchmark(rows, holdings, cfg, crowding=False):
    """Greedy spread ranking under the same cash and concentration budgets."""
    items,groups,_=exposure(holdings)
    existing_reserve=cfg.get("existing_relist_reserve_gold",0)*10000
    cash=max(0,cfg["liquid_gold"]*10000-existing_reserve)*(1-cfg["cash_reserve_fraction"])
    relist_cycles=float(cfg.get("relist_reserve_cycles",1))
    equity=cfg["equity_gold"]*10000
    time_left=math.inf if cfg.get("session_minutes") is None else cfg["session_minutes"]
    usage=defaultdict(int)
    plan=[]
    ranking=sorted(rows,key=lambda c:-(c.forecast["trigger_roi"] if crowding else c.forecast["ask"]*c.output/c.cost))
    for c in ranking:
        if (not crowding and c.forecast["ask"]*c.output<=c.cost) or any(t["item"]==c.item for t in plan):
            continue
        physical_per_decision=state_batches(c)
        indivisible=bool((c.forecast or {}).get("indivisible_lot",False))
        decision_limit=min(1,c.max_batches) if indivisible else c.max_batches
        funding=physical_per_decision*(c.cost+c.deposit)
        reprice_deposit_cash=additional_reprice_deposit_cash(c)
        relist_reserve=physical_per_decision*relist_cycles*c.deposit
        operational_reserve=relist_reserve+reprice_deposit_cash
        cash_use=funding+operational_reserve
        item_room=equity*cfg["max_item_equity_fraction"]-items[c.item]
        group_room=equity*cfg["max_cluster_equity_fraction"]-groups[c.cluster]
        decision_minutes=physical_per_decision*c.minutes
        time_decisions=(decision_limit if math.isinf(time_left) else
                        math.floor((time_left-cfg["ticket_overhead_minutes"])/decision_minutes))
        decisions=min(math.floor(cash/cash_use),math.floor(item_room/funding),
                      math.floor(group_room/funding),decision_limit,time_decisions,
                      *((c.input_caps[i]-usage[i])//(physical_per_decision*q)
                        for i,q in c.inputs.items()))
        if decisions<1:
            continue
        batches=decisions*physical_per_decision
        plan.append({**asdict(c),"batches":batches,
                     "allocation_decisions":decisions,
                     "quantity":batches*c.output,
                     "cash_required":decisions*funding,
                     "relist_reserve":decisions*relist_reserve,
                     "additional_reprice_deposit_cash":(
                         decisions*reprice_deposit_cash
                     ),
                     "operational_reserve":decisions*operational_reserve,
                     "cash_required_with_relist_reserve":decisions*cash_use})
        cash-=decisions*cash_use
        items[c.item]+=decisions*funding
        groups[c.cluster]+=decisions*funding
        time_left-=cfg["ticket_overhead_minutes"]+decisions*decision_minutes
        for i,q in c.inputs.items():
            usage[i]+=batches*q
        if cfg.get("max_trades") is not None and len(plan)>=cfg["max_trades"]:
            break
    return plan


def assess_duration(forecast, cfg, pending, held, cash_budget, equity,
                    enforce_statistical=True):
    items, groups, quantities = held
    original = forecast.candidate
    c = replace(original, blockers=[], forecast=dict(original.forecast))
    held_batches=math.ceil(quantities[c.item] / c.output)
    original_physical_batches=state_batches(c)
    physical_batches=original_physical_batches
    if c.forecast.get("indivisible_lot",False):
        # A replayed state describes the total lot competing for the observed
        # flow. Preserve the old held-output subtraction by reducing the new
        # physical tranche inside that one binary decision, while retaining
        # the state's conservative fill/release path.
        physical_batches=max(0,physical_batches-held_batches)
        c.forecast["state_batches"]=physical_batches
        if (original_physical_batches > 0
                and physical_batches != original_physical_batches
                and "state_locked_copper_hours" in c.forecast):
            scale = physical_batches / original_physical_batches
            c.forecast["state_locked_copper_hours"] = (
                float(c.forecast["state_locked_copper_hours"]) * scale
            )
            if isinstance(c.forecast.get("ex_ante_estimates"), dict):
                ea = dict(c.forecast["ex_ante_estimates"])
                ea["modeled_batches"] = physical_batches
                ea["modeled_output_units"] = physical_batches * c.output
                for field in (
                    "modeled_entry_cost_copper",
                    "modeled_deposit_copper",
                    "modeled_funding_copper",
                    "expected_sold_units",
                    "expected_fee_net_proceeds_copper",
                    "expected_mean_pnl_copper",
                    "expected_robust_pnl_copper",
                    "expected_locked_copper_hours",
                ):
                    if isinstance(ea.get(field), (int, float)) and not isinstance(ea.get(field), bool):
                        ea[field] = float(ea[field]) * scale
                c.forecast["ex_ante_estimates"] = ea
        c.max_batches=1 if physical_batches else 0
    else:
        c.max_batches = max(0, c.max_batches - held_batches)
    funding = physical_batches*(c.cost + c.deposit)
    reprice_deposit_cash=additional_reprice_deposit_cash(c)
    cash_use=(funding
              +physical_batches*float(cfg.get("relist_reserve_cycles",1))*c.deposit
              +reprice_deposit_cash)
    item_room = equity * cfg["max_item_equity_fraction"] - items[c.item]
    group_room = equity * cfg["max_cluster_equity_fraction"] - groups[c.cluster]
    minutes = math.inf if cfg.get("session_minutes") is None else cfg["session_minutes"] - cfg["ticket_overhead_minutes"]
    checks = []
    if c.item in pending:
        checks.append("outstanding or unresolved posting of this item")
    if c.forecast.get("current_target_has_confirmed_trade_support") is False:
        checks.append(
            "posting price lacks confirmed absolute-price support on enough prior days"
        )
    if c.forecast.get("market_rate_pnl", 1) <= 0:
        checks.append("market sell rate below break-even after costs")
    if is_rolling_forecast(c.forecast):
        # Old frozen reports predate the explicit serial contract. Preserve a
        # fail-closed diagnostic field instead of leaving downstream consumers
        # to infer eligibility from its absence.
        c.forecast.setdefault("rolling_sequential_recycling_exact",False)
        support_days=c.forecast.get("absolute_confirmed_price_support_days")
        required_days=c.forecast.get(
            "absolute_confirmed_price_support_required_days"
        )
        rolling_turns=c.forecast.get("capital_turns_per_day")
        exact_serial_replay=(
            c.forecast.get("rolling_production_eligible") is True
            and isinstance(rolling_turns,(int,float))
            and not isinstance(rolling_turns,bool)
            and math.isfinite(float(rolling_turns))
            and rolling_turns>=1
            and int(rolling_turns)==rolling_turns
            and (
                (rolling_turns==1
                 and c.forecast.get("rolling_one_cycle_exact") is True)
                or
                (rolling_turns>1
                 and c.forecast.get(
                     "rolling_sequential_recycling_exact"
                 ) is True
                 and c.forecast.get(
                     "rolling_repeat_cycles_modeled"
                 ) is True)
            )
            and c.forecast.get("current_target_has_confirmed_trade_support") is True
            and isinstance(support_days,(int,float))
            and not isinstance(support_days,bool)
            and isinstance(required_days,(int,float))
            and not isinstance(required_days,bool)
            and support_days>=required_days>=1
        )
        if not exact_serial_replay:
            checks.append(
                "rolling first-ask policy lacks an exact supported serial replay"
            )
    # Treat multiple-testing evidence as a continuous alpha haircut rather
    # than a binary all-cash switch. A q-value is not a posterior probability,
    # but ``1-q`` is a transparent monotone conservatism weight: weak evidence
    # can still fund a robust-positive trade under the deployment mandate,
    # while q=1/non-actionable families receive zero modeled alpha.
    evidence_weight=1.
    if enforce_statistical and c.forecast.get("ordinary_fdr_pass") is not None:
        q=c.forecast.get("ordinary_fdr_q")
        actionable=c.forecast.get("ordinary_fdr_actionable",True)
        if (not actionable or not isinstance(q,(int,float)) or not math.isfinite(q)):
            evidence_weight=0.
        else:
            evidence_weight=max(0.,min(1.,1-float(q)))
        c.forecast["ordinary_evidence_weight"]=evidence_weight
        c.forecast["unweighted_mean_pnl"]=c.mean_pnl
        c.forecast["unweighted_robust_pnl"]=c.robust_pnl
        if "daily_mean_pnl" in c.forecast:
            c.forecast["unweighted_daily_mean_pnl"]=c.forecast["daily_mean_pnl"]
            c.forecast["daily_mean_pnl"]*=evidence_weight
        if "daily_robust_pnl" in c.forecast:
            c.forecast["unweighted_daily_robust_pnl"]=c.forecast["daily_robust_pnl"]
            c.forecast["daily_robust_pnl"]*=evidence_weight
        if "robust_pnl_per_copper_hour" in c.forecast:
            c.forecast["unweighted_robust_pnl_per_copper_hour"]=(
                c.forecast["robust_pnl_per_copper_hour"]
            )
            c.forecast["robust_pnl_per_copper_hour"]*=evidence_weight
        if isinstance(c.forecast.get("ex_ante_estimates"), dict):
            ea = dict(c.forecast["ex_ante_estimates"])
            for field in (
                "expected_mean_pnl_copper",
                "expected_robust_pnl_copper",
                "robust_pnl_per_copper_hour",
            ):
                if isinstance(ea.get(field), (int, float)) and not isinstance(ea.get(field), bool):
                    ea[field] = float(ea[field]) * evidence_weight
            c.forecast["ex_ante_estimates"] = ea
        c.mean_pnl*=evidence_weight
        c.robust_pnl*=evidence_weight
        if evidence_weight<=0:
            checks.append("ordinary signal fails false-discovery control")
    if c.max_batches < 1:
        checks.append("held output exhausts posting capacity")
    if funding > item_room:
        checks.append("item exposure limit")
    if funding > group_room:
        checks.append("group exposure limit")
    if cash_use > cash_budget:
        checks.append("available character cash")
    if not math.isinf(minutes) and physical_batches*c.minutes > minutes:
        checks.append("available session time")
    fundable = not checks
    if c.forecast["cash_profit_if_sold"] <= 0:
        checks.append("fee-adjusted sale below input cost ceiling")
    expected=daily_robust(c)
    ticket_expected=physical_batches*expected
    unweighted=c.forecast.get("unweighted_robust_pnl")
    economic_expected=(float(unweighted)*float(c.forecast.get("capital_turns_per_day",1))
                       if unweighted is not None else expected)
    clears_return = (economic_expected > 0
                     and economic_expected / c.cost >= cfg["min_robust_roi"])
    if not clears_return:
        checks.append("expected net edge below return hurdle")
    minimum = cfg["min_profit_gold"] * 10000
    if minimum > 0 and fundable and clears_return:
        time_batches=(c.max_batches if math.isinf(minutes) else
                      math.floor(minutes/max(physical_batches*c.minutes,1e-12)))
        feasible = min(c.max_batches,math.floor(cash_budget/cash_use),
                       math.floor(item_room/funding),math.floor(group_room/funding),time_batches)
        if feasible * ticket_expected < minimum:
            checks.append("expected ticket profit below minimum")
    c.forecast["allocation_checks"] = checks
    return replace(forecast, candidate=c), fundable, clears_return


def duration_preference(entry):
    forecast, _, clears_return = entry
    return (not forecast.candidate.forecast["allocation_checks"], clears_return, duration_score(forecast))


def decide(session, holdings, cash, equity, pending=None, policy="model", sizing_cfg=None,
           include_working_inventory_sources=False):
    cfg={**(sizing_cfg or session.cfg),"liquid_gold":max(0,cash)/10000,"equity_gold":max(0,equity)/10000}
    pending=pending or {}
    held=exposure(holdings)
    existing_reserve=cfg.get("existing_relist_reserve_gold",0)*10000
    budget=max(0,cash-existing_reserve)*(1-cfg["cash_reserve_fraction"])
    if policy=="crowding_every_opening":
        rows=[c for c in session.crowding.mechanical if c.item not in pending]
        return gross_benchmark(rows,holdings,cfg,crowding=True),{},rows
    if policy in BENCHMARKS:
        rows=[c for c in session.upstream.mechanical if c.item not in pending
              and c.forecast["post_delay_hours"]==BENCHMARKS[policy]
              and (policy not in MARGIN_BENCHMARKS or c.forecast["cash_profit_if_sold"]>0)]
        return gross_benchmark(rows,holdings,cfg,crowding=True),{},rows
    crowded_outputs={s["output"] for s in session.crowding.signals} if policy=="avoid_crowded_crafts" else set()
    grouped=defaultdict(list)
    for f in session.forecasts:
        method=f.candidate.strategy
        if method in ("craft",UPSTREAM) and f.candidate.item in crowded_outputs:
            continue
        if method==UPSTREAM and policy in ("gross","core_only","without_upstream"):
            continue
        if method==CROWD and policy in ("gross","core_only","without_crowding"):
            continue
        if policy in (CROWD,UPSTREAM) and method!=policy:
            continue
        if policy in ("gross","core_only") and method in RULES:
            continue
        if policy in RULES and method!=policy:
            continue
        grouped[f.candidate.key].append(f)
    report,eligible,benchmark=[],[],[]
    report_groups=[]
    for variants in grouped.values():
        if policy=="gross":
            # Eight hours is the benchmark convention, but an exact
            # discounted-prefix replay can have only a shorter/longer
            # fee-positive duration.  Keep the benchmark observable instead
            # of crashing the whole live report when 8h is absent.
            row=next((f for f in variants if f.candidate.listing_hours==8),
                     max(variants,key=duration_score))
            # The quoted-spread portfolio is an independent research
            # benchmark, not a second copy of the model policy.  It keeps the
            # same real cash, inventory, market-rate, time and concentration
            # constraints, but must not inherit the model's significance
            # screen or forward comparison becomes circular.
            chosen,fundable,_=assess_duration(
                row,cfg,pending,held,budget,equity,enforce_statistical=False
            )
            if fundable:
                benchmark.append(chosen.candidate)
        else:
            assessed=[assess_duration(f,cfg,pending,held,budget,equity) for f in variants]
            # Keep the best standalone row as the unallocated diagnostic, but
            # let the portfolio optimizer see every economically eligible
            # duration. Duration affects funding, turnover, covariance and
            # shared input demand, so collapsing it here can make the later
            # deployment/turnover mandate artificially infeasible.
            chosen,_,_=max(assessed,key=duration_preference)
            eligible.extend(row for row,_,_ in assessed
                            if not row.candidate.forecast["allocation_checks"])
            report_groups.append((assessed,chosen))
        report.append(chosen.candidate)
    if policy=="gross":
        return gross_benchmark(benchmark,holdings,cfg),{},report
    # allocate() adds exact binary one-variant-per-output constraints. Passing
    # all variants here lets the deployment and turnover floors choose a
    # shorter duration when its faster release justifies the risk tradeoff.
    selected=list(eligible)
    scenarios,base=risk_paths(session,selected,holdings)
    plan,risk=allocate([f.candidate for f in selected],scenarios,base,holdings,cfg)
    selected_modes={mode_identity_from_row(row) for row in plan}
    report=[]
    for assessed,fallback in report_groups:
        match=next((row for row,_,_ in assessed
                    if mode_identity(row.candidate) in selected_modes),None)
        report.append((match or fallback).candidate)
    tail=np.sort(base)[:max(1,math.ceil(.05*len(base)))]
    cash_on_hand=max(0,cash-sum(t.get("cash_required",0) for t in plan))
    planned_reserve=sum(t.get("relist_reserve",0) for t in plan)
    planned_reprice=sum(
        t.get("additional_reprice_deposit_cash",0) for t in plan
    )
    planned_operational_reserve=planned_reserve+planned_reprice
    total_reserve=existing_reserve+planned_reserve
    total_operational_reserve=existing_reserve+planned_operational_reserve
    # Keep operating-liquidity accounting present when allocate exits before
    # its normal result block (for example, no positive feasible portfolio).
    reserve_baseline={
        "cash_on_hand_after_deployment_gold":cash_on_hand/10000,
        "idle_cash_gold":cash_on_hand/10000,
        "existing_relist_reserve_gold":existing_reserve/10000,
        "planned_relist_reserve_gold":planned_reserve/10000,
        "total_relist_reserve_gold":total_reserve/10000,
        "planned_additional_reprice_deposit_cash_gold":planned_reprice/10000,
        "planned_operational_reserve_gold":planned_operational_reserve/10000,
        "total_operational_reserve_gold":total_operational_reserve/10000,
        "cash_required_with_relist_reserve_gold":sum(
            t.get("cash_required_with_relist_reserve",t.get("cash_required",0))
            for t in plan
        )/10000,
        "cash_required_with_operational_reserve_gold":sum(
            t.get("cash_required",0)+t.get("operational_reserve",0)
            for t in plan
        )/10000,
        "funded_relist_reserve_gold":min(cash_on_hand,total_reserve)/10000,
        "relist_reserve_shortfall_gold":max(0,total_reserve-cash_on_hand)/10000,
        "funded_operational_reserve_gold":(
            min(cash_on_hand,total_operational_reserve)/10000
        ),
        "operational_reserve_shortfall_gold":(
            max(0,total_operational_reserve-cash_on_hand)/10000
        ),
        "discretionary_idle_cash_gold":(
            max(0,cash_on_hand-total_operational_reserve)/10000
        ),
        "relist_reserve_cycles":float(cfg.get("relist_reserve_cycles",1)),
    }
    risk={"cash_budget_gold":budget/10000,"cash_required_gold":0,"robust_expected_new_pnl_gold":0,
          "total_book_sd_gold":float(base.std(ddof=1))/10000,"existing_inventory_sd_gold":float(base.std(ddof=1))/10000,
          "total_book_cvar95_gold":max(0,-float(tail.mean()))/10000,
          **reserve_baseline,**risk}
    risk["qualified_strategies"]=len({f.candidate.item for f in eligible})
    if include_working_inventory_sources:
        # This private, transient payload lets the staged-inventory pass choose
        # a future liquidation duration independently from today's funded
        # posting duration.  It is consumed and removed by
        # attach_working_inventory before the report is serialized.  Keeping
        # it opt-in avoids changing decide()'s public triple return or leaking
        # alternate modes into forward/shadow reports.
        funded={(row["key"],row["item"],row["strategy"]):row for row in plan}
        sources=[]
        for forecast in eligible:
            candidate=forecast.candidate
            live=funded.get((candidate.key,candidate.item,candidate.strategy))
            if live is None or candidate.strategy!="craft":
                continue
            source=asdict(candidate)
            # Buffer liquidation economics come from this assessed duration;
            # the displayed ordinary tranche remains the actually funded lot.
            source.update(
                batches=int(live.get("batches",0)),
                ordinary_post_batches=int(live.get("batches",0)),
                ordinary_post_units=int(live.get("quantity",0)),
                ordinary_post_listing_hours=int(live.get("listing_hours",0)),
            )
            sources.append(source)
        risk["_working_inventory_sources"]=sources
    def before_evidence_daily(c):
        unweighted=(c.forecast or {}).get("unweighted_robust_pnl")
        turns=float((c.forecast or {}).get("capital_turns_per_day",1))
        return (float(unweighted)*turns if unweighted is not None else daily_robust(c))
    positive=[c for c in report
              if before_evidence_daily(c)>0
              and before_evidence_daily(c)/c.cost>=cfg["min_robust_roi"]]
    risk["positive_before_portfolio_limits"]=len(positive)
    statistical={"ordinary signal fails false-discovery control"}
    economics={"market sell rate below break-even after costs",
               "posting price lacks confirmed absolute-price support on enough prior days",
               "fee-adjusted sale below input cost ceiling",
               "expected net edge below return hurdle",
               "expected ticket profit below minimum"}
    statistical_rejections=sum(any(check in statistical for check in c.forecast["allocation_checks"])
                               for c in positive)
    economic_rejections=sum(any(check in economics for check in c.forecast["allocation_checks"])
                            for c in positive)
    portfolio_rejections=sum(any(check not in statistical|economics
                                 for check in c.forecast["allocation_checks"])
                             for c in positive)
    risk["positive_rejection_counts"]={"statistical_evidence":statistical_rejections,
                                       "market_economics":economic_rejections,
                                       "funding_inventory_or_sizing":portfolio_rejections}
    if not plan:
        if not positive:
            risk["reason"]="No forecast clears the net return hurdle."
        else:
            labels=[]
            if statistical_rejections:
                labels.append("statistical evidence controls")
            if economic_rejections:
                labels.append("additional market-economics checks")
            if portfolio_rejections:
                labels.append("funding, inventory or sizing limits")
            if not labels:
                labels.append("portfolio optimization constraints")
            risk["reason"]="Positive forecasts fail "+", and ".join(labels)+"."
    return plan,risk,report
