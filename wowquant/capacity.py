"""Size replenishable merchant inventory under current execution budgets."""
import math
from dataclasses import dataclass
from statistics import mean, median, stdev

from .forecasts import clear_events, lot_fills, unit_deposit
from .model import book_cost, depth_book, group
from .tape import HOUR
from .vendor_inputs import npc_vendor_verification


@dataclass(frozen=True)
class Supply:
    item: int
    cost: int
    pack: int
    merchant: str
    slug: str

    @property
    def source(self):
        return f"https://www.foreverdb.app/en/forever/items/{self.item}/{self.slug}"


# Undiscounted copper per unit. All five are replenishable Alliance supplies.
SUPPLIES = (Supply(5140,25,1,"Jasper Fel, Stormwind","flash-powder"),
            Supply(2723,50,1,"Roberto Pupellyverbos, Stormwind","bottle-of-dalaran-noir"),
            Supply(3372,40,5,"Jasper Fel, Stormwind","leaded-vial"),
            Supply(17029,1000,1,"Kyra Boucher, Stormwind","sacred-candle"),
            Supply(4470,38,1,"general supplies merchant","simple-wood"))
BY_ITEM={s.item:s for s in SUPPLIES}


def sale_terms_diagnostic(tape, offer, hour, cfg, asof=None):
    """Return merchant-resale terms plus explicit evidence failures."""
    item=offer.item
    opening=tape.get(item,hour)
    result={
        "item":item,
        "window_required_intervals":16,
        "required_price_floor_observations":8,
        "window_coverage":[],
        "window_confirmed_units":[],
        "price_floor_observations":0,
        "reasons":[],
        "terms":None,
    }
    if not opening or opening.ask<2 or not opening.depth:
        result["reasons"].append("missing current public ask/depth")
        return result
    current_target=max(1,math.floor(opening.ask)-1)
    current_receipt=math.floor(current_target*(1-cfg["faction_cut"]))
    result.update(
        opening_ask=opening.ask,
        opening_ts=opening.ts,
        current_one_copper_target=current_target,
        current_fee_net_receipt_per_unit=current_receipt,
        current_fee_net_gain_per_unit=current_receipt-offer.cost,
    )
    floors, volumes=[],[]
    for start in (hour-71,hour-47,hour-23):
        flow=[]
        for h in range(start,start+24):
            q,prior=tape.get(item,h),tape.get(item,h-1)
            if not q or not prior or not 0<q.ts-prior.ts<=HOUR*1.5 or q.sure is None:
                continue
            flow.append(q.sure)
            if q.sure and q.low_trade:
                floors.append(q.low_trade)
        coverage=len(flow)
        result["window_coverage"].append(coverage)
        result["window_confirmed_units"].append(sum(flow))
        if coverage<16:
            result["reasons"].append(
                f"market-flow window has {coverage}/16 required intervals"
            )
        volumes.append(sum(flow))
    result["price_floor_observations"]=len(floors)
    if len(floors)<8:
        result["reasons"].append(
            f"confirmed price support has {len(floors)}/8 required observations"
        )
    target=(math.floor(min(opening.ask,median(floors)))-1
            if floors else current_target)
    result["evidence_target"]=target
    result["evidence_fee_net_gain_per_unit"]=(
        math.floor(target*(1-cfg["faction_cut"]))-offer.cost
    )
    if target*(1-cfg["faction_cut"]) < 1.10*offer.cost:
        result["reasons"].append(
            "fee-net target does not clear the 10% merchant-resale hurdle"
        )
    volume=median(volumes)
    result["median_confirmed_units_per_day"]=volume
    sales=tape.market_sales(item,hour,asof or opening.ts,cfg["max_feed_age_hours"])
    result["profiteer_sales"]=sales
    if sales:
        if sales[0]<.5:
            result["reasons"].append(
                f"Profiteer sell rate {sales[0]:.1%} is below 50%"
            )
    elif asof is not None:
        result["reasons"].append("fresh Profiteer demand evidence is missing")
    if result["reasons"]:
        return result
    # These independent feeds are absolute evidence ceilings. A fixed
    # participation percentage discards the actual price/queue response, so
    # the caller searches lot sizes against historical clearing instead.
    maximum=math.floor(min(volume,sales[1] if sales else volume))
    result["terms"]={
        "target":target,"capacity":maximum,
        "confirmed_daily":volume,"sales":sales,
    }
    return result


def sale_terms(tape, offer, hour, cfg, asof=None):
    return sale_terms_diagnostic(tape,offer,hour,cfg,asof)["terms"]


def size_lot(limit, owned, cash, offer, deposit):
    """Buy whole merchant packs, use held units first, and fund every posting deposit."""
    repost=min(owned,limit,math.floor(cash/deposit))
    packs=max(0,math.floor(min(limit-repost,(cash-repost*deposit)/(offer.cost+deposit))/offer.pack))
    bought=packs*offer.pack
    return bought,repost+bought


def replay(tape, offer, vendor, hours, budget, cfg, stressed=False,
           capacity_retention=1., queue_multiple=1., terms_cache=None,
           events_cache=None):
    """Replay merchant inventory with an optional point-in-time flow profile.

    Defaults preserve the original standalone behavior.  Callers with a
    microstructure estimate can reduce evidenced sale capacity and place the
    hypothetical listing behind the corresponding competing queue.
    """
    cash,stock,expiry=budget,0,0
    mail=[]
    curve=[budget]
    filled=bought=0
    deposit=unit_deposit(vendor,24,cfg)
    for hour in hours:
        opening=tape.get(offer.item,hour)
        if opening:
            post=max(opening.ts,expiry) if stock else opening.ts
            if cfg.get("session_minutes") is not None and post>opening.ts+cfg["session_minutes"]*60:
                post=opening.ts
            cash+=sum(value for due,value in mail if due<=post)
            mail=[(due,value) for due,value in mail if due>post]
            terms=(terms_cache.get(hour) if terms_cache is not None and hour in terms_cache
                   else sale_terms(tape,offer,hour,cfg))
            if terms_cache is not None and hour not in terms_cache:
                terms_cache[hour]=terms
            if terms and (not stock or post>=expiry):
                retained=math.floor(terms["capacity"]*capacity_retention)
                cap=min(retained,budget//(offer.cost+deposit))
                added,posted=size_lot(cap,stock,cash,offer,deposit)
                cash-=added*offer.cost+posted*deposit
                stock+=added
                bought+=added
                if posted:
                    target=terms["target"]
                    proceeds_price=math.floor(.9*target) if stressed else target
                    base_queue=max(1.,float(queue_multiple))
                    clearing_queue=max(2.,2*base_queue) if stressed else base_queue
                    future_competition=2. if stressed else 1.
                    event_key=(hour,target,clearing_queue,post,future_competition)
                    events=(events_cache.get(event_key)
                            if events_cache is not None and event_key in events_cache
                            else clear_events(tape,offer.item,hour,target,24,
                                              clearing_queue,post_ts=post,
                                              future_competition_multiple=future_competition))
                    if events_cache is not None and event_key not in events_cache:
                        events_cache[event_key]=events
                    for ts,units in lot_fills(events,posted):
                        value=math.floor(units*proceeds_price*(1-cfg["faction_cut"]))+units*deposit
                        mail.append((ts+cfg["settlement_hours"]*HOUR,value))
                        filled+=units
                        stock-=units
                    expiry=post+24*HOUR
        # Count unsettled sale proceeds once. Any inventory can exit at the NPC bid.
        curve.append(cash+sum(value for _,value in mail)+stock*vendor)
    daily=[b-a for a,b in zip(curve,curve[1:])]
    sd=stdev(daily) if len(daily)>1 else 0
    return {"net":curve[-1]-budget,"filled":filled,"bought":bought,"remaining":stock,
            "daily":daily,"mean_over_sd":mean(daily)/sd if sd else None}


def impact_frontier(tape, offer, vendor, hours, maximum, cfg,
                    capacity_retention=1., queue_multiple=1.):
    """Find the largest merchant pack before marginal robust P&L turns nonpositive.

    Every point is an executable whole-pack lot.  Normal and adverse queue/price
    paths are evaluated independently on the first and second five-visit
    windows.  Confirmed flow and Profiteer units only bound the search; the
    observed price-compatible clearing response determines the chosen size.
    """
    deposit=unit_deposit(vendor,24,cfg)
    frontier=[]
    selected=None
    previous=0.
    cutoff=None
    terms_cache={}
    events_cache={}
    for lot in range(offer.pack,maximum+1,offer.pack):
        budget=lot*(offer.cost+deposit)
        results={
            "train":replay(tape,offer,vendor,hours[:5],budget,cfg,
                           capacity_retention=capacity_retention,
                           queue_multiple=queue_multiple,terms_cache=terms_cache,
                           events_cache=events_cache),
            "train_stress":replay(tape,offer,vendor,hours[:5],budget,cfg,True,
                                  capacity_retention=capacity_retention,
                                  queue_multiple=queue_multiple,terms_cache=terms_cache,
                                  events_cache=events_cache),
            "test":replay(tape,offer,vendor,hours[5:],budget,cfg,
                          capacity_retention=capacity_retention,
                          queue_multiple=queue_multiple,terms_cache=terms_cache,
                          events_cache=events_cache),
            "test_stress":replay(tape,offer,vendor,hours[5:],budget,cfg,True,
                                 capacity_retention=capacity_retention,
                                 queue_multiple=queue_multiple,terms_cache=terms_cache,
                                 events_cache=events_cache),
        }
        robust=min(result["net"] for result in results.values())
        marginal=robust-previous
        frontier.append({"lot_units":lot,"robust_total":robust,
                         "marginal_robust_total":marginal,
                         **{key:value["net"] for key,value in results.items()}})
        if marginal<=0:
            cutoff=lot
            break
        selected=(lot,results)
        previous=robust
    return selected,frontier,cutoff


def capacity_report(session, holdings, pending, cash, receivables, equity, blockers,
                    db=None, now=None):
    """Research-only NPC-to-AH resale capacity on residual production cash.

    ``cash`` must already be the ordinary book's discretionary idle cash after
    its operating reserve.  This function therefore does not subtract any
    existing or proposed reserve again.  Nothing returned here enters official
    deployment, turnover, alpha, Sharpe, or mandate attainment.
    """
    cfg,tape,hour=session.cfg,session.tape,session.hour
    decision_time=int(now or session.decision_time or hour*HOUR)
    hours=list(range(hour-10*24,hour,24))
    item_value,group_value,owned={},{},{}
    for h in holdings:
        item_value[h["item"]]=item_value.get(h["item"],0)+h["value"]
        group_value[h["cluster"]]=group_value.get(h["cluster"],0)+h["value"]
        owned[h["item"]]=owned.get(h["item"],0)+int(h.get("qty",0))

    diagnostics=[]
    rows=[]
    ceiling_rows=[]
    for offer in SUPPLIES:
        info=session.infos.get(offer.item) or {}
        q=tape.get(offer.item,hour)
        diagnostic=sale_terms_diagnostic(
            tape,offer,hour,cfg,session.decision_time
        )
        reasons=[]
        if not info:
            reasons.append("item metadata is missing")
        if not q:
            reasons.append("current public quote is missing")
        elif decision_time-q.ts>HOUR*cfg["max_feed_age_hours"]:
            reasons.append("current public quote is stale")
        terms=(sale_terms(tape,offer,hour,cfg,session.decision_time)
               if info and q and not reasons else None)
        if terms is None:
            reasons.extend(diagnostic["reasons"])

        base={
            "item":offer.item,
            "name":info.get("name",str(offer.item)),
            "cost":offer.cost,
            "pack":offer.pack,
            "merchant":offer.merchant,
            "source":offer.source,
            "pending_exposure":offer.item in pending,
            "sale_evidence":diagnostic,
            "current_ask":q.ask if q else None,
            "current_target":diagnostic.get("current_one_copper_target"),
            "current_fee_net_gain_per_unit":diagnostic.get(
                "current_fee_net_gain_per_unit"
            ),
        }
        if terms is None:
            diagnostics.append({
                **base,"research_status":"REJECTED",
                "rejection_stage":"market_evidence",
                "rejection_reasons":list(dict.fromkeys(reasons)),
                "execution_status":"BLOCKED",
            })
            continue

        microstructure=session.microstructure(offer.item)
        retention=float(microstructure["capacity_retention"])
        queue_multiple=max(1.,float(microstructure["queue_multiple_floor"]))
        raw_capacity=int(terms["capacity"])
        retained_capacity=math.floor(raw_capacity*retention)
        vendor=info.get("vendor") or 0
        deposit=unit_deposit(vendor,24,cfg)
        sector=group(offer.item,info)
        room=max(
            0,equity*cfg["max_item_equity_fraction"]
            -item_value.get(offer.item,0)
        )
        group_room=max(
            0,equity*cfg["max_cluster_equity_fraction"]
            -group_value.get(sector,0)
        )
        risk_budget=math.floor(min(room,group_room))
        search_maximum=min(
            retained_capacity,
            risk_budget//(offer.cost+deposit),
        )
        receipt=math.floor(terms["target"]*(1-cfg["faction_cut"]))
        ceiling_rows.append({
            "item":offer.item,"name":base["name"],
            "units":retained_capacity,
            "funding_copper":retained_capacity*(offer.cost+deposit),
            "relist_reserve_copper":(
                retained_capacity*deposit*float(cfg.get("relist_reserve_cycles",1))
            ),
            "full_fill_profit_copper":retained_capacity*(receipt-offer.cost),
            "target":terms["target"],
            "classification":"non_executable_full_fill_ceiling",
        })
        if search_maximum<offer.pack:
            diagnostics.append({
                **base,**terms,"unadjusted_capacity":raw_capacity,
                "retained_capacity":retained_capacity,"capacity":0,
                "research_status":"REJECTED",
                "rejection_stage":"funding_or_pack_capacity",
                "rejection_reasons":[
                    "retained flow/exposure capacity cannot fund one whole merchant pack"
                ],
                "execution_status":"BLOCKED",
            })
            continue

        # First five visits screen the SKU. The next five start from cash
        # again. Stop before marginal robust P&L becomes nonpositive.
        selected,frontier,cutoff=impact_frontier(
            tape,offer,vendor,hours,search_maximum,cfg,
            capacity_retention=retention,queue_multiple=queue_multiple,
        )
        if selected is None:
            first=frontier[0] if frontier else None
            detail=(
                f"first whole-pack robust total is {first['robust_total']:.0f}c"
                if first else "no whole-pack frontier point could be evaluated"
            )
            diagnostics.append({
                **base,**terms,"unadjusted_capacity":raw_capacity,
                "retained_capacity":retained_capacity,"capacity":0,
                "impact_frontier":frontier,
                "marginal_capacity_cutoff_units":cutoff,
                "microstructure":microstructure,
                "research_status":"REJECTED",
                "rejection_stage":"robust_frontier",
                "rejection_reasons":[detail],
                "execution_status":"BLOCKED",
            })
            continue

        maximum,results=selected
        train=results["train"]
        train_stress=results["train_stress"]
        test=results["test"]
        test_stress=results["test_stress"]
        robust_positive=(min(
            train["net"],train_stress["net"],test["net"],test_stress["net"]
        )>0)
        row={
            **base,**terms,
            "capacity":maximum,"unadjusted_capacity":raw_capacity,
            "retained_capacity":retained_capacity,
            "capacity_method":"marginal price-compatible merchant-pack replay",
            "impact_frontier":frontier,
            "marginal_capacity_cutoff_units":cutoff,
            "microstructure":microstructure,"capacity_retention":retention,
            "queue_multiple":queue_multiple,
            "stress_queue_multiple":max(2.,2*queue_multiple),
            "deposit":deposit,"vendor":vendor,
            "maximum":maximum,"owned":owned.get(offer.item,0),
            "sector":sector,"group_room":group_room,
            "eligible":robust_positive and offer.item not in pending,
            "train":train["net"],"train_stress":train_stress["net"],
            "test":test["net"],"test_stress":test_stress["net"],
        }
        row_reasons=[]
        if not robust_positive:
            row_reasons.append("one or more robust replay partitions are nonpositive")
        if offer.item in pending:
            row_reasons.append("same-item unresolved or scheduled exposure is pending")
        row.update(
            research_status="QUALIFIED" if not row_reasons else "REJECTED",
            rejection_stage=None if not row_reasons else "pending_or_robust",
            rejection_reasons=row_reasons,
            execution_status="BLOCKED",
        )
        rows.append(row)
        diagnostics.append(row)

    by_item={row["item"]:row for row in rows}

    def live_prechecks(row,quantity):
        source={
            "vendor_unit_cost_copper":row["cost"],
            "vendor_pack_units":row["pack"],
        }
        verification=npc_vendor_verification(
            cfg,row["item"],source,quantity,decision_time
        )
        live_blockers=list(verification["blockers"])
        live_book=None
        live_target=None
        live_gain=None
        if db is None:
            live_blockers.append("fresh addon output book was not checked")
        else:
            live_book=depth_book(db,cfg,row["item"],decision_time)
            if (not live_book or live_book.get("complete") is not True
                    or live_book.get("ownershipSafe") is not True):
                live_blockers.append(
                    "capture a complete fresh own/account-safe addon output book"
                )
            else:
                quote=book_cost(live_book,1)
                if not quote:
                    live_blockers.append(
                        "fresh addon output book has no non-owned buyout"
                    )
                else:
                    live_target=max(1,int(math.floor(quote[1]))-1)
                    live_gain=(
                        math.floor(live_target*(1-cfg["faction_cut"]))
                        -row["cost"]
                    )
                    if (live_target*(1-cfg["faction_cut"])
                            <1.10*row["cost"]):
                        live_blockers.append(
                            "fresh output ask no longer clears the 10% resale hurdle"
                        )
        live_blockers=list(dict.fromkeys([*blockers,*live_blockers]))
        return {
            "merchant_verification":verification,
            "fresh_output_book_verified":bool(live_book),
            "live_target":live_target,
            "live_fee_net_gain_per_unit":live_gain,
            "execution_prechecks_passed":not live_blockers,
            "execution_status":(
                "RESEARCH_READY_NOT_PRODUCTION_AUTHORIZED"
                if not live_blockers else "BLOCKED"
            ),
            "blockers":live_blockers,
        }

    def portfolio(wallet):
        relist_cycles=float(cfg.get("relist_reserve_cycles",1))
        # ``wallet`` is already residual cash after the ordinary operating
        # reserve; subtracting cfg.existing_relist_reserve_gold here would
        # reserve the same deposits twice.
        budget=math.floor(max(0,wallet)*(1-cfg["cash_reserve_fraction"]))
        minutes=math.inf if cfg.get("session_minutes") is None else cfg["session_minutes"]
        slots=len(rows) if cfg.get("max_trades") is None else cfg["max_trades"]
        if cfg["ticket_overhead_minutes"]:
            slots=min(slots,math.floor(minutes/cfg["ticket_overhead_minutes"]))
        active=sorted(
            (row for row in rows if row["eligible"]),
            key=lambda x:-x["test_stress"],
        )[:slots]
        sizes={r["item"]:0 for r in active}
        funding={r["item"]:0 for r in active}
        group_spend={}
        used=0
        cash_used=0
        planned_relist=0
        while active:
            r=min(active,key=lambda x:funding[x["item"]])
            i=r["item"]
            current=sizes[i]
            step=1 if current<r["owned"] else r["pack"]
            funding_step=step*(
                r["deposit"]+(0 if current<r["owned"] else r["cost"])
            )
            relist_step=step*r["deposit"]*relist_cycles
            cash_step=funding_step+relist_step
            time_needed=(
                step*.01+(cfg["ticket_overhead_minutes"] if current==0 else 0)
            )
            group_spent=group_spend.get(r["sector"],0)
            if (current+step>r["maximum"] or cash_used+cash_step>budget
                    or group_spent+funding_step>r["group_room"]
                    or time_needed>minutes):
                active.remove(r)
                continue
            sizes[i]+=step
            funding[i]+=funding_step
            used+=funding_step
            planned_relist+=relist_step
            cash_used+=cash_step
            group_spend[r["sector"]]=group_spent+funding_step
            minutes-=time_needed
        plan=[]
        for item,qty in sorted(sizes.items()):
            if not qty:
                continue
            r=by_item[item]
            purchased=max(0,qty-r["owned"])
            offer=BY_ITEM[item]
            test_budget=qty*(r["cost"]+r["deposit"])
            normal=replay(
                tape,offer,r["vendor"],hours[5:],test_budget,cfg,
                capacity_retention=r["capacity_retention"],
                queue_multiple=r["queue_multiple"],
            )
            stress=replay(
                tape,offer,r["vendor"],hours[5:],test_budget,cfg,True,
                capacity_retention=r["capacity_retention"],
                queue_multiple=r["queue_multiple"],
            )
            checks=live_prechecks(r,max(qty,purchased))
            plan.append({
                "item":item,"name":r["name"],"qty":qty,"buy":purchased,
                "merchant":r["merchant"],"target":r["target"],
                "funding":funding[item],
                "relist_reserve":qty*r["deposit"]*relist_cycles,
                "cash_required_with_relist_reserve":(
                    funding[item]+qty*r["deposit"]*relist_cycles
                ),
                "full_net":(
                    math.floor(qty*r["target"]*(1-cfg["faction_cut"]))
                    -qty*r["cost"]
                ),
                "test":normal,"stress":stress,
                **checks,
            })
        daily=(
            [sum(moves) for moves in zip(*(p["test"]["daily"] for p in plan))]
            if plan else []
        )
        dispersion=stdev(daily) if len(daily)>1 else 0
        return {
            "budget":budget,"funding":used,
            "planned_relist_reserve":planned_relist,
            "cash_required_with_relist_reserve":cash_used,"plan":plan,
            "test_net":sum(daily),
            "test_stress":sum(p["stress"]["net"] for p in plan),
            "worst_day":min(daily,default=0),
            "sample_mean_over_sd":mean(daily)/dispersion if dispersion else None,
            "execution_prechecks_passed":bool(plan) and all(
                p["execution_prechecks_passed"] for p in plan
            ),
        }

    ceiling={
        "classification":"non_executable_full_fill_ceiling",
        "rows":ceiling_rows,
        "units":sum(row["units"] for row in ceiling_rows),
        "funding_copper":sum(row["funding_copper"] for row in ceiling_rows),
        "relist_reserve_copper":sum(
            row["relist_reserve_copper"] for row in ceiling_rows
        ),
        "full_fill_profit_copper":sum(
            row["full_fill_profit_copper"] for row in ceiling_rows
        ),
        "official_turnover_inclusion":False,
        "note":(
            "Retained public-flow capacity multiplied by a full-fill scenario; "
            "not expected P&L, executable throughput, or official turnover."
        ),
    }
    residual=max(0,int(math.floor(cash)))
    mail=max(0,int(math.floor(receivables)))
    return {
        "strategy":"npc_to_ah_resale_research",
        "research_only":True,
        "official_alpha_inclusion":False,
        "official_sharpe_inclusion":False,
        "official_deployment_inclusion":False,
        "official_turnover_inclusion":False,
        "wallet_source":"post-production discretionary idle cash",
        "residual_cash_copper":residual,
        "optional_mail_increment_copper":mail,
        "diagnostics":diagnostics,
        "rows":rows,
        "wallet":portfolio(residual),
        "after_mail":portfolio(residual+mail),
        "full_fill_ceiling":ceiling,
        "blockers":list(blockers),"hours":hours,
        "capacity_method":"marginal price-compatible merchant-pack replay",
    }
