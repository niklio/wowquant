"""Exact direct Auction House to NPC-vendor arbitrage diagnostics.

This sleeve is deliberately separate from the stochastic auction-resale model.
An NPC vendor exit has no Auction House fee, deposit or fill risk, but public
books cannot identify the owner's own listings.  Consequently the public
result is a point-in-time market upper bound and never enters portfolio
statistics.  A live target may enter conditional official statistics only
when every existing live and operational gate produces the literal READY state.
"""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict

from .tape import HOUR


STRATEGY = "vendor_arbitrage"
PUBLIC_ATOM_PROVIDER = "forever-ah-auction-atoms"
UNSAFE_BIND_TYPES = {1, 4, 5}  # bind on pickup, quest, account-bound
MINIMUM_ACTION_SEARCH_MAX_NODES = 25_000
MINIMUM_ACTION_SEARCH_MAX_SECONDS = 0.5


def _integer(value, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value < minimum or value != math.floor(value):
        return None
    return int(value)


def vendor_price(info, cfg=None):
    """Return the recorded integer NPC sell value or ``None`` when unsafe."""
    if not isinstance(info, dict):
        return None
    item=_integer(info.get("item"),minimum=1)
    item_class=_integer(info.get("class"),minimum=0)
    bind_type=_integer(info.get("bind_type"),minimum=0)
    value=_integer(info.get("vendor"),minimum=1)
    exclusions=set((cfg or {}).get("inventory_exclusions",[]))
    exclusions.update((cfg or {}).get("vendor_arbitrage_exclusions",[]))
    if (item is None or item in exclusions or item_class is None
            or item_class==12 or bind_type is None
            or bind_type in UNSAFE_BIND_TYPES or value is None):
        return None
    return value


def _sequence(tiers, starting_cash):
    """Sweep exact integer units with immediate sequential cash recycling.

    Every admitted unit has a strictly positive deterministic edge.  Processing
    units in ascending purchase-price order is therefore the affordability-
    maximizing sequence: once the next unit is unaffordable, every remaining
    unit is too.  A tier can be consumed in aggregate after its first unit is
    affordable because each unit increases cash by ``vendor-price``.
    """
    cash=_integer(starting_cash,minimum=0)
    if cash is None:
        raise ValueError("starting cash must be nonnegative integer copper")
    ordered=sorted(
        tiers,
        key=lambda row:(
            row["unit_price_copper"],row["item"],
            row.get("auction_id") or 0,
        ),
    )
    selected=[]
    skipped=[]
    balance=cash
    spend=proceeds=profit=units=auctions=0
    largest_purchase=0
    by_item=defaultdict(lambda:{
        "quantity":0,"purchase_cost_copper":0,"vendor_proceeds_copper":0,
        "gross_profit_copper":0,"auction_count":0,
    })
    # Positive-edge purchases can only increase the balance. Revisit an
    # initially unaffordable indivisible stack after cheaper purchases have
    # recycled their vendor proceeds; a single pass could strand a stack that
    # later becomes fundable.
    pending=ordered
    while pending:
        remaining=[]
        progressed=False
        for row in pending:
            price=row["unit_price_copper"]
            quantity=row["quantity"]
            # Commodity quantities can be bought one unit at a time. A regular
            # item auction is one indivisible purchase even when it is a stack,
            # so it requires the full stack cost up front.
            atomic_purchase=(price*quantity if row.get("indivisible") else price)
            if atomic_purchase>balance:
                remaining.append(row)
                continue
            cost=price*quantity
            vendor=row["vendor_price_copper"]*quantity
            edge=vendor-cost
            if edge<=0:
                raise ValueError("nonpositive vendor tier entered exact sweep")
            balance+=edge
            spend+=cost
            proceeds+=vendor
            profit+=edge
            units+=quantity
            auctions+=row.get("auction_count",0)
            largest_purchase=max(largest_purchase,atomic_purchase)
            selected.append({**row,"purchase_cost_copper":cost,
                             "vendor_proceeds_copper":vendor,
                             "gross_profit_copper":edge,
                             "ah_fee_copper":0,"deposit_copper":0})
            item=by_item[row["item"]]
            item["quantity"]+=quantity
            item["purchase_cost_copper"]+=cost
            item["vendor_proceeds_copper"]+=vendor
            item["gross_profit_copper"]+=edge
            item["auction_count"]+=row.get("auction_count",0)
            progressed=True
        if not progressed:
            skipped=[dict(row,reason="insufficient sequential cash")
                     for row in remaining]
            break
        pending=remaining
    return {
        "starting_cash_copper":cash,
        "ending_cash_copper":balance,
        "gross_purchase_turnover_copper":spend,
        "vendor_proceeds_copper":proceeds,
        "deterministic_gross_profit_copper":profit,
        "units":units,
        "auction_count":auctions,
        "largest_single_unit_purchase_copper":largest_purchase,
        "peak_simultaneous_cash_deployment_copper":largest_purchase,
        "ah_fee_copper":0,
        "deposit_copper":0,
        "selected_tiers":selected,
        "skipped_tiers":skipped,
        "by_item":dict(by_item),
    }


def _minimum_cash(tiers):
    if not tiers:
        return 0
    high=max(
        row["unit_price_copper"]*row["quantity"]
        if row.get("indivisible") else row["unit_price_copper"]
        for row in tiers
    )
    target=sum(row["quantity"] for row in tiers)
    low=0
    while low<high:
        mid=(low+high)//2
        if _sequence(tiers,mid)["units"]==target:
            high=mid
        else:
            low=mid+1
    return low


def _summaries(tiers):
    rows={}
    for tier in tiers:
        row=rows.setdefault(tier["item"],{
            "item":tier["item"],"name":tier["name"],
            "vendor_price_copper":tier["vendor_price_copper"],
            "book_ts":tier["book_ts"],"observed_at":tier["observed_at"],
            "quantity":0,"auction_count":0,"purchase_cost_copper":0,
            "vendor_proceeds_copper":0,"gross_profit_copper":0,
            "minimum_ask_copper":tier["unit_price_copper"],
            "maximum_ask_copper":tier["unit_price_copper"],
        })
        quantity=tier["quantity"]
        cost=tier["unit_price_copper"]*quantity
        proceeds=tier["vendor_price_copper"]*quantity
        row["quantity"]+=quantity
        row["auction_count"]+=tier.get("auction_count",0)
        row["purchase_cost_copper"]+=cost
        row["vendor_proceeds_copper"]+=proceeds
        row["gross_profit_copper"]+=proceeds-cost
        row["minimum_ask_copper"]=min(row["minimum_ask_copper"],tier["unit_price_copper"])
        row["maximum_ask_copper"]=max(row["maximum_ask_copper"],tier["unit_price_copper"])
    return sorted(rows.values(),key=lambda row:(-row["gross_profit_copper"],row["item"]))


def turnover_target_context(equity_copper, production_turnover_copper,
                            daily_equity_turnover_target=3.0):
    """Return the exact vendor bridge from official production to a NAV target.

    Production is the only turnover credited before this research sleeve. The
    target is rounded up and production is expected to be rounded down by the
    caller, so the bridge never overstates attainment by a fractional copper.
    """
    equity=_integer(equity_copper,minimum=0)
    production=_integer(production_turnover_copper,minimum=0)
    target=daily_equity_turnover_target
    if (equity is None or production is None or isinstance(target,bool)
            or not isinstance(target,(int,float)) or not math.isfinite(target)
            or target<0):
        raise ValueError("turnover target inputs must be finite and nonnegative")
    total=int(math.ceil(equity*float(target)-1e-12))
    remaining=max(0,total-production)
    return {
        "daily_equity_turnover_target":float(target),
        "equity_copper":equity,
        "official_production_turnover_copper":production,
        "total_target_turnover_copper":total,
        "remaining_vendor_turnover_copper":remaining,
        "official_production_turnover_fraction":(
            production/equity if equity else None
        ),
        "remaining_vendor_turnover_fraction":(
            remaining/equity if equity else None
        ),
        "vendor_turnover_official_metrics_inclusion":False,
    }


def _action_spend(row):
    return row["unit_price_copper"]*row["quantity"]


def _atomic_purchase(row):
    return (_action_spend(row) if row.get("indivisible")
            else row["unit_price_copper"])


def _live_minimum_action_subset(
    tiers, starting_cash, required_turnover, *,
    max_nodes=MINIMUM_ACTION_SEARCH_MAX_NODES,
    max_seconds=MINIMUM_ACTION_SEARCH_MAX_SECONDS,
):
    """Find the fewest exact live purchase actions that reach ``required``.

    Each uniquely identified item auction is one indivisible action. A
    commodity price tier is one quantity-selected action. Iterative-deepening
    search includes the evolving cash balance, so an action is admitted only
    after prior positive-edge purchases make its atomic purchase affordable.
    The search is strictly bounded by cumulative visited nodes and monotonic
    wall-clock seconds; exhaustion falls back to the exact cash-recycled
    ``capacity`` sweep with ``minimum_actions=None`` and ``proven=False``.
    """
    cash=_integer(starting_cash,minimum=0)
    required=_integer(required_turnover,minimum=0)
    node_budget=_integer(max_nodes,minimum=0)
    if cash is None or required is None:
        raise ValueError("cash and turnover target must be nonnegative integers")
    if (node_budget is None or isinstance(max_seconds,bool)
            or not isinstance(max_seconds,(int,float))
            or not math.isfinite(max_seconds) or max_seconds<0):
        raise ValueError("search budgets must be nonnegative finite numbers")
    empty=_sequence([],cash)
    if required==0:
        return empty,0,True

    capacity=_sequence(tiers,cash)
    actions=list(capacity["selected_tiers"])
    if capacity["gross_purchase_turnover_copper"]<required:
        return capacity,None,False
    actions.sort(key=lambda row:(-_action_spend(row),row["item"],
                                 row.get("auction_id") or 0))
    cumulative=0
    lower_bound=0
    for action in actions:
        cumulative+=_action_spend(action)
        lower_bound+=1
        if cumulative>=required:
            break

    spends=[_action_spend(row) for row in actions]
    profits=[row["vendor_price_copper"]*row["quantity"]-spends[index]
             for index,row in enumerate(actions)]
    atomic=[_atomic_purchase(row) for row in actions]

    nodes=0
    exhausted=False
    deadline=time.monotonic()+float(max_seconds)

    def search(action_limit):
        seen=set()

        def visit(selected,balance,turnover):
            nonlocal nodes,exhausted
            if exhausted:
                return None
            if turnover>=required:
                return selected
            if nodes>=node_budget or time.monotonic()>=deadline:
                exhausted=True
                return None
            nodes+=1
            if len(selected)>=action_limit:
                return None
            key=frozenset(selected)
            if key in seen:
                return None
            seen.add(key)
            slots=action_limit-len(selected)
            remaining=[index for index in range(len(actions))
                       if index not in key]
            if len(remaining)<slots:
                return None
            # Actions are sorted by maximum turnover, so this is a valid
            # optimistic bound on every continuation of this state.
            if turnover+sum(spends[index] for index in remaining[:slots])<required:
                return None
            for index in remaining:
                if exhausted:
                    return None
                if atomic[index]>balance:
                    continue
                found=visit(
                    selected+(index,),balance+profits[index],
                    turnover+spends[index],
                )
                if found is not None:
                    return found
                if exhausted:
                    return None
            return None

        return visit(tuple(),cash,0)

    chosen=None
    minimum_actions=None
    for action_limit in range(lower_bound,len(actions)+1):
        try:
            chosen=search(action_limit)
        except (RecursionError,MemoryError):
            exhausted=True
            chosen=None
            break
        if chosen is not None:
            minimum_actions=action_limit
            break
        if exhausted:
            break
    if chosen is None:
        # ``capacity`` proves a reachable sequence; retain that exact
        # cash-recycled fallback without claiming the minimum-action proof
        # when the bounded search is exhausted, hits recursion/memory limits,
        # or malformed duplicates appear.
        return capacity,None,False

    selected=[dict(actions[index]) for index in chosen]
    # Reduce one divisible commodity tier when possible. This preserves the
    # proven minimum action count while avoiding gratuitous target overshoot.
    total=sum(_action_spend(row) for row in selected)
    for index,row in enumerate(selected):
        if row.get("indivisible") or row["quantity"]<=1:
            continue
        other=total-_action_spend(row)
        needed=max(1,int(math.ceil((required-other)/row["unit_price_copper"])))
        if needed<=row["quantity"]:
            candidate=[dict(value) for value in selected]
            candidate[index]["quantity"]=needed
            exact=_sequence(candidate,cash)
            if (len(exact["selected_tiers"])==len(candidate)
                    and exact["gross_purchase_turnover_copper"]>=required):
                selected=candidate
                break
    exact=_sequence(selected,cash)
    return exact,minimum_actions,True


def live_turnover_target_plan(tiers, starting_cash, target):
    """Exact cash-recycled minimum-action plan for ownership-safe live tiers."""
    required=_integer((target or {}).get("remaining_vendor_turnover_copper",0),
                      minimum=0)
    if required is None:
        raise ValueError("remaining vendor turnover must be an integer")
    sequence,minimum_actions,proven=_live_minimum_action_subset(
        tiers,starting_cash,required
    )
    selected=[]
    cumulative=0
    for rank,row in enumerate(sequence["selected_tiers"],1):
        cumulative+=row["purchase_cost_copper"]
        selected.append({
            **row,
            "target_action_rank":rank,
            "cumulative_target_turnover_copper":cumulative,
        })
    target_met=sequence["gross_purchase_turnover_copper"]>=required
    return {
        "classification":"LIVE_VERIFIED_MINIMUM_ACTION_TURNOVER_TARGET",
        "execution_status":"BLOCKED",
        "execution_eligible":False,
        "official_metrics_inclusion":False,
        "remaining_turnover_target_copper":required,
        "target_met_by_current_book":target_met,
        "minimum_purchase_actions":minimum_actions,
        "minimum_purchase_actions_proven":bool(target_met and proven),
        "purchase_actions":len(selected),
        "exact_cash_recycling":True,
        "gross_purchase_turnover_copper":sequence["gross_purchase_turnover_copper"],
        "peak_simultaneous_cash_deployment_copper":sequence[
            "peak_simultaneous_cash_deployment_copper"
        ],
        "vendor_proceeds_copper":sequence["vendor_proceeds_copper"],
        "deterministic_gross_profit_copper":sequence["deterministic_gross_profit_copper"],
        "starting_cash_copper":sequence["starting_cash_copper"],
        "ending_cash_copper":sequence["ending_cash_copper"],
        "selected_tiers":selected,
        "sequence":{**sequence,"selected_tiers":selected},
        "caveat":(
            "One action means one unique item auction or one commodity price-tier "
            "quantity instruction; client confirmation clicks can differ."
        ),
    }


def public_turnover_target_diagnostic(tiers, starting_cash, target):
    """Minimum displayed-auction aggregate-block diagnostic for public books.

    Public books expose auction counts but not the per-auction stack partition,
    auction IDs, ownership, or exact variants. The dynamic program therefore
    proves a minimum only over whole item aggregate blocks. It deliberately
    makes no claim about the true executable auction-level minimum.
    """
    cash=_integer(starting_cash,minimum=0)
    required=_integer((target or {}).get("remaining_vendor_turnover_copper",0),
                      minimum=0)
    if cash is None or required is None:
        raise ValueError("cash and turnover target must be nonnegative integers")
    rows=_summaries(tiers)
    if required==0:
        sequence=_sequence([],cash)
        chosen_rows=[]
        minimum_auctions=0
        aggregate_minimum=True
    else:
        maximum_auctions=sum(row["auction_count"] for row in rows)
        # At each displayed-auction count retain the aggregate item-block set
        # with the greatest purchase turnover, then gross profit as a tie-break.
        states=[None]*(maximum_auctions+1)
        states[0]=(0,0,tuple())
        for index,row in enumerate(rows):
            clicks=row["auction_count"]
            spend=row["purchase_cost_copper"]
            profit=row["gross_profit_copper"]
            for total_clicks in range(maximum_auctions,clicks-1,-1):
                prior=states[total_clicks-clicks]
                if prior is None:
                    continue
                candidate=(prior[0]+spend,prior[1]+profit,prior[2]+(index,))
                current=states[total_clicks]
                if (current is None or candidate[0]>current[0]
                        or (candidate[0]==current[0]
                            and candidate[1]>current[1])):
                    states[total_clicks]=candidate
        minimum_auctions=None
        selection=tuple()
        for clicks,state in enumerate(states):
            if state is not None and state[0]>=required:
                minimum_auctions=clicks
                selection=state[2]
                break
        aggregate_minimum=minimum_auctions is not None
        if not aggregate_minimum:
            selection=tuple(range(len(rows)))
        chosen_rows=[rows[index] for index in selection]
        selected_items={row["item"] for row in chosen_rows}
        selected_tiers=[row for row in tiers if row["item"] in selected_items]
        sequence=_sequence(selected_tiers,cash)
        expected_units=sum(row["quantity"] for row in selected_tiers)
        if (sequence["units"]!=expected_units
                or sequence["gross_purchase_turnover_copper"]<required):
            # Cash is part of the target problem. If the aggregate minimum is
            # not cash-feasible, publish the exact reachable sweep and withdraw
            # the minimum claim rather than silently assuming more capital.
            sequence=_sequence(tiers,cash)
            chosen_rows=_summaries(sequence["selected_tiers"])
            minimum_auctions=None
            aggregate_minimum=False

    selected=[]
    cumulative=0
    for rank,row in enumerate(chosen_rows,1):
        cumulative+=row["purchase_cost_copper"]
        selected.append({
            **row,
            "target_block_rank":rank,
            "cumulative_target_turnover_copper":cumulative,
        })
    target_met=sequence["gross_purchase_turnover_copper"]>=required
    return {
        "classification":"NON_EXECUTABLE_PUBLIC_TURNOVER_TARGET_DIAGNOSTIC",
        "execution_status":"NON_EXECUTABLE",
        "execution_eligible":False,
        "official_metrics_inclusion":False,
        "remaining_turnover_target_copper":required,
        "target_met_by_displayed_book":target_met,
        "minimum_displayed_auction_count":(
            minimum_auctions if aggregate_minimum and target_met else None
        ),
        "minimum_proven_for_whole_item_aggregate_blocks":bool(
            aggregate_minimum and target_met
        ),
        "auction_level_minimum_unobservable":True,
        "exact_cash_recycling":True,
        "gross_purchase_turnover_copper":sequence["gross_purchase_turnover_copper"],
        "vendor_proceeds_copper":sequence["vendor_proceeds_copper"],
        "deterministic_gross_profit_copper":sequence["deterministic_gross_profit_copper"],
        "starting_cash_copper":sequence["starting_cash_copper"],
        "ending_cash_copper":sequence["ending_cash_copper"],
        "selected_item_blocks":selected,
        "sequence":sequence,
        "caveats":[
            "NON_EXECUTABLE: public books do not identify own or same-account auctions",
            "auction IDs, exact item variants, and per-auction stack partitions are unavailable",
            "the displayed-auction minimum is proven only for whole item aggregate blocks",
            "no public row enters official deployment, turnover, P&L, Sharpe, or mandate attainment",
        ],
    }


def public_book_upper_bound(tape, infos, hour, decision_time, starting_cash, cfg):
    """Point-in-time exact public-book capacity, never an execution ticket."""
    age_minutes=cfg.get(
        "vendor_arbitrage_public_book_max_age_minutes",
        float(cfg.get("max_feed_age_hours",2))*60,
    )
    max_age=float(age_minutes)*60
    tiers=[]
    inspected=complete=0
    if hour is not None:
        for item, info in infos.items():
            vendor=vendor_price(info,cfg)
            if vendor is None:
                continue
            quote=tape.get(item,hour)
            if (quote is None or quote.ts>decision_time
                    or decision_time-quote.ts>max_age or quote.listed<=0):
                continue
            inspected+=1
            versions=tape.levels.get((item,quote.ts),[])
            chosen=None
            for observed,raw in reversed(versions):
                if observed>decision_time:
                    continue
                if not isinstance(raw,list) or not raw:
                    continue
                clean=[]
                valid=True
                for level in raw:
                    if not isinstance(level,(list,tuple)) or len(level)!=3:
                        valid=False
                        break
                    price=_integer(level[0],minimum=1)
                    quantity=_integer(level[1],minimum=1)
                    auctions=_integer(level[2],minimum=1)
                    if (price is None or quantity is None or auctions is None
                            or auctions>quantity
                            or (clean and price<=clean[-1][0])):
                        valid=False
                        break
                    clean.append((price,quantity,auctions))
                # Equality proves that this is the full visible book rather
                # than a provider-capped prefix with unknown cheap depth.
                if (valid and clean[0][0]==quote.ask
                        and sum(row[1] for row in clean)==quote.listed):
                    chosen=(observed,clean)
                    break
            if chosen is None:
                continue
            complete+=1
            observed,levels=chosen
            for price,quantity,auctions in levels:
                if price>=vendor:
                    break
                tiers.append({
                    "source":"public_full_book","item":item,
                    "name":str(info.get("name") or item),
                    "vendor_price_copper":vendor,"unit_price_copper":price,
                    "quantity":quantity,"auction_count":auctions,
                    "book_ts":quote.ts,"observed_at":observed,
                    "ownership_verified":False,"buyout_verified":True,
                })
    unconstrained=_sequence(tiers,_minimum_cash(tiers)) if tiers else _sequence([],0)
    cash_limited=_sequence(tiers,_integer(starting_cash,minimum=0) or 0)
    return {
        "classification":"point_in_time_market_book_upper_bound",
        "execution_eligible":False,
        "portfolio_hour":hour,
        "decision_time":decision_time,
        "freshness_limit_minutes":age_minutes,
        "safe_items_with_fresh_quote":inspected,
        "safe_items_with_complete_full_book":complete,
        "opportunity_items":len({row["item"] for row in tiers}),
        "rows":_summaries(tiers),
        "tiers":tiers,
        "minimum_starting_cash_for_full_sweep_copper":_minimum_cash(tiers),
        "book_upper_bound":unconstrained,
        "cash_constrained_sequence":cash_limited,
        "blockers":[
            "public books do not identify the character's own listings",
            "public tiers are market capacity, not a verified purchase-mail-vendor service rate",
        ],
        "note":(
            "Only exact complete ladders aligned to the portfolio hour are used; "
            "overview quantity, A20/A100 and later-retrieved books never size this result."
        ),
    }


def public_auction_atom_diagnostic(db,cfg,infos,candidate_items,decision_time,
                                   starting_cash,target):
    """Solve a bounded anonymous public atom book, never an execution book.

    Forever AH's current-auctions endpoint preserves exact stack size and a
    multiplicity for identical auctions. It still omits ownership, unique
    auction IDs and exact variants, so these atoms refine only the public
    workload diagnostic and can never enter the live checklist.
    """
    items=[]
    for item in candidate_items:
        if type(item) is int and item>0 and item not in items:
            items.append(item)
    age_minutes=cfg.get(
        "vendor_arbitrage_public_book_max_age_minutes",
        float(cfg.get("max_feed_age_hours",2))*60,
    )
    maximum_age=float(age_minutes)*60
    chosen={}
    if items:
        marks=",".join("?" for _ in items)
        rows=db.execute(
            f"""SELECT item,ts,observed_at,payload FROM history_points
                WHERE provider=? AND region=? AND house=?
                  AND item IN ({marks}) AND ts<=? AND observed_at<=?
                ORDER BY item,observed_at DESC""",
            (PUBLIC_ATOM_PROVIDER,cfg.get("region","us"),cfg["house"],
             *items,decision_time,decision_time),
        )
        for row in rows:
            if row["item"] in chosen or decision_time-row["ts"]>maximum_age:
                continue
            try:
                payload=json.loads(row["payload"])
            except (TypeError,ValueError):
                continue
            if (payload.get("item")!=row["item"]
                    or payload.get("source_ts")!=row["ts"]
                    or payload.get("stack_partition_exact") is not True
                    or payload.get("ownership_verified") is not False
                    or payload.get("auction_ids_available") is not False
                    or not isinstance(payload.get("rows"),list)):
                continue
            chosen[row["item"]]=(row,payload)

    tiers=[]
    source_books=[]
    for item in items:
        source=chosen.get(item)
        vendor=vendor_price(infos.get(item),cfg)
        if source is None or vendor is None:
            continue
        stored,payload=source
        valid=True
        item_tiers=[]
        for group_index,atom in enumerate(payload["rows"]):
            if not isinstance(atom,dict):
                valid=False
                break
            quantity=_integer(atom.get("quantity"),minimum=1)
            count=_integer(atom.get("count"),minimum=1)
            unit_price=_integer(atom.get("unit_buyout"),minimum=1)
            buyout=_integer(atom.get("buyout"),minimum=1)
            if (quantity is None or count is None
                    or (unit_price is None)!=(buyout is None)
                    or (unit_price is not None
                        and buyout!=unit_price*quantity)):
                valid=False
                break
            if unit_price is None or unit_price>=vendor:
                continue
            for occurrence in range(1,count+1):
                item_tiers.append({
                    "source":"forever_ah_anonymous_auction_atom",
                    "item":item,
                    "name":str(infos[item].get("name") or item),
                    "kind":"anonymous_public_item_auction",
                    "vendor_price_copper":vendor,
                    "unit_price_copper":unit_price,
                    "quantity":quantity,"auction_count":1,
                    "book_ts":stored["ts"],
                    "observed_at":stored["observed_at"],
                    "ownership_verified":False,"buyout_verified":True,
                    "indivisible":True,"auction_id":None,
                    "public_atom_group":group_index,
                    "public_atom_occurrence":occurrence,
                    "stack_partition_exact":True,
                })
        if not valid:
            continue
        tiers.extend(item_tiers)
        source_books.append({
            "item":item,"source_ts":stored["ts"],
            "observed_at":stored["observed_at"],
            "total_auctions":payload.get("total_auctions"),
            "total_quantity":payload.get("total_quantity"),
            "sub_vendor_auction_atoms":len(item_tiers),
        })

    required=_integer((target or {}).get("remaining_vendor_turnover_copper",0),
                      minimum=0)
    if required is None:
        raise ValueError("remaining vendor turnover must be an integer")
    sequence,minimum_actions,proven=_live_minimum_action_subset(
        tiers,starting_cash,required
    )
    selected=[]
    cumulative=0
    for rank,row in enumerate(sequence["selected_tiers"],1):
        cumulative+=row["purchase_cost_copper"]
        selected.append({
            **row,"target_atom_rank":rank,
            "cumulative_target_turnover_copper":cumulative,
        })
    target_met=sequence["gross_purchase_turnover_copper"]>=required
    return {
        "classification":"NON_EXECUTABLE_PUBLIC_ATOM_TURNOVER_TARGET_DIAGNOSTIC",
        "execution_status":"NON_EXECUTABLE",
        "execution_eligible":False,"official_metrics_inclusion":False,
        "feed_available":bool(source_books),"source_books":source_books,
        "fresh_target_items":len(source_books),
        "sub_vendor_auction_atoms":len(tiers),
        "remaining_turnover_target_copper":required,
        "target_met_by_anonymous_atom_book":target_met,
        "minimum_anonymous_auction_count":(
            minimum_actions if target_met and proven else None
        ),
        "minimum_anonymous_auction_count_proven":bool(target_met and proven),
        "executable_auction_minimum_unobservable":True,
        "exact_cash_recycling":True,
        "gross_purchase_turnover_copper":sequence["gross_purchase_turnover_copper"],
        "vendor_proceeds_copper":sequence["vendor_proceeds_copper"],
        "deterministic_gross_profit_copper":sequence["deterministic_gross_profit_copper"],
        "starting_cash_copper":sequence["starting_cash_copper"],
        "ending_cash_copper":sequence["ending_cash_copper"],
        "selected_auction_atoms":selected,
        "sequence":{**sequence,"selected_tiers":selected},
        "caveats":[
            "NON_EXECUTABLE: public atoms do not identify own or same-account auctions",
            "public atoms have no unique auction IDs or exact item variants",
            "stack sizes and anonymous auction multiplicities are exact only for this point-in-time snapshot",
            "no public atom enters the live checklist or official deployment, turnover, P&L, Sharpe, or mandate attainment",
        ],
    }


def _live_book(db,cfg,item,now):
    rows=db.execute(
        """SELECT ts,observed_at,kind,complete,payload FROM depth
           WHERE house=? AND item=? AND ts<=? AND observed_at<=?
           ORDER BY ts DESC,observed_at DESC LIMIT 5""",
        (cfg["house"],item,now,now),
    )
    for row in rows:
        if (not row["complete"]
                or now-row["ts"]>cfg["max_depth_age_minutes"]*60):
            continue
        try:
            payload=json.loads(row["payload"])
        except (TypeError,ValueError):
            continue
        if (payload.get("variant") or payload.get("complete") is not True
                or payload.get("ownershipSafe") is not True):
            continue
        if (payload.get("item")!=item or payload.get("kind")!=row["kind"]
                or payload.get("house") not in (None,cfg["house"])
                or payload.get("market") not in (None,"faction")):
            continue
        return row,payload
    return None,None


def _live_tiers(db,cfg,infos,candidate_items,now):
    tiers=[]
    rejected=[]
    for item in sorted(set(candidate_items)):
        info=infos.get(item)
        vendor=vendor_price(info,cfg)
        if vendor is None:
            continue
        row,book=_live_book(db,cfg,item,now)
        if book is None:
            continue
        kind=book.get("kind")
        raw=book.get("tiers")
        raw=list(raw.values()) if isinstance(raw,dict) else raw
        if kind not in ("commodity","item") or not isinstance(raw,list):
            rejected.append({"item":item,"reason":"invalid live book schema"})
            continue
        if kind=="item":
            key=book.get("itemKey")
            if (book.get("variant") is not False or not isinstance(key,dict)
                    or key.get("itemID")!=item
                    or _integer(key.get("itemSuffix",0),minimum=0)!=0):
                rejected.append({"item":item,"reason":"unsafe or unknown item variant"})
                continue
        clean=[]
        valid=True
        seen_auction_ids=set()
        unresolved_grouped=0
        for tier in raw:
            if not isinstance(tier,dict):
                valid=False
                break
            price=_integer(tier.get("price"),minimum=1)
            quantity=_integer(tier.get("qty"),minimum=1)
            own=_integer(tier.get("own"),minimum=0)
            ownership_safe=tier.get("ownershipSafe") is True
            unbuyable=tier.get("unbuyable")
            if (price is None or quantity is None or own is None or own>quantity
                    or not ownership_safe or type(unbuyable) is not bool):
                valid=False
                break
            if ((unbuyable and own!=quantity)
                    or (not unbuyable and own!=0)):
                valid=False
                break
            auction_id=None
            if kind=="item":
                auction_id=_integer(tier.get("auctionID"),minimum=1)
                link=tier.get("link")
                if (auction_id is None or not isinstance(link,str)
                        or f"item:{item}:" not in link
                        or tier.get("indivisible") is not True
                        or _integer(tier.get("auctionCount"),minimum=1)!=1
                        or auction_id in seen_auction_ids):
                    valid=False
                    break
                seen_auction_ids.add(auction_id)
                grouped=tier.get("groupedResult") is True
                unresolved=_integer(tier.get("unresolvedQuantity",0),minimum=0)
                if unresolved is None or (grouped and (quantity!=1 or unresolved<1)):
                    valid=False
                    break
                unresolved_grouped+=unresolved
            clean.append((price,quantity-own,auction_id,bool(tier.get("bidOnly")),
                          unbuyable,kind=="item"))
        if not valid:
            rejected.append({"item":item,"reason":"malformed live tier; entire item failed closed"})
            continue
        if unresolved_grouped:
            rejected.append({
                "item":item,
                "quantity":unresolved_grouped,
                "reason":(
                    "grouped item result exposes only one identified auction; "
                    "unresolved remainder blocked pending a fresh scan"
                ),
            })
        for price,quantity,auction_id,bid_only,unbuyable,indivisible in clean:
            if quantity<=0 or bid_only or unbuyable or price>=vendor:
                continue
            tiers.append({
                "source":"complete_live_addon_book","item":item,
                "name":str(info.get("name") or item),"kind":kind,
                "vendor_price_copper":vendor,"unit_price_copper":price,
                "quantity":quantity,
                "auction_count":1 if kind=="item" else 0,
                "auction_id":auction_id,"book_ts":row["ts"],
                "observed_at":row["observed_at"],"ownership_verified":True,
                "buyout_verified":True,"indivisible":indivisible,
            })
    return tiers,rejected


def operational_gate(cfg,equity_copper,now):
    """Return observed operational throughput, or explicit nulls by default."""
    profile=cfg.get("vendor_arbitrage_operations") or {}
    verified=profile.get("verified") is True
    required={
        "buyer_mail_p75_minutes":profile.get("buyer_mail_p75_minutes"),
        "ah_vendor_service_p75_minutes":profile.get("ah_vendor_service_p75_minutes"),
        "matched_cycles":profile.get("matched_cycles"),
        "observed_daily_turnover_copper":profile.get("observed_daily_turnover_copper"),
        "as_of":profile.get("as_of"),
    }
    current=_integer(now,minimum=0)
    as_of=_integer(required["as_of"],minimum=1)
    maximum_age_hours=cfg.get("vendor_arbitrage_operations_max_age_hours",24)
    maximum_age_seconds=float(maximum_age_hours)*HOUR
    time_valid=(current is not None and as_of is not None
                and 0<=current-as_of<=maximum_age_seconds)
    valid=(
        verified
        and isinstance(required["buyer_mail_p75_minutes"],(int,float))
        and not isinstance(required["buyer_mail_p75_minutes"],bool)
        and math.isfinite(required["buyer_mail_p75_minutes"])
        and required["buyer_mail_p75_minutes"]>=0
        and isinstance(required["ah_vendor_service_p75_minutes"],(int,float))
        and not isinstance(required["ah_vendor_service_p75_minutes"],bool)
        and math.isfinite(required["ah_vendor_service_p75_minutes"])
        and required["ah_vendor_service_p75_minutes"]>0
        and _integer(required["matched_cycles"],minimum=5) is not None
        and _integer(required["observed_daily_turnover_copper"],minimum=1) is not None
        and time_valid
    )
    turnover=(int(required["observed_daily_turnover_copper"]) if valid else None)
    equity=_integer(equity_copper,minimum=0)
    return {
        "verified":bool(valid),
        "daily_turnover_copper":turnover,
        "daily_equity_turnover_fraction":(
            turnover/equity if turnover is not None and equity else None
        ),
        "buyer_mail_p75_minutes":(
            float(required["buyer_mail_p75_minutes"]) if valid else None
        ),
        "ah_vendor_service_p75_minutes":(
            float(required["ah_vendor_service_p75_minutes"]) if valid else None
        ),
        "matched_cycles":int(required["matched_cycles"]) if valid else 0,
        "as_of":int(required["as_of"]) if valid else None,
        "blockers":([] if valid else list(dict.fromkeys([
            "buyer purchase-to-mail latency has not been prospectively verified",
            "AH-to-vendor-to-AH service time and observed daily turnover are unverified",
            *((["operational throughput verification is future-dated or stale"])
              if as_of is not None and not time_valid else []),
        ]))),
        "note":(
            "Operational turnover is an observed manual-cycle statistic, never "
            "the current book multiplied by an assumed number of daily cycles."
        ),
    }


def live_execution_checklist(db,cfg,infos,candidate_items,now,starting_cash,
                             equity_copper,balance_blockers=(),
                             turnover_target=None):
    tiers,rejected=_live_tiers(db,cfg,infos,candidate_items,now)
    sequence=_sequence(tiers,_integer(starting_cash,minimum=0) or 0)
    operations=operational_gate(cfg,equity_copper,now)
    blockers=list(dict.fromkeys([*balance_blockers,*operations["blockers"]]))
    if not tiers:
        blockers.append("capture a complete fresh addon book with exact sub-vendor buyouts")
    elif not sequence["units"]:
        blockers.append("discretionary cash cannot fund the cheapest exact sub-vendor unit")
    status="READY" if sequence["units"] and not blockers else "BLOCKED"
    target_plan=live_turnover_target_plan(tiers,starting_cash,turnover_target or {})
    required=target_plan["remaining_turnover_target_copper"]
    observed_capacity=operations.get("daily_turnover_copper")
    plan_capacity_requirement=(
        target_plan["gross_purchase_turnover_copper"]
        if target_plan["target_met_by_current_book"] else required
    )
    operationally_sufficient=(
        operations["verified"]
        and observed_capacity is not None
        and observed_capacity>=plan_capacity_requirement
    )
    target_blockers=list(blockers)
    if not target_plan["target_met_by_current_book"]:
        target_blockers.append(
            "verified current book cannot fill the remaining daily turnover target"
        )
    if operations["verified"] and not operationally_sufficient:
        target_blockers.append(
            "observed daily purchase-mail-vendor capacity is below the target plan's exact spend"
        )
    target_ready=(status=="READY"
                  and target_plan["target_met_by_current_book"]
                  and operationally_sufficient)
    target_plan.update({
        "execution_status":"READY" if target_ready else "BLOCKED",
        "execution_eligible":target_ready,
        "observed_daily_operational_capacity_copper":observed_capacity,
        "required_daily_operational_capacity_copper":plan_capacity_requirement,
        "operational_capacity_sufficient":operationally_sufficient,
        "blockers":list(dict.fromkeys(target_blockers)),
    })
    return {
        "classification":"complete_live_book_execution_checklist",
        "execution_status":status,
        "starting_discretionary_cash_copper":_integer(starting_cash,minimum=0) or 0,
        "opportunity_items":len({row["item"] for row in tiers}),
        "rows":_summaries(tiers),"tiers":tiers,"rejected_books":rejected,
        "sequence":sequence,"operational_throughput":operations,
        "turnover_target_plan":target_plan,
        "blockers":blockers,
        "excluded_from_portfolio_statistics":True,
    }


def official_portfolio_integration(risk,sleeve,equity_copper):
    """Add an exact READY vendor target to the frozen ordinary portfolio.

    This is residual-cash accounting, not a joint reoptimization.  A blocked
    target is an identity operation.  Recycled purchase spend is turnover;
    only the largest atomic purchase is simultaneous deployment.  Gross edge
    is deterministic *if purchased*, not already realized.
    """
    result=dict(risk or {})
    live=(sleeve or {}).get("live_execution_checklist") or {}
    plan=live.get("turnover_target_plan") or {}
    operations=live.get("operational_throughput") or {}
    blockers=[]
    def gate(ok,reason):
        if not ok:
            blockers.append(reason)
    gate(live.get("execution_status")=="READY","live checklist is not READY")
    gate(plan.get("execution_status")=="READY"
         and plan.get("execution_eligible") is True,
         "target plan is not READY")
    gate(plan.get("target_met_by_current_book") is True,
         "current exact book does not fill the target")
    gate(plan.get("exact_cash_recycling") is True,
         "exact cash recycling is not proven")
    gate(plan.get("operational_capacity_sufficient") is True,
         "observed operational capacity is insufficient")
    gate(operations.get("verified") is True
         and _integer(operations.get("matched_cycles"),minimum=5) is not None,
         "five-cycle operational verification is absent")
    gate(not live.get("blockers") and not plan.get("blockers"),
         "wallet, book, ownership, or operating blockers remain")
    selected=plan.get("selected_tiers") or []
    gate(bool(selected),"target has no selected live rows")
    ids=[]
    for row in selected:
        safe=(isinstance(row,dict)
              and row.get("source")=="complete_live_addon_book"
              and row.get("ownership_verified") is True
              and row.get("buyout_verified") is True
              and row.get("vendor_price_copper",0)>row.get("unit_price_copper",0)
              and row.get("own",0)==0)
        if safe and row.get("kind")=="item":
            auction_id=_integer(row.get("auction_id"),minimum=1)
            safe=auction_id is not None and row.get("indivisible") is True
            if safe:
                ids.append(auction_id)
        elif safe:
            safe=row.get("kind")=="commodity"
        gate(safe,"target contains an owned or unsafe live row")
    gate(len(ids)==len(set(ids)),"target repeats an auction ID")
    cash=_integer(plan.get("starting_cash_copper"),minimum=1)
    turnover=_integer(plan.get("gross_purchase_turnover_copper"),minimum=1)
    profit=_integer(plan.get("deterministic_gross_profit_copper"),minimum=1)
    observed=_integer(plan.get("observed_daily_operational_capacity_copper"),minimum=1)
    gate(cash is not None and turnover is not None and profit is not None,
         "exact positive cash, turnover, or edge is absent")
    gate(observed is not None and turnover is not None and observed>=turnover,
         "observed throughput does not cover exact spend")
    exact=None
    if not blockers:
        exact=_sequence(selected,cash)
        gate(exact["units"]==sum(row["quantity"] for row in selected)
             and exact["gross_purchase_turnover_copper"]==turnover
             and exact["deterministic_gross_profit_copper"]==profit,
             "selected rows do not reconcile to the exact cash sequence")
    eligible=not blockers
    official_turnover=min(turnover,observed) if eligible else 0
    peak=(exact["peak_simultaneous_cash_deployment_copper"]
          if eligible else 0)
    official_profit=profit if eligible else 0
    diagnostic={
        "classification":"CONDITIONAL_OFFICIAL_RESIDUAL_CASH_INTEGRATION",
        "eligible":eligible,"included":eligible,
        "required_gate":"turnover_target_plan.execution_status == READY",
        "joint_reoptimization":False,"ordinary_allocation_frozen":True,
        "global_optimality_claim":False,
        "official_turnover_copper":official_turnover,
        "deterministic_if_purchased_gross_pnl_copper":official_profit,
        "peak_simultaneous_cash_deployment_copper":peak,
        "gross_recycled_spend_is_deployment":False,
        "incremental_modeled_sd_copper":0,
        "operational_risk_treatment":(
            "five-cycle readiness gate and observed-throughput cap; no "
            "unmeasured operational variance or cycle multiplier"
        ),
        "blockers":list(dict.fromkeys(blockers)),
        "note":("Feasible post-allocation residual-cash accounting only; a "
                "joint optimizer could select a different ordinary book."),
    }
    if not eligible:
        return result,diagnostic
    equity=_integer(equity_copper,minimum=1)
    if equity is None:
        diagnostic.update(eligible=False,included=False,
                          official_turnover_copper=0,
                          deterministic_if_purchased_gross_pnl_copper=0,
                          peak_simultaneous_cash_deployment_copper=0,
                          blockers=["official equity is invalid"])
        return result,diagnostic
    keys=("deployed_capital_gold","capital_utilization_fraction",
          "idle_cash_gold","discretionary_idle_cash_gold",
          "robust_expected_new_pnl_gold","daily_notional_turnover_gold",
          "daily_capital_turnover_fraction","total_book_sd_gold",
          "total_book_cvar95_gold","daily_model_sharpe")
    result["ordinary_only_metrics"]={key:result.get(key) for key in keys}
    peak_gold,turnover_gold,profit_gold=(peak/10000,official_turnover/10000,
                                        official_profit/10000)
    equity_gold=equity/10000
    number=lambda key: float(result.get(key,0) or 0)
    result["vendor_arbitrage_official_metrics"]={
        "turnover_gold":turnover_gold,
        "deterministic_if_purchased_gross_pnl_gold":profit_gold,
        "peak_simultaneous_cash_deployment_gold":peak_gold,
        "incremental_modeled_sd_gold":0.,
    }
    result["vendor_arbitrage_official_inclusion"]=True
    for key in ("cash_required_gold","new_deployed_capital_gold",
                "new_operating_funding_gold",
                "cash_required_with_relist_reserve_gold",
                "cash_required_with_operational_reserve_gold"):
        if key in result:
            result[key]=number(key)+peak_gold
    result["deployed_capital_gold"]=number("deployed_capital_gold")+peak_gold
    result["capital_utilization_fraction"]=min(
        1.,result["deployed_capital_gold"]/equity_gold)
    for key in ("idle_cash_gold","cash_on_hand_after_deployment_gold",
                "discretionary_idle_cash_gold"):
        if key in result:
            result[key]=max(0.,number(key)-peak_gold)
    target=float(result.get("capital_utilization_target",0) or 0)
    result["capital_utilization_shortfall_gold"]=max(
        0.,target*equity_gold-result["deployed_capital_gold"])
    result["robust_expected_new_pnl_gold"]=(
        number("robust_expected_new_pnl_gold")+profit_gold)
    result["daily_notional_turnover_gold"]=(
        number("daily_notional_turnover_gold")+turnover_gold)
    result["daily_capital_turnover_fraction"]=(
        result["daily_notional_turnover_gold"]/equity_gold)
    turnover_target=float(result.get("daily_capital_turnover_target",0) or 0)
    result["daily_capital_turnover_target_met"]=(
        result["daily_capital_turnover_fraction"]+1e-9>=turnover_target)
    result["mandate_target_attainment"]=min(
        result["capital_utilization_fraction"]/target if target else 1.,
        result["daily_capital_turnover_fraction"]/turnover_target
        if turnover_target else 1.,
    )
    result["total_book_cvar95_gold"]=max(
        0.,number("total_book_cvar95_gold")-profit_gold)
    sd=number("total_book_sd_gold")
    result["daily_model_sharpe"]=(
        result["robust_expected_new_pnl_gold"]/sd if sd>1e-12 else None)
    days=result.get("selected_modeled_sharpe_effective_days")
    if result["daily_model_sharpe"] is not None and type(days) is int and days>1:
        score=result["daily_model_sharpe"]
        se=math.sqrt((1.+.5*score**2)/(days-1))
        result["selected_modeled_sharpe_standard_error"]=se
        result["selected_modeled_sharpe_one_se_lower_bound"]=score-se
        result["selected_modeled_sharpe_one_se_upper_bound"]=score+se
        result["selected_modeled_sharpe_one_se_lower_bound_positive"]=score-se>0
    result["selected_sharpe_difference_from_maximum"]=None
    result["selected_sharpe_within_one_standard_error"]=None
    result["maximum_sharpe_scope"]=(
        "ordinary_only; vendor sleeve was not jointly reoptimized")
    result["method"]=(str(result.get("method") or "ordinary portfolio model")
                      + "; conditional vendor residual-cash accounting")
    return result,diagnostic


def craft_to_vendor_carry_plan(tape, infos, craft_specs, hour, now, starting_cash, cfg):
    """Route residual dry powder into 0%-regret known craft-to-vendor carry recipes.

    Evaluates known recipes (e.g., Silk Bandage 6450, Simple Poultice 255716) whose
    guaranteed NPC vendor payout strictly exceeds conservative AH input acquisition
    cost. Bounded by visible AH input depth fraction, bag-slot capacity, and
    residual dry powder. Never mixes with AH-resale craft tickets.
    """
    starting_cash = max(0, int(starting_cash))
    if not cfg.get("craft_to_vendor_carry_enabled", True) or not craft_specs or starting_cash <= 0:
        return {
            "enabled": bool(cfg.get("craft_to_vendor_carry_enabled", True)),
            "starting_dry_powder_copper": starting_cash,
            "total_spend_copper": 0,
            "total_vendor_proceeds_copper": 0,
            "total_gross_profit_copper": 0,
            "expected_4h_regret_ratio": 0.0,
            "estimated_occupancy_hours": 0.5,
            "pnl_per_copper_hour": 0.0,
            "actions": [],
        }
    from .forecasts import craft_input_curve, curve_average_price

    depth_frac = max(0.05, min(1.0, float(cfg.get("craft_to_vendor_depth_fraction", 0.5))))
    max_slots = max(1, int(cfg.get("craft_to_vendor_max_slots", 20)))
    max_units_per_slot = 20
    opps = []
    for spec in craft_specs:
        v = vendor_price(infos.get(spec.item), cfg)
        if not v:
            continue
        curves = {}
        ok = True
        for ing, req in spec.inputs.items():
            obs = tape.get(ing, hour)
            curve = craft_input_curve(tape, ing, obs, now, cfg, "craft")
            if not curve or (curve.get("source_kind") != "npc_vendor" and not obs):
                ok = False
                break
            curves[ing] = curve
        if not ok:
            continue
        cost1 = 0.0
        max_batches = 10**9
        for ing, req in spec.inputs.items():
            term = curve_average_price(curves[ing], req)
            if term is None:
                ok = False
                break
            cost1 += float(term[0]) * req
            avail = int(math.floor(curves[ing]["capacity"] * depth_frac)) // req
            max_batches = min(max_batches, avail)
        if not ok or cost1 <= 0 or max_batches < 1:
            continue
        unit_payout = float(v) * int(spec.output)
        unit_edge = unit_payout - cost1
        if unit_edge <= 0:
            continue
        slot_cap = max(1, (max_slots * max_units_per_slot) // max(1, int(spec.output)))
        cap = min(max_batches, slot_cap)
        opps.append({
            "spec": spec,
            "curves": curves,
            "vendor": int(v),
            "cost1": cost1,
            "unit_edge": unit_edge,
            "roi": unit_edge / cost1,
            "cap": cap,
        })

    opps.sort(key=lambda row: (row["roi"], row["unit_edge"]), reverse=True)
    rem_cash = float(starting_cash)
    tot_spend = 0
    tot_proceeds = 0
    tot_profit = 0
    actions = []
    for o in opps:
        spec = o["spec"]
        if rem_cash < o["cost1"]:
            continue
        batches = min(o["cap"], int(rem_cash // o["cost1"]))
        if batches < 1:
            continue
        # Re-price exact ladder cost at selected batches
        exact_spend = 0.0
        ok = True
        for ing, req in spec.inputs.items():
            term = curve_average_price(o["curves"][ing], req * batches)
            if term is None:
                ok = False
                break
            exact_spend += float(term[0]) * req * batches
        if not ok or exact_spend <= 0 or exact_spend > rem_cash + 1e-6:
            continue
        proceeds = int(batches * spec.output * o["vendor"])
        spend_int = int(math.ceil(exact_spend))
        profit = proceeds - spend_int
        if profit <= 0:
            continue
        rem_cash -= spend_int
        tot_spend += spend_int
        tot_proceeds += proceeds
        tot_profit += profit
        actions.append({
            "strategy": "craft_to_vendor_carry",
            "exit_channel": "npc_vendor",
            "item": int(spec.item),
            "name": (infos.get(spec.item) or {}).get("name", str(spec.item)),
            "batches": int(batches),
            "output_units": int(batches * spec.output),
            "inputs": {int(k): int(v * batches) for k, v in spec.inputs.items()},
            "vendor_copper_per_unit": int(o["vendor"]),
            "spend_copper": spend_int,
            "vendor_proceeds_copper": proceeds,
            "gross_profit_copper": profit,
            "roi": float(profit / spend_int),
            "expected_4h_regret_ratio": 0.0,
        })

    occ_h = 0.5
    pnl_per_ch = float(tot_profit / (tot_spend * occ_h)) if tot_spend > 0 else 0.0
    return {
        "enabled": True,
        "starting_dry_powder_copper": starting_cash,
        "total_spend_copper": tot_spend,
        "total_vendor_proceeds_copper": tot_proceeds,
        "total_gross_profit_copper": tot_profit,
        "expected_4h_regret_ratio": 0.0,
        "estimated_occupancy_hours": occ_h,
        "pnl_per_copper_hour": pnl_per_ch,
        "actions": actions,
    }


def report(db,cfg,tape,infos,prices,hour,now,starting_cash,equity_copper,
           balance_blockers=(),production_turnover_copper=0,
           daily_equity_turnover_target=None,craft_specs=()):
    target=turnover_target_context(
        equity_copper,production_turnover_copper,
        (cfg.get("minimum_daily_equity_turnover",3.0)
         if daily_equity_turnover_target is None
         else daily_equity_turnover_target),
    )
    public=public_book_upper_bound(tape,infos,hour,now,starting_cash,cfg)
    public["turnover_target_diagnostic"]=public_turnover_target_diagnostic(
        public["tiers"],starting_cash,target
    )
    atom_items=[
        row["item"]
        for row in public["turnover_target_diagnostic"].get(
            "selected_item_blocks",[]
        )
    ]
    public["auction_atom_target_diagnostic"]=public_auction_atom_diagnostic(
        db,cfg,infos,atom_items,now,starting_cash,target
    )
    candidates=set(public_row["item"] for public_row in public["rows"])
    for item,price in prices.items():
        vendor=vendor_price(infos.get(item),cfg)
        if vendor and _integer(price.get("min_buyout"),minimum=1) is not None \
                and price["min_buyout"]<vendor:
            candidates.add(item)
    for row in db.execute(
            "SELECT DISTINCT item FROM depth WHERE house=? AND ts<=? AND observed_at<=?",
            (cfg["house"],now,now)):
        candidates.add(row["item"])
    live=live_execution_checklist(
        db,cfg,infos,candidates,now,starting_cash,equity_copper,balance_blockers,
        target,
    )
    carry=craft_to_vendor_carry_plan(
        tape,infos,craft_specs,hour,now,starting_cash,cfg,
    )
    return {
        "strategy":STRATEGY,
        "turnover_target":target,
        "market_book_upper_bound":public,
        "live_execution_checklist":live,
        "craft_to_vendor_carry":carry,
        "official_portfolio_inclusion":False,
        "official_sharpe_inclusion":False,
        "official_deployment_inclusion":False,
        "official_turnover_inclusion":False,
        "reason":(
            "Direct vendor gross P&L is deterministic at purchase, but repeated "
            "operational throughput is not yet measured end to end."
        ),
    }
