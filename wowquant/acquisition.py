"""Research-only frontier for recipes the recorded character does not know.

This module is intentionally disconnected from ``catalog()``,
``Session.forecasts`` and the portfolio allocator.  It can identify recipes
worth learning, but it can never create an execution ticket or dilute the
multiple-testing correction used by the production universe.
"""
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import time
from zoneinfo import ZoneInfo

from .forecasts import VERSION, Recipe, Session, ordinary_one_sided_probability
from .information_priority import build_information_priority_queue
from .model import group
from .operations import load_operation_profiles, operationalize_market_metrics
from .report import clean, coins, publish
from .store import ROOT, item_map, saved
from .tape import HOUR, Tape
from .unlocks import load_unlock_profiles


MAX_ACQUISITION_RECIPES = 512
MAX_ADAPTIVE_ACQUISITION_RECIPES = 128
MAX_REPORT_ROWS = 100
BLOCKERS = [
    "unknown_recipe",
    "learning_cost_missing",
    "skill_requirement_missing",
    "learning_location_missing",
    "operational_prerequisites_missing",
]
MISSING_METADATA = [
    "learning_cost","skill_requirement","learning_location",
    "operational_prerequisites",
]
OPERATION_PROFILES_PATH = ROOT/"data"/"recipe_operations.json"
UNLOCK_PROFILES_PATH = ROOT/"data"/"recipe_unlocks.json"


def _values(value):
    if isinstance(value, dict):
        return value.values()
    return value or ()


def character_profession_snapshot(account, configured_character, *, cfg=None):
    """Return saved profession levels for the configured character.

    Profiteer keys profession scans by its full character key while recipe
    capability flags use the short character name. When ``cfg`` is supplied,
    resolve through the verified character-identity resolver without prefix
    guessing; otherwise preserve legacy single-key lookup. Missing or malformed
    scans remain absent rather than being interpreted as skill zero.
    """
    rows=account.get("charProfs") or {}
    if not isinstance(rows,dict):
        return {}
    if cfg is not None:
        from .character_identity import resolve_char_profs
        selected=resolve_char_profs(account, cfg)
    else:
        selected=rows.get(configured_character)
    if not isinstance(selected,dict) and (cfg is None or not cfg.get("character_identity_aliases")):
        short=str(configured_character).split("-",1)[0]
        matches=[value for key,value in rows.items()
                 if str(key).split("-",1)[0]==short and isinstance(value,dict)]
        selected=matches[0] if len(matches)==1 else None
    if not isinstance(selected,dict):
        return {}
    result={}
    for raw_id,row in selected.items():
        if not isinstance(row,dict):
            continue
        name=row.get("name")
        skill=row.get("skill")
        maximum=row.get("maxSkill")
        observed=row.get("scannedAt")
        if (not isinstance(name,str) or not name.strip()
                or type(skill) is not int or skill<0
                or type(maximum) is not int or maximum<skill
                or type(observed) is not int or observed<=0):
            continue
        try:
            profession_id=int(raw_id)
        except (TypeError,ValueError):
            profession_id=None
        result[name.casefold()]={
            "id":profession_id,
            "name":name.strip(),
            "skill":skill,
            "max_skill":maximum,
            "observed_at":observed,
        }
    return result


def unknown_recipe_specs(account, infos, character, observed_at):
    """Return deterministic, tradable recipe specs not known by ``character``.

    The addon records the recipe formula and profession but not the cost,
    skill requirement or location needed to learn it.  Those omissions remain
    explicit blockers in every exported row.
    """
    from .character_identity import is_known_recipe

    specs=[]
    metadata={}
    excluded=Counter()
    for raw_item, spells in sorted(
            (account.get("crafts") or {}).items(), key=lambda row:int(row[0])):
        item=int(raw_item)
        info=infos.get(item)
        for raw_spell, data in sorted(
                (spells or {}).items(), key=lambda row:str(row[0])):
            spell=str(raw_spell)
            if is_known_recipe(data, character):
                excluded["known_recipe"]+=1
                continue
            if (not info or info.get("bind_type") in (1,4)
                    or info.get("class")==12):
                excluded["unsellable_or_unknown_output"]+=1
                continue
            inputs=Counter()
            for reagent in _values(data.get("reagents")):
                try:
                    ingredient=int(reagent["itemID"])
                    count=int(reagent["count"])
                except (KeyError,TypeError,ValueError):
                    inputs.clear()
                    break
                if ingredient<=0 or count<=0:
                    inputs.clear()
                    break
                inputs[ingredient]+=count
            try:
                output=int(data.get("qtyMin",0))
            except (TypeError,ValueError):
                output=0
            if not inputs or output<1:
                excluded["invalid_recipe_formula"]+=1
                continue
            spec=Recipe(
                item,spell,dict(inputs),output,group(item,info,data),
                int(observed_at),
            )
            specs.append(spec)
            metadata[item,spell]={
                "profession":data.get("prof") or "unknown",
                "known_recipe":False,
                "learning_cost":None,
                "skill_requirement":None,
                "learning_location":None,
                "operational_prerequisites":None,
            }
    return specs,metadata,dict(excluded)


def acquisition_discovery_control(forecasts, level):
    """Apply Bonferroni-within-family and BY-across-acquisition-families.

    Only ``acquisition_*`` fields are written.  The function is deliberately
    separate from ordinary production discovery control, and callers pass it
    only forecasts built from unknown recipes.
    """
    grouped={}
    for forecast in forecasts:
        grouped.setdefault(forecast.candidate.key,[]).append(forecast)
    actionable=[]
    for key,variants in grouped.items():
        trial_probabilities={}
        for forecast in variants:
            candidate=forecast.candidate
            probability=ordinary_one_sided_probability(candidate)
            candidate.forecast["acquisition_one_sided_p"]=probability
            trial_id=candidate.forecast.get(
                "ordinary_trial_id",
                f"{candidate.target}:{candidate.listing_hours}",
            )
            trial_probabilities.setdefault(str(trial_id),[]).append(probability)
        trial_minima=[min(values) for values in trial_probabilities.values()]
        tested_count=max(
            [len(trial_minima), *[
                int((row.candidate.forecast or {}).get(
                    "ordinary_price_duration_trials_tested",0
                )) for row in variants
            ]]
        )
        tested_minimum=min(
            [*trial_minima, *[
                float((row.candidate.forecast or {}).get(
                    "ordinary_price_duration_min_p_tested",1.
                )) for row in variants
            ]],
            default=1.,
        )
        hypothesis_count=max(
            tested_count,
            *[
                int((row.candidate.forecast or {}).get(
                    "ordinary_price_duration_lot_hypotheses_tested",0
                )) for row in variants
            ],
        )
        hypothesis_minimum=min(
            tested_minimum,
            *[
                float((row.candidate.forecast or {}).get(
                    "ordinary_price_duration_lot_min_p_tested",1.
                )) for row in variants
            ],
        )
        family_p=min(1.,hypothesis_count*hypothesis_minimum)
        can_pay=any(
            isinstance(row.candidate.forecast.get("cash_profit_if_sold"),(int,float))
            and not isinstance(row.candidate.forecast.get("cash_profit_if_sold"),bool)
            and math.isfinite(float(row.candidate.forecast["cash_profit_if_sold"]))
            and float(row.candidate.forecast["cash_profit_if_sold"])>0
            and row.candidate.forecast.get(
                "current_target_has_confirmed_trade_support"
            ) is not False
            for row in variants
        )
        common={
            "acquisition_family_p":family_p,
            "acquisition_trials_tested":tested_count,
            "acquisition_hypotheses_tested":hypothesis_count,
            "acquisition_fdr_actionable":can_pay,
            "acquisition_fdr_universe_reason":(
                "positive fee-net full-sale payoff" if can_pay else
                "excluded: nonpositive or missing fee-net full-sale payoff"
            ),
        }
        for row in variants:
            row.candidate.forecast.update(common)
        if can_pay:
            actionable.append((key,family_p,variants))
        else:
            for row in variants:
                row.candidate.forecast.update(
                    acquisition_fdr_q=1.,
                    acquisition_fdr_level=float(level),
                    acquisition_fdr_pass=False,
                )
    ranked=sorted(actionable,key=lambda row:row[1])
    tests=len(ranked)
    harmonic=sum(1/i for i in range(1,tests+1)) if tests else 1.
    adjusted=[1.]*tests
    running=1.
    for index in range(tests-1,-1,-1):
        rank=index+1
        running=min(running,ranked[index][1]*tests*harmonic/rank)
        adjusted[index]=min(1.,running)
    for (_,_,variants),q_value in zip(ranked,adjusted,strict=True):
        passed=q_value<=level
        for row in variants:
            row.candidate.forecast.update(
                acquisition_fdr_q=q_value,
                acquisition_fdr_level=float(level),
                acquisition_fdr_pass=passed,
            )
    return forecasts


def _mode_metrics(forecast):
    candidate=forecast.candidate
    detail=candidate.forecast
    batches=int(detail.get("state_batches",1))
    funding=float(detail.get(
        "state_total_funding",batches*(candidate.cost+candidate.deposit)
    ))
    turnover=float(detail.get("state_daily_turnover",funding))
    robust=float(detail.get("daily_robust_pnl",candidate.robust_pnl))*batches
    mean=float(detail.get("daily_mean_pnl",candidate.mean_pnl))*batches
    return {
        "mode_id":detail.get("mode_id"),
        "target_copper":int(candidate.target),
        "listing_hours":int(candidate.listing_hours),
        "batches":batches,
        "output_units":int(detail.get("state_output_units",batches*candidate.output)),
        "funding_gold":funding/10000,
        "daily_turnover_gold":turnover/10000,
        "robust_daily_pnl_gold":robust/10000,
        "mean_daily_pnl_gold":mean/10000,
        "capital_turns_per_day":float(detail.get("capital_turns_per_day",1)),
        "compatible_units_per_day":detail.get(
            "output_price_compatible_units_per_day"
        ),
        "pricing_rule":detail.get("pricing_rule"),
        "adaptive_price_frontier":bool(
            detail.get("acquisition_adaptive_price_frontier",False)
        ),
        "price_targets_tested":int(detail.get(
            "price_frontier_pre_signature_target_count",
            detail.get("ordinary_price_duration_trials_tested",0)//3,
        )),
        "price_signature_representatives":int(detail.get(
            "price_frontier_signature_representatives",0
        )),
        "causal_price_breakpoints":int(detail.get(
            "price_frontier_causal_breakpoints",0
        )),
        "absolute_confirmed_price_support_days":detail.get(
            "absolute_confirmed_price_support_days"
        ),
        "absolute_confirmed_price_observed_days":detail.get(
            "absolute_confirmed_price_observed_days"
        ),
        "absolute_confirmed_price_support_required_days":detail.get(
            "absolute_confirmed_price_support_required_days"
        ),
        "current_target_has_confirmed_trade_support":detail.get(
            "current_target_has_confirmed_trade_support"
        ),
    }


def recorded_funding_ceiling(db, cfg, now):
    """Return the latest explicit cash/equity ceiling in gold.

    Acquisition research does not recompute or mutate the production balance
    sheet.  It reads the latest immutable report at or before the decision
    time and uses the lesser of recorded character cash and sizing equity.
    Manual-capital configurations are a fail-closed fallback.
    """
    row=db.execute(
        "SELECT ts,payload FROM reports WHERE ts<=? ORDER BY ts DESC LIMIT 1",
        (int(now),),
    ).fetchone()
    values=[]
    source="unavailable"
    as_of=None
    if row:
        report=json.loads(row["payload"])
        balance=report.get("balance_sheet") or {}
        for key in ("cash","risk_equity"):
            value=balance.get(key)
            if (isinstance(value,(int,float)) and not isinstance(value,bool)
                    and math.isfinite(float(value)) and value>=0):
                values.append(float(value)/10000)
        source="latest stored production balance: min(character cash, risk equity)"
        as_of=int(row["ts"])
    if len(values)<2:
        values=[]
        for key in ("liquid_gold","equity_gold"):
            value=cfg.get(key)
            if (isinstance(value,(int,float)) and not isinstance(value,bool)
                    and math.isfinite(float(value)) and value>=0):
                values.append(float(value))
        source="manual config: min(liquid gold, equity)" if len(values)==2 else "unavailable"
        as_of=int(now) if len(values)==2 else None
    return {
        "gold":min(values) if len(values)==2 else 0.,
        "source":source,
        "as_of":as_of,
        "available":len(values)==2,
    }


def recorded_production_information_context(db, now):
    """Read the latest immutable production evidence context, if available.

    Acquisition remains an isolated research run.  Reading its sibling
    exploration nominations lets the artifact rank the next data actions
    across sleeves without importing either sleeve into production forecasts
    or recomputing any production q-value.
    """
    try:
        row=db.execute(
            "SELECT ts,payload FROM reports WHERE ts<=? ORDER BY ts DESC LIMIT 1",
            (int(now),),
        ).fetchone()
    except Exception:
        return {}
    if not row:
        return {}
    try:
        payload=json.loads(row["payload"])
        report_ts=int(row["ts"])
    except (KeyError,IndexError,TypeError,ValueError,json.JSONDecodeError):
        return {}
    exploration=payload.get("exploration_probes") or {}
    return {
        "ts":report_ts,
        "risk":payload.get("risk") or {},
        "known_public":exploration.get("public_frontier") or [],
        "known_live":exploration.get("live_frontier") or [],
    }


def acquisition_rows(forecasts, metadata, funding_ceiling_gold):
    """Choose one robust-positive, individually fundable turnover mode.

    Market turnover remains an economic upper bound.  If a recipe has a
    complete, verified operation profile, mode selection uses its lower
    operational turnover; otherwise the operational fields remain null and
    the missing-prerequisites blocker stays active.
    """
    ceiling=float(funding_ceiling_gold)
    if not math.isfinite(ceiling) or ceiling<0:
        raise ValueError("funding_ceiling_gold must be finite and nonnegative")
    grouped={}
    for forecast in forecasts:
        grouped.setdefault(forecast.candidate.key,[]).append(forecast)
    rows=[]
    for variants in grouped.values():
        positive=[]
        for forecast in variants:
            metrics=_mode_metrics(forecast)
            spell=str(forecast.candidate.recipe)
            meta=metadata.get((forecast.candidate.item,spell),{})
            operational=operationalize_market_metrics(
                metrics,meta.get("operation_profile")
            )
            metrics.update(operational)
            payoff=forecast.candidate.forecast.get("cash_profit_if_sold")
            if (metrics["daily_turnover_gold"]>0
                    and metrics["robust_daily_pnl_gold"]>0
                    and metrics["funding_gold"]<=ceiling+1e-12
                    and isinstance(payoff,(int,float)) and payoff>0):
                if metrics[
                    "current_target_has_confirmed_trade_support"
                ] is False:
                    continue
                positive.append((metrics,forecast))
        if not positive:
            continue
        metrics,chosen=max(
            positive,
            key=lambda row:((row[0]["operational_daily_turnover_gold"]
                             if row[0]["operational_daily_turnover_gold"] is not None
                             else row[0]["market_daily_turnover_gold"]),
                            row[0]["robust_daily_pnl_gold"],
                            -row[0]["funding_gold"],
                            row[0]["mode_id"] or ""),
        )
        candidate=chosen.candidate
        detail=candidate.forecast
        spell=str(candidate.recipe)
        meta=metadata.get((candidate.item,spell),{})
        q=float(detail.get("acquisition_fdr_q",1.))
        learning_cost=meta.get("learning_cost")
        skill_requirement=meta.get("skill_requirement")
        learning_location=meta.get("learning_location")
        character_profession=meta.get("character_profession")
        current_skill=(character_profession or {}).get("skill")
        skill_gap=(max(0,int(skill_requirement)-int(current_skill))
                   if type(skill_requirement) is int
                   and type(current_skill) is int else None)
        skill_ready_now=(skill_gap==0 if skill_gap is not None else None)
        current_skill_cap=(character_profession or {}).get("max_skill")
        profession_rank_upgrade_required=(
            int(skill_requirement)>int(current_skill_cap)
            if type(skill_requirement) is int
            and type(current_skill_cap) is int else None
        )
        blockers=["unknown_recipe"]
        if learning_cost is None:
            blockers.append("learning_cost_missing")
        if skill_requirement is None:
            blockers.append("skill_requirement_missing")
        if learning_location is None:
            blockers.append("learning_location_missing")
        if not metrics["operational_metadata_complete"]:
            blockers.append("operational_prerequisites_missing")
        operation_evidence={
            "facility":metrics["operational_facility"],
            "operational_cycle_hours":metrics["operational_cycle_hours"],
            "cooldown_hours":metrics["operational_cooldown_hours"],
            "verified_at":metrics["operational_verified_at"],
            "source":metrics["operational_source"],
        }
        if not any(value is not None for value in operation_evidence.values()):
            operation_evidence=None
        rows.append({
            "item":int(candidate.item),
            "name":candidate.name,
            "spell":spell,
            "profession":meta.get("profession","unknown"),
            "character_profession":character_profession,
            "skill_gap":skill_gap,
            "skill_ready_now":skill_ready_now,
            "profession_rank_upgrade_required":profession_rank_upgrade_required,
            "output_per_craft":int(candidate.output),
            "inputs":{str(item):int(count) for item,count in candidate.inputs.items()},
            "known_recipe":False,
            "research_only":True,
            "execution_authorized":False,
            "execution_status":"BLOCKED",
            "blockers":blockers,
            "learning_cost":learning_cost,
            "skill_requirement":skill_requirement,
            "learning_location":learning_location,
            "learning_type":meta.get("learning_type"),
            "learning_faction":meta.get("learning_faction"),
            "learning_sources":meta.get("learning_sources",[]),
            "learning_verification":meta.get("learning_verification"),
            "learning_verification_note":meta.get(
                "learning_verification_note"
            ),
            "learning_metadata_checked_at":meta.get(
                "learning_metadata_checked_at"
            ),
            "operational_prerequisites":operation_evidence,
            "operational_capacity_status":(
                "VERIFIED" if metrics["operational_metadata_complete"] else
                "BLOCKED_MISSING_METADATA"
            ),
            "funding_ceiling_gold":ceiling,
            "individually_fundable":True,
            "acquisition_family_p":float(detail.get("acquisition_family_p",1.)),
            "acquisition_fdr_q":q,
            "acquisition_fdr_level":float(detail.get("acquisition_fdr_level",1.)),
            "acquisition_fdr_pass":bool(detail.get("acquisition_fdr_pass",False)),
            "acquisition_evidence_weight":max(0.,min(1.,1-q)),
            "acquisition_trials_tested":int(detail.get("acquisition_trials_tested",0)),
            "acquisition_hypotheses_tested":int(detail.get(
                "acquisition_hypotheses_tested",0
            )),
            **metrics,
        })
    return sorted(
        rows,
        key=lambda row:(not row["acquisition_fdr_pass"],
                        -(row["operational_daily_turnover_gold"]
                          if row["operational_daily_turnover_gold"] is not None
                          else row["market_daily_turnover_gold"]),
                        -row["robust_daily_pnl_gold"],
                        row["item"],row["spell"]),
    )


def research(db, cfg, now=None, max_recipes=MAX_ACQUISITION_RECIPES):
    """Build an isolated recipe-learning frontier without allocating cash."""
    now=int(now or time.time())
    if (type(max_recipes) is not int or max_recipes<1
            or max_recipes>MAX_ACQUISITION_RECIPES):
        raise ValueError(
            f"max_recipes must be between 1 and {MAX_ACQUISITION_RECIPES}"
        )
    local_cfg=dict(cfg)
    local_cfg.update(
        strategies=["craft"],
        price_frontier_adaptive_breakpoints=False,
        price_frontier_adaptive_research_enabled=False,
        rolling_first_ask_enabled=False,
    )
    from .character_identity import resolve_character_identities

    infos=item_map(db)
    account=saved(db)
    res=resolve_character_identities(local_cfg,account)
    profession_snapshot=character_profession_snapshot(
        account,local_cfg["character"],cfg=local_cfg
    )
    observed=db.execute(
        "SELECT observed_at FROM personal WHERE source='account'"
    ).fetchone()
    observed_at=min(now,int(observed["observed_at"])) if observed else now
    specs,metadata,pre_exclusions=unknown_recipe_specs(
        account,infos,res.short_names if res.valid else (),observed_at
    )
    for meta in metadata.values():
        meta["character_profession"]=profession_snapshot.get(
            str(meta.get("profession","unknown")).casefold()
        )
    operation_profiles=load_operation_profiles(OPERATION_PROFILES_PATH)
    for identity,profile in operation_profiles.items():
        if identity in metadata:
            metadata[identity]["operation_profile"]=profile
    unlock_profiles=load_unlock_profiles(UNLOCK_PROFILES_PATH)
    for identity,profile in unlock_profiles.items():
        if identity not in metadata:
            continue
        metadata[identity].update(
            learning_cost=profile["learning_cost"],
            skill_requirement=profile["skill_requirement"],
            learning_location=profile["learning_location"],
            learning_type=profile["learning_type"],
            learning_faction=profile["faction"],
            learning_sources=profile["sources"],
            learning_verification=profile["verification"],
            learning_verification_note=profile["verification_note"],
            learning_metadata_checked_at=profile["checked_at"],
        )
    total=len(specs)
    specs=specs[:max_recipes]
    tape=Tape.load(db,local_cfg,now)
    hour=tape.portfolio_hour if tape.portfolio_hour is not None else now//HOUR
    session=Session(tape,local_cfg,infos,specs,hour,now)
    static_forecasts=[]
    for spec in specs:
        static_forecasts.extend(session.predict(spec))

    # The adaptive expansion is predeclared by deterministic current
    # economics, not by a favorable historical p-value: every family with any
    # fee-net-positive full-sale static anchor enters the exact causal
    # breakpoint search.  This preserves the same feasibility universe used
    # by acquisition_discovery_control while avoiding hundreds of expensive
    # searches for recipes that cannot pay their input basis at first ask.
    # The adaptive Session reports the minimum p-value and hypothesis count
    # across every searched price x duration x lot state before Pareto
    # compression; those fields feed the acquisition Bonferroni correction.
    adaptive_identities={
        (forecast.candidate.item,str(forecast.candidate.recipe))
        for forecast in static_forecasts
        if (isinstance(
                forecast.candidate.forecast.get("cash_profit_if_sold"),
                (int,float),
            )
            and not isinstance(
                forecast.candidate.forecast.get("cash_profit_if_sold"),bool
            )
            and math.isfinite(float(
                forecast.candidate.forecast["cash_profit_if_sold"]
            ))
            and float(forecast.candidate.forecast["cash_profit_if_sold"])>0)
    }
    adaptive_specs=[
        spec for spec in specs
        if (spec.item,str(spec.key)) in adaptive_identities
    ]
    adaptive_total=len(adaptive_specs)
    adaptive_specs=adaptive_specs[:MAX_ADAPTIVE_ACQUISITION_RECIPES]
    adaptive_selected={(spec.item,str(spec.key)) for spec in adaptive_specs}
    adaptive_cfg={
        **local_cfg,
        "price_frontier_adaptive_breakpoints":True,
        "price_frontier_adaptive_research_enabled":False,
    }
    adaptive_session=Session(
        tape,adaptive_cfg,infos,adaptive_specs,hour,now
    )
    adaptive_forecasts=[]
    adaptive_diagnostics=[]
    for spec in adaptive_specs:
        rows=adaptive_session.predict(spec)
        identity=(spec.item,str(spec.key))
        if not rows:
            # The inputs, tape and decision clock are identical to the static
            # pass, so this is not expected.  Retain the static family rather
            # than silently deleting it, and disclose the failure count.
            adaptive_selected.discard(identity)
            continue
        for row in rows:
            row.candidate.forecast.update(
                acquisition_adaptive_price_frontier=True,
                acquisition_adaptive_screen=(
                    "positive fee-net full-sale payoff on predeclared "
                    "static price anchors"
                ),
            )
        detail=rows[0].candidate.forecast
        adaptive_diagnostics.append({
            "item":spec.item,
            "spell":str(spec.key),
            "pre_signature_targets":int(detail.get(
                "price_frontier_pre_signature_target_count",0
            )),
            "signature_representatives":int(detail.get(
                "price_frontier_signature_representatives",0
            )),
            "causal_breakpoints":int(detail.get(
                "price_frontier_causal_breakpoints",0
            )),
            "lot_hypotheses_tested":int(detail.get(
                "ordinary_price_duration_lot_hypotheses_tested",0
            )),
        })
        adaptive_forecasts.extend(rows)
    for forecast in static_forecasts:
        identity=(
            forecast.candidate.item,str(forecast.candidate.recipe)
        )
        if identity not in adaptive_selected:
            forecast.candidate.forecast.update(
                acquisition_adaptive_price_frontier=False
            )
    forecasts=[
        forecast for forecast in static_forecasts
        if (forecast.candidate.item,str(forecast.candidate.recipe))
           not in adaptive_selected
    ]+adaptive_forecasts
    acquisition_discovery_control(
        forecasts,float(local_cfg.get("ordinary_forecast_fdr",.10))
    )
    funding_ceiling=recorded_funding_ceiling(db,local_cfg,now)
    rows=acquisition_rows(forecasts,metadata,funding_ceiling["gold"])
    production_context=recorded_production_information_context(db,now)
    information_priority=build_information_priority_queue(
        production_context.get("known_public",()),rows,
        known_live=production_context.get("known_live",()),
        production_risk=production_context.get("risk"),
        production_report_ts=production_context.get("ts"),
    )
    family_actionability={}
    for forecast in forecasts:
        family_actionability.setdefault(forecast.candidate.key,False)
        family_actionability[forecast.candidate.key] |= bool(
            forecast.candidate.forecast.get("acquisition_fdr_actionable",False)
        )
    feed_ts=max(
        (quote.ts for item in tape.items if (quote:=tape.get(item,hour))),
        default=0,
    )
    return {
        "schema":"recipe-acquisition-research-5",
        "production_model":VERSION,
        "ts":now,
        "feed_ts":feed_ts,
        "account_observed_at":observed_at,
        "character_professions":sorted(
            profession_snapshot.values(),key=lambda row:row["name"]
        ),
        "timezone":local_cfg.get("timezone","America/New_York"),
        "research_only":True,
        "execution_authorized":False,
        "production_allocator_invoked":False,
        "production_fdr_universe_modified":False,
        "method":(
            "isolated unknown-recipe causal adaptive-price-duration-lot "
            "replay after a deterministic fee-net feasibility screen and "
            "the production absolute confirmed-price support guard; "
            "Bonferroni within recipe and Benjamini-Yekutieli across the "
            "acquisition-only actionable family universe"
        ),
        "adaptive_price_search":{
            "enabled":True,
            "screen_rule":(
                "any predeclared static anchor has positive fee-net "
                "full-sale payoff"
            ),
            "eligible_recipes":adaptive_total,
            "evaluated_recipes":len(adaptive_selected),
            "limit":MAX_ADAPTIVE_ACQUISITION_RECIPES,
            "truncated":adaptive_total>len(adaptive_specs),
            "failed_after_screen":len(adaptive_specs)-len(adaptive_selected),
            "pre_signature_targets_tested":sum(
                row["pre_signature_targets"]
                for row in adaptive_diagnostics
            ),
            "signature_representatives_evaluated":sum(
                row["signature_representatives"]
                for row in adaptive_diagnostics
            ),
            "causal_breakpoints_tested":sum(
                row["causal_breakpoints"]
                for row in adaptive_diagnostics
            ),
            "price_duration_lot_hypotheses_tested":sum(
                row["lot_hypotheses_tested"]
                for row in adaptive_diagnostics
            ),
        },
        "missing_metadata":list(MISSING_METADATA),
        "operational_capacity":{
            "profile_schema":"recipe-operations-1",
            "profile_path":str(OPERATION_PROFILES_PATH),
            "profiles_loaded":len(operation_profiles),
            "candidate_families_verified":sum(
                row["operational_metadata_complete"] for row in rows
            ),
            "market_turnover_is_economic_upper_bound":True,
        },
        "unlock_metadata":{
            "profile_schema":"recipe-unlocks-1",
            "profile_path":str(UNLOCK_PROFILES_PATH),
            "profiles_loaded":len(unlock_profiles),
            "candidate_families_sourced":sum(
                bool(row.get("learning_sources")) for row in rows
            ),
        },
        "individual_funding_ceiling_gold":funding_ceiling["gold"],
        "individual_funding_ceiling_source":funding_ceiling["source"],
        "individual_funding_ceiling_as_of":funding_ceiling["as_of"],
        "individual_funding_ceiling_available":funding_ceiling["available"],
        "information_priority_queue":information_priority,
        "universe":{
            "unknown_tradable_recipes":total,
            "evaluated_recipes":len(specs),
            "universe_limit":max_recipes,
            "truncated":total>len(specs),
            "forecast_modes":len(forecasts),
            "acquisition_actionable_families_tested":sum(
                family_actionability.values()
            ),
            "positive_recipe_families":len(rows),
            "acquisition_fdr_pass_families":sum(
                row["acquisition_fdr_pass"] for row in rows
            ),
            "pre_forecast_exclusions":pre_exclusions,
            "forecast_exclusions":dict(session.exclusions),
            "adaptive_forecast_exclusions":dict(
                adaptive_session.exclusions
            ),
        },
        "candidates":rows,
    }


def write_acquisition(result, directory=None):
    """Atomically write the standalone JSON and Markdown research artifacts."""
    directory=Path(directory or ROOT/"reports")
    directory.mkdir(parents=True,exist_ok=True)
    json_path=directory/"acquisition.json"
    md_path=directory/"acquisition.md"
    publish(json_path,json.dumps(result,indent=2,allow_nan=False)+"\n")
    timezone=result.get("timezone","America/New_York")
    try:
        stamp=datetime.fromtimestamp(result["ts"],ZoneInfo(timezone)).strftime(
            "%b %d, %I:%M %p %Z"
        )
    except Exception:
        stamp=str(result["ts"])
    universe=result["universe"]
    adaptive=result.get("adaptive_price_search") or {}
    operations=result.get("operational_capacity") or {}
    unlocks=result.get("unlock_metadata") or {}
    frontier_label=(
        "causal adaptive-price frontier"
        if adaptive.get("enabled") else "static frontier"
    )
    lines=[
        "# Recipe acquisition research","",
        "**Research only — do not buy materials, craft, or post any row in this report.**","",
        "Every row is blocked because the recorded character does not know the recipe. "
        "Sourced learning metadata can prioritize an unlock, but it never authorizes "
        "recipe acquisition or auction execution. Missing or Classic-derived fields "
        "remain explicit; end-to-end operational prerequisites are still required.","",
        f"Generated {stamp}. Production model `{result['production_model']}`. "
        "The production allocator was not invoked and its FDR universe was not modified.","",
        f"Evaluated {universe['evaluated_recipes']} of "
        f"{universe['unknown_tradable_recipes']} unknown tradable recipe spells "
        f"(deterministic limit {universe['universe_limit']}; "
        f"{'truncated' if universe['truncated'] else 'not truncated'}). "
        f"Found {universe['positive_recipe_families']} robust-positive recipe families; "
        f"{universe['acquisition_actionable_families_tested']} actionable families entered "
        f"the acquisition-only BY correction and {universe['acquisition_fdr_pass_families']} passed.","",
        (
            f"The exact adaptive search evaluated {adaptive.get('evaluated_recipes',0)} "
            f"of {adaptive.get('eligible_recipes',0)} fee-net-feasible recipes "
            f"(deterministic limit {adaptive.get('limit',0)}; "
            f"{'truncated' if adaptive.get('truncated') else 'not truncated'}). "
            f"It tested {adaptive.get('pre_signature_targets_tested',0):,} causal "
            f"price targets, evaluated "
            f"{adaptive.get('signature_representatives_evaluated',0):,} distinct "
            f"fill signatures and charged "
            f"{adaptive.get('price_duration_lot_hypotheses_tested',0):,} "
            "price-duration-lot hypotheses to the within-recipe corrections."
            if adaptive.get("enabled") else
            "Adaptive acquisition-price search was not enabled for this artifact."
        ),"",
        "Every displayed mode also passes the production absolute-price guard: "
        "confirmed executions reached its literal target on at least the configured "
        "number of independent matured days. Unsupported relative-price spike modes "
        "remain in the charged hypothesis count but cannot enter this frontier.","",
        "The displayed mode maximizes modeled daily funding turnover within each recipe's "
        f"robust-positive {frontier_label} subject to an individual funding ceiling of "
        f"{result['individual_funding_ceiling_gold']:.4f}g "
        f"({result['individual_funding_ceiling_source']}). Rows are not additive: recipes can share input "
        "ladders, cash and buyers.","",
        "Saved profession capability at the latest in-game scan: "
        +(", ".join(
            f"{clean(row['name'])} {row['skill']}/{row['max_skill']}"
            for row in result.get("character_professions",[])
        ) or "unavailable")+".","",
        f"Loaded {unlocks.get('profiles_loaded',0)} sourced unlock profiles; "
        f"{unlocks.get('candidate_families_sourced',0)} displayed candidate families "
        "have learning evidence. `forever_verified` describes the cited unlock facts, "
        "not profitability or execution readiness.","",
        "Market turnover is an economic upper bound based on empirical fill-to-settlement "
        "release. Verified operational turnover additionally requires a measured repeat-cycle "
        "latency for collecting, replenishing, travelling, crafting and reposting. Missing "
        "operation metadata leaves that value unavailable rather than assuming instantaneous "
        f"execution. {operations.get('candidate_families_verified',0)} candidate families "
        "currently have complete operational metadata.","",
    ]
    priority=result.get("information_priority_queue") or {}
    queue=priority.get("queue") or []
    if queue:
        gap=priority.get("production_turnover_gap_gold_per_day")
        gap_text=("unavailable" if gap is None else f"{gap:.4f}g/day")
        lines.extend([
            "## Cross-sleeve evidence queue","",
            f"The bounded next-action queue contains {len(queue)} rows against a "
            f"current 3x-turnover gap of {gap_text}. Its score is a ranking proxy, "
            "not expected alpha, a posterior pass probability, deployable turnover, "
            "or additive capacity. Known-craft rows are limited to one minimal 24h "
            "probe; acquisition rows request another complete paired market-flow day "
            "and missing unlock/operation research. No row changes production "
            "eligibility or either FDR universe.","",
            "| Rank | Sleeve | Item | Turnover information opportunity | Resolution-weighted proxy | Score | Next action | Capital probe ready |",
            "|---:|---|---|---:|---:|---:|---|---|",
        ])
        for row in queue:
            lines.append(
                f"| {row['priority_rank']} | {clean(row['sleeve']).replace('_',' ')} | "
                f"{clean(row['name'])} (`{row['item']}`) | "
                f"{row['turnover_information_opportunity_gold_per_day']:.4f}g/day | "
                f"{row['marginal_turnover_information_gain_proxy_gold_per_day']:.4f}g/day | "
                f"{row['marginal_information_priority_score']:.4f} | "
                f"{clean(row['next_action'])} | "
                f"{'yes' if row['capital_probe_ready'] else 'no'} |"
            )
        lines.append("")
    lines.extend([
        "| Item | Spell / profession | Unlock readiness | Target / hours | Funding | Market turnover upper bound/day | Verified operational turnover/day | Market robust P&L/day | Acquisition q | BY pass | Status |","|---|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for row in result["candidates"][:MAX_REPORT_ROWS]:
        market_turnover=row.get(
            "market_daily_turnover_gold",row["daily_turnover_gold"]
        )
        operational_turnover=row.get("operational_daily_turnover_gold")
        operational_text=(
            "—" if operational_turnover is None else
            f"{operational_turnover:.4f}g"
        )
        market_robust=row.get(
            "market_robust_daily_pnl_gold",row["robust_daily_pnl_gold"]
        )
        profession=row.get("character_profession") or {}
        profession_text=clean(row["profession"])
        if profession:
            profession_text+=(
                f" ({profession['skill']}/{profession['max_skill']})"
            )
        requirement=row.get("skill_requirement")
        gap=row.get("skill_gap")
        if row.get("skill_ready_now") is True:
            readiness=f"ready at {requirement}"
        elif gap is not None:
            readiness=f"+{gap} skill to {requirement}"
        elif requirement is not None:
            readiness=f"requires {requirement}; current skill unknown"
        else:
            readiness="skill requirement unknown"
        if row.get("learning_type"):
            readiness+=f"; {clean(row['learning_type']).replace('_',' ')}"
        if row.get("profession_rank_upgrade_required") is True:
            readiness+="; profession-rank training needed"
        lines.append(
            f"| {clean(row['name'])} (`{row['item']}`) | `{row['spell']}` / "
            f"{profession_text} | {readiness} | {coins(row['target_copper'])} / "
            f"{row['listing_hours']}h | {row['funding_gold']:.4f}g | "
            f"{market_turnover:.4f}g | {operational_text} | "
            f"{market_robust:.4f}g | "
            f"{row['acquisition_fdr_q']:.4g} | "
            f"{'yes' if row['acquisition_fdr_pass'] else 'no'} | BLOCKED: unknown_recipe |"
        )
    sourced=[row for row in result["candidates"]
             if row.get("learning_sources")]
    if sourced:
        lines.extend(["","## Sourced unlock evidence",""])
        for row in sourced:
            links=", ".join(
                f"[source {index+1}]({source})"
                for index,source in enumerate(row["learning_sources"])
            )
            lines.append(
                f"- **{clean(row['name'])}.** {clean(row.get('learning_cost') or 'Learning cost unknown')}; "
                f"{clean(row.get('learning_location') or 'location unknown')}. "
                f"Verification `{row.get('learning_verification')}`: "
                f"{clean(row.get('learning_verification_note') or '')} {links}"
            )
    lines.extend([
        "","## Missing acquisition evidence","",
        "- Learning cost: unknown for recipes without a sourced cost (including Lean Wolf Steak).",
        "- Skill requirement: unknown for recipes without a sourced requirement.",
        "- Learning location or source: unknown for recipes without a sourced route.",
        "- A sourced field marked Classic-derived still requires an in-game check before routing or spending.",
        "- Special facilities, cooldowns and other operational prerequisites: unknown unless explicitly recorded.",
        "- End-to-end repeat-cycle latency (collect, replenish, travel, craft, return, post): unverified.",
        "- The character capability flag must change to known before any recipe can enter production.","",
        "The acquisition correction is independent of the ordinary production correction. "
        "Unknown recipes never enter `catalog()`, `Session.forecasts`, the allocator, or live tickets.","",
    ])
    publish(md_path,"\n".join(lines))
    return md_path,json_path
