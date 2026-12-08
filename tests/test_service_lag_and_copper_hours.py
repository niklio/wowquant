import json
import math
from pathlib import Path

import numpy as np
import pytest

from wowquant.craft_batch import preview_craft_batch
from wowquant.craft_execution import claim_craft, execution_contract, opening_stock_plan
from wowquant.forecasts import (
    VERSION,
    Recipe,
    Session,
)
from wowquant.model import Candidate, allocate
from wowquant.operations import load_operation_profiles, normalize_operation_profile
from wowquant.rolling import frozen_craft_lag_hours, frozen_delayed_craft_outcome
from wowquant.service_lag import craft_service_lag_estimate, extract_ex_ante_estimates
from wowquant.store import config, connect
from wowquant.tape import HOUR, Quote, Tape


REPO_ROOT = Path(__file__).resolve().parent.parent
OPERATIONS_PATH = REPO_ROOT / "data" / "recipe_operations.json"

INPUT = 3864
OUTPUT = 7964
SPELL = "9918"


def _make_lag_tape(days=10, current_hour=24 * 12, d2_sure=500, later_sure=10):
    """Build an hourly tape where hour d+2 clears heavily and later hours are thin.

    With purchase-to-post lag <= 1h, a craft committed at day ``d`` posts at
    ``d + 1`` and captures ``d + 2`` clearing flow.  With lag in ``(1h, 2h]``,
    the craft posts at ``d + 2`` and only sees ``d + 3 .. d + 24``.
    """
    out_quotes = {}
    in_quotes = {}
    in_levels = {}
    for day_idx in range(days):
        day = current_hour - 24 * (days - day_idx)
        for offset in range(25):
            h = day + offset
            ts = h * HOUR + 60
            if offset == 0:
                sure = 0
            elif offset == 2:
                sure = d2_sure
            else:
                sure = later_sure
            ask = 400
            out_quotes[h] = Quote(
                ts, ask, ask + 2, 2000, 100, sure,
                ask if sure else None,
                sure_trades=((ask, sure),) if sure else (),
            )
            in_quotes[h] = Quote(ts, 190, 195, 5000, 5000, 100, 190)
    cur_ts = current_hour * HOUR + 60
    out_quotes[current_hour] = Quote(cur_ts, 400, 402, 2000, 100, 0, None)
    in_quotes[current_hour] = Quote(cur_ts, 190, 195, 5000, 5000, 100, 190)
    in_levels[(INPUT, cur_ts)] = [(cur_ts, ((190, 5000, 250),))]
    return Tape({OUTPUT: out_quotes, INPUT: in_quotes}, levels=in_levels), current_hour, cur_ts


def _cfg(**overrides):
    cfg = config()
    cfg.update(
        execution_mode="continuous",
        strategies=["craft"],
        price_frontier_enabled=True,
        price_discount_grid=[0.0],
        rolling_first_ask_enabled=False,
        craft_purchase_to_post_lag_hours=1,
        settlement_hours=1,
        forecast_min_days=5,
        forecast_lookback_days=10,
        ordinary_forecast_fdr=0.50,
        fresh_undercut_queue_multiple=0.0,
        min_robust_roi=0.01,
        min_profit_gold=0.0,
        equity_gold=500.0,
        liquid_gold=500.0,
        max_item_equity_fraction=1.0,
        max_cluster_equity_fraction=1.0,
        cash_reserve_fraction=0.0,
        relist_reserve_cycles=1,
        session_minutes=None,
        daily_volatility_target=None,
        minimum_capital_utilization=0.0,
        minimum_daily_equity_turnover=0.0,
        scenarios=400,
    )
    cfg.update(overrides)
    return cfg


def test_recipe_operations_loads_verified_cast_times_and_buy_to_post_samples():
    profiles = load_operation_profiles(OPERATIONS_PATH)
    stone = profiles[(7964, "9918")]
    wheel = profiles[(279944, "1230171")]

    assert stone["cast_time_seconds"] == pytest.approx(5.125)
    assert stone["cast_time_verified_at"] == 1796339570
    assert len(stone["buy_to_post_samples"]) == 1
    assert stone["buy_to_post_samples"][0]["batches"] == 1020
    assert stone["buy_to_post_samples"][0]["weighted_post_hours"] == pytest.approx(2.3997)
    assert stone["metadata_complete"] is False

    assert wheel["cast_time_seconds"] == pytest.approx(10.0)
    assert len(wheel["buy_to_post_samples"]) == 1
    assert wheel["buy_to_post_samples"][0]["batches"] == 166
    assert wheel["metadata_complete"] is False

    with pytest.raises(ValueError):
        normalize_operation_profile({
            "buy_to_post_samples": [{
                "observed_at": 1796348652,
                "batches": 100,
                "first_post_hours": 2.0,
                "weighted_post_hours": 1.5,
                "final_post_hours": 3.0,
            }]
        })


def test_craft_service_lag_is_quantity_dependent_shrunk_and_strictly_causal():
    profiles = load_operation_profiles(OPERATIONS_PATH)

    # Archived timestamp strictly before live session measurements: zero lookahead.
    early = craft_service_lag_estimate(
        7964, "9918", 1020, base_lag_hours=1, operations=profiles, as_of=1796300000
    )
    assert early["cast_time_source"] == "default_prior"
    assert early["overhead_source"] == "default_prior"
    assert early["recipe_sample_count"] == 0
    assert early["global_sample_count"] == 0
    assert early["list_while_crafting_assumed"] is False

    # After live session observations: measured cast times and shrunk samples apply.
    as_of = 1796350000
    stone_small = craft_service_lag_estimate(
        7964, "9918", 10, base_lag_hours=1, operations=profiles, as_of=as_of
    )
    stone_large = craft_service_lag_estimate(
        7964, "9918", 1020, base_lag_hours=1, operations=profiles, as_of=as_of
    )
    wheel_166 = craft_service_lag_estimate(
        279944, "1230171", 166, base_lag_hours=1, operations=profiles, as_of=as_of
    )
    unmeasured_anvil = craft_service_lag_estimate(
        7071, "8768", 300, base_lag_hours=1, operations=profiles, as_of=as_of
    )

    assert stone_small["cast_time_seconds"] == pytest.approx(5.125)
    assert stone_small["modeled_lag_hours"] == 1
    assert stone_large["list_while_crafting_assumed"] is True
    assert stone_large["modeled_lag_hours"] > 1.5
    assert (
        stone_large["first_post_lag_hours"]
        < stone_large["weighted_post_lag_hours"]
        < stone_large["final_post_lag_hours"]
    )
    # One shared-queue observation informs the prior via shrinkage rather than
    # snapping the overhead to the raw single-session residual.
    assert 0.50 < stone_large["overhead_hours"] < 1.20
    assert wheel_166["cast_time_seconds"] == pytest.approx(10.0)
    assert 0.90 <= wheel_166["weighted_post_lag_hours"] <= 1.25

    # Unmeasured recipe uses shrunk global prior and sequential facility timing.
    assert unmeasured_anvil["cast_time_source"] == "shrunk_measured_prior"
    assert unmeasured_anvil["overhead_source"] == "shrunk_global_samples"
    assert unmeasured_anvil["list_while_crafting_assumed"] is False
    assert unmeasured_anvil["overlap_fraction"] == 1.0
    assert unmeasured_anvil["overhead_hours"] < stone_large["overhead_hours"]


def test_session_predict_applies_per_lot_craft_lag_causally_and_emits_ex_ante_fields():
    tape, cur_hour, cur_ts = _make_lag_tape(days=10, d2_sure=500, later_sure=10)
    infos = {
        OUTPUT: {"name": "Solid Sharpening Stone", "vendor": 10},
        INPUT: {"name": "Solid Stone", "vendor": 10},
    }
    spec = Recipe(
        item=OUTPUT, cluster="blacksmithing", key=SPELL,
        output=1, inputs={INPUT: 1}, first_seen=0,
    )
    cfg = _cfg()

    # Future timestamped operation profile must not leak into an earlier replay.
    future_ops = {
        (OUTPUT, SPELL): normalize_operation_profile({
            "facility": "Portable",
            "verified_at": cur_ts + 3600,
            "source": "future-session",
            "cast_time_seconds": 25.0,
            "cast_time_verified_at": cur_ts + 3600,
        })
    }
    s_empty = Session(tape, cfg, infos, [spec], cur_hour, decision_time=cur_ts, operations={})
    s_future = Session(tape, cfg, infos, [spec], cur_hour, decision_time=cur_ts, operations=future_ops)
    f_empty = s_empty.predict(spec)
    f_future = s_future.predict(spec)
    assert len(f_empty) == len(f_future) and len(f_empty) > 0
    assert [f.candidate.forecast["mode_id"] for f in f_empty] == [
        f.candidate.forecast["mode_id"] for f in f_future
    ]

    # Now make the slow cast time causally available at decision_time.
    causal_ops = {
        (OUTPUT, SPELL): normalize_operation_profile({
            "facility": "Anvil",
            "verified_at": cur_ts - 60,
            "source": "causal-session",
            "cast_time_seconds": 15.0,
            "cast_time_verified_at": cur_ts - 60,
        })
    }
    s_causal = Session(tape, cfg, infos, [spec], cur_hour, decision_time=cur_ts, operations=causal_ops)
    rows = s_causal.predict(spec)
    assert rows
    d24 = [r for r in rows if r.candidate.listing_hours == 24]
    assert d24
    # Inspect the evaluated lot frontier: small lots have lag 1h and capture
    # d+2 flow; large lots cross 1h, post at d+2, and suffer slower cash release.
    frontier = d24[0].candidate.forecast["lot_size_frontier"]
    assert frontier[0]["craft_modeled_lag_hours"] == 1
    assert frontier[0]["expected_cash_release_hours"] < 10.0

    # Check that selected candidates carry their OWN per-lot lag and ex-ante fields.
    for row in d24:
        fc = row.candidate.forecast
        assert row.candidate.minutes == pytest.approx(15.0 / 60)
        assert fc["model"] == VERSION
        assert fc["capital_turns_per_day"] == pytest.approx(1.0)
        assert fc["expected_cash_release_hours"] > 0
        assert fc["expected_cash_release_hours"] >= fc["mean_cash_release_hours"] - 1e-9
        assert fc["state_locked_copper_hours"] == pytest.approx(
            fc["state_total_funding"] * fc["expected_cash_release_hours"]
        )
        assert math.isfinite(fc["robust_pnl_per_copper_hour"])
        ea = fc["ex_ante_estimates"]
        assert ea["mode_id"] == fc["mode_id"]
        assert ea["craft_purchase_to_post_lag_hours"] == fc["craft_purchase_to_post_lag_hours"]
        assert ea["expected_cash_release_hours"] == pytest.approx(fc["expected_cash_release_hours"])
        assert ea["expected_locked_copper_hours"] == pytest.approx(fc["state_locked_copper_hours"])
        assert ea["craft_cast_time_seconds"] == pytest.approx(15.0)
        json.dumps(fc, allow_nan=False)

    # Confirm a large lot (> 100 batches @ 15s/cast -> > 1h lag) actually gets
    # a >1h lag on the tape and loses d+2 flow compared to a small lot.
    s_slow_high_later = Session(
        _make_lag_tape(days=10, d2_sure=400, later_sure=40)[0],
        cfg, infos, [spec], cur_hour, decision_time=cur_ts, operations=causal_ops,
    )
    high_rows = [r for r in s_slow_high_later.predict(spec) if r.candidate.listing_hours == 24]
    small = min(high_rows, key=lambda r: r.candidate.forecast["state_batches"])
    large = max(high_rows, key=lambda r: r.candidate.forecast["state_batches"])
    assert large.candidate.forecast["state_batches"] > small.candidate.forecast["state_batches"]
    assert large.candidate.forecast["craft_purchase_to_post_lag_hours"] > small.candidate.forecast["craft_purchase_to_post_lag_hours"]
    assert large.candidate.forecast["expected_cash_release_hours"] > small.candidate.forecast["expected_cash_release_hours"]
    assert f":lag{round(float(large.candidate.forecast['craft_purchase_to_post_lag_hours']), 2):g}h" in large.candidate.forecast["mode_id"]


def test_rolling_frozen_lag_accepts_float_craft_lag():
    assert frozen_craft_lag_hours({}) == 0
    assert frozen_craft_lag_hours({"craft_purchase_to_post_lag_hours": 1}) == 1
    assert frozen_craft_lag_hours({"craft_purchase_to_post_lag_hours": 1.0}) == 1
    assert frozen_craft_lag_hours({"craft_purchase_to_post_lag_hours": 1.7716}) == pytest.approx(1.7716)
    assert frozen_craft_lag_hours({"craft_purchase_to_post_lag_hours": True}) == 0
    assert frozen_craft_lag_hours({"craft_purchase_to_post_lag_hours": float("nan")}) == 0
    assert frozen_craft_lag_hours({"craft_purchase_to_post_lag_hours": -2.0}) == 0

    # End-to-end frozen_delayed_craft_outcome with a float lag.
    tape, cur_hour, _ = _make_lag_tape(days=3, d2_sure=50, later_sure=20)
    day = cur_hour - 24
    commit_ts = tape.get(OUTPUT, day).ts
    candidate = {
        "item": OUTPUT, "output": 1, "listing_hours": 24,
        "cost": 190.0, "deposit": 5.0, "target": 399,
        "forecast": {
            "craft_purchase_to_post_lag_hours": 1.7716,
            "modeled_competing_ask": 400.0,
            "price_target": 399,
            "evaluated_lot_units": 10,
            "pricing_rule": "one_copper_undercut",
        },
    }
    outcome = frozen_delayed_craft_outcome(tape, candidate, day, commit_ts, _cfg(), 10.0)
    assert outcome is not None
    assert outcome["craft_purchase_to_post_lag_hours"] == pytest.approx(1.7716)
    # Lag 1.7716h skips day+1 and posts at day+2.
    assert outcome["first_post_hour"] == day + 2
    assert outcome["sold_units"] == pytest.approx(10.0)


def test_allocate_steps_down_dominated_indivisible_lot_and_exports_copper_hours():
    cfg = _cfg(
        equity_gold=100.0,
        liquid_gold=100.0,
        portfolio_objective="net_sharpe",
        minimum_capital_utilization=0.40,
        minimum_daily_equity_turnover=0.40,
        max_item_equity_fraction=1.0,
        max_cluster_equity_fraction=1.0,
    )
    rng = np.random.default_rng(7)
    base = np.zeros(400)

    def _cand(batches, robust_per_batch, release_h):
        funding = batches * (1000.0 + 50.0)
        locked_ch = funding * release_h
        pnl_per_ch = (batches * robust_per_batch) / locked_ch
        return Candidate(
            key="craft:7964:9918", strategy="craft", item=7964,
            name="Solid Sharpening Stone", cluster="blacksmithing", recipe="9918",
            output=1, inputs={3864: 1}, input_prices={3864: 1000.0},
            input_caps={3864: 5000}, cost=1000.0, deposit=50.0, target=1400,
            fill_probability=0.9, sigma=0.05, history_n=12,
            max_batches=1, minutes=1.0, live_depth=True, blockers=[],
            mean_pnl=robust_per_batch + 20.0, robust_pnl=robust_per_batch,
            pnl_sd=60.0, stress_pnl=-500.0, listing_hours=24,
            forecast={
                "indivisible_lot": True,
                "state_batches": batches,
                "mode_id": f"craft:7964:9918:p1400:d24:n{batches}",
                "pricing_rule": "one_copper_undercut",
                "capital_turns_per_day": 1.0,
                "expected_cash_release_hours": release_h,
                "state_locked_copper_hours": locked_ch,
                "robust_pnl_per_copper_hour": pnl_per_ch,
                "ex_ante_estimates": {
                    "mode_id": f"craft:7964:9918:p1400:d24:n{batches}",
                    "modeled_batches": batches,
                    "modeled_output_units": batches,
                    "expected_cash_release_hours": release_h,
                    "expected_locked_copper_hours": locked_ch,
                    "robust_pnl_per_copper_hour": pnl_per_ch,
                },
            },
        )

    # Case 1: Bloated lot (400 batches) has LOWER total robust return AND slower
    # release than smaller lot (200 batches) -> alpha_efficient steps it down!
    small = _cand(200, 180.0, 6.0)    # total robust = 36,000
    bloated = _cand(400, 80.0, 20.0)  # total robust = 32,000 (negative marginal alpha!)
    noise = rng.normal(0.0, 40.0, size=(400, 1))
    scenarios = np.hstack([180.0 + noise, 80.0 + noise])

    plan, risk = allocate([small, bloated], scenarios, base, [], cfg)
    assert len(plan) == 1
    assert plan[0]["batches"] == 200
    assert plan[0]["expected_cash_release_hours"] == pytest.approx(6.0)
    assert plan[0]["locked_copper_hours"] == pytest.approx(plan[0]["cash_required"] * 6.0)
    assert plan[0]["robust_pnl_per_copper_hour"] > 0
    assert risk["portfolio_locked_copper_hours"] == pytest.approx(plan[0]["locked_copper_hours"])
    assert risk["portfolio_weighted_cash_release_hours"] == pytest.approx(6.0)
    assert risk["portfolio_robust_pnl_per_copper_hour"] > 0

    # Case 2: Viable larger lot (400 batches) has genuinely POSITIVE marginal
    # alpha (52,000 > 36,000) -> deployment mandate can legitimately select 400!
    viable_large = _cand(400, 130.0, 10.0)  # total robust = 52,000
    scenarios2 = np.hstack([180.0 + noise, 130.0 + noise])
    plan2, _ = allocate([small, viable_large], scenarios2, base, [], cfg)
    assert len(plan2) == 1
    assert plan2[0]["batches"] == 400


def test_craft_batch_fallback_ranks_by_copper_hours_and_propagates_forecast_assumptions(tmp_path, monkeypatch):
    now = 10000
    raw = 100
    cfg = config()
    cfg.update(existing_relist_reserve_gold=0.0, staged_initial_posting_earmark_gold=0.0)
    db = connect(tmp_path / "batch_ch.sqlite3")
    # Wallet can afford ANY TWO of the three 100c crafts, NOT all three.
    wallet = {"cash": 240, "cash_at": now, "blocking_reasons": []}
    monkeypatch.setattr("wowquant.craft_batch.addon_balance", lambda *_: wallet)
    monkeypatch.setattr("wowquant.craft_execution.addon_balance", lambda *_: wallet)

    capture = {"inventory": {cfg["character"]: {"at": {"bags": now - 10}, "places": {"bags": {}}}}}
    with db:
        db.execute("INSERT OR REPLACE INTO personal VALUES (?, ?, ?, ?)",
                   ("account", now - 10, now - 10, json.dumps(capture)))
        for item, price, qty in ((raw, 20, 50), (301, 50, 50), (302, 50, 50), (303, 50, 50)):
            book = {"ts": now - 5, "tiers": {"0": {"price": price, "qty": qty}}}
            db.execute("INSERT OR REPLACE INTO depth VALUES (?,?,?,?,?,?,?,?)",
                       (str(item), now - 5, now - 5, cfg["house"], item, "full", 1, json.dumps(book)))

    def _v31_trade(key, item, release_h, pnl_per_ch):
        funding = 105.0
        locked_ch = funding * release_h
        return {
            "key": key, "strategy": "craft", "item": item, "name": f"Item {item}",
            "batches": 5, "quantity": 5, "output": 1, "inputs": {raw: 1},
            "input_prices": {raw: 20}, "input_names": {raw: "Ore"}, "deposit": 1,
            "target": 49, "listing_hours": 24, "cost": 20, "cash_required": funding,
            "expected_pnl": 40.0, "expected_daily_pnl": locked_ch * pnl_per_ch,
            "operational_reserve": 5, "expected_cash_release_hours": release_h,
            "locked_copper_hours": locked_ch, "robust_pnl_per_copper_hour": pnl_per_ch,
            "forecast": {
                "pricing_rule": "confirmed_trade_anchor",
                "confirmed_trade_anchor_target": 49,
                "mode_id": f"{key}:p49:d24:n5:lag1h",
                "craft_purchase_to_post_lag_hours": 1,
                "craft_first_post_lag_hours": 0.65,
                "craft_weighted_post_lag_hours": 0.85,
                "craft_final_post_lag_hours": 0.95,
                "craft_cast_time_seconds": 5.125,
                "expected_cash_release_hours": release_h,
                "mean_cash_release_hours": release_h * 0.9,
                "state_locked_copper_hours": locked_ch,
                "robust_pnl_per_copper_hour": pnl_per_ch,
                "ex_ante_estimates": {
                    "mode_id": f"{key}:p49:d24:n5:lag1h",
                    "modeled_batches": 5,
                    "modeled_output_units": 5,
                    "expected_cash_release_hours": release_h,
                    "expected_locked_copper_hours": locked_ch,
                    "robust_pnl_per_copper_hour": pnl_per_ch,
                    "craft_cast_time_seconds": 5.125,
                },
            },
        }

    # Slow ticket is listed FIRST; the two fast high-copper-hour tickets are 2nd and 3rd.
    slow = _v31_trade("craft:301:1", 301, 24.0, 0.01)
    fast1 = _v31_trade("craft:302:2", 302, 3.0, 0.25)
    fast2 = _v31_trade("craft:303:3", 303, 4.0, 0.18)
    plan = [slow, fast1, fast2]

    opening = opening_stock_plan(db, cfg, plan, now, [], [])
    contract = execution_contract(db, cfg, plan, opening, now, 240)
    assert all(t["status"] == "CHECK_REQUIRED" for t in contract["tickets"])
    assert all("forecast_assumptions" in t for t in contract["tickets"])
    assert contract["tickets"][1]["forecast_assumptions"]["expected_cash_release_hours"] == pytest.approx(3.0)

    report = {"config": cfg, "plan": plan, "execution_contract": contract}
    with db:
        db.execute("INSERT INTO reports VALUES (?, ?, ?)", (now, "test", json.dumps(report)))

    # Batch preview cannot fund all 3; fallback ranks by robust_pnl_per_copper_hour
    # and selects fast1 + fast2 instead of slow + fast1.
    preview = preview_craft_batch(db, cfg, now, now + 1)
    assert preview["status"] == "CHECK_REQUIRED"
    assert preview["ticket_keys"] == ["craft:302:2", "craft:303:3"]
    assert all("forecast_assumptions" in order for order in preview["orders"])
    assert preview["orders"][0]["forecast_assumptions"]["craft_cast_time_seconds"] == pytest.approx(5.125)

    # Single claim also carries forecast_assumptions.
    claimed = claim_craft(db, cfg, now, "craft:302:2", now + 1)
    assert claimed["status"] == "CLAIMED"
    assert claimed["forecast_assumptions"]["robust_pnl_per_copper_hour"] == pytest.approx(0.25)

    # Legacy trade without ex-ante timing fields produces None (preserving legacy shape).
    legacy_trade = {"key": "craft:999:1", "forecast": {"pricing_rule": "confirmed_trade_anchor"}}
    assert extract_ex_ante_estimates(legacy_trade) is None
