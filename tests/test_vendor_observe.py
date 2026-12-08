import json
import sqlite3

import pytest

from wowquant import vendor_observe


@pytest.mark.parametrize("inline_status", ["vendor_purchase_committed", "live_ledger_unavailable"])
@pytest.mark.parametrize("units", [20, 807])
def test_live_vendor_observer_commits_full_and_partial_purchases_at_merchant(
    tmp_path, monkeypatch, capsys, inline_status, units,
):
    from wowquant import __main__ as cli

    (tmp_path / "data").mkdir()
    with sqlite3.connect(tmp_path / "data/research.sqlite3") as db:
        db.execute("CREATE TABLE craft_execution_claims (id, character, house, released_at)")
        db.execute("INSERT INTO craft_execution_claims VALUES ('claim', 'Steve-?', 111, NULL)")
    cfg = {"character": "Steve-?", "house": 111, "executor_live_merchant_enabled": True,
           "executor_live_bags_enabled": True, "executor_live_ledger_enabled": True}
    cash_after = 208151 - 35 * units
    samples = iter({"observed_at": t, "quantities": {4470: units}, "wallet_copper": cash_after} for t in (101, 103))
    monkeypatch.setattr(vendor_observe, "ROOT", tmp_path)
    monkeypatch.setattr(vendor_observe, "config", lambda: cfg)
    monkeypatch.setattr(vendor_observe, "craft_claim_orders", lambda *_: {"ticket": {"item": 279981}})
    monkeypatch.setattr(vendor_observe, "_strategy_active", lambda _: True)
    monkeypatch.setattr(vendor_observe, "passive_bag_stock", lambda *_: next(samples))
    monkeypatch.setattr(vendor_observe.time, "sleep", lambda _: None)
    retry = ["./wowq", "collect", "--receipt"]

    def collect(args, supplied_cfg, *, evidence_wait_seconds):
        assert supplied_cfg is cfg and evidence_wait_seconds == vendor_observe.VENDOR_COLLECTION_WAIT_SECONDS
        assert args.vendor_wallet == (208151, cash_after)
        assert args.vendor_line == ["4470,0,807,35"] and args.vendor_claim == "claim"
        return {"status": inline_status, "recheck_argv": retry, "recheck_game_command": "/wqcheckpoint"}

    monkeypatch.setattr(cli, "live_vendor_receipt", collect)
    purchases = [{"source": "npc_vendor", "merchant": "Thurman Mullby", "item": 4470,
                  "quantity": 807, "quoted_worst_unit_price_copper": 35}]
    argv = vendor_observe.vendor_observer_step("claim", "ticket", purchases, {}, 208151, 100, cfg=cfg)
    assert "--collect-live" in argv["vendor_purchase_observe_argv"]
    vendor_observe.main(argv["vendor_purchase_observe_argv"][2:])
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == ("purchase_observed" if units == 807 else "partial_purchase_confirmed")
    assert receipt["live_collection"]["status"] == inline_status
    route = receipt["after_purchase"]
    assert "save_game_command" not in route["on_completed_arrival"]
    assert route["before_departure"]["requires_receipt_status"] == "vendor_purchase_committed"
    if inline_status == "vendor_purchase_committed":
        assert route["before_departure"]["receipt_status"] == inline_status
        assert "before_departure_collect_argv" not in route
    else:
        assert route["before_departure_collect_argv"] == retry
        assert route["before_departure"]["recheck_game_command"] == "/wqcheckpoint"


@pytest.mark.parametrize(
    ("at", "wood", "after_cash", "status"),
    [
        (100, 807, 180551, None),
        (101, 807, 180551, "purchase_awaiting_confirmation"),
        (101, 807, 179905, "purchase_evidence_mismatch"),
        (101, 808, 180551, "purchase_evidence_mismatch"),
        (101, 807, 208151, "purchase_evidence_mismatch"),
        (101, 20, 207467, "partial_purchase_observed"),
    ],
)
def test_vendor_checkout_observes_exact_units_and_preserves_copper_cap(at, wood, after_cash, status):
    result = vendor_observe.observed_checkout(
        {"observed_at": at, "quantities": {4470: wood}, "wallet_copper": after_cash},
        [(4470, 0, 807, 35)], 100, 208151,
    )
    assert result.get("status") == status


@pytest.mark.parametrize("wait_seconds, elapsed, status", [
    (0, 0, "purchase_awaiting_confirmation"),
    (20, 4, "purchase_observed"),
])
def test_vendor_observer_requires_two_advancing_complete_samples(
    tmp_path, monkeypatch, capsys, wait_seconds, elapsed, status,
):
    data = tmp_path / "data"
    data.mkdir()
    with sqlite3.connect(data / "research.sqlite3") as db:
        db.execute("CREATE TABLE craft_execution_claims (id TEXT, character TEXT, house INTEGER, released_at INTEGER)")
        db.execute("INSERT INTO craft_execution_claims VALUES ('claim','Steve-?',111,NULL)")
    first = {"observed_at": 101, "quantities": {4470: 807}, "wallet_copper": 180551}
    samples = iter([first, first, {**first, "observed_at": 103}])
    clock = [0]
    monkeypatch.setattr(vendor_observe, "ROOT", tmp_path)
    monkeypatch.setattr(vendor_observe, "config", lambda: {"character": "Steve-?", "house": 111})
    monkeypatch.setattr(vendor_observe, "craft_claim_orders", lambda *_: {"ticket": {"item": 279981}})
    monkeypatch.setattr(vendor_observe, "_strategy_active", lambda _: True)
    monkeypatch.setattr(vendor_observe, "passive_bag_stock", lambda *_: next(samples))
    monkeypatch.setattr(vendor_observe.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(vendor_observe.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))

    vendor_observe.main([
        "--claim-id", "claim", "--ticket", "ticket", "--after", "100",
        "--wallet-before", "208151", "--line", "4470", "0", "807", "35",
        "--merchant", "Thurman Mullby", "--wait-seconds", str(wait_seconds),
    ])
    result = json.loads(capsys.readouterr().out)
    assert clock[0] == elapsed
    assert result["status"] == status
    assert result["wallet_debit_copper"] == 27600
    assert result["cost_cap_for_observed_units_copper"] == 28245
    assert result["trade_authorized"] is False
    if status == "purchase_observed":
        assert result["observed_at"] == 103
        assert result["after_purchase"]["navigate_argv"] == ["./wowq", "navigate", "thurman_mullby", "mailbox"]
        assert result["after_purchase"]["on_completed_arrival"]["collect_argv"] == [
            "./wowq", "collect", "--receipt", "--station", "mailbox",
        ]
    else:
        assert "after_purchase" not in result
