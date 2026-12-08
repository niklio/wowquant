import pytest

from wowquant.report import (
    CRAFT_EXECUTION_SCHEMA,
    _craft_execution_contract,
    _craft_proposals,
    _legacy_craft_trade,
    tickets,
)


def campfire_report():
    trade = {
        "key": "craft:campfire", "item": 279981, "name": "Basic Campfire Kit",
        "strategy": "craft", "batches": 331, "quantity": 331,
        "listing_hours": 8, "target": 49, "cash_required": 11585,
        "expected_pnl": 400, "inputs": {4470: 1}, "input_prices": {4470: 34},
        "input_names": {4470: "Simple Wood"}, "forecast": {},
        "execution_status": "READY", "status": "READY_FOR_MANUAL_REVIEW", "blockers": [],
    }
    contract = {
        "schema": CRAFT_EXECUTION_SCHEMA, "report_ts": 1000, "character": "Steve",
        "house": 1, "status": "CHECK_REQUIRED", "inventory_observed_at": 999,
        "inventory_fingerprint": "matching-bags",
        "tickets": [{
            "ticket_key": "craft:campfire", "item": 279981, "status": "CHECK_REQUIRED",
            "target_output_units": 331, "owned_output_units": 81,
            "craft_batches": 250, "craft_output_units": 250,
            "ingredients": [{"item": 4470, "name": "Simple Wood", "gross_requirement": 331,
                             "craft_requirement": 250,
                             "reserve_from_bags": 250, "net_buy_quantity": 0}],
            "purchases": [], "new_input_cash_copper": 0, "post_deposit_copper": 331,
        }],
    }
    return {"ts": 1000, "config": {"character": "Steve", "house": 1},
            "plan": [trade], "execution_contract": contract}


def test_campfire_report_separates_finished_stock_new_crafts_and_net_purchases():
    report = campfire_report()
    proposals = _craft_proposals(_craft_execution_contract(report))
    text = "\n".join(tickets(report["plan"], str, craft_proposals=proposals, report_ts=1000))

    assert "**81 already finished** to list and **250 units** from 250 new craft batches" in text
    assert "| Simple Wood | 331 | 250 | 0 |" in text
    assert "No ingredient purchases proposed." in text
    assert "./wowq craft-claim --report-ts 1000 --ticket craft:campfire" in text
    assert "| Input | Units | Source | Maximum average price |" not in text
    assert "Execution status **USE_EXECUTION_CONTRACT**" in text
    assert report["plan"][0]["inputs"] == {4470: 1}


@pytest.mark.parametrize("mismatch", ["missing", "report", "character", "house", "bags"])
def test_wrong_contract_cannot_authorize_legacy_ready_craft(mismatch):
    report = campfire_report()
    contract = report["execution_contract"]
    if mismatch == "missing":
        report.pop("execution_contract")
    else:
        key, value = {"report": ("report_ts", 999), "character": ("character", "Another"),
                      "house": ("house", 2), "bags": ("inventory_observed_at", 1001)}[mismatch]
        contract[key] = value

    blocked = _craft_execution_contract(report)
    proposals = _craft_proposals(blocked)
    text = "\n".join(tickets(report["plan"], str, craft_proposals=proposals, report_ts=1000))
    assert blocked["status"] == "BLOCKED" and blocked["tickets"] == []
    assert _legacy_craft_trade(report["plan"][0], proposals)["execution_status"] == "BLOCKED"
    assert "craft-claim" not in text
    assert "| Simple Wood |" not in text


def test_after_mail_and_incoherent_net_quantities_cannot_promote_a_craft():
    report = campfire_report()
    contract = _craft_execution_contract(report)
    initial = _craft_proposals(contract)
    assert _legacy_craft_trade(report["plan"][0], initial, conditional=True)["execution_status"] == "BLOCKED"

    contract["tickets"][0]["purchases"] = [{"item": 4470, "quantity": 260}]
    assert _craft_proposals(contract) == {}


def test_floor_rounding_reports_the_unfilled_remainder_and_blocks_overages():
    report = campfire_report()
    contract = _craft_execution_contract(report)
    ticket = contract["tickets"][0]
    ticket.update(owned_output_units=80, unfilled_target_output_units=1)
    proposals = _craft_proposals(contract)
    assert "craft:campfire" in proposals
    assert "**1 target unit stays unfilled**" in "\n".join(
        tickets(report["plan"], str, craft_proposals=proposals)
    )

    ticket["craft_output_units"] = 251
    assert _craft_proposals(contract) == {}

    ticket["craft_output_units"] = 250
    ticket["ingredients"][0]["craft_requirement"] = 251
    assert _craft_proposals(contract) == {}
