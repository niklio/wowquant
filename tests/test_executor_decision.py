import hashlib
import json
import sys

import pytest
import wowquant.next_task as legacy_scheduler

from test_next_task import (
    AUCTION_ID,
    BOOK_AT,
    CRAFT_KEY,
    KITS,
    NOW,
    OWNED_AT,
    REPORT_TS,
    STONES,
    WOOD,
    kit_post,
    owned_kit_review,
    save_account,
    save_book,
    save_report,
)
from wowquant import __main__ as cli_main
from wowquant import craft_watch, executor_decision, executor_handoff
from wowquant.craft_execution import (
    SCHEMA as CRAFT_SCHEMA,
    claim_craft,
    current_bag_stock,
    execution_contract,
    opening_stock_plan,
    reconcile_craft_posting_receipt,
    release_craft,
)
from wowquant.executor_decision import (
    DECISION_EVENT_KEYS,
    EVENT_SCHEMA,
    SCHEMA as DECISION_SCHEMA,
    next_decision,
    parse_canary_flag,
    resolve_canaries,
    session_in_flight_state,
)
from wowquant.next_task import SCHEMA as LEGACY_SCHEMA, next_task
from wowquant.store import config, connect, getmeta, saved, setmeta


ALL_CANARIES = {
    "enabled": True,
    "craft_claim": True,
    "checkout": True,
    "posting": True,
    "mailbox": True,
}


def _assert_stable_event(decision):
    assert decision["schema"] == DECISION_SCHEMA
    event = decision["event"]
    assert tuple(event.keys()) == DECISION_EVENT_KEYS
    assert event["event_schema"] == EVENT_SCHEMA
    assert event["status"] == decision["status"]
    assert event["action"] == decision["action"]
    assert event["reason_code"] == decision["reason_code"]
    assert event["decision_key"] == decision["decision_key"]
    assert event["workflow"] == decision["workflow"]
    assert event["canary"] == decision["canary"]
    assert event["canary_enabled"] == decision["canary_enabled"]
    assert event["fallback_to_legacy"] == decision["fallback_to_legacy"]
    assert event["unsupported_branch"] == decision["unsupported_branch"]
    assert event["as_of"] == decision["as_of"]


def _replace_report(db, cfg, **kwargs):
    with db:
        db.execute("DELETE FROM reports")
    save_report(db, cfg, **kwargs)


def _seed_craft_opening(db, cfg, *, bag_wood=50, bag_kits=0, wallet_cash=500_000,
                        kit_ask=50, wood_ask=20, target=45, batches=5,
                        output_per_batch=10, deposit_per_batch=10,
                        vendor_wood=False, vendor_as_of=NOW - 100):
    character = cfg["character"]
    short, _, realm = character.partition("-")
    if vendor_wood:
        cfg["npc_vendor_verifications"] = {
            str(WOOD): {
                "as_of": vendor_as_of,
                "merchant": "Thurman Mullby",
                "merchant_item_index": 25,
                "unit_cost_copper": 35,
                "pack_units": 1,
                "in_stock": True,
                "unlimited_stock": True,
                "extended_cost": False,
                "purchasable": True,
                "verified": True,
            }
        }
    account = {
        "inventory": {character: {
            "at": {"bags": OWNED_AT, "mail": OWNED_AT - 50},
            "places": {"bags": {KITS: bag_kits, WOOD: bag_wood}, "mail": {}},
        }},
        "auctionsByChar": {character: {"f": {"at": NOW - 200, "rows": {}}}},
        "crafts": {str(KITS): {"1229737": {"prof": "Cooking"}}},
    }
    capture = {
        "wallets": {short: {
            "at": NOW - 16, "house": cfg["house"], "realm": realm,
            "amount": wallet_cash, "revision": 10,
        }},
        "mailboxes": {short: {
            "at": NOW - 65, "house": cfg["house"], "realm": realm,
            "total": 0, "loaded": 0, "complete": True, "money": 0, "ahMoney": 0,
            "wallet_cash": wallet_cash, "wallet_revision": 10,
        }},
    }
    with db:
        db.executemany(
            "INSERT OR REPLACE INTO personal VALUES (?,?,?,?)",
            [(key, NOW - 15, NOW - 15, json.dumps(body))
             for key, body in (("account", account), ("capture", capture))],
        )
        db.execute(
            "INSERT OR REPLACE INTO items VALUES (?,?,?,?,?,?,?,?)",
            (KITS, "Basic Campfire Kit", 1, 10, 7, 0, 20, 0),
        )
        db.execute(
            "INSERT OR REPLACE INTO items VALUES (?,?,?,?,?,?,?,?)",
            (WOOD, "Simple Wood", 1, 5, 7, 0, 20, 0),
        )
        db.execute(
            "INSERT OR REPLACE INTO depth VALUES (?,?,?,?,?,?,?,?)",
            (f"book-{KITS}", BOOK_AT, BOOK_AT, cfg["house"], KITS, "commodity", 1,
             json.dumps({"ts": BOOK_AT, "tiers": {"1": {"price": kit_ask, "qty": 200}}})),
        )
        db.execute(
            "INSERT OR REPLACE INTO depth VALUES (?,?,?,?,?,?,?,?)",
            (f"book-{WOOD}", BOOK_AT, BOOK_AT, cfg["house"], WOOD, "commodity", 1,
             json.dumps({"ts": BOOK_AT, "tiers": {"1": {"price": wood_ask, "qty": 500}}})),
        )
    trade = {
        "key": CRAFT_KEY,
        "strategy": "craft",
        "item": KITS,
        "name": "Basic Campfire Kit",
        "recipe": "1229737",
        "batches": batches,
        "output": output_per_batch,
        "quantity": batches * output_per_batch,
        "inputs": {WOOD: 10},
        "input_names": {WOOD: "Simple Wood"},
        "input_prices": {WOOD: 40},
        "cost": 400.0,
        "deposit": deposit_per_batch,
        "target": target,
        "listing_hours": 24,
        "expected_pnl": 5000,
        "leave_one_ticket_out_robust_pnl": 4000,
        "robust_pnl": 4000,
        "operational_reserve": 0,
        "forecast": (
            {"vendor_input_sources": {str(WOOD): {
                "merchant": "Thurman Mullby",
                "vendor_pack_units": 1,
                "vendor_unit_cost_copper": 35,
                "modeled_unit_cost_copper": 35,
                "manual_verification_required": True,
            }}}
            if vendor_wood else {}
        ),
    }
    opening = opening_stock_plan(db, cfg, [trade], REPORT_TS, set(), [])
    contract = execution_contract(db, cfg, [trade], opening, REPORT_TS, wallet_cash)
    _replace_report(db, cfg, contract=contract, plan=[trade], balance={"cash": wallet_cash, "receivables": 0, "blocking_reasons": []})
    return trade, contract


def _update_account_and_capture(db, cfg, *, bags=None, bags_at=None, mail=None, mail_at=None,
                                mail_complete=True, mail_money=0, ah_money=0,
                                wallet_cash=500_000, wallet_at=None, wallet_rev=11,
                                auctions=None, auctions_at=None, same_wallet_on_mail=True):
    character = cfg["character"]
    short, _, realm = character.partition("-")
    account = json.loads(db.execute("SELECT payload FROM personal WHERE source='account'").fetchone()[0])
    capture = json.loads(db.execute("SELECT payload FROM personal WHERE source='capture'").fetchone()[0])
    inv = account["inventory"][character]
    if bags is not None:
        inv["places"]["bags"] = bags
    if bags_at is not None:
        inv["at"]["bags"] = bags_at
    if mail is not None:
        inv["places"]["mail"] = mail
    if mail_at is not None:
        inv["at"]["mail"] = mail_at
    if auctions is not None:
        account["auctionsByChar"][character]["f"]["rows"] = auctions
    if auctions_at is not None:
        account["auctionsByChar"][character]["f"]["at"] = auctions_at
    w = capture["wallets"][short]
    w["amount"] = wallet_cash
    if wallet_at is not None:
        w["at"] = wallet_at
    w["revision"] = wallet_rev
    m = capture["mailboxes"][short]
    if mail_at is not None:
        m["at"] = mail_at
    m["complete"] = mail_complete
    m["money"] = mail_money
    m["ahMoney"] = ah_money
    m["total"] = 1 if (mail_money or ah_money or mail) else 0
    m["loaded"] = m["total"] if mail_complete else 0
    if same_wallet_on_mail:
        m["wallet_cash"] = wallet_cash
        m["wallet_revision"] = wallet_rev
    with db:
        obs = max(x for x in (bags_at, mail_at, wallet_at, auctions_at, NOW) if x is not None)
        db.executemany(
            "INSERT OR REPLACE INTO personal VALUES (?,?,?,?)",
            [(key, obs, obs, json.dumps(body)) for key, body in (("account", account), ("capture", capture))],
        )


def test_legacy_next_task_unchanged_and_canary_isolation(tmp_path):
    db = connect(tmp_path / "research.sqlite3")
    cfg = {**config(), "executor_decision_canaries": {"enabled": False}}
    save_account(db, cfg)
    save_book(db, cfg, KITS)
    save_report(db, cfg, reviews=[owned_kit_review(kit_post())])

    # Default config keeps all canaries OFF and legacy next_task output strictly unchanged.
    legacy = next_task(db, cfg, NOW, station="auction_house")
    assert legacy["schema"] == LEGACY_SCHEMA
    assert legacy["task"]["kind"] == "post_stock"
    assert "compact_decision" not in legacy

    # Master enabled=False disables all workflows even if individual flags are True.
    cfg_master_off = {**cfg, "executor_decision_canaries": {
        "enabled": False, "craft_claim": True, "checkout": True, "posting": True, "mailbox": True,
    }}
    d_off = next_decision(db, cfg_master_off, NOW, station="auction_house")
    _assert_stable_event(d_off)
    assert d_off["status"] == "fallback"
    assert d_off["reason_code"] == "canary_disabled"
    assert d_off["canary"] == "posting"
    assert d_off["canary_enabled"] is False
    assert d_off["fallback_to_legacy"] is True

    # Enabling only mailbox leaves posting in fallback; enabling posting makes it ready.
    d_other = next_decision(db, cfg, NOW, station="auction_house", canaries={"mailbox": True})
    _assert_stable_event(d_other)
    assert d_other["status"] == "fallback"
    assert d_other["reason_code"] == "canary_disabled"

    d_posting = next_decision(db, cfg, NOW, station="auction_house", canaries={"posting": True})
    _assert_stable_event(d_posting)
    assert d_posting["status"] == "ready"
    assert d_posting["action"] == "post_stock"
    assert d_posting["canary_enabled"] is True
    assert d_posting["fallback_to_legacy"] is False

    # Opting into compact via config attaches additive compact_decision while preserving v1 fields.
    cfg_opt_in = {**cfg, "executor_decision_canaries": {
        "enabled": True, "craft_claim": False, "checkout": False, "posting": True, "mailbox": False,
    }}
    with_compact = next_task(db, cfg_opt_in, NOW, station="auction_house")
    assert with_compact["schema"] == LEGACY_SCHEMA
    assert with_compact["task"]["kind"] == "post_stock"
    assert with_compact["compact_decision"]["status"] == "ready"
    assert with_compact["compact_decision"]["action"] == "post_stock"
    db.close()


def test_canary_config_and_flag_validation_fail_closed(tmp_path):
    base = config()
    bad_key_path = tmp_path / "bad_key.json"
    bad_key_path.write_text(json.dumps({**base, "executor_decision_canaries": {"bank": True}}))
    with pytest.raises(ValueError, match="Unknown executor_decision_canaries"):
        config(bad_key_path)

    bad_type_path = tmp_path / "bad_type.json"
    bad_type_path.write_text(json.dumps({**base, "executor_decision_canaries": {"posting": 1}}))
    with pytest.raises(ValueError, match="must be true or false"):
        config(bad_type_path)

    assert parse_canary_flag("all") == ALL_CANARIES
    assert parse_canary_flag("none") == {k: False for k in ALL_CANARIES}
    assert parse_canary_flag("craft_claim,mailbox") == {
        "enabled": True, "craft_claim": True, "checkout": False, "posting": False, "mailbox": True,
    }
    with pytest.raises(ValueError, match="Unknown --canary"):
        parse_canary_flag("craft_claim,bank")
    with pytest.raises(ValueError, match="Unknown canary override"):
        resolve_canaries(base, overrides={"quotes": True})


def test_unsupported_workflows_flag_branch_and_fallback(tmp_path):
    db = connect(tmp_path / "research.sqlite3")
    cfg = config()
    save_account(db, cfg)
    save_report(db, cfg, reviews=[owned_kit_review()])  # Missing book -> refresh_books (quotes workflow)

    d_quotes = next_decision(db, cfg, NOW, station="auction_house", canaries=ALL_CANARIES)
    _assert_stable_event(d_quotes)
    assert d_quotes["workflow"] == "quotes"
    assert d_quotes["status"] == "fallback"
    assert d_quotes["action"] == "refresh_books"
    assert d_quotes["unsupported_branch"] == "quotes_workflow_not_in_slice"
    assert d_quotes["fallback_to_legacy"] is True
    assert d_quotes["game_command"] == f"/wqscan {KITS}"
    db.close()


def test_running_claim_quote_checkpoint_checks_the_current_ticket_and_book(tmp_path):
    db = connect(tmp_path / "research.sqlite3")
    cfg = config()
    _seed_craft_opening(db, cfg, bag_wood=50, bag_kits=0, wallet_cash=500_000, kit_ask=50, target=45)
    claimed = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW)
    assert claimed["status"] == "CLAIMED"
    expires = BOOK_AT + int(cfg["max_depth_age_minutes"] * 60)
    as_of = expires - 90
    _update_account_and_capture(db, cfg, bags={WOOD: 50}, bags_at=as_of - 5, wallet_at=as_of - 5)
    checkpoint = {"claim_id": claimed["claim_id"], "ticket": CRAFT_KEY, "observed_cutoff": expires}

    def decision(check):
        return next_decision(
            db, cfg, as_of, station="auction_house", canaries={"craft_claim": True},
            in_flight={"queue_status": "running", "claim_quote_checkpoint": check},
        )

    due = decision(checkpoint)
    assert due["status"] == "wait"
    assert due["action"] == "capture_claim_checkpoint_after_queue"
    assert due["reason_code"] == "claim_output_quote_recheck_due"
    assert due["after_queue_idle"]["stop_repeat_game_command"] == "/run C_TradeSkillUI.StopRecipeRepeat()"
    live_due = next_decision(
        db, {**cfg, "executor_live_bags_enabled": True, "executor_live_quote_enabled": True},
        as_of, station="auction_house", canaries={"craft_claim": True},
        in_flight={"queue_status": "running", "claim_quote_checkpoint": checkpoint},
    )
    assert live_due["after_queue_idle"]["stop_repeat_game_command"] == "/run C_TradeSkillUI.StopRecipeRepeat()"
    assert due["after_queue_idle"]["quote_game_command"] == f"/wqscan {KITS}"
    assert due["after_queue_idle"]["requires_native_queue_idle"] is True
    assert due["limits"]["trading_authorized"] is False
    assert decision({**checkpoint, "ticket": "another"})["reason_code"] != due["reason_code"]
    with db:
        db.execute(
            "INSERT OR REPLACE INTO depth VALUES (?,?,?,?,?,?,?,?)",
            ("newer-book", as_of, as_of, cfg["house"], KITS, "commodity", 1,
             json.dumps({"ts": as_of, "tiers": {"1": {"price": 50, "qty": 200}}})),
        )
    assert decision(checkpoint)["reason_code"] != due["reason_code"]
    complete = decision({**checkpoint, "queue_completion": [WOOD, 50, as_of - 5]})
    assert complete["reason_code"] == "claim_queue_target_observed"
    assert complete["after_queue_idle"]["requires_native_queue_idle"] is True
    assert "stop_repeat_game_command" not in complete["after_queue_idle"]
    assert decision({**checkpoint, "queue_completion": [WOOD, 49, as_of - 5]})["reason_code"] != complete["reason_code"]
    plan = {"claim_id": claimed["claim_id"], "ticket_key": CRAFT_KEY, "planned_at": as_of - 4,
            "quote_expires_at": expires, "completion": (WOOD, 50)}
    in_flight = {"queue_status": "running", "running_craft_checkpoint": plan}
    saved_only = next_decision(db, cfg, as_of, station="auction_house", in_flight=in_flight)
    assert saved_only["reason_code"] != "claim_queue_target_observed"

    name, _, realm = cfg["character"].partition("-")
    passive = tmp_path / "character-state.json"
    passive.write_text(json.dumps({
        "bags": f"WQ1|{name}|{realm}|{cfg['house']}|bags|{as_of}|500000|{WOOD},50",
    }))
    fresh = next_decision(
        db, {**cfg, "passive_character_state_path": str(passive)}, as_of, station="auction_house",
        canaries={"craft_claim": True}, in_flight=in_flight,
    )
    assert fresh["reason_code"] == "claim_queue_target_observed"
    assert fresh["after_queue_idle"]["requires_native_queue_idle"] is True
    assert fresh["limits"]["trading_authorized"] is False
    db.close()


def test_posting_funding_hold_survives_the_running_queue_and_idle_recheck(tmp_path):
    db = connect(tmp_path / "research.sqlite3")
    cfg = {**config(), "passive_character_state_path": None}
    _seed_craft_opening(db, cfg, bag_wood=50, bag_kits=0, wallet_cash=500_000, kit_ask=50, target=45)
    opened = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW)
    assert opened["status"] == "CLAIMED"
    claim = opened["claim_id"]
    _update_account_and_capture(
        db, cfg, bags={WOOD: 30, KITS: 20}, bags_at=NOW + 12, wallet_at=NOW + 12,
        auctions_at=NOW + 9, mail_at=NOW + 10, mail_complete=True, mail_money=500,
        same_wallet_on_mail=False,
    )

    stop = next_decision(
        db, cfg, NOW + 13, station="auction_house", canaries={"craft_claim": True},
        in_flight={"queue_status": "crafting"},
    )
    assert stop["status"] == "wait" and stop["action"] == "capture_claim_checkpoint_after_queue"
    assert stop["reason_code"] == "claim_posting_receivables_out_of_sync"
    assert stop["ids"]["claim_id"] == claim and stop["navigate_argv"] is None
    assert stop["limits"]["travel_authorized"] is False and stop["limits"]["trading_authorized"] is False
    assert stop["after_queue_idle"] == {
        "stop_repeat_game_command": "/run C_TradeSkillUI.StopRecipeRepeat()",
        "requires_native_queue_idle": True,
        "game_command": executor_decision.BAG_CAPTURE_COMMAND,
        "save_game_command": "/reload",
        "command_argv": ["./wowq", "collect", "--receipt", "--station", "auction_house"],
    }
    live_stop = next_decision(
        db, {**cfg, "executor_live_bags_enabled": True, "executor_live_mail_enabled": True},
        NOW + 13, station="auction_house", canaries={"craft_claim": True},
        in_flight={"queue_status": "crafting"},
    )
    assert live_stop["after_queue_idle"]["stop_repeat_game_command"] == "/run C_TradeSkillUI.StopRecipeRepeat()"

    next_step = next_decision(db, cfg, NOW + 14, station="auction_house", canaries={"craft_claim": True})
    assert next_step["action"] == "inspect_mailbox"
    assert next_step["ids"]["claim_id"] == claim
    assert next_step["navigate_argv"] == ["./wowq", "navigate", "auction_house", "mailbox"]
    assert next_step["command_argv"] == ["./wowq", "collect", "--receipt", "--station", "mailbox"]
    assert next_step["limits"] == {
        "capture_only": True, "collect_money": False, "collect_items": False,
        "pending_proceeds_spendable": False,
    }

    _update_account_and_capture(
        db, cfg, bags={WOOD: 30, KITS: 20}, bags_at=NOW + 15, wallet_at=NOW + 15,
        mail_at=NOW + 15, mail_complete=True, mail_money=500, same_wallet_on_mail=True,
    )
    resumed = next_decision(db, cfg, NOW + 16, station="mailbox", canaries={"craft_claim": True})
    assert resumed["ids"]["claim_id"] == claim
    assert resumed["action"] == "craft_claim_order"
    assert resumed["navigate_argv"] == ["./wowq", "navigate", "mailbox", "auction_house"]
    assert resumed["limits"]["extra_purchase_authorized"] is False
    db.close()


def test_sale_attribution_hold_can_refresh_held_stock_from_the_auction_house(tmp_path, monkeypatch):
    db = connect(tmp_path / "research.sqlite3")
    cfg = {**config(), "passive_character_state_path": None}
    _seed_craft_opening(db, cfg, bag_wood=50, bag_kits=0, wallet_cash=500_000, kit_ask=50, target=45)
    opened = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW)
    assert opened["status"] == "CLAIMED"
    _update_account_and_capture(
        db, cfg, bags={WOOD: 30, KITS: 20}, bags_at=NOW + 12, wallet_at=NOW + 12, auctions_at=NOW + 12,
    )
    with db:
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("sale", NOW + 10, cfg["character"], "sale", KITS, 1, 50, 0, "recorded", '{"ah":"f"}'),
        )
    monkeypatch.setattr(legacy_scheduler, "attribute_pre_claim_sales", lambda *_, **__: {
        "valid": False,
        "error": ("Non-posting ledger event (sale) could not be attributed: "
                  "Post-baseline sale occurred at or after post-claim listing activity"),
    })

    def choose(station="auction_house"):
        return next_decision(db, cfg, NOW + 14, station=station, canaries={"craft_claim": True})

    assert choose()["reason_code"] == "prior_sale_unattributed"
    with db:
        db.execute("DELETE FROM depth WHERE item=?", (KITS,))
    assert choose("mailbox")["reason_code"] == "prior_sale_unattributed"
    scan = choose()
    assert scan["action"] == "refresh_books" and scan["reason_code"] == "quote_held_stock_during_sale_reconciliation"
    assert scan["game_command"] == f"/wqscan {KITS}"
    assert scan["limits"]["capture_only"] is True and scan["limits"]["trading_authorized"] is False
    assert scan["limits"]["extra_purchase_authorized"] is False and scan["navigate_argv"] is None
    assert scan["ids"]["claim_id"] == opened["claim_id"]

    capture = saved(db, "capture")
    capture["depthScan"] = {"character": cfg["character"].split("-", 1)[0], "house": cfg["house"],
                            "finishedAt": NOW + 13, "items": [KITS]}
    with db:
        db.execute("UPDATE personal SET payload=? WHERE source='capture'", (json.dumps(capture),))
    assert choose()["reason_code"] == "prior_sale_unattributed"
    db.close()


@pytest.mark.parametrize(("crafted_units", "wood_remaining"), [(30, 10), (40, 10), (30, 0)])
def test_adverse_partial_claim_revalidates_idle_checkpoint_and_current_quote(
    tmp_path, monkeypatch, capsys, crafted_units, wood_remaining,
):
    database = tmp_path / "research.sqlite3"
    db = connect(database)
    cfg = {**config(), "executor_decision_canaries": ALL_CANARIES}
    _seed_craft_opening(db, cfg, bag_wood=crafted_units + wood_remaining, bag_kits=0, wallet_cash=500_000, kit_ask=50, target=45)
    opened = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW)
    assert opened["status"] == "CLAIMED"
    claim = opened["claim_id"]
    bags = {KITS: crafted_units}
    if wood_remaining:
        bags[WOOD] = wood_remaining
    _update_account_and_capture(db, cfg, bags=bags, bags_at=NOW + 11, wallet_at=NOW + 11)

    def quote(at, target):
        with db:
            db.execute(
                "INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
                (f"exit-quote-{at}", at, at, cfg["house"], KITS, "commodity", 1,
                 json.dumps({"ts": at, "tiers": {"1": {"price": target, "qty": 200}}})),
            )

    quote(NOW + 12, 40)
    session = tmp_path / "session"
    session.mkdir()
    (tmp_path / "current-executor-session.json").write_text(json.dumps({"session": str(session)}))
    state_path = session / "EXECUTOR_STATE.json"
    read_session = session_in_flight_state
    monkeypatch.setattr(executor_decision, "session_in_flight_state", lambda: read_session(tmp_path))

    def capture(native_idle_at, status="idle"):
        state_path.write_text(json.dumps({
            "station": "auction_house", "verified_station": "auction_house", "queue_status": status,
            "active_claim_id": claim, "active_queue": {
                "status": "completed", "claim_id": claim, "native_idle_verified_at": native_idle_at,
            },
        }))

    def decision(at):
        return next_decision(db, cfg, at, station="auction_house", in_flight=read_session(tmp_path))

    capture(NOW + 10, status="running")
    assert decision(NOW + 13)["action"] != "release_claim"
    capture(NOW + 12)
    assert decision(NOW + 13)["action"] == "refresh_wallet"
    capture(NOW + 10)
    step = decision(NOW + 13)
    assert step["action"] == "release_claim"
    assert step["reason_code"] == "partial_claim_adverse_price_ready_to_release"
    assert step["command_argv"] == [
        "./wowq", "craft-release", "--claim-id", claim, "--after-adverse-checkpoint",
    ]
    assert step["limits"]["adverse_orders"][0]["quantity"] == crafted_units
    assert step["limits"]["further_crafting_authorized"] is False
    assert step["limits"]["extra_purchase_authorized"] is False

    with db:
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("uncollected-wood", NOW + 9, cfg["character"], "buy", WOOD, 10, 200, 0, "recorded",
             json.dumps({"market": "f"})),
        )
    blocked_step = decision(NOW + 13)
    if wood_remaining:
        assert "unreconciled_claim_input_receipts" in blocked_step["blockers"]
    else:
        assert blocked_step["action"] == "collect_claim_materials_mail"
    assert release_craft(db, cfg, claim, NOW + 13, after_adverse_checkpoint=True)["status"] == "BLOCKED"
    with db:
        db.execute("DELETE FROM ledger WHERE id='uncollected-wood'")

    quote(NOW + 14, 52)
    assert release_craft(db, cfg, claim, NOW + 15, after_adverse_checkpoint=True)["status"] == "BLOCKED"
    assert decision(NOW + 15)["action"] == ("craft_claim_order" if wood_remaining else "post_claim_output")
    quote(NOW + 16, 40)

    def after_release(argv, **kwargs):
        assert argv[-4:] == ["next-decision", "--station", "auction_house", "--include-legacy"]
        with cli_main.sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as observed:
            row = observed.execute("SELECT released_at FROM craft_execution_claims WHERE id=?", (claim,)).fetchone()
        assert row == (NOW + 17,)
        return json.dumps({"action": "post_stock", "status": "ready"})

    monkeypatch.setattr(cli_main, "config", lambda _path: cfg)
    monkeypatch.setattr(cli_main, "connect", lambda: connect(database))
    monkeypatch.setattr(cli_main.time, "time", lambda: NOW + 17)
    monkeypatch.setattr(cli_main.subprocess, "check_output", after_release)
    monkeypatch.setattr(sys, "argv", step["command_argv"])
    cli_main.main()
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == "RELEASED"
    assert receipt["next_step"]["action"] == "post_stock"
    assert receipt["recheck_argv"] == ["./wowq", "next-decision", "--station", "auction_house"]
    assert current_bag_stock(db, cfg, NOW + 17)["quantities"] == bags
    assert receipt["progress_argv"] == ["./wowq", "craft-progress", "--claim-id", claim]

    from wowquant.claim_progress import released_claim_progress

    with db:
        db.execute(
            "INSERT INTO personal_history SELECT source, 'test-release', observed_at, file_mtime, payload "
            "FROM personal WHERE source='account'",
        )
    progress = released_claim_progress(db, cfg, claim, NOW + 18)
    assert progress["status"] == "verified"
    assert progress["released_at"] == NOW + 17
    assert progress["trading_authorized"] is False
    assert progress["orders"][0]["progress"]["bag_output_units"] == crafted_units
    assert progress["orders"][0]["progress"]["completed_output_units"] == crafted_units
    with db:
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("later-listing", NOW + 19, cfg["character"], "deposit", KITS, 1, 1, 0, "recorded",
             json.dumps({"ah": "f"})),
        )
    later = released_claim_progress(db, cfg, claim, NOW + 20)
    assert later["status"] == "unverified"
    assert later["orders"] == []
    db.close()


def test_bounded_native_batch_supplies_a_start_command_after_recipe_selection(tmp_path):
    db = connect(tmp_path / "research.sqlite3")
    cfg = config()
    _seed_craft_opening(db, cfg, bag_wood=50, bag_kits=0, wallet_cash=500_000, kit_ask=50, target=45)
    assert claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW)["status"] == "CLAIMED"
    expiry = BOOK_AT + int(cfg["max_depth_age_minutes"] * 60)
    as_of = expiry - 150
    _update_account_and_capture(db, cfg, bags={WOOD: 50}, bags_at=as_of - 1, wallet_at=as_of - 1)
    start = next_decision(db, cfg, as_of, station="auction_house", canaries={"craft_claim": True})
    assert start["action"] == "craft_claim_order"
    assert start["game_command"] is None
    count = start["limits"]["native_queue_batches"]
    assert 0 < count < start["limits"]["authorized_batches_now"]
    expected_recipe = "1229737"
    command = start["limits"]["native_queue_start"]
    assert command["requires_recipe_selected"] is True
    assert command["requires_native_queue_idle"] is True
    assert command["recipe"] == expected_recipe
    assert command["game_command"] == (
        f"/run if time()<{expiry} then C_TradeSkillUI.CraftRecipe({expected_recipe},{count}) "
        'else print("WowQuant quote expired") end'
    )
    assert start["reason"].startswith(f'Select {command["recipe_name"]} first,')
    db.close()


def test_checkpoint_adds_twenty_to_held_output_and_lists_all_verified_units(tmp_path, monkeypatch):
    from wowquant import craft_watch

    db = connect(tmp_path / "carryover.sqlite3")
    cfg = config()
    _seed_craft_opening(db, cfg, bag_wood=50, bag_kits=0, wallet_cash=500_000, kit_ask=50, target=45)
    assert claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW)["status"] == "CLAIMED"
    _update_account_and_capture(db, cfg, bags={WOOD: 40, KITS: 10}, bags_at=NOW + 10, wallet_at=NOW + 10)
    start = next_decision(db, cfg, NOW + 11, station="auction_house", canaries={"craft_claim": True})
    assert start["action"] == "craft_claim_order"
    assert "parallel_posting_authorized" not in start["limits"]
    first_watch = start["limits"]["checkpoint_watch_argv"]
    assert first_watch[first_watch.index("--minimum-bag-units") + 1] == "30"

    _update_account_and_capture(db, cfg, bags={WOOD: 20, KITS: 30}, bags_at=NOW + 20, wallet_at=NOW + 20)
    posting = next_decision(db, cfg, NOW + 21, station="auction_house", canaries={"craft_claim": True},
                            in_flight={"queue_status": "crafting"})
    assert posting["action"] == "post_claim_output"
    assert posting["limits"]["quantity"] == 30
    assert posting["limits"]["maximum_deposit_copper"] == 30
    assert posting["limits"]["remaining_post_cap_units"] == 50
    assert posting["limits"]["start_new_craft_authorized"] is False
    observer = posting["post_observe_and_watch_argv"]
    assert observer[observer.index("--quantity") + 1] == "30"
    minimum = int(observer[observer.index("--next-watch-units") + 1])
    assert minimum == 20

    # Three crafts finish while the posting is being confirmed. Their stock
    # counts toward the next checkpoint, so only seventeen more are needed.
    start_watch = NOW + 50
    clock = [start_watch]
    bags = {0: 3, 3: 19, 6: 20}
    monkeypatch.setattr(craft_watch, "passive_bag_stock", lambda *_: {
        "observed_at": clock[0], "quantities": {KITS: bags[clock[0] - start_watch]},
    })

    def advance(seconds):
        clock[0] += seconds

    checkpoint = craft_watch.wait_for_checkpoint(
        db, cfg, start["ids"]["claim_id"], CRAFT_KEY, minimum, NOW + 22, NOW + 120,
        strategy_active=lambda: True, now=lambda: clock[0], sleep=advance,
    )
    assert checkpoint["status"] == "checkpoint_observed"
    assert checkpoint["bag_units"] == 20
    assert checkpoint["observed_at"] == start_watch + 6
    db.close()


def test_craft_claim_full_lifecycle_craft_post_release(tmp_path, monkeypatch, capsys):
    database = tmp_path / "research.sqlite3"
    db = connect(database)
    cfg = config()
    _seed_craft_opening(db, cfg, bag_wood=50, bag_kits=0, wallet_cash=500_000, kit_ask=50, target=45)

    claimed = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW)
    assert claimed["status"] == "CLAIMED"
    claim_id = claimed["claim_id"]

    # 1. Immediately after claim (bags predate claimed_at) -> wait for post-claim capture.
    d1 = next_decision(db, cfg, NOW + 5, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d1)
    assert d1["status"] == "wait"
    assert d1["action"] == "collect_post_claim_capture"
    assert d1["reason_code"] == "awaiting_post_claim_capture"
    assert d1["ids"]["claim_id"] == claim_id

    # 2. Fresh post-claim bags with full materials -> ready to craft exact authorized batches.
    _update_account_and_capture(db, cfg, bags={WOOD: 50}, bags_at=NOW + 10, wallet_at=NOW + 10)
    running = next_decision(db, cfg, NOW + 15, station="auction_house", canaries={"craft_claim": True},
                            in_flight={"queue_status": "crafting"})
    assert running["reason_code"] == "parallel_posting_checkpoint"
    assert running["fallback_to_legacy"] is True
    assert running["limits"]["start_new_craft_authorized"] is False
    d2 = next_decision(db, cfg, NOW + 15, station="mailbox", canaries={"craft_claim": True})
    _assert_stable_event(d2)
    assert d2["status"] == "ready"
    assert d2["action"] == "craft_claim_order"
    assert d2["reason_code"] == "claim_craft_ready"
    assert d2["station_target"] == "auction_house"
    assert d2["navigate_argv"] == ["./wowq", "navigate", "mailbox", "auction_house"]
    assert d2["limits"]["authorized_batches_now"] == 5
    assert d2["limits"]["authorized_output_units_now"] == 50
    assert d2["limits"]["live_target_copper"] == 49
    assert d2["limits"]["approved_target_copper"] == 45
    assert d2["limits"]["extra_purchase_authorized"] is False
    assert d2["limits"]["checkpoint_watch_argv"] == [
        "./wowq", "craft-watch", "--claim-id", claim_id, "--ticket", CRAFT_KEY,
        "--minimum-bag-units", "20", "--after", str(NOW + 10),
        "--deadline", str(d2["recheck_by"]),
    ]

    # 3. Output price breaches claim floor before crafting -> fail closed exception.
    with db:
        db.execute(
            "INSERT OR REPLACE INTO depth VALUES (?,?,?,?,?,?,?,?)",
            (f"book-{KITS}-low", NOW + 12, NOW + 12, cfg["house"], KITS, "commodity", 1,
             json.dumps({"ts": NOW + 12, "tiers": {"1": {"price": 40, "qty": 200}}})),
        )
    d_breach = next_decision(db, cfg, NOW + 15, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_breach)
    assert d_breach["status"] == "exception"
    assert d_breach["action"] == "halt_craft_price_breach"
    assert d_breach["reason_code"] == "output_price_below_approved_target"
    assert d_breach["limits"]["live_target_copper"] == 39
    assert d_breach["limits"]["approved_target_copper"] == 45

    # Restore valid live book.
    with db:
        db.execute(
            "INSERT OR REPLACE INTO depth VALUES (?,?,?,?,?,?,?,?)",
            (f"book-{KITS}-ok", NOW + 18, NOW + 18, cfg["house"], KITS, "commodity", 1,
             json.dumps({"ts": NOW + 18, "tiers": {"1": {"price": 52, "qty": 200}}})),
        )

    # A short follow-up craft wakes on the newly made units. The held lot can post immediately.
    _update_account_and_capture(db, cfg, bags={KITS: 40, WOOD: 10}, bags_at=NOW + 19, wallet_at=NOW + 19)
    followup = next_decision(db, cfg, NOW + 19, station="auction_house", canaries={"craft_claim": True})
    assert followup["action"] == "craft_claim_order"
    assert followup["limits"]["parallel_posting_authorized"]["quantity"] == 40
    assert followup["post_observe_argv"] == [
        "./wowq", "post-observe", "--claim-id", claim_id, "--ticket", CRAFT_KEY,
        "--quantity", "40", "--unit-price", "51", "--hours", "24", "--after", str(NOW + 19),
        "--wallet-before", "500000", "--deposit-cap", "40", "--next-watch-units", "10",
        "--next-watch-deadline", str(followup["recheck_by"]),
        "--next-watch-queue-completion", str(WOOD), "0",
    ]
    assert followup["limits"]["checkpoint_watch_argv"] == [
        "./wowq", "craft-watch", "--claim-id", claim_id, "--ticket", CRAFT_KEY,
        "--minimum-bag-units", "50", "--after", str(NOW + 19),
        "--deadline", str(followup["recheck_by"]), "--queue-completion", str(WOOD), "0",
    ]
    # Commodity stack size must not make the executor wait for a 200-unit lot.
    with db:
        db.execute("UPDATE items SET stack=200 WHERE item=?", (KITS,))
    running_followup = next_decision(
        db, cfg, NOW + 19, station="auction_house", canaries={"craft_claim": True},
        in_flight={"queue_status": "crafting"},
    )
    assert running_followup["action"] == "post_claim_output"
    assert running_followup["limits"]["quantity"] == 40
    assert running_followup["limits"]["maximum_deposit_copper"] == 40
    assert running_followup["post_observe_argv"][-4:] == [
        "--next-watch-units", "10", "--next-watch-deadline", str(running_followup["recheck_by"]),
    ]
    assert running_followup["post_observe_and_watch_argv"] == [
        *running_followup["post_observe_argv"], "--follow-watch",
    ]
    assert running_followup["limits"]["checkpoint_watch_argv"][-6:] == [
        "--minimum-bag-units", "10", "--after", str(NOW + 19),
        "--deadline", str(running_followup["recheck_by"]),
    ]
    recovered_followup = next_decision(
        db, cfg, NOW + 19, station="auction_house", canaries={"craft_claim": True},
        in_flight={
            "queue_status": "running",
            "running_craft_checkpoint": {
                "claim_id": claim_id, "ticket_key": CRAFT_KEY, "planned_at": NOW + 18,
                "quote_expires_at": running_followup["recheck_by"], "completion": (WOOD, 0),
            },
        },
    )
    assert recovered_followup["action"] == "post_claim_output"
    assert recovered_followup["limits"]["quantity"] == running_followup["limits"]["quantity"]
    assert recovered_followup["limits"]["checkpoint_watch_argv"][-3:] == ["--queue-completion", str(WOOD), "0"]
    assert recovered_followup["post_observe_and_watch_argv"][-4:] == [
        "--next-watch-queue-completion", str(WOOD), "0", "--follow-watch",
    ]
    assert recovered_followup["post_rejection_observe_argv"] == [
        *recovered_followup["post_observe_and_watch_argv"], "--native-rejected",
    ]

    # 4. All 50 units crafted and cleanly in bags -> ready to post_claim_output.
    _update_account_and_capture(db, cfg, bags={KITS: 50}, bags_at=NOW + 20, wallet_at=NOW + 20)
    d_post = next_decision(db, cfg, NOW + 25, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_post)
    assert d_post["status"] == "ready"
    assert d_post["action"] == "post_claim_output"
    assert d_post["reason_code"] == "claim_output_ready_to_post"
    assert d_post["station_target"] == "auction_house"
    assert d_post["limits"]["quantity"] == 50
    assert d_post["limits"]["unit_price_copper"] == 51
    assert d_post["limits"]["listing_hours"] == 24
    assert d_post["limits"]["maximum_deposit_copper"] == 50
    assert d_post["limits"]["remaining_deposit_cap_copper"] == 50
    assert d_post["limits"]["pending_proceeds_spendable"] is False
    assert d_post["post_observe_argv"] == [
        "./wowq", "post-observe", "--claim-id", claim_id, "--ticket", CRAFT_KEY,
        "--quantity", "50", "--unit-price", "51", "--hours", "24", "--after", str(NOW + 25),
        "--wallet-before", "500000", "--deposit-cap", "50",
    ]
    live_cfg = {**cfg, "executor_live_bags_enabled": True, "executor_live_ledger_enabled": True,
                "executor_live_owned_enabled": True, "executor_live_auction_journal_enabled": True}
    live_post = next_decision(db, live_cfg, NOW + 25, station="auction_house", canaries={"craft_claim": True})
    assert live_post["post_observe_argv"] == [*d_post["post_observe_argv"], "--collect-live"]
    in_queue = next_decision(
        db, live_cfg, NOW + 25, station="auction_house", canaries={"craft_claim": True},
        in_flight={"queue_status": "crafting"},
    )
    assert in_queue["action"] == "post_claim_output"
    assert in_queue["limits"]["quantity"] == 50
    assert "checkpoint_watch_argv" not in in_queue["limits"]
    assert "--collect-live" not in in_queue["post_observe_argv"]
    assert in_queue["limits"]["travel_authorized"] is False
    assert in_queue["limits"]["start_new_craft_authorized"] is False

    sessions = tmp_path / "sessions"
    session = sessions / "current"
    session.mkdir(parents=True)
    (sessions / "current-executor-session.json").write_text(json.dumps({"session": str(session)}))
    (session / "EXECUTOR_STATE.json").write_text(json.dumps({
        "station": "auction_house", "verified_station": "auction_house", "queue_status": "crafting",
    }))
    (session / "manual-queue.json").write_text("{}")
    with monkeypatch.context() as patch:
        patch.setattr(executor_handoff, "SESSIONS", sessions)
        patch.setattr(craft_watch.time, "time", lambda: NOW + 25)
        checkpoint = {
            "status": "checkpoint_observed", "claim_id": claim_id, "ticket": CRAFT_KEY,
            "item": KITS, "bag_units": 50, "observed_at": NOW + 20,
        }
        assert craft_watch._checkpoint_posting_step(db, cfg, sessions, checkpoint, NOW + 35) == in_queue

    # 5. All 50 units posted (recorded deposit + post-claim bags=0), but wallet predates claim -> refresh_wallet.
    with db:
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("dep-1", NOW + 26, cfg["character"], "deposit", KITS, 50, 50, 0, "recorded",
             json.dumps({"market": "f"})),
        )
    _update_account_and_capture(
        db, cfg, bags={}, bags_at=NOW + 30, wallet_cash=499_950, wallet_at=NOW - 5,
        auctions={1: {1: KITS, 2: 50, 3: 51, 4: "active", 5: NOW + 86400, 6: 777001, 7: 50, 8: False}},
        auctions_at=NOW + 30,
    )
    d_need_wallet = next_decision(db, cfg, NOW + 35, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_need_wallet)
    assert d_need_wallet["status"] == "ready"
    assert d_need_wallet["action"] == "refresh_wallet"
    assert d_need_wallet["reason_code"] == "release_requires_post_claim_wallet"

    # 6. Post-claim wallet & bags both verified -> ready to release_claim!
    _update_account_and_capture(
        db, cfg, bags={}, bags_at=NOW + 30, wallet_cash=499_950, wallet_at=NOW + 32,
        auctions={1: {1: KITS, 2: 50, 3: 51, 4: "active", 5: NOW + 86400, 6: 777001, 7: 50, 8: False}},
        auctions_at=NOW + 30,
    )
    d_rel = next_decision(db, cfg, NOW + 35, station="mailbox", canaries={"craft_claim": True})
    _assert_stable_event(d_rel)
    assert d_rel["status"] == "ready"
    assert d_rel["action"] == "release_claim"
    assert d_rel["reason_code"] == "claim_ready_to_release"
    assert d_rel["command_argv"] == [
        "./wowq", "craft-release", "--claim-id", claim_id, "--receipt", "--station", "mailbox",
    ]

    def after_release(argv, **kwargs):
        assert argv[-4:] == ["next-decision", "--station", "mailbox", "--include-legacy"]
        with cli_main.sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as observed:
            row = observed.execute("SELECT released_at FROM craft_execution_claims WHERE id=?", (claim_id,)).fetchone()
        assert row == (NOW + 35,)
        return json.dumps({"action": "post_stock", "status": "ready", "station_target": "auction_house"})

    monkeypatch.setattr(cli_main, "config", lambda _path: cfg)
    monkeypatch.setattr(cli_main, "connect", lambda: connect(database))
    monkeypatch.setattr(cli_main.time, "time", lambda: NOW + 35)
    monkeypatch.setattr(cli_main.subprocess, "check_output", after_release)
    monkeypatch.setattr(sys, "argv", d_rel["command_argv"])
    cli_main.main()
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == "RELEASED"
    assert receipt["next_step"]["action"] == "post_stock"
    assert receipt["recheck_argv"] == ["./wowq", "next-decision", "--station", "mailbox"]
    db.close()


def test_craft_claim_partial_materials_mail_and_partial_fill_never_rebuys(tmp_path, monkeypatch):
    db = connect(tmp_path / "research.sqlite3")
    cfg = config()
    # Start with 20 wood in bags (need 30 more bought from AH for 5 batches).
    _seed_craft_opening(db, cfg, bag_wood=20, bag_kits=0, wallet_cash=500_000, kit_ask=50, target=45)
    claimed = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW)
    assert claimed["status"] == "CLAIMED"

    # 1. Partial materials verified in bags (20 wood -> 2 of 5 batches ready) -> craft only 2 batches!
    _update_account_and_capture(db, cfg, bags={WOOD: 20}, bags_at=NOW + 10, wallet_at=NOW + 10)
    d_partial = next_decision(db, cfg, NOW + 15, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_partial)
    assert d_partial["status"] == "ready"
    assert d_partial["action"] == "craft_claim_order"
    assert d_partial["reason_code"] == "claim_craft_ready_partial"
    assert d_partial["limits"]["authorized_batches_now"] == 2
    assert d_partial["limits"]["partial_materials"] is True
    assert d_partial["limits"]["extra_purchase_authorized"] is False

    # The completed owned-input lot can post before an inbox visit when no paid delivery is outstanding.
    _update_account_and_capture(db, cfg, bags={KITS: 20}, bags_at=NOW + 16, wallet_at=NOW + 16)
    d_post_before_mail = next_decision(db, cfg, NOW + 17, station="auction_house", canaries={"craft_claim": True})
    assert d_post_before_mail["action"] == "post_claim_output"
    assert d_post_before_mail["limits"]["quantity"] == 20
    assert d_post_before_mail["limits"]["extra_purchase_authorized"] is False

    # 2. Craft those 2 batches (20 kits in bags, 0 wood left), 30 wood sitting in post-claim mail!
    _update_account_and_capture(
        db, cfg, bags={KITS: 20}, bags_at=NOW + 20,
        mail={WOOD: 30}, mail_at=NOW + 20, mail_complete=True, wallet_at=NOW + 20,
    )
    d_mail = next_decision(db, cfg, NOW + 25, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_mail)
    assert d_mail["status"] == "ready"
    assert d_mail["action"] == "collect_claim_materials_mail"
    assert d_mail["reason_code"] == "purchased_inputs_in_mailbox"
    assert d_mail["station_target"] == "mailbox"
    assert d_mail["limits"]["items_in_mail"] == {WOOD: 30}
    assert d_mail["limits"]["extra_purchase_authorized"] is False

    # 3. Partial fill: a buy of only 10 wood occurred at NOW+12, complete mailbox already checked at NOW+25 with 0 wood,
    #    and bags still short (30 wood missing), while 20 verified unlisted claim-output kits sit in bags.
    #    Those 20 kits are reliably attributable and pass claim posting checks -> post them without extra purchases!
    with db:
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("buy-partial", NOW + 12, cfg["character"], "buy", WOOD, 10, 200, 0, "recorded",
             json.dumps({"market": "f"})),
        )
        db.execute(
            "INSERT INTO items (item,name,stack) VALUES (?,?,?) ON CONFLICT(item) DO UPDATE SET stack=excluded.stack",
            (WOOD, "Simple Wood", 20),
        )
        capture = saved(db, "capture")
        short_name, realm = cfg["character"].split("-", 1)
        capture["mailboxes"][short_name].update(
            character=short_name, realm=realm, loaded=1, total=1,
            buyerLetters={"1": {"index": 1, "attachments": {
                "1": {"slot": 1, "item": WOOD, "quantity": 20},
                "2": {"slot": 2, "item": WOOD, "quantity": 10},
            }}},
        )
        db.execute("UPDATE personal SET payload=? WHERE source='capture'", (json.dumps(capture),))
    d_pickup = next_decision(
        db, cfg, NOW + 25, station="mailbox", canaries={"craft_claim": True},
        ordinary_free_slots=2,
    )
    assert d_pickup["action"] == "collect_claim_materials_mail"
    assert d_pickup["limits"]["pickup_tranche"]["pickup_caps"] == {WOOD: 10}
    assert d_pickup["limits"]["pickup_tranche"]["ordinary_slots_reserved_for_output"] == 1
    attachment_plan = d_pickup["limits"]["pickup_tranche"]["attachment_plan"]
    assert attachment_plan["letters"] == [{"inbox_index_hint": 1, "attachments": [
        {"slot_hint": 2, "item": WOOD, "quantity": 10},
    ]}]
    assert attachment_plan["mail_observed_at"] == NOW + 20
    assert d_pickup["limits"]["extra_purchase_authorized"] is False
    live_cfg = {**cfg, "executor_live_bags_enabled": True, "executor_live_ledger_enabled": True,
                "executor_live_mail_enabled": True}
    live_bags = {
        "at": NOW + 24, "counts": {KITS: 20}, "capacity": {"ordinaryFreeSlots": 2},
        "wallet": {"amount": d_pickup["evidence"]["spendable_cash_copper"]},
    }
    monkeypatch.setattr("wowquant.live_inventory.await_bag_checkpoint", lambda *_args, **_kwargs: live_bags)
    live_pickup = next_decision(db, live_cfg, NOW + 25, station="mailbox", canaries={"craft_claim": True})
    assert live_pickup["action"] == "collect_claim_materials_mail"
    assert live_pickup["before_mail_pickup_argv"][-2:] == ["--mail-item-cap", f"{WOOD},10"]
    for change in ({"at": NOW - 8}, {"counts": {KITS: 19}}, {"wallet": {"amount": 1}}):
        monkeypatch.setattr("wowquant.live_inventory.await_bag_checkpoint",
                            lambda *_args, **_kwargs: {**live_bags, **change})
        unmatched = next_decision(db, live_cfg, NOW + 25, station="mailbox", canaries={"craft_claim": True})
        assert unmatched["action"] == "inspect_mailbox"
        assert "before_mail_pickup_argv" not in unmatched
    _update_account_and_capture(
        db, cfg, bags={KITS: 20}, bags_at=NOW + 25,
        mail={}, mail_at=NOW + 25, mail_complete=True, wallet_at=NOW + 25,
    )
    d_post_partial = next_decision(db, cfg, NOW + 30, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_post_partial)
    assert d_post_partial["status"] == "ready"
    assert d_post_partial["action"] == "post_claim_output"
    assert d_post_partial["reason_code"] == "claim_output_ready_to_post"
    assert d_post_partial["station_target"] == "auction_house"
    assert d_post_partial["limits"]["quantity"] == 20
    assert d_post_partial["limits"]["unit_price_copper"] == 49
    assert d_post_partial["limits"]["maximum_deposit_copper"] == 20
    assert d_post_partial["limits"]["extra_purchase_authorized"] is False
    assert d_post_partial["limits"]["pending_proceeds_spendable"] is False

    # 4. Once those 20 kits are posted (0 unlisted output left in bags, 30 wood still missing) ->
    #    FAIL CLOSED with partial hold, never authorize an extra purchase or automatic release!
    with db:
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("dep-partial-20", NOW + 31, cfg["character"], "deposit", KITS, 20, 20, 0, "recorded",
             json.dumps({"market": "f"})),
        )
    _update_account_and_capture(
        db, cfg, bags={}, bags_at=NOW + 32,
        mail={}, mail_at=NOW + 25, mail_complete=True,
        wallet_cash=499_980, wallet_at=NOW + 32, wallet_rev=12,
        auctions={1: {1: KITS, 2: 20, 3: 49, 4: "active", 5: NOW + 86400, 6: 777020, 7: 20, 8: False}},
        auctions_at=NOW + 32, same_wallet_on_mail=False,
    )
    d_short = next_decision(db, cfg, NOW + 35, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_short)
    assert d_short["status"] == "exception"
    assert d_short["action"] == "halt_partial_fill_shortage"
    assert d_short["reason_code"] == "partial_fill_shortage_no_extra_purchase"
    assert d_short["command_argv"] is None
    assert d_short["limits"]["extra_purchase_authorized"] is False
    assert d_short["limits"]["recorded_bought_by_item"] == {WOOD: 10}
    db.close()


def test_craft_claim_mixed_ownership_ambiguity_and_receipt_caps_fail_closed(tmp_path):
    db = connect(tmp_path / "research.sqlite3")
    cfg = config()
    # Seed bags with 10 pre-claim kits, then claim with baseline_bag=10 and owned_output_units=10 vs mixed!
    _seed_craft_opening(db, cfg, bag_wood=50, bag_kits=10, wallet_cash=500_000, kit_ask=50, target=45)
    claimed = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW)
    assert claimed["status"] == "CLAIMED"
    claim_id = claimed["claim_id"]

    # Simulate mixed ownership: baseline_bag_output_units (15) > owned_output_units (10).
    with db:
        db.execute(
            "UPDATE craft_execution_claim_orders SET baseline_bag_output_units=15 WHERE claim_id=?",
            (claim_id,),
        )
    _update_account_and_capture(db, cfg, bags={KITS: 55}, bags_at=NOW + 10, wallet_at=NOW + 10)
    d_mixed = next_decision(db, cfg, NOW + 15, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_mixed)
    assert d_mixed["status"] == "exception"
    assert d_mixed["reason_code"] == "mixed_ownership_stock"

    # Restore clean baseline (10 == 10) and inject unrecorded post-claim listing -> ambiguity exception!
    with db:
        db.execute(
            "UPDATE craft_execution_claim_orders SET baseline_bag_output_units=10 WHERE claim_id=?",
            (claim_id,),
        )
    _update_account_and_capture(
        db, cfg, bags={KITS: 10}, bags_at=NOW + 20, wallet_at=NOW + 20,
        auctions={1: {1: KITS, 2: 40, 3: 49, 4: "active", 5: NOW + 86400, 6: 888001, 7: 40, 8: False}},
        auctions_at=NOW + 20,
    )
    # Add created_signal + unrecorded listing -> craft_execution sees posted=40 from auction snap,
    # now add a wallet drift via passive feed OR unmatched deposit excess to trigger ambiguous!
    with db:
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("dep-small", NOW + 12, cfg["character"], "deposit", KITS, 10, 10, 0, "recorded",
             json.dumps({"market": "f"})),
        )
    d_ambig = next_decision(db, cfg, NOW + 25, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_ambig)
    assert d_ambig["status"] == "exception"
    assert d_ambig["action"] == "reconcile_claim_ambiguity"
    assert d_ambig["reason_code"] == "missing_posting_receipt_or_deposit"

    # Also prove passive CharacterFeed with stale SavedVariables bags does NOT authorize release_claim!
    with db:
        db.execute("DELETE FROM ledger WHERE id='dep-small'")
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("dep-full", NOW + 12, cfg["character"], "deposit", KITS, 50, 50, 0, "recorded",
             json.dumps({"market": "f"})),
        )
    # SavedVariables bags predate claim; passive feed has 0 kits after claim.
    _update_account_and_capture(
        db, cfg, bags={KITS: 10}, bags_at=NOW - 10, wallet_cash=499_950, wallet_at=NOW + 20,
        auctions={1: {1: KITS, 2: 50, 3: 49, 4: "active", 5: NOW + 86400, 6: 888001, 7: 50, 8: False}},
        auctions_at=NOW + 18,
    )
    char_name, _, realm = cfg["character"].partition("-")
    passive_file = tmp_path / "character-state.json"
    passive_file.write_text(json.dumps({
        "bags": f"WQ1|{char_name}|{realm}|{cfg['house']}|bags|{NOW + 20}|499950|",
    }))
    cfg_passive = {**cfg, "passive_character_state_path": str(passive_file)}
    d_passive = next_decision(db, cfg_passive, NOW + 25, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_passive)
    assert d_passive["status"] == "ready"
    assert d_passive["action"] == "refresh_bags"
    assert d_passive["reason_code"] == "release_requires_post_claim_bags"

    passive_file.write_text(json.dumps({
        "bags": f"WQ1|{char_name}|{realm}|{cfg['house']}|bags|{NOW + 21}|499949|",
    }))
    d_wallet = next_decision(
        db, cfg_passive, NOW + 25, station="auction_house", canaries={"craft_claim": True},
        in_flight={"queue_status": "crafting"},
    )
    assert d_wallet["status"] == "wait"
    assert d_wallet["action"] == "capture_claim_checkpoint_after_queue"
    assert d_wallet["ids"]["claim_id"] == claim_id
    assert d_wallet["command_argv"] is None
    assert d_wallet["game_command"] is None
    assert d_wallet["after_queue_idle"] == {
        "requires_native_queue_idle": True,
        "game_command": "/run ForeverProfiteer.Inventory:ReadBags()",
        "save_game_command": "/reload",
        "command_argv": ["./wowq", "collect", "--receipt", "--station", "auction_house"],
    }
    assert all(not d_wallet["limits"][key] for key in (
        "trading_authorized", "travel_authorized", "start_new_craft_authorized",
    ))

    live_flags = dict.fromkeys(("executor_live_bags_enabled", "executor_live_ledger_enabled",
                               "executor_live_owned_enabled", "executor_live_auction_journal_enabled"), True)
    live = legacy_scheduler.next_task(
        db, {**cfg_passive, **live_flags}, NOW + 25, station="auction_house",
        include_compact=True, canaries={"craft_claim": True}, in_flight={"queue_status": "crafting"},
    )
    assert live["compact_decision"]["after_queue_idle"]["game_command"] == "/wqcheckpoint"
    assert "--live-ledger-after" in live["compact_decision"]["after_queue_idle"]["command_argv"]
    assert any("compact_decision.after_queue_idle" in check for check in live["task"]["checks"])
    assert not any("reload" in check.lower() or "save" in check.lower() for check in live["task"]["checks"])

    with db:
        db.execute("DELETE FROM depth WHERE item=?", (KITS,))
    stale_output = next_decision(
        db, cfg_passive, NOW + 25, station="auction_house", canaries={"craft_claim": True},
        in_flight={"queue_status": "crafting"},
    )
    assert stale_output["reason_code"] == d_wallet["reason_code"]
    assert stale_output["after_queue_idle"] == {
        **d_wallet["after_queue_idle"],
        "quote_game_command": f"/wqscan {KITS}",
        "requires_completed_scan": False,
    }
    assert stale_output["limits"]["items"][0]["item"] == KITS
    assert all(not stale_output["limits"][key] for key in (
        "trading_authorized", "travel_authorized", "start_new_craft_authorized",
    ))

    combined_cfg = {**cfg_passive, **live_flags, "executor_live_quote_enabled": True}
    combined = next_decision(
        db, combined_cfg, NOW + 25, station="auction_house", canaries={"craft_claim": True},
        in_flight={"queue_status": "crafting", "claim_quote_checkpoint": {
            "claim_id": claim_id, "ticket": CRAFT_KEY, "observed_cutoff": NOW + 26,
        }},
    )
    assert combined["reason_code"] == "claim_output_quote_recheck_due"
    after_idle = combined["after_queue_idle"]
    assert after_idle["quote_game_command"] == f"/wqscan {KITS}"
    assert after_idle["game_command"] == "/wqcheckpoint"
    assert after_idle["capture_transport"] == "passive_character_feed"
    assert "live collect command" in combined["reason"]
    assert "record_idle_and_collect_argv" in after_idle["checks"][1]
    assert after_idle["record_idle_and_collect_argv"] == [
        *after_idle["command_argv"], "--record-native-idle-at", "VERIFIED_IDLE_EPOCH",
    ]
    assert "recheck_argv" in after_idle["checks"][2]
    assert after_idle["requires_native_queue_idle"] is True
    assert after_idle["requires_completed_scan"] is False
    assert "--live-ledger-after" in after_idle["command_argv"]
    assert "--live-scan-after" in after_idle["command_argv"]
    assert "save_game_command" not in after_idle
    assert combined["limits"]["trading_authorized"] is False

    idle_step = next_decision(
        db, combined_cfg, NOW + 25, station="auction_house", canaries={"craft_claim": True},
        include_legacy=True,
        in_flight={"native_idle_checkpoint": {"claim_id": claim_id, "observed_at": NOW + 24}},
    )
    assert idle_step["reason_code"] == "wallet_drift_unreconciled"
    assert idle_step["game_command"] == "/wqcheckpoint"
    assert idle_step["limits"]["capture_only"] is True
    assert idle_step["limits"]["trading_authorized"] is False
    assert idle_step["command_argv"] == [
        "./wowq", "collect", "--receipt", "--station", "auction_house",
        "--native-idle-claim", claim_id, "--live-bags-after", str(NOW + 24), "--live-ledger-after", str(NOW + 24),
    ]
    assert idle_step["legacy"]["task"]["checks"] == [
        "Follow compact_decision to refresh My Auctions and collect the live checkpoint.",
    ]

    # Also test unpersisted legacy claim and quest-protected claim fail closed!
    with db:
        db.execute("DELETE FROM craft_execution_claim_orders WHERE claim_id=?", (claim_id,))
    d_unpersisted = next_decision(db, cfg, NOW + 25, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_unpersisted)
    assert d_unpersisted["status"] == "exception"
    assert d_unpersisted["action"] == "manual_reconcile_legacy_claim"
    assert d_unpersisted["reason_code"] == "unpersisted_claim_baseline"
    assert d_unpersisted["unsupported_branch"] == "unpersisted_legacy_claim"

    cfg_protected = {**cfg, "restedxp_fallback_items": [*cfg.get("restedxp_fallback_items", []), KITS]}
    d_prot = next_decision(db, cfg_protected, NOW + 25, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_prot)
    assert d_prot["status"] == "exception"
    assert d_prot["action"] == "halt_protected_stock"
    assert d_prot["reason_code"] == "claim_uses_protected_item"
    db.close()


def test_craft_claim_deposit_never_spends_pending_proceeds(tmp_path):
    db = connect(tmp_path / "research.sqlite3")
    cfg = config()
    _seed_craft_opening(db, cfg, bag_wood=50, bag_kits=0, wallet_cash=500_000, kit_ask=50, target=45)
    claimed = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW)
    assert claimed["status"] == "CLAIMED"

    # All 50 kits crafted in bags (deposit needed = 50c), spendable cash = 20c,
    # huge FUTURE pending sale (deliverable at NOW + 3000) -> NOT spendable, NOT yet collectible -> exception!
    _update_account_and_capture(
        db, cfg, bags={KITS: 50}, bags_at=NOW + 10, wallet_cash=20, wallet_at=NOW + 10,
        mail_at=NOW + 10, mail_complete=True, mail_money=0, ah_money=0,
        auctions={1: {1: STONES, 2: 10, 3: 500, 4: "sold", 5: NOW + 3000, 6: 9001, 7: 10, 8: False}},
        auctions_at=NOW + 5,
    )
    d_no_cash = next_decision(db, cfg, NOW + 15, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_no_cash)
    assert d_no_cash["status"] == "exception"
    assert d_no_cash["reason_code"] == "insufficient_spendable_cash_for_deposit"
    assert d_no_cash["limits"]["pending_proceeds_spendable"] is False
    assert d_no_cash["evidence"]["spendable_cash_copper"] == 20
    assert d_no_cash["evidence"]["pending_receivables_copper"] > 0

    # Now make mail money actually collectible in mailbox (ahMoney=100c) -> routes to mailbox, still never posting!
    _update_account_and_capture(
        db, cfg, bags={KITS: 50}, bags_at=NOW + 10, wallet_cash=20, wallet_at=NOW + 10,
        mail_at=NOW + 10, mail_complete=True, mail_money=100, ah_money=100,
    )
    d_mail = next_decision(db, cfg, NOW + 15, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_mail)
    assert d_mail["status"] == "ready"
    assert d_mail["action"] == "collect_mail_proceeds"
    assert d_mail["reason_code"] == "collect_proceeds_for_claim_deposit"
    assert d_mail["station_target"] == "mailbox"
    assert d_mail["limits"]["minimum_collect_copper"] == 30
    assert d_mail["limits"]["pending_proceeds_spendable"] is False
    db.close()


def test_checkout_single_claim_and_prepare_vendor(tmp_path):
    db = connect(tmp_path / "research.sqlite3")
    cfg = config()
    _seed_craft_opening(db, cfg, bag_wood=20, bag_kits=0, wallet_cash=500_000, kit_ask=50, target=45)

    d_claim = next_decision(db, cfg, NOW, station="mailbox", canaries={"checkout": True})
    _assert_stable_event(d_claim)
    assert d_claim["workflow"] == "checkout"
    assert d_claim["status"] == "ready"
    assert d_claim["action"] == "claim_craft"
    assert d_claim["reason_code"] == "craft_ticket_ready_to_claim"
    assert d_claim["station_target"] == "auction_house"
    assert d_claim["navigate_argv"] == ["./wowq", "navigate", "mailbox", "auction_house"]
    assert d_claim["command_argv"][:2] == ["./wowq", "craft-claim"]
    assert d_claim["limits"]["pending_proceeds_spendable"] is False

    # Vendor craft without merchant window open -> open_merchant_window.
    _seed_craft_opening(db, cfg, bag_wood=0, bag_kits=0, wallet_cash=500_000, kit_ask=50, target=45, vendor_wood=True)
    d_prep = next_decision(db, cfg, NOW, station="unknown", canaries={"checkout": True})
    _assert_stable_event(d_prep)
    assert d_prep["workflow"] == "checkout"
    assert d_prep["status"] == "ready"
    assert d_prep["action"] == "open_merchant_window"
    assert d_prep["reason_code"] == "merchant_window_required_before_claim"
    assert d_prep["ids"]["merchant"] == "Thurman Mullby"
    assert d_prep["navigate_argv"] is None

    departure = next_decision(db, cfg, NOW, station="auction_house", canaries={"checkout": True})
    assert departure["action"] == "open_merchant_window"
    assert departure["station_target"] == "mailbox"
    assert departure["navigate_argv"] == ["./wowq", "navigate", "auction_house", "mailbox", "--merchant-staging"]
    assert departure["on_completed_arrival_argv"] == ["./wowq", "next-decision", "--station", "mailbox"]

    approach = next_decision(db, cfg, NOW, station="mailbox", canaries={"checkout": True})
    assert approach["action"] == "open_merchant_window"
    assert approach["station_target"] == "thurman_mullby"
    assert approach["navigate_argv"] == ["./wowq", "navigate", "mailbox", "thurman_mullby"]
    assert approach["command_argv"] == ["./wowq", "next-decision", "--station", "unknown",
                                        "--vendor-at", "Thurman Mullby"]
    assert approach["on_verified_merchant_argv"] == [
        "./wowq", "collect", "--receipt", "--station", "unknown", "--vendor-at", "Thurman Mullby",
    ]
    db.close()


def test_posting_owned_stock_and_cancel_listing(tmp_path):
    db = connect(tmp_path / "research.sqlite3")
    cfg = config()
    save_account(db, cfg)
    save_book(db, cfg, KITS)
    save_report(db, cfg, reviews=[owned_kit_review(kit_post())])

    d_post = next_decision(db, cfg, NOW, station="mailbox", canaries={"posting": True})
    _assert_stable_event(d_post)
    assert d_post["workflow"] == "posting"
    assert d_post["status"] == "ready"
    assert d_post["action"] == "post_stock"
    assert d_post["reason_code"] == "owned_stock_ready_to_post"
    assert d_post["navigate_argv"] == ["./wowq", "navigate", "mailbox", "auction_house"]
    assert d_post["ids"]["action_id"] == "kit-post"
    assert d_post["limits"]["quantity"] == 170
    assert d_post["limits"]["target_copper"] == 49
    assert d_post["limits"]["listing_hours"] == 2
    assert d_post["limits"]["maximum_deposit_copper"] == 170
    assert "post_observe_argv" not in d_post
    ready_post = next_decision(db, cfg, NOW, station="auction_house", canaries={"posting": True})
    assert ready_post["post_observe_argv"] == [
        "./wowq", "post-observe", "--item", str(KITS),
        "--quantity", "170", "--unit-price", "49", "--hours", "2",
        "--after", str(NOW), "--before", str(ready_post["recheck_by"]),
        "--wallet-before", str(ready_post["limits"]["spendable_cash_copper"]), "--deposit-cap", "170",
    ]
    live_cfg = {**cfg, "executor_live_bags_enabled": True, "executor_live_ledger_enabled": True,
                "executor_live_owned_enabled": True, "executor_live_auction_journal_enabled": True}
    live_post = next_decision(db, live_cfg, NOW, station="auction_house", canaries={"posting": True}, include_legacy=True)
    assert live_post["post_observe_argv"] == [*ready_post["post_observe_argv"], "--collect-live"]
    assert live_post["legacy"]["task"]["checks"][-1].endswith("post_observe_argv for its live receipt.")
    from_bank = next_decision(db, live_cfg, NOW, station="bank", canaries={"posting": True}, include_legacy=True)
    assert from_bank["action"] == "post_stock"
    assert from_bank["navigate_argv"] == ["./wowq", "navigate", "bank", "auction_house"]
    assert from_bank["on_completed_arrival_argv"] == ["./wowq", "next-decision", "--station", "auction_house"]
    assert "post_observe_argv" not in from_bank
    assert from_bank["legacy"]["task"]["checks"] == [
        "At verified Auction House arrival, run compact_decision.on_completed_arrival_argv before posting.",
    ]

    # Cancel-relist decision.
    save_book(db, cfg, STONES)
    cancel_review = {
        "item": STONES, "name": "Coarse Sharpening Stone", "quantity": 40,
        "location": "ah", "auction_id": AUCTION_ID, "owned_observed_at": NOW - 200,
        "book_observed_at": BOOK_AT, "status": "REVIEW",
        "recommended_action": {
            "action_id": "cancel-stone", "action": "cancel_relist", "quantity": 40,
            "target_copper": 115, "listing_hours": 2, "maximum_new_cash_copper": 40,
            "new_deposit_copper": 40, "paired_robust_gain_copper": 800,
        },
        "blockers": [],
    }
    _replace_report(db, cfg, reviews=[cancel_review])
    d_cancel = next_decision(db, cfg, NOW, station="auction_house", canaries={"posting": True})
    _assert_stable_event(d_cancel)
    assert d_cancel["workflow"] == "posting"
    assert d_cancel["status"] == "ready"
    assert d_cancel["action"] == "cancel_listing"
    assert d_cancel["reason_code"] == "listing_ready_to_cancel"
    assert d_cancel["ids"]["auction_id"] == AUCTION_ID
    assert d_cancel["limits"]["new_target_copper"] == 115
    assert d_cancel["game_command"] is None
    assert d_cancel["cancel_ui"] == {
        "panel": "My Auctions",
        "row_match": {"auction_id": AUCTION_ID, "item": STONES, "quantity": 40, "unit_price_copper": 129},
        "row_menu_action": "Cancel Auction",
        "confirmation_button": "Accept",
    }
    assert d_cancel["after_confirmed_cancel"] == {
        "save_game_command": "/reload",
        "command_argv": ["./wowq", "collect", "--receipt", "--station", "auction_house"],
    }
    live_cancel = next_decision(db, live_cfg, NOW, station="auction_house", canaries={"posting": True},
                                include_legacy=True)
    assert "--confirm-cancel" in live_cancel["after_confirmed_cancel"]["command_argv"]
    assert "after_confirmed_cancel for live confirmation" in live_cancel["legacy"]["task"]["checks"][-1]

    passive = tmp_path / "cancel-owned-feed.json"
    name, _, realm = cfg["character"].partition("-")
    passive_cfg = {**cfg, "passive_character_state_path": str(passive)}
    prefix = f"WQ1|{name}|{realm}|{cfg['house']}"

    def decide_with_live_rows(at, rows):
        body = ";".join(f"{item},{units},{status},{price},0,-,{auction_id}"
                        for auction_id, item, status, units, price in rows)
        passive.write_text(json.dumps({
            "bags": f"{prefix}|bags|{NOW}|313605|{KITS},170",
            "faction": f"{prefix}|faction|{at}|{body}",
        }))
        return next_decision(db, passive_cfg, NOW, station="auction_house", canaries={"posting": True})

    sold = (AUCTION_ID, STONES, 1, 40, 129)
    filled = decide_with_live_rows(NOW - 27, [sold])
    assert filled["action"] == "refresh_owned_auctions"
    assert filled["reason_code"] == "cancel_listing_changed_since_saved_capture"
    assert filled["ids"]["auction_id"] == AUCTION_ID
    assert filled["limits"]["active_quantity"] == 0
    assert filled["limits"]["sold_quantity"] == 40
    assert filled["limits"]["trading_authorized"] is False
    assert filled["limits"]["capture_only"] is True
    assert filled["save_game_command"] == "/reload"
    assert filled["command_argv"] == ["./wowq", "collect", "--receipt", "--station", "auction_house"]
    assert "cancel_ui" not in filled
    assert "after_confirmed_cancel" not in filled
    live_filled = next_decision(db, {**live_cfg, "passive_character_state_path": str(passive)},
                                NOW, station="auction_house", canaries={"posting": True}, include_legacy=True)
    assert live_filled["action"] == "refresh_owned_auctions"
    assert live_filled["legacy"]["task"]["checks"] == [
        "Refresh My Auctions and follow compact_decision to collect the live rows.",
    ]

    active = (AUCTION_ID, STONES, 0, 23, 129)
    part = decide_with_live_rows(NOW - 2, [active, (AUCTION_ID, STONES, 1, 17, 129)])
    assert part["action"] == "refresh_owned_auctions"
    assert part["limits"]["active_quantity"] == 23
    assert part["limits"]["sold_quantity"] == 17
    assert decide_with_live_rows(NOW - 3, [active])["action"] == "refresh_owned_auctions"
    for at, rows in (
        (NOW - 61, [sold]),
        (NOW - 3, [(AUCTION_ID + 1, STONES, 1, 40, 129)]),
        (NOW - 3, [(AUCTION_ID, STONES, 1, 40, 158)]),
        (NOW - 3, [(AUCTION_ID, STONES, 0, 40, 129)]),
    ):
        assert decide_with_live_rows(at, rows)["action"] == "cancel_listing"
    db.close()


def test_mailbox_collect_due_funding_shortfall_inspect_and_future_wait(tmp_path):
    db = connect(tmp_path / "research.sqlite3")
    cfg = config()

    # 1. General due auction mail before idle wait.
    save_account(db, cfg, mailbox_total=1, mail_cash=5384)
    save_book(db, cfg, KITS)
    save_book(db, cfg, STONES)
    _replace_report(db, cfg, reviews=[])
    d_due = next_decision(db, cfg, NOW, station="auction_house", canaries={"mailbox": True})
    _assert_stable_event(d_due)
    assert d_due["workflow"] == "mailbox"
    assert d_due["status"] == "ready"
    assert d_due["action"] == "collect_mail_proceeds"
    assert d_due["reason_code"] == "auction_mail_due"
    assert d_due["station_target"] == "mailbox"
    assert d_due["limits"]["estimated_collectible_copper"] == 5384
    assert d_due["limits"]["pending_proceeds_spendable"] is False
    live_cfg = {**cfg, "executor_live_bags_enabled": True, "executor_live_ledger_enabled": True,
                "executor_live_mail_enabled": True}
    live_due = next_decision(db, live_cfg, NOW, station="auction_house", canaries={"mailbox": True},
                             include_legacy=True)
    assert "--prepare-mail-pickup" in live_due["before_mail_pickup_argv"]
    assert live_due["legacy"]["task"]["checks"] == [
        "Open the complete inbox and run compact_decision.before_mail_pickup_argv before taking mail.",
        "Take only the prepared items or gold and run the receipt's after_mail_pickup_argv.",
    ]

    # 2. Funding shortfall unlocked by collectible mail.
    save_account(db, cfg, mailbox_total=1, wallet_cash=50, mail_cash=5384)
    _replace_report(db, cfg, reviews=[owned_kit_review(kit_post())])
    d_gap = next_decision(db, cfg, NOW, station="auction_house", canaries={"mailbox": True})
    _assert_stable_event(d_gap)
    assert d_gap["workflow"] == "mailbox"
    assert d_gap["status"] == "ready"
    assert d_gap["action"] == "collect_mail_proceeds"
    assert d_gap["reason_code"] == "collect_proceeds_for_funding_gap"
    assert d_gap["limits"]["minimum_collect_copper"] == 120
    assert d_gap["limits"]["pending_proceeds_spendable"] is False

    # 3. Unsynced receivables (cash newer than mailbox with pending sales) -> inspect_mailbox capture_only!
    save_account(db, cfg, mailbox_total=1, wallet_cash=313_605, mail_cash=5384)
    _update_account_and_capture(
        db, cfg, wallet_cash=315_000, wallet_at=NOW - 5, wallet_rev=99,
        mail_at=NOW - 65, mail_complete=True, mail_money=5384, ah_money=5384,
        same_wallet_on_mail=False,
    )
    _replace_report(db, cfg, reviews=[owned_kit_review(kit_post())])
    d_inspect = next_decision(db, cfg, NOW, station="auction_house", canaries={"mailbox": True})
    _assert_stable_event(d_inspect)
    assert d_inspect["workflow"] == "mailbox"
    assert d_inspect["status"] == "ready"
    assert d_inspect["action"] == "inspect_mailbox"
    assert d_inspect["reason_code"] == "reconcile_unsynced_receivables"
    assert d_inspect["limits"]["capture_only"] is True
    assert d_inspect["limits"]["collect_money"] is False
    assert d_inspect["limits"]["pending_proceeds_spendable"] is False
    live_inspect = next_decision(db, live_cfg, NOW, station="auction_house", canaries={"mailbox": True},
                                 include_legacy=True)
    assert "--live-mail-after" in live_inspect["command_argv"]
    assert live_inspect["legacy"]["task"]["checks"][-1] == "Leave attachments and gold in the inbox during this capture."

    # 4. Imminent future sale delivery -> wait_for_mail_delivery.
    save_account(db, cfg, mailbox_total=0, sale_delivery_at=NOW + 20, wallet_cash=313_605, mail_cash=0)
    _update_account_and_capture(
        db, cfg, wallet_cash=315_000, wallet_at=NOW - 5, wallet_rev=99,
        mail_at=NOW - 65, mail_complete=True, mail_money=0, ah_money=0,
        same_wallet_on_mail=False,
    )
    _replace_report(db, cfg, reviews=[owned_kit_review(kit_post())])
    d_wait = next_decision(db, cfg, NOW, station="auction_house", canaries={"mailbox": True})
    _assert_stable_event(d_wait)
    assert d_wait["workflow"] == "mailbox"
    assert d_wait["status"] == "wait"
    assert d_wait["action"] == "wait_for_mail_delivery"
    assert d_wait["reason_code"] == "wait_for_imminent_mail_delivery"
    assert d_wait["recheck_at"] == NOW + 20
    assert d_wait["limits"]["pending_proceeds_spendable"] is False
    db.close()


def test_handoff_preflight_and_in_flight_guards_never_bypassed(tmp_path):
    db = connect(tmp_path / "research.sqlite3")
    cfg = config()
    save_account(db, cfg)
    save_book(db, cfg, KITS)
    save_report(db, cfg, reviews=[owned_kit_review(kit_post())])

    # Handoff preflight overrides a ready post_stock even with ALL canaries enabled.
    preflight = {
        "kind": "reconcile_inventory",
        "station": "bank",
        "reason": "Post-handoff inventory needs bank.",
        "task_id": "owner_handoff_100_reconcile_inventory",
    }
    d_pre = next_decision(
        db, cfg, NOW, station="auction_house", handoff_task=preflight, canaries=ALL_CANARIES,
    )
    _assert_stable_event(d_pre)
    assert d_pre["workflow"] == "handoff"
    assert d_pre["status"] == "ready"
    assert d_pre["action"] == "handoff_reconcile_inventory"
    assert d_pre["reason_code"] == "handoff_preflight_required"
    assert d_pre["limits"]["preflight_required"] is True
    assert d_pre["limits"]["trading_authorized"] is False
    assert d_pre["station_target"] == "bank"

    # Owner control holds everything.
    owner = {"kind": "owner_control", "station": None, "reason": "The owner is playing."}
    d_owner = next_decision(
        db, cfg, NOW, station="auction_house", handoff_task=owner, canaries=ALL_CANARIES,
    )
    _assert_stable_event(d_owner)
    assert d_owner["status"] == "wait"
    assert d_owner["action"] == "hold_owner_control"
    assert d_owner["reason_code"] == "owner_control_active"

    # Known in-flight craft queue waits; unknown in-flight action fails closed as exception.
    d_busy = next_decision(
        db, cfg, NOW, station="auction_house", canaries=ALL_CANARIES,
        in_flight={"queue_status": "crafting"},
    )
    _assert_stable_event(d_busy)
    assert d_busy["status"] == "wait"
    assert d_busy["action"] == "wait_in_flight_action"
    assert d_busy["reason_code"] == "in_flight_action_active"

    d_unknown = next_decision(
        db, cfg, NOW, station="auction_house", canaries=ALL_CANARIES,
        in_flight={"unknown_action": "mystery_click"},
    )
    _assert_stable_event(d_unknown)
    assert d_unknown["status"] == "exception"
    assert d_unknown["action"] == "halt_unknown_in_flight"
    assert d_unknown["reason_code"] == "unknown_in_flight_action"

    # Corrupt EXECUTOR_STATE.json -> fail closed via session_in_flight_state().
    session = tmp_path / "sess"
    session.mkdir()
    (tmp_path / "current-executor-session.json").write_text(json.dumps({"session": str(session)}))
    (session / "EXECUTOR_STATE.json").write_text("{corrupt json")
    assert session_in_flight_state(tmp_path) == {"unknown_action": "unreadable_executor_state"}
    (session / "EXECUTOR_STATE.json").write_text(json.dumps({
        "native_trip_in_flight": {"trace": "navigation/current.jsonl"},
    }))
    in_flight = session_in_flight_state(tmp_path)
    route_wait = next_decision(db, cfg, NOW, station="auction_house", in_flight=in_flight)
    assert route_wait["command_argv"] == [
        "./wowq", "route-recovery", "--enable-route-pass", "--events",
        str(session / "navigation/current.jsonl"), "--wait-seconds", "60",
    ]
    assert route_wait["limits"]["trading_authorized"] is False
    for trace, action in [("navigation/current.jsonl", "wait_in_flight_action"),
                          ("../unbound.jsonl", "halt_unknown_in_flight")]:
        (session / "EXECUTOR_STATE.json").write_text(json.dumps({
            "queue_status": "navigation", "native_trip_in_flight": {"trace": trace},
        }))
        nav = next_decision(db, cfg, NOW, station="auction_house", in_flight=session_in_flight_state(tmp_path))
        assert nav["action"] == action
        assert nav["limits"]["trading_authorized"] is False
    (session / "EXECUTOR_STATE.json").write_text(json.dumps({
        "native_trip_in_flight": {"log": "navigation/current.jsonl", "handoff_dir": "navigation/current"},
    }))
    old_trip = session_in_flight_state(tmp_path)
    assert old_trip["route_wait_argv"] == [*route_wait["command_argv"], "--handoff-dir",
                                          str(session / "navigation/current")]
    assert "arrived_panel_checkpoint" not in old_trip
    db.close()


def test_running_queue_restores_only_its_bound_initial_checkpoint(tmp_path):
    session = tmp_path / "session"
    store = session / "receipts"
    store.mkdir(parents=True)
    (tmp_path / "current-executor-session.json").write_text(json.dumps({"session": str(session)}))
    status = session / "EXECUTOR_STATE.json"
    active = {
        "claim_id": "claim", "decision_key": "old-decision", "receipt": "receipts/start.json",
        "item": KITS, "recipe": 1229737, "native_queue_batches": 70, "quote_expires_at": NOW + 800,
    }
    state = {"station": "auction_house", "verified_station": "auction_house", "active_claim_id": "claim",
             "queue_status": "running", "active_queue": active}
    start = {
        "schema": "wowquant.executor_decision.v1", "status": "ready", "action": "craft_claim_order",
        "station": "auction_house", "decision_key": "old-decision", "as_of": NOW,
        "recheck_by": NOW + 800, "ids": {"claim_id": "claim", "ticket_key": CRAFT_KEY,
                                         "item": KITS, "recipe": "1229737"},
        "limits": {"native_queue_batches": 70, "checkpoint_watch_argv": [
            "./wowq", "craft-watch", "--queue-completion", str(WOOD), "442",
        ]},
    }
    receipt = {"schema": "wowquant.executor_collect.v1", "status": "collected", "next_step": start}
    (store / "start.json").write_text(json.dumps(receipt))
    (session / "outside.json").write_text(json.dumps(start))

    def running():
        status.write_text(json.dumps(state))
        return session_in_flight_state(tmp_path)

    assert running()["running_craft_checkpoint"] == {
        "claim_id": "claim", "ticket_key": CRAFT_KEY, "planned_at": NOW,
        "quote_expires_at": NOW + 800, "completion": (WOOD, 442),
    }
    for field, mismatched in (
        ("receipt", "outside.json"), ("decision_key", "another-decision"),
        ("quote_expires_at", NOW + 801), ("native_queue_batches", 71), ("status", "completed"),
    ):
        state["active_queue"] = {**active, field: mismatched}
        assert running() == {"queue_status": "running"}
    state["active_queue"] = {**active, "status": "claim_released_after_price_breach"}
    state["active_claim"] = "claim"
    current = {**active, "status": "running", "native_verified_at": NOW + 3,
               "quote_expires": NOW + 800, "raw_finish_target": 442}
    state["current_craft_queue"] = current
    assert running()["running_craft_checkpoint"]["completion"] == (WOOD, 442)
    for field, mismatched in (
        ("native_verified_at", None), ("native_verified_at", NOW - 1), ("native_verified_at", NOW + 800),
        ("quote_expires", NOW + 801), ("raw_finish_target", 441), ("claim_id", "other-claim"),
    ):
        state["current_craft_queue"] = {**current, field: mismatched}
        assert running() == {"queue_status": "running"}
    state["current_craft_queue"] = current
    state["queue_status"] = "idle"
    assert running() is None


@pytest.mark.parametrize("source,destination,error,route", [
    ("auction_house", "thurman_mullby", "live support advance observed_endpoint_outside_trajectory", "merchant"),
    ("auction_house", "mailbox", "lost local route continuity toward mailbox", "mailbox"),
    ("auction_house", "mailbox", "no locally connected forward direction", "mailbox"),
    ("auction_house", "mailbox", "settled support changed before forward publication", "mailbox"),
    ("auction_house", "mailbox", "no fresh authenticated capture", "mailbox"),
    ("mailbox", "auction_house", "no fresh authenticated capture", "auction_house"),
    ("mailbox", "auction_house", "no fresh authenticated stationary capture", "auction_house"),
    ("auction_house", "mailbox", "live support advance observed_endpoint_outside_trajectory", None),
])
@pytest.mark.parametrize("recorded_endpoints", [False, True])
def test_native_route_stop_returns_a_data_only_recovery_command(
    tmp_path, source, destination, error, route, recorded_endpoints,
):
    session = tmp_path / "session"
    navigation = session / "navigation"
    navigation.mkdir(parents=True)
    trace = navigation / "merchant.jsonl"
    proof = navigation / "prior-proof.json"
    stamp = NOW * 1000
    (tmp_path / "current-executor-session.json").write_text(json.dumps({"session": str(session)}))
    state_path = session / "EXECUTOR_STATE.json"
    endpoints = ({"from": source, "to": destination} if recorded_endpoints else
                 {"source": source, "destination": destination})
    state = {
        "queue_status": "navigation" if recorded_endpoints else "idle",
        "native_trip_in_flight": {**endpoints, "trace": "navigation/merchant.jsonl"},
    }
    state_path.write_text(json.dumps(state))
    events = [
        {"event": "station_route_started", "from": source, "to": destination,
         "started_at_epoch_ms": stamp - 100},
        {"event": "collision_roundtrip_shutdown_finished", "actuator_release_method": "terminal_receipt"},
        {"event": "qwen_ghost_supervisor_error",
         "error": f"Collision roundtrip: {error}"},
        {"event": "collision_roundtrip_attempt_finished", "outcome": "failed",
         "finished_at_epoch_ms": stamp, "collision_roundtrip_proof": str(proof)},
    ]
    trace.write_text("\n".join(map(json.dumps, events)))
    db = connect(tmp_path / "research.sqlite3")
    cfg = config()
    stop = next_decision(db, cfg, NOW, station="unknown", in_flight=session_in_flight_state(tmp_path))
    if route:
        assert stop["action"] == f"prepare_{route}_route_continuation"
        assert stop["reason_code"] == f"{route}_route_stopped_with_keys_released"
        assert stop["limits"] == {"travel_authorized": False, "trading_authorized": False}
        assert stop["command_argv"] == [
            "./.venv/bin/python", "-m", "wowquant.route_continuation",
            "--prior-trace", str(trace), "--prior-proof", str(proof), "--destination", destination,
            "--output-dir", str(navigation / f"merchant-continuation-{stamp}"),
        ]
    else:
        assert stop["action"] == "wait_in_flight_action"
    if recorded_endpoints:
        state["native_trip_in_flight"]["destination"] = "bank"
        state_path.write_text(json.dumps(state))
        conflict = next_decision(db, cfg, NOW, station="unknown", in_flight=session_in_flight_state(tmp_path))
        assert conflict["action"] == "wait_in_flight_action"
        del state["native_trip_in_flight"]["destination"]
        state_path.write_text(json.dumps(state))
    events[1]["actuator_release_method"] = "unknown"
    trace.write_text("\n".join(map(json.dumps, events)))
    unknown = next_decision(db, cfg, NOW, station="unknown", in_flight=session_in_flight_state(tmp_path))
    assert unknown["action"] == "wait_in_flight_action"
    db.close()


@pytest.mark.parametrize("source", ["auction_house_route_start", "mailbox_route_stop"])
def test_start_recovery_and_continuation_endpoint_stops_return_mailbox_route_continuation(tmp_path, source):
    session = tmp_path / "session"
    navigation = session / "navigation"
    navigation.mkdir(parents=True)
    trace = navigation / "ironbar-mail-recovery.jsonl"
    proof = navigation / "start-recovery-proof.json"
    stamp = NOW * 1000
    (tmp_path / "current-executor-session.json").write_text(json.dumps({"session": str(session)}))
    (session / "EXECUTOR_STATE.json").write_text(json.dumps({
        "queue_status": "idle",
        "native_trip_in_flight": {
            "source": source,
            "destination": "mailbox",
            "trace": "navigation/ironbar-mail-recovery.jsonl",
        },
    }))
    trace.write_text("\n".join(map(json.dumps, [
        {"event": "station_route_started", "from": source, "to": "mailbox",
         "started_at_epoch_ms": stamp - 100},
        {"event": "collision_roundtrip_shutdown_finished", "actuator_release_method": "terminal_receipt"},
        {"event": "qwen_ghost_supervisor_error",
         "error": "Collision roundtrip: live support advance observed_endpoint_outside_trajectory"},
        {"event": "collision_roundtrip_attempt_finished", "outcome": "failed",
         "finished_at_epoch_ms": stamp, "collision_roundtrip_proof": str(proof)},
    ])))
    db = connect(tmp_path / "research.sqlite3")
    stop = next_decision(db, config(), NOW, station="unknown", in_flight=session_in_flight_state(tmp_path))
    assert stop["action"] == "prepare_mailbox_route_continuation"
    assert stop["reason_code"] == "mailbox_route_stopped_with_keys_released"
    assert stop["limits"] == {"travel_authorized": False, "trading_authorized": False}
    assert stop["command_argv"] == [
        "./.venv/bin/python", "-m", "wowquant.route_continuation",
        "--prior-trace", str(trace), "--prior-proof", str(proof), "--destination", "mailbox",
        "--output-dir", str(navigation / f"ironbar-mail-recovery-continuation-{stamp}"),
    ]
    db.close()


def test_mailbox_to_auction_house_start_floor_refusal_returns_auction_house_route_continuation(tmp_path):
    session = tmp_path / "session"
    navigation = session / "navigation"
    navigation.mkdir(parents=True)
    trace = navigation / "task-4022.jsonl"
    proof = navigation / "mailbox-thurman-to-auction_house-proof.json"
    stamp = NOW * 1000
    (tmp_path / "current-executor-session.json").write_text(json.dumps({"session": str(session)}))
    (session / "EXECUTOR_STATE.json").write_text(json.dumps({
        "queue_status": "idle",
        "native_trip_in_flight": {
            "source": "mailbox",
            "destination": "auction_house",
            "trace": "navigation/task-4022.jsonl",
        },
    }))
    trace.write_text("\n".join(map(json.dumps, [
        {"event": "station_route_started", "from": "mailbox", "to": "auction_house",
         "started_at_epoch_ms": stamp - 100},
        {"event": "collision_roundtrip_shutdown_finished", "actuator_release_method": "terminal_receipt"},
        {"event": "qwen_ghost_supervisor_error",
         "error": "Collision roundtrip: start support is on a different floor"},
        {"event": "collision_roundtrip_attempt_finished", "outcome": "failed",
         "finished_at_epoch_ms": stamp, "collision_roundtrip_proof": str(proof)},
    ])))
    db = connect(tmp_path / "research.sqlite3")
    stop = next_decision(db, config(), NOW, station="unknown", in_flight=session_in_flight_state(tmp_path))
    assert stop["action"] == "prepare_auction_house_route_continuation"
    assert stop["reason_code"] == "auction_house_route_stopped_with_keys_released"
    assert stop["limits"] == {"travel_authorized": False, "trading_authorized": False}
    assert stop["command_argv"] == [
        "./.venv/bin/python", "-m", "wowquant.route_continuation",
        "--prior-trace", str(trace), "--prior-proof", str(proof), "--destination", "auction_house",
        "--output-dir", str(navigation / f"task-4022-continuation-{stamp}"),
    ]
    db.close()


def test_pre_actuation_start_refusal_returns_a_signed_route_preparation_step(tmp_path):
    session = tmp_path / "session"
    navigation = session / "navigation"
    navigation.mkdir(parents=True)
    trace = navigation / "trip.jsonl"
    (tmp_path / "current-executor-session.json").write_text(json.dumps({"session": str(session)}))
    (session / "EXECUTOR_STATE.json").write_text(json.dumps({
        "queue_status": "idle",
        "native_trip_in_flight": {"source": "mailbox", "destination": "auction_house", "trace": "navigation/trip.jsonl"},
    }))
    events = [
        {"event": "station_route_started", "from": "mailbox", "to": "auction_house",
         "started_at_epoch_ms": NOW * 1000 - 50},
        {"event": "station_route_error", "from": "mailbox", "to": "auction_house",
         "reason_code": "station_start_outside_cache", "actuation_started": False, "finished_at_epoch_ms": NOW * 1000},
    ]
    db = connect(tmp_path / "research.sqlite3")

    def decision():
        trace.write_text("\n".join(map(json.dumps, events)))
        return next_decision(db, config(), NOW, station="unknown", in_flight=session_in_flight_state(tmp_path))

    step = decision()
    assert step["action"] == "prepare_station_start_recovery"
    assert step["limits"] == {"travel_authorized": False, "trading_authorized": False}
    assert step["command_argv"] == [
        "./.venv/bin/python", "-m", "wowquant.route_continuation", "--start-refusal",
        "--prior-trace", str(trace), "--destination", "auction_house",
        "--output-dir", str(navigation / f"trip-start-recovery-{NOW * 1000}"),
    ]
    events[1]["actuation_started"] = True
    assert decision()["action"] == "wait_in_flight_action"
    db.close()


def test_idempotent_decision_key_across_time_and_mutation_sensitivity(tmp_path):
    db = connect(tmp_path / "research.sqlite3")
    cfg = config()
    save_account(db, cfg)
    save_book(db, cfg, KITS)
    save_report(db, cfg, reviews=[owned_kit_review(kit_post())])

    d1 = next_decision(db, cfg, NOW, station="auction_house", canaries={"posting": True})
    d2 = next_decision(db, cfg, NOW + 5, station="auction_house", canaries={"posting": True})
    d3 = next_decision(db, cfg, NOW + 10, station="auction_house", canaries={"posting": True})
    assert d1["decision_key"] == d2["decision_key"] == d3["decision_key"]

    # Changing station changes decision_key (travel vs execute).
    d_moved = next_decision(db, cfg, NOW + 10, station="mailbox", canaries={"posting": True})
    assert d_moved["decision_key"] != d1["decision_key"]

    # Changing wallet cash changes decision_key.
    save_account(db, cfg, wallet_cash=313_606)
    d_cash = next_decision(db, cfg, NOW + 10, station="auction_house", canaries={"posting": True})
    assert d_cash["decision_key"] != d1["decision_key"]
    db.close()


def test_cli_next_task_compatible_and_next_decision_subcommand(tmp_path, monkeypatch, capsys):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    db_path = data_dir / "research.sqlite3"
    db = connect(db_path)
    cfg = {**config(), "executor_decision_canaries": {"enabled": False}, "executor_quote_pass_enabled": False}
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(cfg))
    save_account(db, cfg)
    save_book(db, cfg, KITS)
    save_report(db, cfg, reviews=[owned_kit_review(kit_post())])
    db.close()

    monkeypatch.setattr(cli_main, "ROOT", tmp_path)
    monkeypatch.setattr(cli_main.time, "time", lambda: NOW)

    # 1. Legacy next-task without flags has NO compact_decision key.
    monkeypatch.setattr(sys, "argv", ["wowq", "--config", str(cfg_path), "next-task", "--station", "ah"])
    cli_main.main()
    out_legacy = json.loads(capsys.readouterr().out)
    assert out_legacy["schema"] == LEGACY_SCHEMA
    assert out_legacy["task"]["kind"] == "post_stock"
    assert "compact_decision" not in out_legacy

    # 2. Additive --compact --canary posting attaches compact_decision while preserving legacy fields.
    monkeypatch.setattr(
        sys, "argv",
        ["wowq", "--config", str(cfg_path), "next-task", "--station", "ah", "--compact", "--canary", "posting"],
    )
    cli_main.main()
    out_compact = json.loads(capsys.readouterr().out)
    assert out_compact["schema"] == LEGACY_SCHEMA
    assert out_compact["task"]["kind"] == "post_stock"
    assert out_compact["compact_decision"]["schema"] == DECISION_SCHEMA
    assert out_compact["compact_decision"]["status"] == "ready"
    assert out_compact["compact_decision"]["action"] == "post_stock"

    # 3. Versioned next-decision subcommand with --include-legacy and --in-flight.
    monkeypatch.setattr(
        sys, "argv",
        ["wowq", "--config", str(cfg_path), "next-decision", "--station", "ah", "--canary", "all", "--include-legacy"],
    )
    cli_main.main()
    out_v2 = json.loads(capsys.readouterr().out)
    _assert_stable_event(out_v2)
    assert out_v2["status"] == "ready"
    assert out_v2["action"] == "post_stock"
    assert out_v2["legacy"]["schema"] == LEGACY_SCHEMA

    with monkeypatch.context() as patch:
        patch.setattr(cli_main, "wait_for_decision_evidence", lambda *_: pytest.fail("A ready task must not wait"))
        patch.setattr(sys, "argv", ["wowq", "--config", str(cfg_path), "next-decision", "--station", "ah",
                                    "--canary", "posting", "--wait-seconds", "60"])
        cli_main.main()
        assert json.loads(capsys.readouterr().out)["action"] == "post_stock"

    monkeypatch.setattr(
        sys, "argv",
        ["wowq", "--config", str(cfg_path), "next-decision", "--station", "ah", "--canary", "all", "--in-flight", "click"],
    )
    cli_main.main()
    out_inf = json.loads(capsys.readouterr().out)
    _assert_stable_event(out_inf)
    assert out_inf["status"] == "exception"
    assert out_inf["reason_code"] == "unknown_in_flight_action"

    # A scheduler-requested report exposes the bounded receipt to legacy task consumers.
    cfg["executor_quote_pass_enabled"] = True
    cfg_path.write_text(json.dumps(cfg))
    with connect(db_path) as db:
        db.execute("DELETE FROM reports")
        save_account(db, cfg, mail_cash=0)
    monkeypatch.setattr(sys, "argv", ["wowq", "--config", str(cfg_path), "next-task", "--station", "ah"])
    cli_main.main()
    report = json.loads(capsys.readouterr().out)
    assert report["task"]["kind"] == "refresh_report"
    assert report["task"]["command_argv"] == [
        "./wowq", "--config", str(cfg_path), "report", "--receipt", "--station", "auction_house",
    ]


def test_wait_for_decision_evidence_wakes_on_change_or_deadline():
    elapsed = 0

    def sleep(seconds):
        nonlocal elapsed
        elapsed += seconds

    cli_main.wait_for_decision_evidence(lambda: elapsed >= 4, False, 60, clock=lambda: elapsed, sleep=sleep)
    assert elapsed == 4
    cli_main.wait_for_decision_evidence(lambda: False, False, 5, clock=lambda: elapsed, sleep=sleep)
    assert elapsed == 5


@pytest.mark.parametrize("mode", ["legacy", "ready", "quote", "timeout", "vendor", "vendor_busy"])
def test_collect_receipt_reuses_scheduler_after_the_capture_commit(tmp_path, monkeypatch, capsys, mode):
    data = tmp_path / "data"
    data.mkdir()
    database = data / "research.sqlite3"
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(config()))
    counts = {"personal_changed": 1}
    vendor_flags = ["--vendor-at", "Thurman Mullby"] if mode.startswith("vendor") else []
    station = "unknown" if vendor_flags else "auction_house"

    def collect_once(db, _cfg):
        with db:
            setmeta(db, "collected_capture", True)
        return counts

    def choose(argv, **kwargs):
        assert mode not in {"legacy", "vendor_busy"}
        expected = ["--config", str(cfg_path), "next-decision", "--station", station, *vendor_flags, "--include-legacy"]
        assert argv[-len(expected):] == expected
        assert kwargs["cwd"] == tmp_path
        with cli_main.sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as db:
            assert getmeta(db, "collected_capture") is True
        if mode == "timeout":
            raise cli_main.subprocess.TimeoutExpired(argv, timeout=15)
        result = {"status": "ready", "action": "post_claim_output", "legacy": {"task": {"kind": "continue_claim"}}}
        if mode == "vendor":
            result = {"status": "ready", "action": "claim_craft"}
        if mode == "quote":
            result.update(status="fallback", quote_pass={"handled": True, "action": "run_scan_pass"})
        return json.dumps(result)

    monkeypatch.setattr(cli_main, "ROOT", tmp_path)
    monkeypatch.setattr(cli_main, "connect", lambda: connect(database))
    monkeypatch.setattr(cli_main, "collect", collect_once)
    monkeypatch.setattr(cli_main.subprocess, "check_output", choose)
    if mode == "vendor_busy":
        monkeypatch.setattr(cli_main, "collect_checkpoint", lambda _: (None, False))
    argv = ["wowq", "--config", str(cfg_path), "collect"]
    if mode != "legacy":
        argv.extend(["--receipt", "--station", station, *vendor_flags])
    monkeypatch.setattr(sys, "argv", argv)
    cli_main.main()
    result = json.loads(capsys.readouterr().out)
    if mode == "legacy":
        assert result == counts
        return
    if mode == "vendor_busy":
        assert result["status"] == "collector_busy"
        assert result["next_step"] is None
        assert result["recheck_argv"] == ["./wowq", *argv[1:]]
        return
    assert result["counts"] == counts
    if mode == "timeout":
        assert result["status"] == "recheck_required"
        assert result["next_step"] is None
    else:
        assert result["status"] == "collected"
        expected_action = {"quote": "run_scan_pass", "vendor": "claim_craft"}.get(mode, "post_claim_output")
        assert result["next_step"]["action"] == expected_action
        assert "legacy" not in result["next_step"]
    assert result["recheck_argv"] == [
        "./wowq", "--config", str(cfg_path), "next-decision", "--station", station, *vendor_flags,
    ]


@pytest.mark.parametrize("outcome", ["cleared", "deadline", "new_hold"])
def test_cli_wait_coalesces_unrelated_commits_for_the_same_sale_hold(tmp_path, monkeypatch, capsys, outcome):
    data = tmp_path / "data"
    data.mkdir()
    database = data / "research.sqlite3"
    db = connect(database)
    with db:
        setmeta(db, "test_sale_reconciled", False)
    db.close()
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({**config(), "executor_quote_pass_enabled": False}))
    clock = [100.0]
    deadlines = []
    monkeypatch.setattr(cli_main.time, "monotonic", lambda: clock[0])

    def choose(db, _cfg, now, **_):
        if getmeta(db, "test_sale_reconciled"):
            return {"compact_decision": {"action": "refresh_books", "status": "ready"}}
        return {"compact_decision": {"action": "reconcile_claim_ambiguity", "status": "exception",
                                     "reason_code": "prior_sale_unattributed", "recheck_at": now + 60,
                                     "ids": {"claim_id": getmeta(db, "test_blocked_claim", "original")},
                                     "decision_key": str(getmeta(db, "test_market_revision", 0))}}

    def complete_wait(signature, original, deadline):
        assert signature() == original
        deadlines.append(deadline)
        if len(deadlines) == 2 and outcome == "deadline":
            clock[0] = deadline
            return
        clock[0] += 12
        writer = connect(database)
        with writer:
            if len(deadlines) == 1:
                setmeta(writer, "test_market_revision", 1)
            elif outcome == "cleared":
                setmeta(writer, "test_sale_reconciled", True)
            else:
                setmeta(writer, "test_blocked_claim", "new")
        writer.close()
        assert signature() != original

    monkeypatch.setattr(legacy_scheduler, "next_task", choose)
    monkeypatch.setattr(cli_main, "ROOT", tmp_path)
    monkeypatch.setattr(cli_main, "wait_for_decision_evidence", complete_wait)
    monkeypatch.setattr(sys, "argv", ["wowq", "--config", str(cfg_path), "next-decision", "--wait-seconds", "60"])
    cli_main.main()
    result = json.loads(capsys.readouterr().out)
    assert len(deadlines) == 2 and deadlines[0] == deadlines[1] <= 160
    if outcome == "cleared":
        assert result == {"action": "refresh_books", "status": "ready"}
    else:
        assert result["reason_code"] == "prior_sale_unattributed"
        assert result["ids"]["claim_id"] == ("new" if outcome == "new_hold" else "original")
    assert (clock[0] == deadlines[0]) is (outcome == "deadline")


def test_checkout_craft_batch_ready_decision(tmp_path):
    db = connect(tmp_path / "research.sqlite3")
    cfg = config()
    trade1, _ = _seed_craft_opening(
        db, cfg, bag_wood=0, bag_kits=0, wallet_cash=500_000, kit_ask=50, wood_ask=20, target=45,
    )
    second_item = STONES
    second_key = f"craft:{second_item}:2665"
    with db:
        db.execute(
            "INSERT OR REPLACE INTO items VALUES (?,?,?,?,?,?,?,?)",
            (second_item, "Coarse Sharpening Stone", 1, 10, 7, 0, 20, 0),
        )
        db.execute(
            "INSERT OR REPLACE INTO depth VALUES (?,?,?,?,?,?,?,?)",
            (f"book-{second_item}", BOOK_AT, BOOK_AT, cfg["house"], second_item, "commodity", 1,
             json.dumps({"ts": BOOK_AT, "tiers": {"1": {"price": 60, "qty": 200}}})),
        )
    trade2 = {
        "key": second_key,
        "strategy": "craft",
        "item": second_item,
        "name": "Coarse Sharpening Stone",
        "recipe": "2665",
        "batches": 2,
        "output": 10,
        "quantity": 20,
        "inputs": {WOOD: 5},
        "input_names": {WOOD: "Simple Wood"},
        "input_prices": {WOOD: 40},
        "cost": 200.0,
        "deposit": 10,
        "target": 55,
        "listing_hours": 24,
        "expected_pnl": 2000,
        "leave_one_ticket_out_robust_pnl": 1800,
        "robust_pnl": 1800,
        "operational_reserve": 0,
        "forecast": {},
    }
    opening = opening_stock_plan(db, cfg, [trade1, trade2], REPORT_TS, set(), [])
    contract = execution_contract(db, cfg, [trade1, trade2], opening, REPORT_TS, 500_000)
    _replace_report(
        db, cfg, contract=contract, plan=[trade1, trade2],
        balance={"cash": 500_000, "receivables": 0, "blocking_reasons": []},
    )

    d_batch = next_decision(db, cfg, NOW, station="mailbox", canaries={"checkout": True})
    _assert_stable_event(d_batch)
    assert d_batch["workflow"] == "checkout"
    assert d_batch["status"] == "ready"
    assert d_batch["action"] == "claim_craft_batch"
    assert d_batch["reason_code"] == "craft_batch_ready_to_claim"
    assert d_batch["station_target"] == "auction_house"
    assert d_batch["navigate_argv"] == ["./wowq", "navigate", "mailbox", "auction_house"]
    assert d_batch["command_argv"][:2] == ["./wowq", "craft-batch-claim"]
    assert set(d_batch["ids"]["ticket_keys"]) == {CRAFT_KEY, second_key}
    assert len(d_batch["ids"]["orders"]) == 2
    assert len(d_batch["limits"]["shopping_list"]) == 1
    assert d_batch["limits"]["shopping_list"][0]["quantity"] == 60
    assert d_batch["limits"]["pending_proceeds_spendable"] is False
    db.close()


def test_craft_claim_reconciled_receipt_updates_remaining_deposit_cap(tmp_path):
    db = connect(tmp_path / "research.sqlite3")
    cfg = config()
    _seed_craft_opening(
        db, cfg, bag_wood=50, bag_kits=0, wallet_cash=500_000,
        kit_ask=50, target=45, batches=5, output_per_batch=10, deposit_per_batch=10,
    )
    claimed = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW)
    assert claimed["status"] == "CLAIMED"
    claim_id = claimed["claim_id"]

    # Record an immutable corroborated posting receipt for 20 of 50 units (deposit=20c), leaving 30 units in bags.
    _update_account_and_capture(
        db, cfg, bags={KITS: 30}, bags_at=NOW + 25, wallet_cash=499_980, wallet_at=NOW + 25,
        auctions={1: {1: KITS, 2: 20, 3: 49, 4: "active", 5: NOW + 86400, 6: 666001, 7: 20, 8: False}},
        auctions_at=NOW + 20,
    )
    receipt_path = tmp_path / "post_receipt.json"
    receipt_path.write_text(json.dumps({
        "claim_id": claim_id,
        "item": KITS,
        "auction_id": 666001,
        "ts": NOW + 15,
        "quantity": 20,
        "unit_copper": 49,
        "listing_hours": 24,
        "deposit_copper": 20,
        "wallet_before": 500_000,
        "wallet_after": 499_980,
    }))
    rec = reconcile_craft_posting_receipt(
        db, cfg, claim_id, CRAFT_KEY, 666001, str(receipt_path), NOW + 26, note="test",
    )
    assert rec["status"] == "RECONCILED"

    # Now remaining 30 units in bags are ready to post with exact remaining deposit cap = 50 - 20 = 30c.
    d_rem = next_decision(db, cfg, NOW + 30, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_rem)
    assert d_rem["status"] == "ready"
    assert d_rem["action"] == "post_claim_output"
    assert d_rem["limits"]["quantity"] == 30
    assert d_rem["limits"]["maximum_deposit_copper"] == 30
    assert d_rem["limits"]["remaining_deposit_cap_copper"] == 30
    assert d_rem["limits"]["remaining_post_cap_units"] == 30

    # If a deposit cap breach occurs (remaining deposit cap too small for remaining units), fail closed!
    with db:
        db.execute(
            "UPDATE craft_execution_claim_posting_receipts SET deposit_copper=25, wallet_after_copper=499975 WHERE claim_id=?",
            (claim_id,),
        )
    # Keep wallet consistent with 25c debit so validate_craft_claim_posting_receipts passes and deposit-cap check fires.
    _update_account_and_capture(
        db, cfg, bags={KITS: 30}, bags_at=NOW + 25, wallet_cash=499_975, wallet_at=NOW + 25,
        auctions={1: {1: KITS, 2: 20, 3: 49, 4: "active", 5: NOW + 86400, 6: 666001, 7: 25, 8: False}},
        auctions_at=NOW + 20,
    )
    d_cap = next_decision(db, cfg, NOW + 30, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_cap)
    assert d_cap["status"] == "exception"
    assert d_cap["reason_code"] == "posting_deposit_cap_exceeded"
    assert d_cap["limits"]["required_deposit_copper"] == 30
    assert d_cap["limits"]["remaining_deposit_cap_copper"] == 25
    db.close()


def _seed_partial_two_input_claim(db, cfg, *, batches=65, deposit_per_batch=10, kit_ask=50, target=45):
    character = cfg["character"]
    short, _, realm = character.partition("-")
    account = {
        "inventory": {character: {
            "at": {"bags": OWNED_AT, "mail": OWNED_AT - 50},
            "places": {"bags": {KITS: 0, WOOD: 0, STONES: 0}, "mail": {}},
        }},
        "auctionsByChar": {character: {"f": {"at": NOW - 200, "rows": {}}}},
        "crafts": {str(KITS): {"1229737": {"prof": "Cooking"}}},
    }
    capture = {
        "wallets": {short: {
            "at": NOW - 16, "house": cfg["house"], "realm": realm,
            "amount": 500_000, "revision": 10,
        }},
        "mailboxes": {short: {
            "at": NOW - 65, "house": cfg["house"], "realm": realm,
            "total": 0, "loaded": 0, "complete": True, "money": 0, "ahMoney": 0,
            "wallet_cash": 500_000, "wallet_revision": 10,
        }},
    }
    with db:
        db.executemany(
            "INSERT OR REPLACE INTO personal VALUES (?,?,?,?)",
            [(key, NOW - 15, NOW - 15, json.dumps(body))
             for key, body in (("account", account), ("capture", capture))],
        )
        db.execute(
            "INSERT OR REPLACE INTO items VALUES (?,?,?,?,?,?,?,?)",
            (KITS, "First Aid Kit", 1, 10, 7, 0, 20, 0),
        )
        db.execute(
            "INSERT OR REPLACE INTO items VALUES (?,?,?,?,?,?,?,?)",
            (WOOD, "Linen Bandage", 1, 5, 7, 0, 20, 0),
        )
        db.execute(
            "INSERT OR REPLACE INTO items VALUES (?,?,?,?,?,?,?,?)",
            (STONES, "Refreshing Spring Water", 1, 5, 7, 0, 20, 0),
        )
        db.execute(
            "INSERT OR REPLACE INTO depth VALUES (?,?,?,?,?,?,?,?)",
            (f"book-{KITS}", BOOK_AT, BOOK_AT, cfg["house"], KITS, "commodity", 1,
             json.dumps({"ts": BOOK_AT, "tiers": {"1": {"price": kit_ask, "qty": 200}}})),
        )
        db.execute(
            "INSERT OR REPLACE INTO depth VALUES (?,?,?,?,?,?,?,?)",
            (f"book-{WOOD}", BOOK_AT, BOOK_AT, cfg["house"], WOOD, "commodity", 1,
             json.dumps({"ts": BOOK_AT, "tiers": {"1": {"price": 20, "qty": 500}}})),
        )
        db.execute(
            "INSERT OR REPLACE INTO depth VALUES (?,?,?,?,?,?,?,?)",
            (f"book-{STONES}", BOOK_AT, BOOK_AT, cfg["house"], STONES, "commodity", 1,
             json.dumps({"ts": BOOK_AT, "tiers": {"1": {"price": 15, "qty": 500}}})),
        )
    trade = {
        "key": CRAFT_KEY,
        "strategy": "craft",
        "item": KITS,
        "name": "First Aid Kit",
        "recipe": "1229737",
        "batches": batches,
        "output": 1,
        "quantity": batches,
        "inputs": {WOOD: 3, STONES: 1},
        "input_names": {WOOD: "Linen Bandage", STONES: "Refreshing Spring Water"},
        "input_prices": {WOOD: 40, STONES: 40},
        "cost": 160.0,
        "deposit": deposit_per_batch,
        "target": target,
        "listing_hours": 24,
        "expected_pnl": 5000,
        "leave_one_ticket_out_robust_pnl": 4000,
        "robust_pnl": 4000,
        "operational_reserve": 0,
        "forecast": {},
    }
    opening = opening_stock_plan(db, cfg, [trade], REPORT_TS, set(), [])
    contract = execution_contract(db, cfg, [trade], opening, REPORT_TS, 500_000)
    _replace_report(
        db, cfg, contract=contract, plan=[trade],
        balance={"cash": 500_000, "receivables": 0, "blocking_reasons": []},
    )
    claimed = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW)
    assert claimed["status"] == "CLAIMED"
    return claimed["claim_id"]


def test_craft_claim_partial_fill_posts_remaining_output_then_holds(tmp_path):
    """65 planned, 195 bandages + 11 waters filled, 11 crafted (7 posted + 4 left) -> post 4, then hold."""
    db = connect(tmp_path / "research.sqlite3")
    cfg = config()
    claim_id = _seed_partial_two_input_claim(db, cfg)

    # Partial purchase filled 195 bandages and 11 waters (54 waters unfilled); mail collected once at NOW+15.
    with db:
        db.executemany(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            [
                ("buy-wood", NOW + 10, cfg["character"], "buy", WOOD, 195, 3900, 0, "recorded",
                 json.dumps({"market": "f"})),
                ("buy-stones", NOW + 10, cfg["character"], "buy", STONES, 11, 165, 0, "recorded",
                 json.dumps({"market": "f"})),
            ],
        )
    _update_account_and_capture(
        db, cfg, bags={WOOD: 195, STONES: 11}, bags_at=NOW + 15,
        mail={}, mail_at=NOW + 15, mail_complete=True,
        wallet_cash=495_935, wallet_at=NOW + 15, wallet_rev=11,
    )
    d_craft = next_decision(db, cfg, NOW + 18, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_craft)
    assert d_craft["status"] == "ready"
    assert d_craft["action"] == "craft_claim_order"
    assert d_craft["reason_code"] == "claim_craft_ready_partial"
    assert d_craft["limits"]["authorized_batches_now"] == 11
    assert d_craft["limits"]["authorized_output_units_now"] == 11
    assert d_craft["limits"]["native_queue_batches"] == 11
    assert d_craft["limits"]["native_queue_start"]["game_command"] == (
        f"/run if time()<{d_craft['recheck_by']} then C_TradeSkillUI.CraftRecipe(1229737,11) "
        'else print("WowQuant quote expired") end'
    )
    assert d_craft["limits"]["checkpoint_watch_argv"][-3:] == ["--queue-completion", str(WOOD), "162"]
    assert d_craft["limits"]["partial_materials"] is True
    assert d_craft["limits"]["extra_purchase_authorized"] is False

    # 7 finished units already posted during casting; queue finishes with 4 verified unlisted output in bags,
    # 162 leftover bandages, 0 water, wallet/deposit reconciled, and no paid materials awaiting mail.
    with db:
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("dep-7", NOW + 20, cfg["character"], "deposit", KITS, 7, 70, 0, "recorded",
             json.dumps({"market": "f"})),
        )
    _update_account_and_capture(
        db, cfg, bags={KITS: 4, WOOD: 162}, bags_at=NOW + 25,
        wallet_cash=495_865, wallet_at=NOW + 25, wallet_rev=12,
        auctions={1: {1: KITS, 2: 7, 3: 49, 4: "active", 5: NOW + 86400, 6: 777101, 7: 70, 8: False}},
        auctions_at=NOW + 25, same_wallet_on_mail=False,
    )
    d_post = next_decision(db, cfg, NOW + 30, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_post)
    assert d_post["status"] == "ready"
    assert d_post["action"] == "post_claim_output"
    assert d_post["reason_code"] == "claim_output_ready_to_post"
    assert d_post["station_target"] == "auction_house"
    assert d_post["ids"]["claim_id"] == claim_id
    assert d_post["ids"]["item"] == KITS
    assert d_post["limits"]["quantity"] == 4
    assert d_post["limits"]["unit_price_copper"] == 49
    assert d_post["limits"]["minimum_target_copper"] == 45
    assert d_post["limits"]["listing_hours"] == 24
    assert d_post["limits"]["maximum_deposit_copper"] == 40
    assert d_post["limits"]["remaining_deposit_cap_copper"] == 580
    assert d_post["limits"]["remaining_post_cap_units"] == 58
    assert d_post["limits"]["extra_purchase_authorized"] is False
    assert d_post["limits"]["pending_proceeds_spendable"] is False

    # After posting the remaining 4 units (11 posted total, 0 unlisted in bags, 54 waters still short),
    # keep the existing partial hold rather than authorizing extra buys or an unproven automatic release.
    with db:
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("dep-4", NOW + 32, cfg["character"], "deposit", KITS, 4, 40, 0, "recorded",
             json.dumps({"market": "f"})),
        )
    _update_account_and_capture(
        db, cfg, bags={WOOD: 162}, bags_at=NOW + 35,
        wallet_cash=495_825, wallet_at=NOW + 35, wallet_rev=13,
        auctions={
            1: {1: KITS, 2: 7, 3: 49, 4: "active", 5: NOW + 86400, 6: 777101, 7: 70, 8: False},
            2: {1: KITS, 2: 4, 3: 49, 4: "active", 5: NOW + 86400, 6: 777102, 7: 40, 8: False},
        },
        auctions_at=NOW + 35, same_wallet_on_mail=False,
    )
    d_hold = next_decision(db, cfg, NOW + 40, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_hold)
    assert d_hold["status"] == "exception"
    assert d_hold["action"] == "halt_partial_fill_shortage"
    assert d_hold["reason_code"] == "partial_fill_shortage_no_extra_purchase"
    assert d_hold["command_argv"] is None
    assert d_hold["limits"]["extra_purchase_authorized"] is False
    assert d_hold["limits"]["pending_proceeds_spendable"] is False
    assert d_hold["limits"]["recorded_bought_by_item"] == {STONES: 11}
    assert d_hold["limits"]["shortages"] == [{
        "item": STONES,
        "name": "Refreshing Spring Water",
        "required": 54,
        "in_bags": 0,
        "missing": 54,
        "ticket_key": CRAFT_KEY,
    }]
    db.close()


def test_craft_claim_partial_fill_posting_guards_and_ambiguity_fail_closed(tmp_path):
    db = connect(tmp_path / "research.sqlite3")
    cfg = config()
    _seed_partial_two_input_claim(db, cfg)

    with db:
        db.executemany(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            [
                ("buy-wood", NOW + 10, cfg["character"], "buy", WOOD, 195, 3900, 0, "recorded",
                 json.dumps({"market": "f"})),
                ("buy-stones", NOW + 10, cfg["character"], "buy", STONES, 11, 165, 0, "recorded",
                 json.dumps({"market": "f"})),
                ("dep-7", NOW + 20, cfg["character"], "deposit", KITS, 7, 70, 0, "recorded",
                 json.dumps({"market": "f"})),
            ],
        )
    active_7 = {1: {1: KITS, 2: 7, 3: 49, 4: "active", 5: NOW + 86400, 6: 777101, 7: 70, 8: False}}
    _update_account_and_capture(
        db, cfg, bags={KITS: 4, WOOD: 162}, bags_at=NOW + 25,
        mail={}, mail_at=NOW + 25, mail_complete=True,
        wallet_cash=495_865, wallet_at=NOW + 25, wallet_rev=12,
        auctions=active_7, auctions_at=NOW + 25,
    )

    # 1. Pending purchased materials in mailbox still take priority over posting partial output.
    _update_account_and_capture(
        db, cfg, mail={STONES: 5}, mail_at=NOW + 25, mail_complete=True,
        wallet_cash=495_865, wallet_at=NOW + 25, wallet_rev=12,
    )
    d_mail = next_decision(db, cfg, NOW + 30, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_mail)
    assert d_mail["status"] == "ready"
    assert d_mail["action"] == "collect_claim_materials_mail"
    assert d_mail["reason_code"] == "purchased_inputs_in_mailbox"
    assert d_mail["limits"]["extra_purchase_authorized"] is False

    # 2. Incomplete mailbox capture cannot verify shortage or unlock partial output posting.
    _update_account_and_capture(
        db, cfg, mail={}, mail_at=NOW + 25, mail_complete=False,
        wallet_cash=495_865, wallet_at=NOW + 25, wallet_rev=12,
    )
    d_inc = next_decision(db, cfg, NOW + 30, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_inc)
    assert d_inc["status"] == "ready"
    assert d_inc["action"] == "collect_claim_materials_mail"
    assert d_inc["reason_code"] == "purchased_inputs_pending_mail_check"

    # Restore verified complete empty mailbox.
    _update_account_and_capture(
        db, cfg, mail={}, mail_at=NOW + 25, mail_complete=True,
        wallet_cash=495_865, wallet_at=NOW + 25, wallet_rev=12,
    )

    # 3. Stale output book requires refresh before posting; exact-boundary expiry waits for fresh window.
    with db:
        db.execute("DELETE FROM depth WHERE item=?", (KITS,))
        db.execute(
            "INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
            (f"book-{KITS}-stale", NOW - 2000, NOW - 2000, cfg["house"], KITS, "commodity", 1,
             json.dumps({"ts": NOW - 2000, "tiers": {"1": {"price": 50, "qty": 200}}})),
        )
    d_stale = next_decision(db, cfg, NOW + 30, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_stale)
    assert d_stale["status"] == "ready"
    assert d_stale["action"] == "refresh_books"
    assert d_stale["reason_code"] == "refresh_output_book_before_claim_post"
    assert d_stale["limits"]["extra_purchase_authorized"] is False

    max_age = int(cfg["max_depth_age_minutes"] * 60)
    boundary_ts = (NOW + 30) - max_age
    with db:
        db.execute("DELETE FROM depth WHERE item=?", (KITS,))
        db.execute(
            "INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
            (f"book-{KITS}-edge", boundary_ts, boundary_ts, cfg["house"], KITS, "commodity", 1,
             json.dumps({"ts": boundary_ts, "tiers": {"1": {"price": 50, "qty": 200}}})),
        )
    d_edge = next_decision(db, cfg, NOW + 30, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_edge)
    assert d_edge["status"] == "wait"
    assert d_edge["action"] == "capture_fresh_bags"
    assert d_edge["reason_code"] == "stale_claim_inventory"
    assert d_edge["limits"]["extra_purchase_authorized"] is False

    # 4. Output price below approved claim floor fails closed.
    with db:
        db.execute("DELETE FROM depth WHERE item=?", (KITS,))
        db.execute(
            "INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
            (f"book-{KITS}-low", NOW + 26, NOW + 26, cfg["house"], KITS, "commodity", 1,
             json.dumps({"ts": NOW + 26, "tiers": {"1": {"price": 40, "qty": 200}}})),
        )
    d_floor = next_decision(db, cfg, NOW + 30, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_floor)
    assert d_floor["status"] == "exception"
    assert d_floor["action"] == "reconcile_claim_posting_exception"
    assert d_floor["reason_code"] == "output_price_below_approved_target"
    assert d_floor["limits"]["live_target_copper"] == 39
    assert d_floor["limits"]["approved_target_copper"] == 45
    assert d_floor["limits"]["extra_purchase_authorized"] is False

    # Restore valid fresh output book.
    with db:
        db.execute("DELETE FROM depth WHERE item=?", (KITS,))
        db.execute(
            "INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
            (f"book-{KITS}-ok", NOW + 27, NOW + 27, cfg["house"], KITS, "commodity", 1,
             json.dumps({"ts": NOW + 27, "tiers": {"1": {"price": 50, "qty": 200}}})),
        )

    # 5. Pending sale proceeds are never spendable for the 40c posting deposit.
    _update_account_and_capture(
        db, cfg, bags={KITS: 4, WOOD: 162}, bags_at=NOW + 25,
        mail={}, mail_at=NOW + 25, mail_complete=True, mail_money=0, ah_money=0,
        wallet_cash=10, wallet_at=NOW + 25, wallet_rev=12,
        auctions={
            **active_7,
            2: {1: STONES, 2: 10, 3: 500, 4: "sold", 5: NOW + 3000, 6: 777999, 7: 10, 8: False},
        },
        auctions_at=NOW + 25, same_wallet_on_mail=True,
    )
    d_cash = next_decision(db, cfg, NOW + 30, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_cash)
    assert d_cash["status"] == "exception"
    assert d_cash["action"] == "reconcile_claim_posting_exception"
    assert d_cash["reason_code"] == "insufficient_spendable_cash_for_deposit"
    assert d_cash["limits"]["extra_purchase_authorized"] is False
    assert d_cash["limits"]["pending_proceeds_spendable"] is False
    assert d_cash["evidence"]["pending_receivables_copper"] > 0

    # Restore spendable cash and active auctions without pending sale.
    _update_account_and_capture(
        db, cfg, bags={KITS: 4, WOOD: 162}, bags_at=NOW + 25,
        mail={}, mail_at=NOW + 25, mail_complete=True,
        wallet_cash=495_865, wallet_at=NOW + 25, wallet_rev=12,
        auctions=active_7, auctions_at=NOW + 25, same_wallet_on_mail=True,
    )

    # 6. Unverified posting ambiguity (7 listed > 3 recorded deposits) fails closed before any posting.
    with db:
        db.execute("UPDATE ledger SET qty=3, amount=30 WHERE id='dep-7'")
    d_ambig = next_decision(db, cfg, NOW + 30, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_ambig)
    assert d_ambig["status"] == "exception"
    assert d_ambig["action"] == "reconcile_claim_ambiguity"
    assert d_ambig["reason_code"] == "missing_posting_receipt_or_deposit"
    assert d_ambig["limits"]["extra_purchase_authorized"] is False

    # 7. Zero finished output (0 in bags, 0 posted) after reconciled partial fill -> halt_partial_fill_shortage.
    with db:
        db.execute("DELETE FROM ledger WHERE id='dep-7'")
    _update_account_and_capture(
        db, cfg, bags={WOOD: 195}, bags_at=NOW + 25,
        mail={}, mail_at=NOW + 25, mail_complete=True,
        wallet_cash=495_935, wallet_at=NOW + 25, wallet_rev=12,
        auctions={}, auctions_at=NOW + 25, same_wallet_on_mail=True,
    )
    d_zero = next_decision(db, cfg, NOW + 30, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_zero)
    assert d_zero["status"] == "exception"
    assert d_zero["action"] == "halt_partial_fill_shortage"
    assert d_zero["reason_code"] == "partial_fill_shortage_no_extra_purchase"
    assert d_zero["limits"]["extra_purchase_authorized"] is False
    assert d_zero["limits"]["recorded_bought_by_item"] == {STONES: 11}
    db.close()
