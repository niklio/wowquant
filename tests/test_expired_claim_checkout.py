import json

from test_executor_decision import (
    _assert_stable_event,
    _replace_report,
    _seed_craft_opening,
    _seed_partial_two_input_claim,
    _update_account_and_capture,
)
from test_next_task import BOOK_AT, CRAFT_KEY, KITS, NOW, OWNED_AT, REPORT_TS, STONES, WOOD
from wowquant.craft_batch import claim_craft_batch
from wowquant.craft_execution import claim_craft, execution_contract, opening_stock_plan, release_craft
from wowquant.executor_decision import next_decision
from wowquant.store import (
    CRAFT_CLAIM_GRANT_META_PREFIX,
    config,
    connect,
    craft_claim_grant,
    setmeta,
)


BANDAGE = 1251
WATER = 159
SECOND_KEY = f"craft:{STONES}:2665"


def _test_cfg():
    return {
        **config(),
        "passive_character_state_path": None,
        "executor_live_bags_enabled": False,
        "executor_live_ledger_enabled": False,
        "executor_live_mail_enabled": False,
        "executor_live_owned_enabled": False,
        "executor_live_quote_enabled": False,
        "executor_live_auction_journal_enabled": False,
        "executor_live_bank_enabled": False,
        "executor_live_merchant_enabled": False,
    }


def _seed_mixed_batch_claim(db, cfg):
    character = cfg["character"]
    short, _, realm = character.partition("-")
    account = {
        "inventory": {character: {
            "at": {"bags": OWNED_AT, "mail": OWNED_AT - 50},
            "places": {"bags": {WOOD: 5}, "mail": {}},
        }},
        "auctionsByChar": {character: {"f": {"at": NOW - 200, "rows": {}}}},
        "crafts": {
            str(KITS): {"1229737": {"prof": "Cooking"}},
            str(STONES): {"2665": {"prof": "First Aid"}},
        },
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
        db.executemany(
            "INSERT OR REPLACE INTO items VALUES (?,?,?,?,?,?,?,?)",
            [
                (KITS, "Basic Campfire Kit", 1, 10, 7, 0, 20, 0),
                (STONES, "First Aid Kit", 1, 10, 7, 0, 20, 0),
                (WOOD, "Simple Wood", 1, 5, 7, 0, 20, 0),
                (BANDAGE, "Linen Bandage", 1, 5, 7, 0, 20, 0),
                (WATER, "Refreshing Spring Water", 1, 5, 7, 0, 20, 0),
            ],
        )
        db.executemany(
            "INSERT OR REPLACE INTO depth VALUES (?,?,?,?,?,?,?,?)",
            [
                (f"book-{KITS}", BOOK_AT, BOOK_AT, cfg["house"], KITS, "commodity", 1,
                 json.dumps({"ts": BOOK_AT, "tiers": {"1": {"price": 50, "qty": 200}}})),
                (f"book-{STONES}", BOOK_AT, BOOK_AT, cfg["house"], STONES, "commodity", 1,
                 json.dumps({"ts": BOOK_AT, "tiers": {"1": {"price": 200, "qty": 200}}})),
                (f"book-{WOOD}", BOOK_AT, BOOK_AT, cfg["house"], WOOD, "commodity", 1,
                 json.dumps({"ts": BOOK_AT, "tiers": {"1": {"price": 20, "qty": 500}}})),
                (f"book-{BANDAGE}", BOOK_AT, BOOK_AT, cfg["house"], BANDAGE, "commodity", 1,
                 json.dumps({"ts": BOOK_AT, "tiers": {"1": {"price": 20, "qty": 500}}})),
                (f"book-{WATER}", BOOK_AT, BOOK_AT, cfg["house"], WATER, "commodity", 1,
                 json.dumps({"ts": BOOK_AT, "tiers": {"1": {"price": 15, "qty": 500}}})),
            ],
        )
    trade1 = {
        "key": CRAFT_KEY,
        "strategy": "craft",
        "item": KITS,
        "name": "Basic Campfire Kit",
        "recipe": "1229737",
        "batches": 5,
        "output": 1,
        "quantity": 5,
        "inputs": {WOOD: 1},
        "input_names": {WOOD: "Simple Wood"},
        "input_prices": {WOOD: 40},
        "cost": 40.0,
        "deposit": 40,
        "target": 45,
        "listing_hours": 24,
        "expected_pnl": 500,
        "leave_one_ticket_out_robust_pnl": 400,
        "robust_pnl": 400,
        "operational_reserve": 0,
        "forecast": {},
    }
    trade2 = {
        "key": SECOND_KEY,
        "strategy": "craft",
        "item": STONES,
        "name": "First Aid Kit",
        "recipe": "2665",
        "batches": 10,
        "output": 1,
        "quantity": 10,
        "inputs": {BANDAGE: 3, WATER: 1},
        "input_names": {BANDAGE: "Linen Bandage", WATER: "Refreshing Spring Water"},
        "input_prices": {BANDAGE: 40, WATER: 40},
        "cost": 160.0,
        "deposit": 10,
        "target": 180,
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
    claimed = claim_craft_batch(db, cfg, REPORT_TS, NOW)
    assert claimed["status"] == "CLAIMED"
    assert claimed["new_input_cash_copper"] > 0
    return claimed


def test_expired_mixed_claim_unused_checkout_reconciles_at_station_with_conditional_release(tmp_path):
    db = connect(tmp_path / "research.sqlite3")
    cfg = _test_cfg()
    claimed = _seed_mixed_batch_claim(db, cfg)
    claim_id = claimed["claim_id"]
    expiry = claimed["purchase_cap_valid_until"]
    after_expiry = expiry + 10

    with db:
        db.execute(
            "INSERT OR REPLACE INTO depth VALUES (?,?,?,?,?,?,?,?)",
            (f"book-{KITS}-fresh", after_expiry - 5, after_expiry - 5, cfg["house"], KITS, "commodity", 1,
             json.dumps({"ts": after_expiry - 5, "tiers": {"1": {"price": 50, "qty": 200}}})),
        )

    # 1. Funded crafting work on sibling 1 retains strict precedence even after purchase cap expiry.
    _update_account_and_capture(
        db, cfg, bags={WOOD: 5}, bags_at=after_expiry - 5,
        wallet_cash=500_000, wallet_at=after_expiry - 5, auctions_at=after_expiry - 5,
    )
    d_craft = next_decision(db, cfg, after_expiry, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_craft)
    assert d_craft["status"] == "ready"
    assert d_craft["action"] == "craft_claim_order"
    assert d_craft["ids"]["ticket_key"] == CRAFT_KEY

    # 2. Funded posting work on sibling 1 retains strict precedence even after purchase cap expiry.
    _update_account_and_capture(
        db, cfg, bags={KITS: 5}, bags_at=after_expiry - 4,
        wallet_cash=500_000, wallet_at=after_expiry - 4, auctions_at=after_expiry - 4,
    )
    d_post = next_decision(db, cfg, after_expiry, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_post)
    assert d_post["status"] == "ready"
    assert d_post["action"] == "post_claim_output"
    assert d_post["ids"]["ticket_key"] == CRAFT_KEY
    assert d_post["limits"]["quantity"] == 5

    # 3. Sibling 1 fully posted, sibling 2 untouched, cap expired, no buy/mail evidence, fresh bags/wallet ->
    #    reconcile at current station without sending to mailbox or authorizing blind release/buys.
    with db:
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("dep-sib1", after_expiry - 3, cfg["character"], "deposit", KITS, 5, 200, 0, "recorded",
             json.dumps({"ah": "f"})),
        )
    _update_account_and_capture(
        db, cfg, bags={}, bags_at=after_expiry - 2,
        wallet_cash=499_800, wallet_at=after_expiry - 2, wallet_rev=12,
        auctions={1: {1: KITS, 2: 5, 3: 49, 4: "active", 5: after_expiry + 86400, 6: 901001, 7: 200, 8: False}},
        auctions_at=after_expiry - 2, same_wallet_on_mail=False,
    )
    def decision_at(at, idle=None):
        return next_decision(db, cfg, at, station="auction_house", canaries={"craft_claim": True},
                             in_flight={"native_idle_checkpoint": idle} if idle else None)

    for idle in (None, {"claim_id": "another-claim", "observed_at": after_expiry - 1},
                 {"claim_id": claim_id, "observed_at": NOW - 1},
                 {"claim_id": claim_id, "observed_at": after_expiry + 1}):
        held = decision_at(after_expiry, idle)
        assert held["action"] == "reconcile_expired_claim_checkout"
        assert "native_queue_idle_unverified" in held["blockers"]
        assert "conditional_release_option" not in held
        assert held["command_argv"] is None

    idle = {"claim_id": claim_id, "observed_at": after_expiry - 1}
    d_exp = decision_at(after_expiry, idle)
    _assert_stable_event(d_exp)
    assert d_exp["status"] == "exception"
    assert d_exp["action"] == "reconcile_expired_claim_checkout"
    assert d_exp["reason_code"] == "expired_claim_checkout_no_recorded_purchase"
    assert d_exp["station_target"] is None
    assert d_exp["navigate_argv"] is None
    assert d_exp["command_argv"] is None
    assert d_exp["game_command"] is None
    assert d_exp["unsupported_branch"] is None
    assert d_exp["ids"]["claim_id"] == claim_id
    assert d_exp["limits"]["trading_authorized"] is False
    assert d_exp["limits"]["extra_purchase_authorized"] is False
    assert d_exp["limits"]["further_crafting_authorized"] is False
    assert d_exp["limits"]["travel_authorized"] is False
    assert d_exp["limits"]["purchase_cap_valid_until"] == expiry
    assert d_exp["limits"]["new_input_cash_copper"] == claimed["new_input_cash_copper"]
    assert d_exp["limits"]["release_evidence_ready"] is True
    assert d_exp["limits"]["incomplete_ticket_keys"] == [SECOND_KEY]
    assert d_exp["blockers"] == ["expired_claim_purchase_cap"]

    opt = d_exp["conditional_release_option"]
    assert opt["command_argv"] == [
        "./wowq", "craft-release", "--claim-id", claim_id, "--receipt", "--station", "auction_house",
    ]
    assert any("pending order" in check for check in opt["required_executor_checks"])

    d_exp_later = decision_at(after_expiry + 5, idle)
    assert d_exp_later["decision_key"] == d_exp["decision_key"]

    # Ordinary release succeeds once executor verifies the conditional preconditions.
    released = release_craft(db, cfg, claim_id, after_expiry + 5)
    assert released["status"] == "RELEASED"
    db.close()


def test_expired_claim_checkout_preserves_genuine_purchase_and_mail_branches(tmp_path):
    db = connect(tmp_path / "research.sqlite3")
    cfg = _test_cfg()
    claim_id = _seed_partial_two_input_claim(db, cfg, batches=10)
    found, grant = craft_claim_grant(db, claim_id)
    assert found and grant is not None
    expiry = grant["purchase_cap_valid_until"]
    after_expiry = expiry + 10
    short, _, realm = cfg["character"].partition("-")

    _update_account_and_capture(
        db, cfg, bags={}, bags_at=after_expiry - 2,
        wallet_cash=500_000, wallet_at=after_expiry - 2, auctions_at=after_expiry - 2,
    )
    d_base = next_decision(db, cfg, after_expiry, station="auction_house", canaries={"craft_claim": True})
    assert d_base["action"] == "reconcile_expired_claim_checkout"

    # 1. Purchased inputs sitting in mailbox retain mailbox pickup priority.
    _update_account_and_capture(
        db, cfg, bags={}, bags_at=after_expiry - 2,
        mail={WOOD: 10}, mail_at=after_expiry - 2, mail_complete=True,
        wallet_cash=500_000, wallet_at=after_expiry - 2, auctions_at=after_expiry - 2,
    )
    d_mail = next_decision(db, cfg, after_expiry, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_mail)
    assert d_mail["action"] == "collect_claim_materials_mail"
    assert d_mail["reason_code"] == "purchased_inputs_in_mailbox"
    assert "conditional_release_option" not in d_mail

    # 2. Post-claim buyer_mail_arrival newer than mailbox check still routes to mailbox.
    _update_account_and_capture(
        db, cfg, bags={}, bags_at=after_expiry - 2,
        mail={}, mail_at=NOW - 65, mail_complete=True,
        wallet_cash=500_000, wallet_at=after_expiry - 2, auctions_at=after_expiry - 2,
    )
    with db:
        db.execute(
            "INSERT INTO personal_auction_events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("ev-bmail", NOW + 20, NOW + 20, 1, 1, short, realm, cfg["house"],
             "buyer_mail_arrival", None, None, None, None, "{}"),
        )
    d_bmail = next_decision(db, cfg, after_expiry, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_bmail)
    assert d_bmail["action"] == "collect_claim_materials_mail"
    assert d_bmail["reason_code"] == "purchase_delivery_awaiting_mail_collection"
    assert "conditional_release_option" not in d_bmail

    # 3. Even after mailbox check clears buyer_mail_arrival, recorded mail arrival is not unused checkout.
    _update_account_and_capture(
        db, cfg, bags={}, bags_at=after_expiry - 2,
        mail={}, mail_at=after_expiry - 2, mail_complete=True,
        wallet_cash=500_000, wallet_at=after_expiry - 2, auctions_at=after_expiry - 2,
    )
    d_bmail_checked = next_decision(db, cfg, after_expiry, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_bmail_checked)
    assert d_bmail_checked["action"] == "reconcile_missing_claim_materials"
    assert "conditional_release_option" not in d_bmail_checked

    # 4. Recorded AH buy on a shortage item still hits halt_partial_fill_shortage.
    with db:
        db.execute("DELETE FROM personal_auction_events WHERE id='ev-bmail'")
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("buy-wood", NOW + 20, cfg["character"], "buy", WOOD, 10, 200, 0, "recorded",
             json.dumps({"ah": "f"})),
        )
    d_partial = next_decision(db, cfg, after_expiry, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_partial)
    assert d_partial["action"] == "halt_partial_fill_shortage"
    assert d_partial["reason_code"] == "partial_fill_shortage_no_extra_purchase"
    assert "conditional_release_option" not in d_partial

    # 5. Recorded AH buy on the non-shortage input (all 30 wood in bags, only water short) is not unused checkout.
    _update_account_and_capture(
        db, cfg, bags={WOOD: 30}, bags_at=after_expiry - 1,
        mail={}, mail_at=after_expiry - 1, mail_complete=True,
        wallet_cash=499_800, wallet_at=after_expiry - 1, auctions_at=after_expiry - 1,
    )
    d_other_buy = next_decision(db, cfg, after_expiry, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_other_buy)
    assert d_other_buy["action"] == "reconcile_missing_claim_materials"
    assert "conditional_release_option" not in d_other_buy

    # 6. Recorded vendor buy (vbuy) on an incomplete-order input is not unused checkout.
    with db:
        db.execute("DELETE FROM ledger WHERE id='buy-wood'")
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("vbuy-wood", NOW + 20, cfg["character"], "vbuy", WOOD, 10, 200, 0, "recorded", "{}"),
        )
    _update_account_and_capture(
        db, cfg, bags={}, bags_at=after_expiry - 1,
        mail={}, mail_at=NOW - 65, mail_complete=True,
        wallet_cash=499_800, wallet_at=after_expiry - 1, auctions_at=after_expiry - 1,
    )
    d_vbuy = next_decision(db, cfg, after_expiry, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_vbuy)
    assert d_vbuy["action"] == "await_claim_materials"
    assert "conditional_release_option" not in d_vbuy
    db.close()


def test_expired_claim_checkout_rejects_unexpired_zero_cost_missing_and_invalid_grant(tmp_path):
    db = connect(tmp_path / "positive.sqlite3")
    cfg = _test_cfg()
    _seed_craft_opening(db, cfg, bag_wood=0, bag_kits=0, wallet_cash=500_000, kit_ask=50, target=45)
    claimed = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW)
    assert claimed["status"] == "CLAIMED"
    assert claimed["new_input_cash_copper"] > 0
    claim_id = claimed["claim_id"]
    expiry = claimed["purchase_cap_valid_until"]

    # 1. Unexpired positive checkout keeps existing await_claim_materials fallback.
    before_expiry = expiry - 10
    _update_account_and_capture(
        db, cfg, bags={}, bags_at=before_expiry - 2,
        wallet_cash=500_000, wallet_at=before_expiry - 2, auctions_at=before_expiry - 2,
    )
    d_unexpired = next_decision(db, cfg, before_expiry, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_unexpired)
    assert d_unexpired["action"] == "await_claim_materials"
    assert d_unexpired["station_target"] == "mailbox"
    assert "conditional_release_option" not in d_unexpired

    # Baseline at expiry+10 with valid persisted grant recognizes the expired unused checkout.
    after_expiry = expiry + 10
    _update_account_and_capture(
        db, cfg, bags={}, bags_at=after_expiry - 2,
        wallet_cash=500_000, wallet_at=after_expiry - 2, auctions_at=after_expiry - 2,
    )
    d_valid = next_decision(db, cfg, after_expiry, station="auction_house", canaries={"craft_claim": True})
    assert d_valid["action"] == "reconcile_expired_claim_checkout"

    found, orig_grant = craft_claim_grant(db, claim_id)
    assert found and orig_grant is not None
    grant_key = f"{CRAFT_CLAIM_GRANT_META_PREFIX}{claim_id}"

    # 2. Missing persisted grant (legacy report_contract fallback) does not trigger expired checkout path.
    with db:
        db.execute("DELETE FROM meta WHERE key=?", (grant_key,))
    d_missing = next_decision(db, cfg, after_expiry, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_missing)
    assert d_missing["action"] == "await_claim_materials"
    assert "conditional_release_option" not in d_missing

    # 3. Invalid persisted grant (tampered deposit cap fails resolve_craft_claim_terms) fails closed.
    with db:
        setmeta(db, grant_key, {**orig_grant, "post_deposit_copper": orig_grant["post_deposit_copper"] + 1})
    d_invalid = next_decision(db, cfg, after_expiry, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_invalid)
    assert d_invalid["action"] == "await_claim_materials"
    assert "conditional_release_option" not in d_invalid

    # 4. Invalid checkout expiry (purchase_cap_valid_until <= claimed_at) fails closed.
    with db:
        setmeta(db, grant_key, {**orig_grant, "purchase_cap_valid_until": NOW})
    d_bad_exp = next_decision(db, cfg, after_expiry, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_bad_exp)
    assert d_bad_exp["action"] == "await_claim_materials"
    assert "conditional_release_option" not in d_bad_exp
    db.close()

    # 5. Zero-cost claim (new_input_cash_copper == 0) never enters expired unused checkout path.
    db_zero = connect(tmp_path / "zero.sqlite3")
    _seed_craft_opening(db_zero, cfg, bag_wood=50, bag_kits=0, wallet_cash=500_000, kit_ask=50, target=45)
    claimed_zero = claim_craft(db_zero, cfg, REPORT_TS, CRAFT_KEY, NOW)
    assert claimed_zero["status"] == "CLAIMED"
    assert claimed_zero["new_input_cash_copper"] == 0
    zero_after = claimed_zero["purchase_cap_valid_until"] + 10
    _update_account_and_capture(
        db_zero, cfg, bags={}, bags_at=zero_after - 2,
        wallet_cash=500_000, wallet_at=zero_after - 2, auctions_at=zero_after - 2,
    )
    d_zero = next_decision(db_zero, cfg, zero_after, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_zero)
    assert d_zero["action"] == "await_claim_materials"
    assert "conditional_release_option" not in d_zero
    db_zero.close()


def test_expired_claim_checkout_withholds_release_option_when_readiness_uncertain(tmp_path):
    db = connect(tmp_path / "research.sqlite3")
    cfg = _test_cfg()
    _seed_craft_opening(db, cfg, bag_wood=0, bag_kits=0, wallet_cash=500_000, kit_ask=50, target=45)
    claimed = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW)
    assert claimed["status"] == "CLAIMED"
    expiry = claimed["purchase_cap_valid_until"]
    after_expiry = expiry + 10

    # 1. Wallet predates claim -> still reconcile at station, but withhold conditional release option.
    _update_account_and_capture(
        db, cfg, bags={}, bags_at=after_expiry - 2,
        wallet_cash=500_000, wallet_at=NOW - 5, auctions_at=after_expiry - 2,
    )
    d_old_wallet = next_decision(db, cfg, after_expiry, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_old_wallet)
    assert d_old_wallet["status"] == "exception"
    assert d_old_wallet["action"] == "reconcile_expired_claim_checkout"
    assert d_old_wallet["station_target"] is None
    assert d_old_wallet["command_argv"] is None
    assert d_old_wallet["limits"]["release_evidence_ready"] is False
    assert "conditional_release_option" not in d_old_wallet
    assert "wallet_predates_claim" in d_old_wallet["blockers"]

    # 2. Funding blocker (stale owned auctions) -> withhold conditional release option.
    _update_account_and_capture(
        db, cfg, bags={}, bags_at=after_expiry - 2,
        wallet_cash=500_000, wallet_at=after_expiry - 2, auctions_at=after_expiry - 10_000,
    )
    d_blocker = next_decision(db, cfg, after_expiry, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_blocker)
    assert d_blocker["action"] == "reconcile_expired_claim_checkout"
    assert d_blocker["limits"]["release_evidence_ready"] is False
    assert "conditional_release_option" not in d_blocker

    # 3. Fresh passive bags but SavedVariables bags predate claim -> withhold conditional release option.
    _update_account_and_capture(
        db, cfg, bags={}, bags_at=NOW - 5,
        wallet_cash=500_000, wallet_at=after_expiry - 2, auctions_at=after_expiry - 2,
    )
    short, _, realm = cfg["character"].partition("-")
    passive_file = tmp_path / "character-state.json"
    passive_file.write_text(json.dumps({
        "bags": f"WQ1|{short}|{realm}|{cfg['house']}|bags|{after_expiry - 1}|500000|",
    }))
    cfg_passive = {**cfg, "passive_character_state_path": str(passive_file)}
    d_passive = next_decision(db, cfg_passive, after_expiry, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_passive)
    assert d_passive["action"] == "reconcile_expired_claim_checkout"
    assert d_passive["station_target"] is None
    assert d_passive["command_argv"] is None
    assert d_passive["limits"]["release_evidence_ready"] is False
    assert "conditional_release_option" not in d_passive
    assert "saved_bags_predate_claim" in d_passive["blockers"]

    # 4. Stale bags (unverified progress) -> waiting_for_evidence, never emit a release option.
    later = after_expiry + 100
    _update_account_and_capture(
        db, cfg, bags={}, bags_at=NOW + 10,
        wallet_cash=500_000, wallet_at=later - 2, auctions_at=later - 2,
    )
    d_stale = next_decision(db, cfg, later, station="auction_house", canaries={"craft_claim": True})
    _assert_stable_event(d_stale)
    assert d_stale["action"] == "capture_fresh_bags"
    assert "conditional_release_option" not in d_stale

    # 5. In-flight actions prevent reaching the expired-checkout release option.
    _update_account_and_capture(
        db, cfg, bags={}, bags_at=after_expiry - 2,
        wallet_cash=500_000, wallet_at=after_expiry - 2, auctions_at=after_expiry - 2,
    )
    d_queue = next_decision(
        db, cfg, after_expiry, station="auction_house", canaries={"craft_claim": True},
        in_flight={"queue_status": "crafting"},
    )
    assert d_queue["action"] != "reconcile_expired_claim_checkout"
    assert "conditional_release_option" not in d_queue

    d_trip = next_decision(
        db, cfg, after_expiry, station="auction_house", canaries={"craft_claim": True},
        in_flight={"native_trip_in_flight": True},
    )
    assert d_trip["action"] == "wait_in_flight_action"
    assert "conditional_release_option" not in d_trip
    db.close()
