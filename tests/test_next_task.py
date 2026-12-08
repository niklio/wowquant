import json

import pytest

from wowquant.craft_execution import (
    SCHEMA as CRAFT_SCHEMA,
    current_bag_stock,
    execution_contract,
    opening_stock_plan,
)
from wowquant.next_task import next_task
from wowquant.store import config, connect
from wowquant.tape import BOOK, FLOW


NOW = 100_000
KITS = 279981
STONES = 2863
WOOD = 4470
BRONZE = 2841
AUCTION_ID = 332951786
OWNED_AT = NOW - 40
BOOK_AT = NOW - 35
REPORT_TS = NOW - 10
CRAFT_KEY = "craft:279981:1229737"


def save_account(db, cfg, *, mailbox_total=0, sale_delivery_at=None, wallet_cash=313605, mail_cash=5384):
    character = cfg["character"]
    character_name, _, realm = character.partition("-")
    auction_rows = {
        1: {
            1: STONES, 2: 40, 3: 129, 4: "undercut", 5: NOW + 7000,
            6: AUCTION_ID, 7: 80, 8: False,
        },
    }
    if sale_delivery_at is not None:
        auction_rows[2] = {1: STONES, 2: 51, 3: 109, 4: "sold", 5: sale_delivery_at, 7: 102}

    account = {
        "inventory": {character: {
            "at": {"bags": OWNED_AT},
            "places": {"bags": {KITS: 170, WOOD: 571}},
        }},
        "auctionsByChar": {character: {"f": {"at": NOW - 200, "rows": auction_rows}}},
    }
    capture = {
        "wallets": {character_name: {
            "at": NOW - 16, "house": cfg["house"], "realm": realm, "amount": wallet_cash, "revision": 64,
        }},
        "mailboxes": {character_name: {
            "at": NOW - 65, "house": cfg["house"], "realm": realm, "total": mailbox_total,
            "loaded": mailbox_total, "complete": True, "money": mail_cash if mailbox_total else 0,
            "ahMoney": mail_cash if mailbox_total else 0,
            "wallet_cash": wallet_cash, "wallet_revision": 64,
        }},
    }
    with db:
        db.executemany(
            "INSERT OR REPLACE INTO personal VALUES (?,?,?,?)",
            [(key, NOW - 15, NOW - 15, json.dumps(body))
             for key, body in (("account", account), ("capture", capture))],
        )


def owned_kit_review(action=None, *, book_at=BOOK_AT):
    return {
        "item": KITS, "name": "Basic Campfire Kit", "quantity": 170,
        "location": "bags", "auction_id": None, "owned_observed_at": OWNED_AT,
        "book_observed_at": book_at if action else None,
        "status": "REVIEW" if action else "BLOCKED", "recommended_action": action,
        "blockers": [] if action else ["need a complete current competing book"],
    }


def kit_post():
    return {
        "action_id": "kit-post", "action": "post", "quantity": 170,
        "target_copper": 49, "listing_hours": 2, "maximum_new_cash_copper": 170,
        "new_deposit_copper": 170, "mean_sold_units": 140, "robust_value_copper": 7350,
        "mean_cash_release_hours": 3, "decision_at": REPORT_TS,
        "paired_post_minus_hold_copper": 940,
    }


def save_book(db, cfg, item, book_at=BOOK_AT):
    book = {"ts": book_at, "tiers": {"1": {"price": 50, "qty": 200}}}
    with db:
        db.execute(
            "INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
            (f"book-{item}", book_at, book_at, cfg["house"], item, "commodity", 1, json.dumps(book)),
        )


def save_report(db, cfg, *, reviews=(), raw_reviews=(), balance=None, contract=None, plan=(), after_mail=None):
    payload = {
        "ts": REPORT_TS, "feed_ts": REPORT_TS - 9, "model": "test",
        "config": cfg, "balance_sheet": balance or {"receivables": 0, "blocking_reasons": []},
        "plan": plan, "execution_contract": contract, "after_mail": after_mail,
        "owned_inventory_reviews": {"finished_stock": reviews, "raw_materials": raw_reviews},
        "inventory": [
            {"item": KITS, "name": "Basic Campfire Kit", "places": {"bags": 170},
             "qty": 170, "value": 6201, "mark": 36.48, "stale": False},
            {"item": STONES, "name": "Coarse Sharpening Stone", "places": {"ah": 40},
             "qty": 40, "value": 2128, "mark": 53.2, "stale": False},
        ],
    }
    with db:
        db.execute("INSERT INTO reports VALUES (?,?,?)", (REPORT_TS, "test", json.dumps(payload)))


@pytest.fixture
def account_db(tmp_path):
    db = connect(tmp_path / "research.sqlite3")
    cfg = config()
    try:
        yield db, cfg
    finally:
        db.close()


@pytest.mark.parametrize(("feed_ts", "overview_ts", "observed_at", "provider", "mail_due", "expected"), [
    (NOW - 3600, NOW - 600, NOW - 1, BOOK, False, True),
    (NOW - 3599, NOW - 600, NOW - 1, BOOK, False, False),
    (NOW - 3600, NOW - 600, NOW + 1, BOOK, False, False),
    (NOW - 3600, NOW - 600, REPORT_TS, BOOK, False, False),
    (NOW - 3600, NOW - 3600, NOW - 1, BOOK, False, False),
    (NOW - 3600, NOW - 600, NOW - 1, FLOW, False, False),
    (NOW - 3600, NOW - 600, NOW - 1, BOOK, True, False),
])
def test_expired_feed_refresh_survives_recent_depth_pass(
    account_db, feed_ts, overview_ts, observed_at, provider, mail_due, expected,
):
    db, cfg = account_db
    cfg["max_feed_age_hours"] = 1
    save_account(db, cfg, mailbox_total=int(mail_due))
    save_report(db, cfg)
    with db:
        db.execute("UPDATE reports SET payload=json_set(payload, '$.feed_ts', ?)", (feed_ts,))
        scan = {"house": cfg["house"], "character": cfg["character"].split("-", 1)[0],
                "startedAt": NOW - 4, "finishedAt": NOW - 2, "items": [KITS]}
        db.execute("UPDATE personal SET payload=json_set(payload, '$.depthScan', json(?)) WHERE source='capture'",
                   (json.dumps(scan),))
        db.execute("INSERT INTO history_points VALUES (?,?,?,?,?,?,?,?,?)",
                   (provider, cfg.get("region", "us"), cfg["house"], KITS, overview_ts, observed_at, "test", 59, "{}"))
    task = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert (task["kind"] == "refresh_report") is expected
    if expected:
        assert task["command_argv"] == ["./wowq", "report"]
    if mail_due:
        assert task["kind"] == "collect_mail"


def test_quest_protection_excludes_bag_units_and_stale_owned_posting_review(account_db):
    db, cfg = account_db
    save_account(db, cfg)
    save_book(db, cfg, KITS)
    save_report(db, cfg, reviews=[owned_kit_review(kit_post())])
    unprotected = current_bag_stock(db, cfg, NOW)
    cfg["restedxp_fallback_items"] = [KITS]
    restricted = current_bag_stock(db, cfg, NOW)
    assert unprotected["quantities"][KITS] == 170
    assert KITS not in restricted["quantities"]
    assert restricted["fingerprint"] == unprotected["fingerprint"]
    task = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert task["kind"] == "wait"
    assert not task["watch_items"]


def _enroll_gauntlets(db, cfg):
    from wowquant.skillup_sales import enroll

    with db:
        db.execute("INSERT INTO items VALUES (7919,'Heavy Mithril Gauntlet',2,2476,4,3,1,2)")
    return enroll(db, cfg, NOW - 50, item=7919, quantity=11, keep=1)


def _save_skillup_counts(db, cfg, *, bank, bags, at):
    character = cfg["character"]
    with db:
        db.execute(
            "UPDATE personal SET payload=json_set(payload,?,json(?),?,?,?,?,?,?) WHERE source='account'",
            (f'$.inventory."{character}".places.bank', json.dumps({"7919": bank} if bank else {}),
             f'$.inventory."{character}".at.bank', at,
             f'$.inventory."{character}".places.bags."7919"', bags,
             f'$.inventory."{character}".at.bags', at),
        )


def test_skillup_sale_checks_bank_before_assuming_missing_inventory(account_db):
    db, cfg = account_db
    save_account(db, cfg)
    save_report(db, cfg)
    _enroll_gauntlets(db, cfg)
    _save_skillup_counts(db, cfg, bank=12, bags=0, at=NOW - 60)

    decision = next_task(db, cfg, NOW, station="auction_house")
    task = decision["task"]
    assert task["kind"] == "check_bank_stock"
    assert task["items"] == [{"item": 7919, "name": "Heavy Mithril Gauntlet", "quantity": 12}]
    assert task["navigate_argv"] == ["./wowq", "navigate", "auction_house", "bank"]
    assert not decision["skillup_sales"][0]["bank_verified"]


@pytest.mark.parametrize("funding_hold", [False, True])
def test_skillup_price_pass_precedes_other_work_and_needs_no_wallet_reconciliation(
    account_db, monkeypatch, funding_hold,
):
    from wowquant import next_task as scheduler
    from wowquant.skillup_sales import enroll

    db, cfg = account_db
    save_account(db, cfg)
    save_book(db, cfg, KITS)
    save_report(db, cfg, reviews=[owned_kit_review(kit_post())])
    _enroll_gauntlets(db, cfg)
    with db:
        db.execute("INSERT INTO items VALUES (6040,'Golden Scale Bracers',2,1315,4,3,1,2)")
    enroll(db, cfg, NOW - 50, item=6040, quantity=12)
    _save_skillup_counts(db, cfg, bank=12, bags=0, at=NOW - 40)
    with db:
        db.execute("UPDATE personal SET payload=json_set(payload,?,4) WHERE source='account'",
                   (f'$.inventory."{cfg["character"]}".places.bank."6040"',))
    if funding_hold:
        balance = scheduler.addon_balance
        monkeypatch.setattr(scheduler, "addon_balance", lambda *args: {
            **balance(*args), "blocking_reasons": [scheduler.RECEIVABLES_OUT_OF_SYNC],
        })

    task = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert task["kind"] == "refresh_books"
    assert task["game_command"] == "/wqscan 7919 6040"

    for item, price in ((7919, 7500), (6040, 4200)):
        book = {"ts": NOW, "tiers": {"1": {"price": price, "qty": 1}}}
        with db:
            db.execute("INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
                       (f"skillup-{item}", NOW, NOW, cfg["house"], item, "item", 1, json.dumps(book)))
    task = next_task(db, cfg, NOW, station="auction_house")["task"]
    if funding_hold:
        assert task["kind"] != "withdraw_bank_stock"
    else:
        assert task["kind"] == "withdraw_bank_stock"
        assert [(lot["item"], lot["quantity"], lot["reserved_quantity"]) for lot in task["items"]] == [
            (7919, 1, 1), (6040, 1, 0),
        ]


@pytest.mark.parametrize("gate", ["waiting_for_materials", "ready"])
def test_skillup_scan_preserves_claim_and_adds_followup_only_when_waiting(account_db, monkeypatch, gate):
    from wowquant.next_task import _Decision

    db, cfg = account_db
    save_account(db, cfg)
    save_report(db, cfg)
    _enroll_gauntlets(db, cfg)
    _save_skillup_counts(db, cfg, bank=12, bags=0, at=NOW - 40)
    monkeypatch.setattr(_Decision, "account_task", lambda self: {
        "kind": "continue_claim", "craft_gate": gate, "station": None, "checks": [],
    })
    task = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert task["kind"] == "continue_claim"
    if gate == "waiting_for_materials":
        assert task["followup_price_check"]["game_command"] == "/wqscan 7919"
    else:
        assert "followup_price_check" not in task


def test_thin_skillup_probe_is_short_and_stops_after_two_failed_listings(account_db):
    from wowquant.skillup_sales import recovery_quote
    from wowquant.tape import FLOW

    db, cfg = account_db
    lot = {**_enroll_gauntlets(db, cfg), "net_deposits_paid_copper": 0}
    with db:
        for hour in range(1, 150):
            at = NOW - hour * 3600
            db.execute(
                "INSERT INTO history_points(provider,region,house,item,ts,observed_at,price,payload,digest) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (FLOW, cfg["region"], cfg["house"], 7919, at, at, 4200, '{"sure":0}', str(hour)),
            )
    book = {"ts": NOW, "tiers": {"1": {"price": 4200, "qty": 1}}}
    q = recovery_quote(db, cfg, lot, book, NOW, 300000)
    assert q["quote_evidence"] == "thin_market_probe"
    assert q["listing_hours"] == 2 and q["quantity"] == 1
    assert q["minimum_bid_copper"] == q["target_copper"] == 4199
    assert q["net_if_sold_copper"] - q["maximum_deposit_copper"] >= 2476
    assert recovery_quote(db, cfg, {**lot, "failed_listing_units": 2}, book, NOW, 300000) is None
    low = {"ts": NOW, "tiers": {"1": {"price": 2500, "qty": 1}}}
    assert recovery_quote(db, cfg, lot, low, NOW, 300000) is None


def test_empty_skillup_book_needs_two_distinct_prior_books_or_a_confirmed_price(account_db):
    from wowquant.skillup_sales import recovery_quote
    from wowquant.tape import FLOW

    db, cfg = account_db
    lot = {**_enroll_gauntlets(db, cfg), "net_deposits_paid_copper": 0}
    book = {"ts": NOW, "tiers": {}, "complete": True, "ownershipSafe": True, "resultCount": 0}
    assert recovery_quote(db, cfg, lot, book, NOW, 300000) is None

    def earlier(ident, stamp, price):
        with db:
            db.execute("INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
                       (ident, stamp, stamp, cfg["house"], 7919, "item", 1,
                        json.dumps({"ts": stamp, "tiers": {"1": {"price": price, "qty": 1}}})))

    earlier("prior", NOW - 70, 4400)
    earlier("same-observation", NOW - 70, 4400)
    assert recovery_quote(db, cfg, lot, book, NOW, 300000) is None
    earlier("older", NOW - 150, 4200)
    quote = recovery_quote(db, cfg, lot, book, NOW, 300000)
    assert (quote["quote_evidence"], quote["target_copper"], quote["listing_hours"], quote["quantity"]) == (
        "empty_buyout_probe", 4200, 2, 1,
    )
    assert recovery_quote(db, cfg, lot, None, NOW, 300000) is None
    assert recovery_quote(db, cfg, lot, {**book, "resultCount": None}, NOW, 300000) is None
    assert recovery_quote(db, cfg, lot, {**book, "resultCount": 1}, NOW, 300000) is None
    assert recovery_quote(db, cfg, lot, {**book, "complete": False}, NOW, 300000) is None
    assert recovery_quote(db, cfg, lot, book, NOW + 901, 300000) is None
    bid_only = {**book, "tiers": {"1": {"price": 4400, "qty": 1, "bidOnly": True}}}
    assert recovery_quote(db, cfg, lot, bid_only, NOW, 300000) is None
    assert recovery_quote(db, cfg, {**lot, "failed_listing_units": 2}, book, NOW, 300000) is None

    with db:
        db.execute(
            "INSERT INTO history_points(provider,region,house,item,ts,observed_at,price,payload,digest) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (FLOW, cfg["region"], cfg["house"], 7919, NOW - 90, NOW - 90, 3950,
             '{"sure":1,"sure_trades":[[3950,1]]}', "confirmed-glove"),
        )
    assert recovery_quote(db, cfg, lot, book, NOW, 300000)["target_copper"] == 3950


def test_skillup_vendor_exit_requires_two_low_books_and_keeps_one(account_db):
    db, cfg = account_db
    save_account(db, cfg)
    save_report(db, cfg)
    _enroll_gauntlets(db, cfg)
    _save_skillup_counts(db, cfg, bank=0, bags=3, at=NOW - 40)
    save_book(db, cfg, 7919, NOW - 10)
    task = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert task["kind"] != "prepare_vendor"

    older_ts = NOW - 150
    with db:
        db.execute("INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
                   ("older-glove", older_ts, older_ts, cfg["house"], 7919, "item", 1,
                    json.dumps({"ts": older_ts, "tiers": {"1": {"price": 2400, "qty": 4}}})))
    task = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert task["kind"] == "prepare_vendor"
    assert task["merchant"] == "Thurman Mullby"
    sale = next_task(db, cfg, NOW, vendor_at=task["merchant"])["task"]
    assert sale["kind"] == "vendor_stock"
    assert (sale["quantity"], sale["reserved_quantity"], sale["minimum_total_vendor_copper"]) == (2, 1, 4952)


def test_expired_skillup_window_vendors_verified_bank_stock_without_a_quote(account_db):
    db, cfg = account_db
    save_account(db, cfg)
    save_report(db, cfg)
    _enroll_gauntlets(db, cfg)
    _save_skillup_counts(db, cfg, bank=12, bags=0, at=NOW - 40)
    with db:
        db.execute("UPDATE meta SET value=json_set(value,'$[0].target_at',?) WHERE key LIKE 'skillup_sales:%'",
                   (NOW - 1,))
    task = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert task["kind"] == "withdraw_bank_stock"
    assert task["exit_route"] == "vendor"
    assert (task["quantity"], task["reserved_quantity"]) == (4, 1)


def test_skillup_vendor_receipt_reduces_cap_and_preserves_proceeds(account_db):
    db, cfg = account_db
    save_account(db, cfg)
    save_report(db, cfg)
    _enroll_gauntlets(db, cfg)
    stamp = NOW - 20
    with db:
        db.execute("INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
                   ("vendor-sale", stamp, cfg["character"], "vsale", 7919, 2, 4952, 0, "exact", "{}"))
    _save_skillup_counts(db, cfg, bank=1, bags=0, at=NOW - 10)
    progress = next_task(db, cfg, NOW)["skillup_sales"][0]
    assert (progress["vendored_units"], progress["remaining_units"], progress["net_recovery_copper"]) == (2, 9, 4952)
    assert progress["available_bank"] == 0


def test_skillup_sale_rechecks_after_withdrawal_and_protects_last_glove(account_db):
    from wowquant.skillup_sales import progress
    from wowquant.store import saved

    db, cfg = account_db
    save_account(db, cfg)
    save_report(db, cfg)
    lot = _enroll_gauntlets(db, cfg)
    _save_skillup_counts(db, cfg, bank=12, bags=0, at=NOW - 40)
    book_at = NOW - 20
    book = {"ts": book_at, "tiers": {"1": {"price": 7500, "qty": 3}}}
    with db:
        db.execute("INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
                   ("gloves", book_at, book_at, cfg["house"], 7919, "item", 1, json.dumps(book)))
    task = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert task["kind"] == "withdraw_bank_stock"
    assert task["quantity"] == 1 and task["reserved_quantity"] == 1

    _save_skillup_counts(db, cfg, bank=11, bags=1, at=NOW + 1)
    task = next_task(db, cfg, NOW + 2, station="auction_house")["task"]
    assert task["kind"] == "refresh_books"
    assert task["game_command"] == "/wqscan 7919"

    book["ts"] = NOW + 3
    with db:
        db.execute("INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
                   ("gloves-after-bank", NOW + 3, NOW + 3, cfg["house"], 7919, "item", 1, json.dumps(book)))
    task = next_task(db, cfg, NOW + 4, station="auction_house")["task"]
    assert task["kind"] == "post_stock" and task["strategy"] == "blacksmithing_skillup"
    assert task["quantity"] == 1
    assert task["net_if_sold_copper"] > 2476

    _save_skillup_counts(db, cfg, bank=0, bags=1, at=NOW + 5)
    bag = current_bag_stock(db, cfg, NOW + 6)
    state = progress(db, cfg, saved(db), bag, [], NOW + 6, [lot])[0]
    assert (state["available_bank"], state["available_bags"]) == (0, 0)


def test_skillup_sales_do_not_count_one_auction_and_its_mail_twice(account_db):
    from wowquant.skillup_sales import progress
    from wowquant.store import saved

    db, cfg = account_db
    save_account(db, cfg)
    lot = _enroll_gauntlets(db, cfg)
    stamp = NOW - 5
    character, _, realm = cfg["character"].partition("-")
    with db:
        db.execute("INSERT INTO personal_auction_events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   ("sale-status", stamp, stamp, 1, 1, character, realm, cfg["house"],
                    "sold_status", 45022, 7919, 1, 4200, "{}"))
        db.execute("INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
                   ("sale-mail", stamp + 1, cfg["character"], "sale", 7919, 1, 4010, 20, "exact", '{"ah":"f"}'))
    bag = current_bag_stock(db, cfg, NOW)
    state = progress(db, cfg, saved(db), bag, [], NOW, [lot])[0]
    assert state["sold_units"] == state["settled_units"] == 1
    assert state["remaining_units"] == 10


def test_skillup_sale_collects_an_expired_listing_before_another_withdrawal(account_db):
    db, cfg = account_db
    save_account(db, cfg)
    save_report(db, cfg)
    _enroll_gauntlets(db, cfg)
    _save_skillup_counts(db, cfg, bank=11, bags=0, at=NOW - 40)
    character = cfg["character"]
    with db:
        db.execute(
            "UPDATE personal SET payload=json_set(payload,?,json(?),?,?) WHERE source='account'",
            (f'$.inventory."{character}".places.mail', '{"7919":1}', f'$.inventory."{character}".at.mail', NOW - 5),
        )
    task = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert task["kind"] == "collect_mail"
    assert task["strategy"] == "blacksmithing_skillup"
    assert task["quantity"] == 1


def test_empty_reconciled_mailbox_prioritizes_owned_stock_books_over_repeat_mail(account_db):
    db, cfg = account_db
    save_account(db, cfg, sale_delivery_at=NOW + 600)
    save_report(
        db, cfg, reviews=[owned_kit_review()],
        balance={"receivables": 5383, "blocking_reasons": ["reconcile after collecting mail"]},
    )
    changes = db.total_changes

    recommendation = next_task(db, cfg, NOW, station="mailbox")

    assert recommendation["schema"] == "wowquant.next_task.v1"
    task = recommendation["task"]
    assert task["kind"] == "refresh_books"
    assert task["station"] == "auction_house"
    assert KITS in [item["item"] for item in task["items"]]
    assert task["navigate_argv"][1:3] == ["navigate", "mailbox"]
    assert task["navigate_argv"][3] in {"AH", "auction_house", "auction house"}
    assert db.total_changes == changes


def test_collectible_mail_at_current_station_does_not_preempt_market_books(account_db):
    db, cfg = account_db
    save_account(db, cfg, mailbox_total=1)
    save_report(db, cfg, reviews=[owned_kit_review()])

    task = next_task(db, cfg, NOW, station="mailbox")["task"]

    assert task["kind"] == "refresh_books"
    assert task["station"] == "auction_house"
    assert task["navigate_argv"] == ["./wowq", "navigate", "mailbox", "auction_house"]


def test_recorded_sale_due_for_delivery_does_not_preempt_market_books(account_db):
    db, cfg = account_db
    save_account(db, cfg, sale_delivery_at=NOW - 20)
    save_report(db, cfg, reviews=[owned_kit_review()])

    task = next_task(db, cfg, NOW, station="auction_house")["task"]

    assert task["kind"] == "refresh_books"
    assert task["station"] == "auction_house"
    assert not task.get("navigate_argv")


@pytest.mark.parametrize(("mailbox_total", "sale_delivery_at"), [(1, None), (0, NOW - 20)])
@pytest.mark.parametrize("station", ["auction_house", "mailbox"])
def test_affordable_profitable_post_precedes_mail(
    account_db, mailbox_total, sale_delivery_at, station,
):
    db, cfg = account_db
    save_account(db, cfg, mailbox_total=mailbox_total, sale_delivery_at=sale_delivery_at)
    save_report(db, cfg, reviews=[owned_kit_review(kit_post())])
    save_book(db, cfg, KITS)

    decision = next_task(db, cfg, NOW, station=station)

    assert decision["task"]["kind"] == "post_stock"
    assert decision["task"]["item"] == KITS
    assert decision["account"]["spendable_cash_copper"] == 313605
    assert decision["account"]["receivables_copper"] > 0


@pytest.mark.parametrize(("mailbox_total", "sale_delivery_at"), [(1, None), (0, NOW - 20)])
@pytest.mark.parametrize("station", ["auction_house", "mailbox"])
def test_ready_mail_precedes_idle_wait(account_db, mailbox_total, sale_delivery_at, station):
    db, cfg = account_db
    save_account(db, cfg, mailbox_total=mailbox_total, sale_delivery_at=sale_delivery_at)
    save_report(db, cfg)

    task = next_task(db, cfg, NOW, station=station)["task"]

    assert task["kind"] == "collect_mail"
    assert task["station"] == "mailbox"
    assert not task.get("funds_task")
    assert not task.get("cash_shortfall_copper")
    if station == "mailbox":
        assert not task.get("navigate_argv")
    else:
        assert task["navigate_argv"] == ["./wowq", "navigate", station, "mailbox"]


@pytest.mark.parametrize("station", ["auction_house", "mailbox", "forge", "unknown"])
def test_idle_executor_waits_with_auction_house_open(account_db, station):
    db, cfg = account_db
    save_account(db, cfg, sale_delivery_at=NOW + 120)
    save_report(db, cfg)

    task = next_task(db, cfg, NOW, station=station)["task"]

    assert task["kind"] == "wait"
    assert task["station"] == "auction_house"
    assert task["recheck_at"] == NOW + 60
    checks = " ".join(task["checks"]).lower()
    assert "auction house" in checks and "open" in checks and "book" in checks
    if station in ("mailbox", "forge"):
        assert task["navigate_argv"] == ["./wowq", "navigate", station, "auction_house"]
    else:
        assert not task.get("navigate_argv")


def test_generic_inbox_contents_do_not_keep_executor_at_mailbox(account_db):
    db, cfg = account_db
    save_account(db, cfg, mailbox_total=1, mail_cash=0)
    save_report(db, cfg)

    task = next_task(db, cfg, NOW, station="mailbox")["task"]

    assert task["kind"] == "wait"
    assert task["station"] == "auction_house"
    assert task["navigate_argv"] == ["./wowq", "navigate", "mailbox", "auction_house"]


@pytest.mark.parametrize("seconds_to_mail", [None, 20])
def test_idle_executor_scans_relevant_book_when_there_is_time_before_mail(account_db, seconds_to_mail):
    db, cfg = account_db
    sale_delivery = NOW + seconds_to_mail if seconds_to_mail is not None else None
    save_account(db, cfg, sale_delivery_at=sale_delivery)
    refresh_at = NOW + 30
    book_at = refresh_at - cfg["max_depth_age_minutes"] * 60 - 1
    post = {**kit_post(), "paired_post_minus_hold_copper": 0}
    save_report(db, cfg, reviews=[owned_kit_review(post, book_at=book_at)])
    save_book(db, cfg, KITS, book_at)
    save_book(db, cfg, BRONZE)

    task = next_task(db, cfg, NOW, station="auction_house")["task"]

    assert task["station"] == "auction_house"
    if seconds_to_mail is None:
        assert task["kind"] == "refresh_books"
        assert task["scan_purpose"] == "idle"
        assert task["game_command"] == f"/wqscan {KITS}"
        assert task["items"] == [{"item": KITS, "name": "Basic Campfire Kit"}]
    else:
        assert task["kind"] == "wait"
        assert task["recheck_at"] == sale_delivery
        assert task["watch_items"] == [{
            "item": KITS, "name": "Basic Campfire Kit", "book_observed_at": book_at, "refresh_at": refresh_at,
        }]


def test_idle_scan_rotates_missing_and_old_books_in_short_batches(account_db):
    db, cfg = account_db
    save_account(db, cfg)
    character = cfg["character"].split("-", 1)[0]
    tin = 3576
    latest_scan = {"character": character, "house": cfg["house"], "startedAt": NOW - 3,
                   "finishedAt": NOW - 2, "items": [tin], "passed": [tin]}
    failed_scan = {"character": character, "house": cfg["house"], "startedAt": NOW - 25,
                   "finishedAt": NOW - 20, "items": [BRONZE], "passed": [], "failed": [BRONZE]}
    with db:
        db.execute("UPDATE personal SET payload=json_set(payload,'$.depthScan',json(?)) WHERE source='capture'",
                   (json.dumps(latest_scan),))
        db.execute("INSERT INTO personal_history VALUES (?,?,?,?,?)",
                   ("capture", "failed-bronze", NOW - 20, NOW - 20, json.dumps({"depthScan": failed_scan})))
    kit_book_at = NOW - 120
    post = {**kit_post(), "paired_post_minus_hold_copper": 0}
    plan = [
        {"item": item, "name": name, "key": f"flip:{item}", "strategy": "flip",
         "expected_pnl": 200, "execution_status": "BLOCKED"}
        for item, name in [(KITS, "Basic Campfire Kit"), (BRONZE, "Bronze Bar"),
                           (STONES, "Coarse Sharpening Stone"), (WOOD, "Simple Wood"), (tin, "Tin Bar")]
    ]
    save_report(db, cfg, plan=plan, reviews=[owned_kit_review(post, book_at=kit_book_at)])
    save_book(db, cfg, KITS, kit_book_at)
    save_book(db, cfg, WOOD, NOW - 75)
    save_book(db, cfg, tin, NOW - 2)

    task = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert task["scan_purpose"] == "idle"
    assert task["game_command"] == f"/wqscan {STONES} {KITS}"

    # A newer receipt for a different item leaves Bronze on cooldown.
    # Once its own cooldown expires, the still-missing book rotates back in.
    next_pass = next_task(db, cfg, NOW + 40, station="auction_house")["task"]
    assert next_pass["scan_purpose"] == "idle"
    assert next_pass["game_command"] == f"/wqscan {BRONZE} {STONES}"


def test_stale_empty_inbox_does_not_requeue_an_older_delivery(account_db):
    db, cfg = account_db
    mailbox_at = NOW - 3600 * cfg["max_balance_age_hours"] - 1
    save_account(db, cfg, sale_delivery_at=mailbox_at - 1)
    save_report(db, cfg)
    short_name = cfg["character"].split("-", 1)[0]
    with db:
        db.execute(
            "UPDATE personal SET payload=json_set(payload,?,?) WHERE source='capture'",
            (f'$.mailboxes."{short_name}".at', mailbox_at),
        )

    task = next_task(db, cfg, NOW, station="mailbox")["task"]

    assert task["kind"] == "wait"
    assert task["station"] == "auction_house"
    assert task["navigate_argv"] == ["./wowq", "navigate", "mailbox", "auction_house"]


@pytest.mark.parametrize(("mailbox_total", "mail_cash", "sale_delivery_at", "expected", "funds_post"), [
    (1, 5384, None, "collect_mail", True),
    (0, 0, NOW - 20, "collect_mail", True),
    (1, 69, None, "collect_mail", False),
    (0, 0, NOW + 120, "wait", False),
])
def test_mail_only_unlocks_an_unfunded_profitable_post_when_enough_is_deliverable(
    account_db, mailbox_total, mail_cash, sale_delivery_at, expected, funds_post,
):
    db, cfg = account_db
    save_account(db, cfg, mailbox_total=mailbox_total, mail_cash=mail_cash,
                 sale_delivery_at=sale_delivery_at, wallet_cash=100)
    save_report(db, cfg, reviews=[owned_kit_review(kit_post())])
    save_book(db, cfg, KITS)

    decision = next_task(db, cfg, NOW, station="auction_house")
    task = decision["task"]

    assert task["kind"] == expected
    assert decision["account"]["spendable_cash_copper"] == 100
    assert task.get("cash_shortfall_copper") == (70 if funds_post else None)
    assert task.get("funds_task") == ("post_stock" if funds_post else None)
    if expected == "collect_mail":
        assert task["station"] == "mailbox"
        assert task["navigate_argv"] == ["./wowq", "navigate", "auction_house", "mailbox"]
    else:
        assert not task.get("navigate_argv")


def test_mail_has_to_cover_both_the_cash_reserve_and_the_trade(account_db):
    db, cfg = account_db
    cfg["existing_relist_reserve_gold"] = 0.1
    save_account(db, cfg, mailbox_total=1, mail_cash=200, wallet_cash=100)
    save_report(db, cfg, reviews=[owned_kit_review(kit_post())])
    save_book(db, cfg, KITS)

    task = next_task(db, cfg, NOW, station="auction_house")["task"]

    assert task["kind"] == "collect_mail"
    assert not task.get("funds_task")
    assert not task.get("cash_shortfall_copper")


def test_non_auction_mail_does_not_unlock_a_trading_shortfall(account_db):
    db, cfg = account_db
    save_account(db, cfg, mailbox_total=1, wallet_cash=100)
    short_name = cfg["character"].split("-", 1)[0]
    with db:
        db.execute("UPDATE personal SET payload=json_set(payload,?,0) WHERE source='capture'",
                   (f'$.mailboxes."{short_name}".ahMoney',))
    save_report(db, cfg, reviews=[owned_kit_review(kit_post())])
    save_book(db, cfg, KITS)

    task = next_task(db, cfg, NOW, station="auction_house")["task"]

    assert task["kind"] == "wait"


@pytest.mark.parametrize(("wallet_cash", "mailbox_total", "price", "book_at", "extra_blockers", "funds_craft"), [
    (1000, 1, 49, BOOK_AT, [], True),
    (1200, 1, 49, BOOK_AT, [], False),
    (1000, 0, 49, BOOK_AT, [], False),
    (1000, 1, 51, BOOK_AT, [], False),
    (1000, 1, 49, NOW - 901, [], False),
    (1000, 1, 49, BOOK_AT, ["refresh output depth and confirm competing asks"], False),
])
def test_mail_can_unlock_a_revalidated_after_mail_craft_without_authorizing_it(
    account_db, wallet_cash, mailbox_total, price, book_at, extra_blockers, funds_craft,
):
    db, cfg = account_db
    save_account(db, cfg, mailbox_total=mailbox_total, sale_delivery_at=NOW + 120,
                 mail_cash=300, wallet_cash=wallet_cash)
    save_book(db, cfg, KITS, book_at)
    save_book(db, cfg, WOOD)
    conditional = {
        "strategy": "craft", "item": KITS, "name": "Basic Campfire Kit", "key": CRAFT_KEY,
        "output": 1, "quantity": 750, "batches": 750, "inputs": {WOOD: 1},
        "input_prices": {WOOD: 50}, "deposit": 1, "target": price, "expected_pnl": 5000,
        "blockers": ["hypothetical cash after collection",
                     "collect mail, refresh bags and wallet, and regenerate the craft contract", *extra_blockers],
    }
    save_report(db, cfg, after_mail={"plan": [conditional]})

    task = next_task(db, cfg, NOW, station="auction_house")["task"]

    assert task["kind"] == ("collect_mail" if mailbox_total else "wait")
    assert not task.get("command_argv")
    if funds_craft:
        assert task["item"] == KITS
        # 170 finished Kits and 571 Wood cover most of the lot. Only nine
        # units of Wood need purchasing at 50c each, plus the 750c deposit.
        assert task["cash_shortfall_copper"] == 200
    else:
        assert not task.get("funds_task")
        assert not task.get("cash_shortfall_copper")


def test_selected_relist_names_the_exact_mail_return_lot(account_db):
    db, cfg = account_db
    save_account(db, cfg, mailbox_total=1)
    save_book(db, cfg, STONES)
    save_report(db, cfg, reviews=[{
        "item": STONES, "name": "Coarse Sharpening Stone", "quantity": 40,
        "location": "auction", "auction_id": AUCTION_ID, "owned_observed_at": NOW - 200,
        "book_observed_at": BOOK_AT, "status": "REVIEW", "blockers": [],
        "recommended_action": {
            "action": "cancel_relist", "quantity": 40, "maximum_new_cash_copper": 100,
            "paired_robust_gain_copper": 900, "action_id": "stone-relist",
        },
    }])

    task = next_task(db, cfg, NOW, station="auction_house")["task"]

    assert task["kind"] == "cancel_listing"
    assert task["return_from_mail"] == {"auction_id": AUCTION_ID, "item": STONES, "quantity": 40}


def test_stale_wallet_requires_only_a_new_wallet_capture(account_db):
    db, cfg = account_db
    save_account(db, cfg)
    save_report(db, cfg)
    short_name = cfg["character"].split("-", 1)[0]
    with db:
        db.execute("UPDATE personal SET payload=json_set(payload,?,?) WHERE source='capture'",
                   (f'$.wallets."{short_name}".at', NOW - 3600 * cfg["max_balance_age_hours"] - 1))

    task = next_task(db, cfg, NOW, station="auction_house")["task"]

    assert task["kind"] == "refresh_wallet"
    assert task["station"] is None
    assert not task.get("navigate_argv")

    live = next_task(db, {**cfg, "executor_live_bags_enabled": True}, NOW, station="forge", include_compact=True)
    argv = ["./wowq", "collect", "--receipt", "--station", "forge", "--live-bags-after", str(NOW)]
    assert live["task"]["command_argv"] == live["compact_decision"]["command_argv"] == argv
    assert live["compact_decision"]["status"] == "ready"
    assert live["compact_decision"]["action"] == "refresh_wallet"
    assert live["compact_decision"]["navigate_argv"] is None
    assert "save_game_command" not in live["compact_decision"]


def test_missing_owned_auctions_requires_only_my_auctions_capture(account_db):
    db, cfg = account_db
    save_account(db, cfg)
    save_report(db, cfg)
    with db:
        db.execute("UPDATE personal SET payload=json_remove(payload,?) WHERE source='account'",
                   (f'$.auctionsByChar."{cfg["character"]}"',))

    task = next_task(db, cfg, NOW, station="mailbox")["task"]

    assert task["kind"] == "refresh_owned_auctions"
    assert task["station"] == "auction_house"
    assert task["navigate_argv"] == ["./wowq", "navigate", "mailbox", "auction_house"]

    live = next_task(db, {**cfg, "executor_live_owned_enabled": True}, NOW, station="mailbox", include_compact=True)
    compact = live["compact_decision"]
    argv = ["./wowq", "collect", "--receipt", "--station", "auction_house", "--live-owned-after", str(NOW)]
    assert live["task"]["command_argv"] == compact["command_argv"] == argv
    assert live["task"]["game_command"] == compact["game_command"] == "/wqcheckpoint"
    assert compact["status"] == "ready"
    assert compact["action"] == "refresh_owned_auctions"
    assert compact["navigate_argv"] == task["navigate_argv"]
    assert "save_game_command" not in compact


def test_stale_bag_capture_does_not_require_a_station_trip(account_db):
    db, cfg = account_db
    save_account(db, cfg)
    save_report(db, cfg)
    with db:
        db.execute("UPDATE personal SET payload=json_set(payload,?,?) WHERE source='account'",
                   (f'$.inventory."{cfg["character"]}".at.bags', NOW - 60 * cfg["max_depth_age_minutes"] - 1))

    response = next_task(db, cfg, NOW, station="forge", include_compact=True)
    task = response["task"]

    assert task["kind"] == "refresh_bags"
    assert task["station"] is None
    assert not task.get("navigate_argv")
    compact = response["compact_decision"]
    assert compact["status"] == "ready"
    assert compact["action"] == "refresh_bags"
    assert compact["navigate_argv"] is None
    assert compact["game_command"] == "/run ForeverProfiteer.Inventory:ReadBags()"
    assert compact["save_game_command"] == "/reload"
    assert compact["command_argv"] == ["./wowq", "collect"]
    assert compact["limits"] == {"capture_only": True, "trading_authorized": False}

    busy = next_task(
        db, cfg, NOW, station="forge", include_compact=True, in_flight={"queue_status": "crafting"},
    )["compact_decision"]
    assert busy["action"] == "wait_in_flight_action"
    assert busy["game_command"] is None
    assert "save_game_command" not in busy

    live_cfg = {**cfg, "executor_live_bags_enabled": True}
    live = next_task(db, live_cfg, NOW, station="forge", include_compact=True)
    argv = ["./wowq", "collect", "--receipt", "--station", "forge", "--live-bags-after", str(NOW)]
    assert live["task"]["command_argv"] == live["compact_decision"]["command_argv"] == argv
    assert live["compact_decision"]["action"] == "refresh_bags"
    assert "save_game_command" not in live["compact_decision"]


@pytest.mark.parametrize(("sale_delivery_at", "review_ready", "expected"), [
    (NOW + 30, True, "wait"),
    (0, True, "inspect_mail"),
    (0, False, "wait"),
])
def test_uncertain_receivables_require_mail_inspection_only_if_a_trade_needs_it(
    account_db, sale_delivery_at, review_ready, expected,
):
    db, cfg = account_db
    save_account(db, cfg, sale_delivery_at=sale_delivery_at)
    save_report(db, cfg, reviews=[owned_kit_review(kit_post())] if review_ready else [])
    save_book(db, cfg, KITS)
    character = cfg["character"]
    short_name = character.split("-", 1)[0]
    with db:
        db.execute("UPDATE personal SET payload=json_set(payload,?,?) WHERE source='account'",
                   (f'$.auctionsByChar."{character}".f.at', NOW - 25))
        db.execute("UPDATE personal SET payload=json_set(payload,?,?,?,?) WHERE source='capture'",
                   (f'$.wallets."{short_name}".amount', 313705, f'$.wallets."{short_name}".revision', 65))

    recommendation = next_task(db, cfg, NOW, station="auction_house")
    task = recommendation["task"]

    assert recommendation["account"]["funding_blockers"]
    assert task["kind"] == expected
    if expected == "wait":
        assert task["station"] == "auction_house"
        if sale_delivery_at > NOW:
            assert task["recheck_at"] == sale_delivery_at
    else:
        assert task["station"] == "mailbox"
        assert task["navigate_argv"] == ["./wowq", "navigate", "auction_house", "mailbox"]


def test_pending_sale_and_changed_wallet_do_not_preempt_independent_market_work(account_db):
    db, cfg = account_db
    save_account(db, cfg, sale_delivery_at=NOW + 600)
    save_report(db, cfg, reviews=[owned_kit_review(kit_post()), {
        **owned_kit_review(), "item": BRONZE, "name": "Bronze Bar", "quantity": 68,
    }])
    save_book(db, cfg, KITS)
    save_book(db, cfg, BRONZE, REPORT_TS + 1)
    short_name = cfg["character"].split("-", 1)[0]
    with db:
        db.execute("UPDATE personal SET payload=json_set(payload,?,?,?,?) WHERE source='capture'",
                   (f'$.wallets."{short_name}".amount', 313705, f'$.wallets."{short_name}".revision', 65))

    recommendation = next_task(db, cfg, NOW, station="auction_house")

    assert recommendation["task"]["kind"] == "refresh_report"
    assert recommendation["task"]["station"] is None
    assert recommendation["account"]["funding_blockers"]
    assert recommendation["account"]["spendable_cash_copper"] == 313705
    assert recommendation["account"]["receivables_copper"] == 5383


@pytest.mark.parametrize("review_ready", [False, True])
def test_recorded_posting_deposit_preserves_market_work_before_sale_delivery(account_db, review_ready):
    db, cfg = account_db
    save_account(db, cfg, sale_delivery_at=NOW + 600)
    book_at = BOOK_AT if review_ready else REPORT_TS + 1
    post = {**kit_post(), "action_id": "bronze-post", "quantity": 68} if review_ready else None
    save_report(db, cfg, reviews=[{
        **owned_kit_review(post, book_at=book_at), "item": BRONZE, "name": "Bronze Bar", "quantity": 68,
    }])
    save_book(db, cfg, BRONZE, book_at)
    character = cfg["character"]
    short_name = character.split("-", 1)[0]
    deposit_at = NOW - 50
    deposit = {"char": character, "type": "deposit", "itemID": KITS, "amount": 1,
               "ah": "f", "qty": 332, "t": deposit_at, "name": "Basic Campfire Kit"}
    with db:
        db.execute("UPDATE personal SET payload=json_set(payload,?,?,?,?) WHERE source='account'",
                   (f'$.inventory."{character}".places.bags."{BRONZE}"', 68,
                    f'$.auctionsByChar."{character}".f.at', NOW - 25))
        db.execute("UPDATE personal SET payload=json_set(payload,?,?,?,?) WHERE source='capture'",
                   (f'$.wallets."{short_name}".amount', 313604, f'$.wallets."{short_name}".revision', 65))
        db.execute("INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
                   ("verified-deposit", deposit_at, character, "deposit", KITS, 332, 1, 0,
                    "recorded", json.dumps(deposit)))
        db.execute("INSERT INTO personal_auction_events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   ("listing-created", deposit_at, NOW - 15, 1, 1, short_name, "?",
                    cfg["house"], "created_signal", 335867093, None, None, None, "{}"))

    recommendation = next_task(db, cfg, NOW, station="auction_house")

    assert recommendation["task"]["kind"] == ("post_stock" if review_ready else "refresh_report")
    assert recommendation["account"]["spendable_cash_copper"] == 313604
    assert recommendation["account"]["receivables_copper"] == 5383


@pytest.mark.parametrize(("book_age", "expected"), [(35, "post_stock"), (901, "refresh_books")])
def test_owned_stock_posting_requires_a_current_order_book(account_db, book_age, expected):
    db, cfg = account_db
    save_account(db, cfg)
    book_at = NOW - book_age
    save_report(db, cfg, reviews=[owned_kit_review(kit_post(), book_at=book_at)])
    save_book(db, cfg, KITS, book_at)

    task = next_task(db, cfg, NOW, station="auction_house")["task"]

    assert task["kind"] == expected
    assert task["station"] == "auction_house"
    assert not task.get("navigate_argv")


@pytest.mark.parametrize("confirmed_sales", [True, False])
def test_finished_stock_is_repriced_from_current_book_without_portfolio_report(account_db, confirmed_sales):
    from wowquant.balance import addon_balance

    db, cfg = account_db
    save_account(db, cfg)
    save_book(db, cfg, KITS, NOW - 5)
    save_report(db, cfg, reviews=[owned_kit_review()], balance=addon_balance(db, cfg, [], NOW))
    hour = REPORT_TS // 3600
    with db:
        db.execute(
            "INSERT INTO items (item,name,vendor,class,stack,bind_type) VALUES (?,?,?,?,?,?)",
            (KITS, "Basic Campfire Kit", 1, 7, 20, 0),
        )
        for h in range(hour - 7 * 24, hour + 1):
            stamp = h * 3600
            sales = 500 if confirmed_sales else 0
            quote = {"ts": stamp, "ask": 50, "second": 51, "listed": 500, "depth": 500,
                     "sure": sales, "low_trade": 50 if sales else None}
            db.execute("INSERT INTO history_points VALUES (?,?,?,?,?,?,?,?,?)",
                       (FLOW, cfg["region"], cfg["house"], KITS, stamp, REPORT_TS, str(h), 50, json.dumps(quote)))

    result = next_task(db, cfg, NOW, station="auction_house", include_compact=True)
    assert result["report_ts"] == REPORT_TS
    assert db.execute("SELECT COUNT(*) FROM reports").fetchone()[0] == 1
    task = result["task"]
    if not confirmed_sales:
        assert task["kind"] == "wait"
        assert task["station"] == "auction_house"
        return
    assert task["kind"] == "post_stock"
    assert task["quote_source"] == "owned_stock_live_book"
    assert task["book_observed_at"] == NOW - 5
    assert task["quantity"] == 170
    assert result["compact_decision"]["status"] == "ready"


def _setup_bank_only_finished_stock(
    db, cfg, *, bank_qty=500, bank_at=OWNED_AT, bag_qty=0, book_at=NOW - 5,
    free_slots=4, contract=None,
):
    from wowquant.balance import addon_balance

    save_account(db, cfg)
    character = cfg["character"]
    short_name, _, realm = character.partition("-")
    bag_places = {WOOD: 571, **({KITS: bag_qty} if bag_qty else {})}
    account = json.loads(db.execute("SELECT payload FROM personal WHERE source='account'").fetchone()[0])
    account["inventory"][character]["at"] = {"bags": OWNED_AT, "bank": bank_at}
    account["inventory"][character]["places"] = {
        "bags": bag_places,
        "bank": {KITS: bank_qty},
    }
    capture = json.loads(db.execute("SELECT payload FROM personal WHERE source='capture'").fetchone()[0])
    if free_slots is not None:
        capture["bagCapacity"] = {
            character: {
                "at": OWNED_AT, "complete": True, "house": cfg["house"],
                "character": short_name, "realm": realm,
                "ordinaryFreeSlots": free_slots, "ordinaryTotalSlots": 16,
                "counts": {str(item): qty for item, qty in bag_places.items()},
            },
        }
    with db:
        db.execute("UPDATE personal SET payload=? WHERE source='account'", (json.dumps(account),))
        db.execute("UPDATE personal SET payload=? WHERE source='capture'", (json.dumps(capture),))
    if book_at is not None:
        save_book(db, cfg, KITS, book_at)
    save_report(
        db, cfg, reviews=[owned_kit_review()],
        balance=addon_balance(db, cfg, [], NOW), contract=contract,
    )
    hour = REPORT_TS // 3600
    with db:
        db.execute(
            "INSERT INTO items (item,name,vendor,class,stack,bind_type) VALUES (?,?,?,?,?,?)",
            (KITS, "Basic Campfire Kit", 1, 7, 20, 0),
        )
        for h in range(hour - 7 * 24, hour + 1):
            stamp = h * 3600
            quote = {"ts": stamp, "ask": 50, "second": 51, "listed": 500, "depth": 500,
                     "sure": 500, "low_trade": 50}
            db.execute("INSERT INTO history_points VALUES (?,?,?,?,?,?,?,?,?)",
                       (FLOW, cfg["region"], cfg["house"], KITS, stamp, REPORT_TS, str(h), 50, json.dumps(quote)))


def test_bank_only_finished_stock_withdraws_then_posts_after_confirmed_bags(account_db):
    db, cfg = account_db
    _setup_bank_only_finished_stock(db, cfg, bank_qty=500, free_slots=4)

    first = next_task(db, cfg, NOW, station="auction_house", include_compact=True)
    task = first["task"]
    assert task["kind"] == "withdraw_bank_stock"
    assert task["station"] == "bank"
    assert task["navigate_argv"] == ["./wowq", "navigate", "auction_house", "bank"]
    assert task["item"] == KITS
    assert task["quantity"] == 80
    assert task["bank_units"] == 500
    assert task["bank_observed_at"] == OWNED_AT
    assert task["book_observed_at"] == NOW - 5
    assert task["strategy"] == "owned_inventory_bank_selldown"
    assert any("fresh next-task" in check for check in task["checks"])
    assert first["compact_decision"]["status"] == "fallback"
    assert first["compact_decision"]["fallback_to_legacy"] is True

    # Confirm bank-to-bag transfer without rebuilding the portfolio report.
    character = cfg["character"]
    transfer_at = NOW - 2
    account = json.loads(db.execute("SELECT payload FROM personal WHERE source='account'").fetchone()[0])
    account["inventory"][character]["at"] = {"bags": transfer_at, "bank": transfer_at}
    account["inventory"][character]["places"] = {
        "bags": {WOOD: 571, KITS: 80},
        "bank": {KITS: 420},
    }
    capture = json.loads(db.execute("SELECT payload FROM personal WHERE source='capture'").fetchone()[0])
    capture["bagCapacity"][character].update(
        at=transfer_at, ordinaryFreeSlots=0, counts={str(WOOD): 571, str(KITS): 80},
    )
    with db:
        db.execute("UPDATE personal SET payload=? WHERE source='account'", (json.dumps(account),))
        db.execute("UPDATE personal SET payload=? WHERE source='capture'", (json.dumps(capture),))

    second = next_task(db, cfg, NOW, station="auction_house", include_compact=True)
    assert db.execute("SELECT COUNT(*) FROM reports").fetchone()[0] == 1
    post = second["task"]
    assert post["kind"] == "post_stock"
    assert post["item"] == KITS
    assert post["quantity"] == 80
    assert post["quote_source"] == "owned_stock_live_book"
    assert second["compact_decision"]["status"] == "ready"


@pytest.mark.parametrize(("case", "expected_kind"), [
    ("missing_capacity", "refresh_bags"),
    ("expiring_book", "refresh_books"),
    ("stale_bank", None),
    ("locked", None),
])
def test_bank_finished_stock_blocks_missing_capacity_stale_or_locked(account_db, case, expected_kind):
    db, cfg = account_db
    kwargs = {"bank_qty": 500, "free_slots": 4}
    if case == "missing_capacity":
        kwargs["free_slots"] = None
    elif case == "expiring_book":
        kwargs["book_at"] = NOW - 800
    elif case == "stale_bank":
        kwargs["bank_at"] = NOW - int(25 * 3600)
    elif case == "locked":
        kwargs["contract"] = {"locked_units": {str(KITS): 1}}
    _setup_bank_only_finished_stock(db, cfg, **kwargs)

    result = next_task(db, cfg, NOW, station="auction_house", include_compact=True)
    task = result["task"]
    if expected_kind is not None:
        assert task["kind"] == expected_kind
    assert task["kind"] not in {"withdraw_bank_stock", "post_stock"}
    if case == "missing_capacity":
        assert "bag_capacity_missing" in (task.get("blockers") or [])
        assert result["compact_decision"]["status"] == "ready"
        assert result["compact_decision"]["action"] == "refresh_bags"


def test_bank_only_finished_stock_withdraws_with_protected_quest_item_in_bags(account_db):
    db, cfg = account_db
    _setup_bank_only_finished_stock(db, cfg, bank_qty=500, free_slots=4)
    cfg["restedxp_fallback_items"] = [WOOD]

    task = next_task(db, cfg, NOW, station="auction_house")["task"]

    assert task["kind"] == "withdraw_bank_stock"
    assert task["item"] == KITS
    assert task["quantity"] == 80


def test_owned_exit_uses_forward_recovery_instead_of_hold_mark(account_db):
    db, cfg = account_db
    save_account(db, cfg)
    save_book(db, cfg, KITS)
    action = {**kit_post(), "paired_post_minus_hold_copper": -50,
              "forward_exit_value_copper": 40, "exit_mode": "modeled_loss_aware_exit"}
    save_report(db, cfg, reviews=[owned_kit_review(action)])

    result = next_task(db, cfg, NOW, station="auction_house", include_compact=True)

    assert result["task"]["kind"] == "post_stock"
    assert result["task"]["quantity"] == 170
    assert result["task"]["conservative_value_copper"] == 40
    assert result["compact_decision"]["action"] == "post_stock"


@pytest.mark.parametrize("condition", ["eligible", "one_book", "craft_reserved", "better_ah_exit"])
def test_owned_stock_merchant_exit_requires_supported_recovery(account_db, condition):
    db, cfg = account_db
    save_account(db, cfg)
    save_book(db, cfg, KITS)
    contract = {"locked_units": {str(KITS): 1}} if condition == "craft_reserved" else None
    action = None
    if condition == "better_ah_exit":
        action = {**kit_post(), "forward_exit_value_copper": 40,
                  "paired_post_minus_hold_copper": -50, "exit_mode": "modeled_loss_aware_exit"}
    save_report(db, cfg, reviews=[owned_kit_review(action)], contract=contract)
    with db:
        db.execute(
            "INSERT INTO items (item,name,vendor,class,stack,bind_type) VALUES (?,?,?,?,?,?)",
            (KITS, "Basic Campfire Kit", 48, 7, 20, 0),
        )
        if condition != "one_book":
            prior_at = BOOK_AT - 120
            book = {"ts": prior_at, "tiers": {"1": {"price": 49, "qty": 220}}}
            db.execute(
                "INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
                ("older-kit-book", prior_at, prior_at, cfg["house"], KITS,
                 "commodity", 1, json.dumps(book)),
            )

    result = next_task(db, cfg, NOW, station="auction_house", include_compact=True)
    if condition != "eligible":
        assert result["task"]["kind"] not in {"prepare_vendor", "vendor_stock"}
        return
    assert result["task"]["kind"] == "prepare_vendor"
    assert result["compact_decision"]["fallback_to_legacy"]
    sale = next_task(db, cfg, NOW, vendor_at="Thurman Mullby")["task"]
    assert sale["kind"] == "vendor_stock"
    assert sale["strategy"] == "owned_inventory_vendor_exit"
    assert sale["quantity"] == 170
    assert sale["minimum_total_vendor_copper"] == 8160
    assert sale["estimated_bag_slots_freed"] == 9
    assert sale["recheck_by"] > NOW


@pytest.mark.parametrize("can_post_now", [True, False])
def test_short_posting_job_can_beat_higher_gross_value_craft(account_db, can_post_now):
    db, cfg = account_db
    save_account(db, cfg)
    save_book(db, cfg, KITS)
    bag = current_bag_stock(db, cfg, NOW)
    contract = {
        "schema": CRAFT_SCHEMA, "report_ts": REPORT_TS, "character": cfg["character"],
        "house": cfg["house"], "status": "CHECK_REQUIRED",
        "inventory_fingerprint": bag["fingerprint"], "inventory_observed_at": bag["observed_at"],
        "tickets": [{
            "ticket_key": CRAFT_KEY, "status": "CHECK_REQUIRED", "item": KITS,
            "name": "Basic Campfire Kit", "target_output_units": 670, "owned_output_units": 170,
            "craft_batches": 500, "craft_output_units": 500, "purchases": [],
            "new_input_cash_copper": 0, "post_deposit_copper": 670, "target_copper": 49,
        }],
    }
    craft = {"key": CRAFT_KEY, "strategy": "craft", "target": 49,
             "recipe": "1229737", "expected_pnl": 5000, "minutes": 0.05}
    reviews = [owned_kit_review(kit_post())] if can_post_now else []
    save_report(db, cfg, reviews=reviews, contract=contract, plan=[craft])

    task = next_task(db, cfg, NOW, station="auction_house")["task"]

    if can_post_now:
        assert task["kind"] == "post_stock"
    else:
        assert task["kind"] == "claim_craft"
        assert task["estimated_net_buy_units"] == 0
        assert task["craft_workflow"] == {"station": "auction_house", "list_while_crafting": True}
        assert any("While the queue runs" in check for check in task["checks"])
        assert task["command_argv"] == [
            "./wowq", "craft-claim", "--report-ts", str(REPORT_TS), "--ticket", CRAFT_KEY,
        ]
    assert db.execute("SELECT count(*) FROM craft_execution_claims").fetchone()[0] == 0


def test_open_claim_is_an_explicit_handoff_without_a_new_claim(account_db):
    db, cfg = account_db
    save_account(db, cfg)
    save_report(db, cfg, reviews=[owned_kit_review()])
    with db:
        db.execute(
            "INSERT INTO craft_execution_claims VALUES (?,?,?,?,?,?,NULL)",
            ("existing-claim", cfg["character"], cfg["house"], REPORT_TS,
             CRAFT_KEY, NOW - 5),
        )
    changes = db.total_changes

    task = next_task(db, cfg, NOW, station="auction_house")["task"]

    assert task["kind"] == "continue_claim"
    assert task["orders"][0]["craft_workflow"] == {"station": "auction_house", "list_while_crafting": True}
    assert any("defer travel, reloads" in check for check in task["checks"])
    assert db.total_changes == changes
    assert db.execute(
        "SELECT id, released_at FROM craft_execution_claims",
    ).fetchone()[:] == ("existing-claim", None)


@pytest.mark.parametrize(("vendor_at", "book_at", "kind"), [
    (None, BOOK_AT, "prepare_vendor"),
    ("Thurman Mullby", BOOK_AT, "claim_craft"),
    ("Thurman Mullby", NOW - 865, "refresh_books"),
])
def test_vendor_claim_requires_position_and_checkout_time(account_db, vendor_at, book_at, kind):
    db, cfg = account_db
    save_account(db, cfg)
    save_book(db, cfg, KITS, book_at)
    bag = current_bag_stock(db, cfg, NOW)
    contract = {
        "schema": CRAFT_SCHEMA, "report_ts": REPORT_TS, "character": cfg["character"],
        "house": cfg["house"], "status": "CHECK_REQUIRED",
        "inventory_fingerprint": bag["fingerprint"], "inventory_observed_at": bag["observed_at"],
        "tickets": [{
            "ticket_key": CRAFT_KEY, "status": "CHECK_REQUIRED", "item": KITS,
            "name": "Basic Campfire Kit", "target_output_units": 770, "owned_output_units": 170,
            "craft_batches": 600, "craft_output_units": 600, "target_copper": 49,
            "purchases": [{"item": WOOD, "quantity": 29, "source": "npc_vendor", "merchant": "Thurman Mullby",
                           "name": "Simple Wood", "quote_valid_until": NOW + 300}],
            "new_input_cash_copper": 1015, "post_deposit_copper": 770,
        }],
    }
    craft = {"key": CRAFT_KEY, "strategy": "craft", "item": KITS, "name": "Basic Campfire Kit",
             "target": 49, "recipe": "1229737", "expected_pnl": 5000, "minutes": 0.05}
    save_report(db, cfg, contract=contract, plan=[craft])

    task = next_task(db, cfg, NOW, station="auction_house", vendor_at=vendor_at)["task"]

    assert task["kind"] == kind
    if kind == "prepare_vendor":
        assert task["merchant"] == "Thurman Mullby"
        assert "command_argv" not in task
    if kind == "refresh_books":
        assert task["items"] == [{"item": KITS, "name": "Basic Campfire Kit"}]


@pytest.mark.parametrize("second_item,second_recipe,station,overlap", [
    (7964, 9918, "auction_house", True),
    (7071, 8768, "forge", False),
])
def test_next_task_previews_one_net_basket_and_recognizes_batch_lease(account_db, second_item, second_recipe,
                                                                     station, overlap, monkeypatch):
    from wowquant.craft_batch import claim_craft_batch
    from wowquant.operations import load_operation_profiles
    def measured_operations(path):
        profiles = load_operation_profiles(path)
        profiles[second_item, str(second_recipe)].update(cast_time_seconds=5.125, cast_time_verified_at=NOW - 1)
        return profiles

    monkeypatch.setattr("wowquant.next_task.load_operation_profiles", measured_operations)

    db, cfg = account_db
    save_account(db, cfg)
    second_key = f"craft:{second_item}:{second_recipe}"
    save_book(db, cfg, KITS)
    save_book(db, cfg, second_item)
    wood = {"ts": BOOK_AT, "tiers": {"1": {"price": 12, "qty": 800}}}
    with db:
        db.execute("INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
                   ("wood", BOOK_AT, BOOK_AT, cfg["house"], WOOD, "commodity", 1, json.dumps(wood)))
    template = {"strategy": "craft", "output": 1, "inputs": {WOOD: 1}, "input_prices": {WOOD: 15},
                "input_names": {WOOD: "Simple Wood"}, "cost": 15, "robust_pnl": 6,
                "expected_pnl": 3000, "target": 49, "deposit": 1, "listing_hours": 24, "forecast": {}}
    plan = [
        {**template, "item": KITS, "name": "Basic Campfire Kit", "key": CRAFT_KEY,
         "quantity": 900, "batches": 900, "forecast": {"ex_ante_estimates": {
             "modeled_batches": 900, "expected_cash_release_hours": 8.5,
             "expected_locked_copper_hours": 9000, "expected_robust_pnl_copper": 900,
         }}},
        {**template, "item": second_item, "name": "Test Kit", "key": second_key,
         "quantity": 150, "batches": 150},
    ]
    opening = opening_stock_plan(db, cfg, plan, REPORT_TS, [], [])
    contract = execution_contract(db, cfg, plan, opening, REPORT_TS, 313605)
    save_report(db, cfg, plan=plan, contract=contract)

    task = next_task(db, cfg, NOW, station="auction_house")["task"]

    assert task["kind"] == "claim_craft_batch"
    assert task["ticket_keys"] == [CRAFT_KEY, second_key]
    assert len(task["shopping_list"]) == 1
    assert task["shopping_list"][0]["quantity"] == 309
    # The shopping allocation remains tied to ticket order. The executor
    # receives the separate craft queue in economic service order.
    legacy, first = task["orders"]
    assert [legacy["ticket_key"], first["ticket_key"]] == [second_key, CRAFT_KEY]
    assert [first["owned_inputs"].get(WOOD, 0), legacy["owned_inputs"].get(WOOD, 0)] == [571, 0]
    estimates = first["forecast_assumptions"]
    assert estimates["modeled_batches"] == first["craft_batches"] == 730
    assert estimates["expected_cash_release_hours"] == 8.5
    assert estimates["expected_locked_copper_hours"] == 7300
    assert estimates["robust_pnl_per_copper_hour"] == 0.1
    assert "forecast_assumptions" not in legacy
    assert legacy["craft_queue_ahead_seconds"] == 0
    assert first["craft_queue_ahead_seconds"] == legacy["craft_work_seconds"]
    assert legacy["craft_cast_time_seconds"] == 5.125
    assert legacy["craft_work_seconds"] == pytest.approx(5.125 * legacy["craft_batches"])
    assert task["craft_work_seconds"] == pytest.approx(first["craft_work_seconds"] + legacy["craft_work_seconds"])
    assert [row["craft_workflow"] for row in task["orders"]] == [
        {"station": station, "list_while_crafting": overlap},
        {"station": "auction_house", "list_while_crafting": True},
    ]
    assert db.execute("SELECT count(*) FROM craft_execution_claims").fetchone()[0] == 0
    claim = claim_craft_batch(db, cfg, REPORT_TS, NOW, ticket_keys=task["ticket_keys"])
    assert claim["status"] == "CLAIMED"
    with db:
        db.execute("INSERT INTO reports VALUES (?, ?, ?)", (REPORT_TS + 1, "new", "{}"))
    continued = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert continued["kind"] == "continue_claim"
    assert continued["claim"]["id"] == claim["claim_id"]
    assert set(continued["claim"]["ticket_keys"]) == {CRAFT_KEY, second_key}
    assert {order["ticket_key"]: order["craft_workflow"] for order in continued["orders"]} == {
        order["ticket_key"]: order["craft_workflow"] for order in task["orders"]
    }


@pytest.mark.parametrize(("forge_profit", "first_item"), [(620, KITS), (6500, 7071)])
def test_auction_side_craft_priority_uses_margin_and_travel(account_db, monkeypatch, forge_profit, first_item):
    db, cfg = account_db
    save_account(db, cfg)
    # Equal cast time and current books, and only the forge order needs travel.
    # A sufficiently better margin can still pay for that trip.
    from wowquant.next_task import _Decision
    monkeypatch.setattr("wowquant.next_task._travel", lambda source, target: 0 if source == target else 90)
    monkeypatch.setattr(_Decision, "craft_cast_time_seconds", lambda *args, **kwargs: 10)
    for item in (KITS, 7071, WOOD):
        save_book(db, cfg, item)
    with db:
        db.execute(
            "UPDATE depth SET payload=json_set(payload,'$.tiers.1.price',12,'$.tiers.1.qty',800) WHERE item=?",
            (WOOD,),
        )
    save_report(db, cfg, contract={"tickets": [
        {"status": "CHECK_REQUIRED", "purchases": []}, {"status": "CHECK_REQUIRED", "purchases": []},
    ]})
    checks = [(KITS, CRAFT_KEY, 600), (7071, "craft:7071:8768", forge_profit)]
    preview = {
        "status": "CHECK_REQUIRED", "ticket_keys": [key for _, key, _ in checks],
        "orders": [{"item": item, "ticket_key": key, "name": key, "craft_batches": 10,
                    "conservative_craft_value_copper": profit} for item, key, profit in checks],
        "purchases": [], "quoted_new_input_cash_copper": 0, "new_input_cash_copper": 0,
        "post_deposit_copper": 0, "purchase_cap_valid_until": NOW + 100,
    }
    monkeypatch.setattr("wowquant.craft_batch.preview_craft_batch", lambda *args, **kwargs: preview)
    task = _Decision(db, cfg, NOW, "auction_house", None).craft_batch_task()
    assert task["orders"][0]["item"] == first_item
    assert task["orders"][0]["priority_copper_per_service_minute"] > task["orders"][1]["priority_copper_per_service_minute"]
    assert task["ticket_keys"] == preview["ticket_keys"]


def test_finish_owned_portable_craft_uses_auction_house_and_requires_an_approved_exit(account_db):
    db, cfg = account_db
    save_account(db, cfg)
    save_book(db, cfg, KITS)
    save_book(db, cfg, WOOD)
    save_report(db, cfg, raw_reviews=[{
        "status": "REVIEW", "recipe": "279981:1229737", "output_item": KITS,
        "output_name": "Basic Campfire Kit", "recommended_action": {
            "action": "finish_craft", "action_id": "finish-kit", "batches": 200,
            "quantity": 200, "owned_reagents": {WOOD: 200}, "missing_reagents": {},
            "maximum_new_cash_copper": 200, "paired_craft_minus_resale_copper": 2000,
        },
    }])

    task = next_task(db, cfg, NOW, station="mailbox")["task"]

    assert task["kind"] == "finish_owned_craft"
    assert task["navigate_argv"] == ["./wowq", "navigate", "mailbox", "auction_house"]
    assert task["craft_workflow"] == {"station": "auction_house", "list_while_crafting": True}
    assert any("Request a posting decision at a safe stop" in check for check in task["checks"])

    live_cfg = {**cfg, "executor_live_bags_enabled": True}
    live = next_task(db, live_cfg, NOW, station="mailbox", include_compact=True, canaries={"posting": True})
    step = live["compact_decision"]
    assert step["action"] == "finish_owned_craft" and step["status"] == "ready"
    assert live["task"]["after_craft"] == step["after_craft"] == {
        "capture_transport": "passive_character_feed",
        "requires_native_queue_idle": True,
        "command_argv": ["./wowq", "collect", "--receipt", "--station", "auction_house",
                         "--live-bags-after", str(NOW)],
    }
    assert "after_craft.command_argv" in step["reason"]
    assert not any("reload" in check for check in live["task"]["checks"])


@pytest.mark.parametrize("unit_price,expected,already_captured", [
    (12, "claim_craft_batch", False), (30, "wait", False), (12, "claim_craft_batch", True),
])
def test_one_price_pass_requotes_a_selected_trade_or_waits(account_db, unit_price, expected, already_captured):
    from wowquant.craft_batch import claim_craft_batch

    db, cfg = account_db
    save_account(db, cfg)
    started_at = NOW - 8
    scan = {"house": cfg["house"], "character": cfg["character"].split("-")[0],
            "startedAt": started_at, "finishedAt": NOW - 2, "complete": 2,
            "items": {"1": KITS, "2": WOOD}, "passed": {"1": KITS, "2": WOOD}}
    if already_captured:
        scan.update(items={"1": BRONZE}, passed={"1": BRONZE}, complete=1)
    book_at = NOW - (15 if already_captured else 2)
    save_book(db, cfg, KITS, book_at)
    wood = {"ts": book_at, "tiers": {"1": {"price": unit_price, "qty": 800}}}
    with db:
        db.execute("UPDATE personal SET payload=json_set(payload,'$.depthScan',json(?)) WHERE source='capture'",
                   (json.dumps(scan),))
        if unit_price > 15:
            db.execute("UPDATE personal SET payload=json_set(payload,?,0) WHERE source='account'",
                       (f'$.inventory."{cfg["character"]}".places.bags."{WOOD}"',))
        db.execute("INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
                   ("wood", book_at, book_at, cfg["house"], WOOD, "commodity", 1, json.dumps(wood)))
    trade = {"key": CRAFT_KEY, "item": KITS, "name": "Basic Campfire Kit", "strategy": "craft",
             "output": 1, "quantity": 900, "batches": 900, "inputs": {WOOD: 1}, "input_prices": {WOOD: 15},
             "input_names": {WOOD: "Simple Wood"}, "cost": 15, "robust_pnl": 6, "expected_pnl": 5400,
             "target": 49, "deposit": 1, "listing_hours": 24, "forecast": {}}
    original = {"status": "BLOCKED", "tickets": [{"ticket_key": CRAFT_KEY, "item": KITS, "name": trade["name"],
                "status": "BLOCKED", "purchases": [], "ingredients": []}]}
    save_report(db, cfg, plan=[trade], contract=original)

    task = next_task(db, cfg, NOW, station="auction_house")["task"]

    assert task["kind"] == expected
    if expected == "claim_craft_batch":
        assert task["ticket_keys"] == [CRAFT_KEY]
        assert str(started_at) in task["command_argv"]
        assert task["shopping_list"][0]["quantity"] == 159
        claim = claim_craft_batch(db, cfg, REPORT_TS, NOW, [CRAFT_KEY], after_scan=started_at)
        assert claim["status"] == "CLAIMED"
    else:
        assert "price-check pass" in task["reason"]


def test_blocked_craft_requests_market_evidence_for_net_deficit_only(account_db):
    db, cfg = account_db
    save_account(db, cfg)
    save_book(db, cfg, KITS)
    contract = {
        "status": "BLOCKED",
        "tickets": [{
            "ticket_key": CRAFT_KEY, "item": KITS, "name": "Basic Campfire Kit",
            "status": "BLOCKED", "purchases": [],
            "ingredients": [
                {"item": WOOD, "name": "Simple Wood", "net_buy_quantity": 0},
                {"item": 2840, "name": "Copper Bar", "net_buy_quantity": 3},
            ],
        }],
    }
    craft = {"key": CRAFT_KEY, "strategy": "craft", "expected_pnl": 50}
    save_report(db, cfg, contract=contract, plan=[craft])

    task = next_task(db, cfg, NOW, station="auction_house")["task"]

    assert task["kind"] == "refresh_books"
    assert task["items"] == [{"item": 2840, "name": "Copper Bar"}]
    assert "command_argv" not in task


@pytest.mark.parametrize(
    ("unit_price", "sale_delivery_at", "station", "expected_kind"),
    [
        (12, NOW + 250, "auction_house", "inspect_mail"),
        (12, NOW + 250, "mailbox", "inspect_mail"),
        (12, NOW + 30, "auction_house", "wait"),
        (12, NOW + 30, "mailbox", "inspect_mail"),
        (30, NOW + 250, "auction_house", "wait"),
    ],
)
def test_post_scan_unsynced_receivables_inspects_mail_only_when_opening_is_executable(
    account_db, unit_price, sale_delivery_at, station, expected_kind,
):
    db, cfg = account_db
    save_account(db, cfg, sale_delivery_at=sale_delivery_at)
    character = cfg["character"]
    short_name = character.split("-", 1)[0]
    started_at = NOW - 8
    scan = {"house": cfg["house"], "character": short_name,
            "startedAt": started_at, "finishedAt": NOW - 2, "complete": 2,
            "items": {"1": KITS, "2": WOOD}, "passed": {"1": KITS, "2": WOOD}}
    book_at = NOW - 2
    save_book(db, cfg, KITS, book_at)
    wood = {"ts": book_at, "tiers": {"1": {"price": unit_price, "qty": 800}}}
    with db:
        db.execute(
            "UPDATE personal SET payload=json_set(payload,'$.depthScan',json(?),?,?,?,?) WHERE source='capture'",
            (json.dumps(scan),
             f'$.wallets."{short_name}".amount', 313705,
             f'$.wallets."{short_name}".revision', 65),
        )
        if unit_price > 15:
            db.execute("UPDATE personal SET payload=json_set(payload,?,0) WHERE source='account'",
                       (f'$.inventory."{character}".places.bags."{WOOD}"',))
        db.execute("INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
                   ("wood", book_at, book_at, cfg["house"], WOOD, "commodity", 1, json.dumps(wood)))
    trade = {"key": CRAFT_KEY, "item": KITS, "name": "Basic Campfire Kit", "strategy": "craft",
             "output": 1, "quantity": 900, "batches": 900, "inputs": {WOOD: 1}, "input_prices": {WOOD: 15},
             "input_names": {WOOD: "Simple Wood"}, "cost": 15, "robust_pnl": 6, "expected_pnl": 5400,
             "target": 49, "deposit": 1, "listing_hours": 24, "forecast": {}}
    original = {"status": "BLOCKED", "tickets": [{"ticket_key": CRAFT_KEY, "item": KITS, "name": trade["name"],
                "status": "BLOCKED", "purchases": [], "ingredients": []}]}
    save_report(db, cfg, plan=[trade], contract=original)

    recommendation = next_task(db, cfg, NOW, station=station)
    task = recommendation["task"]

    assert recommendation["account"]["funding_blockers"]
    assert task["kind"] == expected_kind
    if expected_kind == "inspect_mail":
        assert task["station"] == "mailbox"
        assert task["funds_task"] == "claim_craft_batch"
        assert task["item"] == KITS
        assert task["ticket_keys"] == [CRAFT_KEY]
        if station == "mailbox":
            assert not task.get("navigate_argv")
        else:
            assert task["navigate_argv"] == ["./wowq", "navigate", station, "mailbox"]
    else:
        assert task["station"] == "auction_house"
        if unit_price > 15:
            assert "price-check pass" in task["reason"]
        else:
            assert task["recheck_at"] == sale_delivery_at


def test_continue_claim_computes_partial_and_completed_progress_for_repriced_batch(account_db):
    from wowquant.craft_batch import claim_craft_batch

    db, cfg = account_db
    save_account(db, cfg)
    character = cfg["character"]
    short_name = character.split("-", 1)[0]
    started_at = NOW - 8
    scan = {"house": cfg["house"], "character": short_name,
            "startedAt": started_at, "finishedAt": NOW - 2, "complete": 2,
            "items": {"1": KITS, "2": WOOD}, "passed": {"1": KITS, "2": WOOD}}
    book_at = NOW - 2
    save_book(db, cfg, KITS, book_at)
    wood = {"ts": book_at, "tiers": {"1": {"price": 12, "qty": 800}}}
    with db:
        db.execute("UPDATE personal SET payload=json_set(payload,'$.depthScan',json(?)) WHERE source='capture'",
                   (json.dumps(scan),))
        db.execute("INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
                   ("wood", book_at, book_at, cfg["house"], WOOD, "commodity", 1, json.dumps(wood)))
    trade = {"key": CRAFT_KEY, "item": KITS, "name": "Basic Campfire Kit", "strategy": "craft",
             "output": 1, "quantity": 900, "batches": 900, "inputs": {WOOD: 1}, "input_prices": {WOOD: 15},
             "input_names": {WOOD: "Simple Wood"}, "cost": 15, "robust_pnl": 6, "expected_pnl": 5400,
             "target": 49, "deposit": 1, "listing_hours": 24, "forecast": {}}
    original = {"status": "BLOCKED", "tickets": [{"ticket_key": CRAFT_KEY, "item": KITS, "name": trade["name"],
                "status": "BLOCKED", "purchases": [], "ingredients": []}]}
    save_report(db, cfg, plan=[trade], contract=original)

    claim = claim_craft_batch(db, cfg, REPORT_TS, NOW, [CRAFT_KEY], after_scan=started_at)
    assert claim["status"] == "CLAIMED"
    assert claim["orders"][0]["craft_output_units"] == 730

    # Pre-claim bag snapshot (NOW - 40 <= claimed_at NOW): do not guess progress, still report verified bag count.
    pre = next_task(db, cfg, NOW + 1, station="auction_house")["task"]
    assert pre["kind"] == "continue_claim"
    order = pre["orders"][0]
    assert order["name"] == "Basic Campfire Kit"
    assert order["planned_output_units"] == 730
    assert order["progress"]["status"] == "awaiting_post_claim_capture"
    assert order["progress"]["bag_output_units"] == 170
    assert order["progress"]["remaining_craft_units"] is None

    # Crafted 200 new units into bags (170 baseline + 200 = 370).
    with db:
        db.execute(
            "UPDATE personal SET payload=json_set(payload,?,?,?,?) WHERE source='account'",
            (f'$.inventory."{character}".at.bags', NOW + 5,
             f'$.inventory."{character}".places.bags."{KITS}"', 370),
        )
    partial_bags = next_task(db, cfg, NOW + 6, station="auction_house")["task"]["orders"][0]["progress"]
    assert partial_bags["status"] == "verified"
    assert partial_bags["bag_output_units"] == 370
    assert partial_bags["posted_output_units"] == 0
    assert partial_bags["completed_output_units"] == 200
    assert partial_bags["remaining_craft_units"] == 530
    assert partial_bags["remaining_craft_batches"] == 530
    assert partial_bags["remaining_craft_work_seconds"] == 530 * partial_bags["craft_cast_time_seconds"]

    # Posted 400 units (including the 170 baseline + 230 new) and crafted 100 more (70 left in bags -> 300 net crafted).
    with db:
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("dep-1", NOW + 10, character, "deposit", KITS, 400, 400, 0, "recorded", json.dumps({"ah": "f"})),
        )
        db.execute(
            "UPDATE personal SET payload=json_set(payload,?,?,?,?) WHERE source='account'",
            (f'$.inventory."{character}".at.bags', NOW + 12,
             f'$.inventory."{character}".places.bags."{KITS}"', 70),
        )
    partial_posted = next_task(db, cfg, NOW + 13, station="auction_house")["task"]["orders"][0]["progress"]
    assert partial_posted["status"] == "verified"
    assert partial_posted["bag_output_units"] == 70
    assert partial_posted["posted_output_units"] == 400
    assert partial_posted["completed_output_units"] == 300
    assert partial_posted["remaining_craft_units"] == 430

    # Finished crafting and posted the remaining 500 units (900 total posted, 0 in bags -> 730 net crafted, 0 left).
    with db:
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("dep-2", NOW + 20, character, "deposit", KITS, 500, 500, 0, "recorded", json.dumps({"ah": "f"})),
        )
        db.execute(
            "UPDATE personal SET payload=json_set(payload,?,?,?,?) WHERE source='account'",
            (f'$.inventory."{character}".at.bags', NOW + 22,
             f'$.inventory."{character}".places.bags."{KITS}"', 0),
        )
    done_task = next_task(db, cfg, NOW + 23, station="auction_house")["task"]
    done_progress = done_task["orders"][0]["progress"]
    assert done_progress["status"] == "verified"
    assert done_progress["bag_output_units"] == 0
    assert done_progress["posted_output_units"] == 900
    assert done_progress["completed_output_units"] == 730
    assert done_progress["remaining_craft_units"] == 0
    assert done_progress["remaining_craft_batches"] == 0
    assert any("still in flight" in check for check in done_task["checks"])
    assert "0 of 730 left to craft in saved state" in done_task["reason"]

    # Also verify all_crafted when unlisted units remain in bags: must NOT blanket-authorize posting total bag count.
    with db:
        db.execute(
            "UPDATE personal SET payload=json_set(payload,?,?) WHERE source='account'",
            (f'$.inventory."{character}".places.bags."{KITS}"', 170),
        )
    done_with_bags = next_task(db, cfg, NOW + 24, station="auction_house")["task"]
    assert done_with_bags["orders"][0]["progress"]["remaining_craft_units"] == 0
    assert any("pre-claim or non-claim stock" in check for check in done_with_bags["checks"])
    assert any("still in flight" in check for check in done_with_bags["checks"])


def test_continue_claim_handles_old_stale_and_ambiguous_evidence_without_guessing(account_db):
    from wowquant.craft_batch import claim_craft_batch

    db, cfg = account_db
    save_account(db, cfg)
    character = cfg["character"]
    save_report(db, cfg, reviews=[owned_kit_review()])
    # 1. Old/unpersisted claim (no craft_execution_claim_orders row): still report verified bag count, never guess.
    with db:
        db.execute(
            "INSERT INTO craft_execution_claims VALUES (?,?,?,?,?,?,NULL)",
            ("legacy-claim", character, cfg["house"], REPORT_TS, CRAFT_KEY, NOW - 5),
        )
    legacy_order = next_task(db, cfg, NOW, station="auction_house")["task"]["orders"][0]
    assert legacy_order["name"] == "Basic Campfire Kit"
    assert legacy_order["planned_output_units"] is None
    assert legacy_order["progress"]["status"] == "unpersisted_claim"
    assert legacy_order["progress"]["bag_output_units"] == 170
    assert legacy_order["progress"]["remaining_craft_units"] is None
    assert legacy_order["progress"]["reason"]

    # Replace with a persisted batch claim to test stale, listing-attributed, and ambiguous evidence.
    with db:
        db.execute("UPDATE craft_execution_claims SET released_at=?", (NOW,))
        db.execute("DELETE FROM reports")
    short_name = character.split("-", 1)[0]
    started_at = NOW - 8
    scan = {"house": cfg["house"], "character": short_name,
            "startedAt": started_at, "finishedAt": NOW - 2, "complete": 2,
            "items": {"1": KITS, "2": WOOD}, "passed": {"1": KITS, "2": WOOD}}
    save_book(db, cfg, KITS, NOW - 2)
    wood = {"ts": NOW - 2, "tiers": {"1": {"price": 12, "qty": 800}}}
    with db:
        db.execute("UPDATE personal SET payload=json_set(payload,'$.depthScan',json(?)) WHERE source='capture'",
                   (json.dumps(scan),))
        db.execute("INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
                   ("wood", NOW - 2, NOW - 2, cfg["house"], WOOD, "commodity", 1, json.dumps(wood)))
    trade = {"key": CRAFT_KEY, "item": KITS, "name": "Basic Campfire Kit", "strategy": "craft",
             "output": 1, "quantity": 900, "batches": 900, "inputs": {WOOD: 1}, "input_prices": {WOOD: 15},
             "input_names": {WOOD: "Simple Wood"}, "cost": 15, "robust_pnl": 6, "expected_pnl": 5400,
             "target": 49, "deposit": 1, "listing_hours": 24, "forecast": {}}
    save_report(db, cfg, plan=[trade], contract={"status": "BLOCKED", "tickets": [
        {"ticket_key": CRAFT_KEY, "item": KITS, "name": trade["name"], "status": "BLOCKED",
         "purchases": [], "ingredients": []},
    ]})
    assert claim_craft_batch(db, cfg, REPORT_TS, NOW, [CRAFT_KEY], after_scan=started_at)["status"] == "CLAIMED"

    # 2. Attributable post-claim active listing (without ledger deposit) when auction_at <= bag_at.
    with db:
        db.execute(
            "UPDATE personal SET payload=json_set(payload,?,?,?,json(?),?,?) WHERE source='account'",
            (f'$.auctionsByChar."{character}".f.at', NOW + 10,
             f'$.auctionsByChar."{character}".f.rows."9"',
             json.dumps({"1": KITS, "2": 200, "3": 49, "4": "lowest", "5": NOW + 7000, "6": 999001, "7": 200}),
             f'$.inventory."{character}".at.bags', NOW + 12),
        )
    listed_prog = next_task(db, cfg, NOW + 13, station="auction_house")["task"]["orders"][0]["progress"]
    assert listed_prog["status"] == "verified"
    assert listed_prog["posted_output_units"] == 200
    assert listed_prog["remaining_craft_units"] == 530

    # 3. Auction snapshot newer than bags -> stale_inventory (must not double-count).
    with db:
        db.execute(
            "UPDATE personal SET payload=json_set(payload,?,?) WHERE source='account'",
            (f'$.auctionsByChar."{character}".f.at', NOW + 15),
        )
    stale_prog = next_task(db, cfg, NOW + 16, station="auction_house")["task"]["orders"][0]["progress"]
    assert stale_prog["status"] == "stale_inventory"
    assert stale_prog["remaining_craft_units"] is None

    # 4. Cancelled ledger event after baseline -> ambiguous (never guess), still report verified bag count.
    with db:
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("cancel-1", NOW + 18, character, "cancelled", KITS, 50, 0, 0, "recorded", json.dumps({"ah": "f"})),
        )
        db.execute(
            "UPDATE personal SET payload=json_set(payload,?,?) WHERE source='account'",
            (f'$.inventory."{character}".at.bags', NOW + 20),
        )
    ambig_prog = next_task(db, cfg, NOW + 21, station="auction_house")["task"]["orders"][0]["progress"]
    assert ambig_prog["status"] == "ambiguous"
    assert ambig_prog["bag_output_units"] == 170
    assert ambig_prog["remaining_craft_units"] is None
    assert ambig_prog["reason"]


def test_passive_character_feed_tracks_shared_materials_and_gates_stale_or_small_stock(account_db, tmp_path):
    from wowquant.craft_batch import claim_craft_batch

    db, cfg = account_db
    state_file = tmp_path / "character-state.json"
    cfg["passive_character_state_path"] = str(state_file)
    save_account(db, cfg)
    character = cfg["character"]
    name, _, realm = character.partition("-")
    second_item, second_recipe = 7964, 9918
    second_key = f"craft:{second_item}:{second_recipe}"
    save_book(db, cfg, KITS)
    save_book(db, cfg, second_item)
    wood = {"ts": BOOK_AT, "tiers": {"1": {"price": 12, "qty": 800}}}
    with db:
        db.execute("INSERT INTO depth VALUES (?,?,?,?,?,?,?,?)",
                   ("wood", BOOK_AT, BOOK_AT, cfg["house"], WOOD, "commodity", 1, json.dumps(wood)))
    template = {"strategy": "craft", "output": 1, "inputs": {WOOD: 1}, "input_prices": {WOOD: 15},
                "input_names": {WOOD: "Simple Wood"}, "cost": 15, "robust_pnl": 6,
                "expected_pnl": 3000, "target": 49, "deposit": 1, "listing_hours": 24, "forecast": {}}
    plan = [
        {**template, "item": KITS, "name": "Basic Campfire Kit", "key": CRAFT_KEY,
         "quantity": 900, "batches": 900},
        {**template, "item": second_item, "name": "Solid Sharpening Stone", "key": second_key,
         "quantity": 150, "batches": 150},
    ]
    opening = opening_stock_plan(db, cfg, plan, REPORT_TS, [], [])
    contract = execution_contract(db, cfg, plan, opening, REPORT_TS, 313605)
    save_report(db, cfg, plan=plan, contract=contract)

    # Before claiming, a fresher passive polling timestamp must NOT invalidate report claim fingerprints.
    state_file.write_text(json.dumps({
        "bags": f"WQ1|{name}|{realm}|{cfg['house']}|bags|{NOW - 2}|313605|{KITS},170;{WOOD},571",
    }))
    pre_claim = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert pre_claim["kind"] == "claim_craft_batch"

    claim = claim_craft_batch(db, cfg, REPORT_TS, NOW, [CRAFT_KEY, second_key])
    assert claim["status"] == "CLAIMED"
    # Expire DB bags so only the passive feed is fresh.
    with db:
        db.execute("UPDATE personal SET payload=json_remove(payload,?) WHERE source='account'",
                   (f'$.inventory."{character}"',))

    # 1. Partial shared stock in passive feed (matching saved wallet 313605):
    # 780 WOOD covers all 730 Kits + only 50 of 150 Stones.
    state_file.write_text(json.dumps({
        "bags": f"WQ1|{name}|{realm}|{cfg['house']}|bags|{NOW + 10}|313605|{KITS},170;{WOOD},780",
    }))
    rec = next_task(db, cfg, NOW + 12, station="auction_house")
    task = rec["task"]
    assert task["kind"] == "continue_claim"
    assert task["craft_gate"] == "ready"
    assert rec["account"]["bags_status"] == "VERIFIED"
    assert rec["account"]["bags_source"] == "passive_character_feed"
    assert any("Craft up to the authorized batch count" in check for check in task["checks"])
    assert not any("recount" in check.lower() for check in task["checks"])
    orders_by_key = {order["ticket_key"]: order for order in task["orders"]}
    kit_order, stone_order = orders_by_key[CRAFT_KEY], orders_by_key[second_key]
    assert kit_order["progress"]["status"] == "verified"
    assert kit_order["progress"]["bag_source"] == "passive_character_feed"
    assert kit_order["materials"]["status"] == "ready"
    assert kit_order["materials"]["authorized_batches_now"] == 730
    assert stone_order["materials"]["status"] == "partial"
    assert stone_order["materials"]["authorized_batches_now"] == 50
    assert stone_order["materials"]["shortages"] == [{
        "item": WOOD, "name": "Simple Wood", "required": 150, "in_bags": 50, "missing": 100,
    }]

    # 1b. Live wallet change unexplained by saved evidence (e.g. unrecorded posting deposit):
    # must hold as ambiguous without assuming posted_output_units == 0, while still exposing physical ready_batches.
    state_file.write_text(json.dumps({
        "bags": f"WQ1|{name}|{realm}|{cfg['house']}|bags|{NOW + 11}|313400|{KITS},170;{WOOD},780",
    }))
    wallet_drift = next_task(db, cfg, NOW + 13, station="auction_house")["task"]
    assert wallet_drift["craft_gate"] == "waiting_for_evidence"
    for order in wallet_drift["orders"]:
        assert order["progress"]["status"] == "ambiguous"
        assert order["progress"]["remaining_craft_units"] is None
        assert order["materials"]["can_craft_now"] is False
        assert order["materials"]["authorized_batches_now"] is None
        assert order["materials"]["ready_batches"] is not None

    # 1c. Global hold consistency: if one sibling is ambiguous (e.g. cancelled ledger event on second_item),
    # the verified sibling must ALSO have can_craft_now=False / authorized_batches_now=None while keeping physical ready_batches.
    with db:
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("cancel-stone", NOW + 14, character, "cancelled", second_item, 10, 0, 0, "recorded", json.dumps({"ah": "f"})),
        )
    state_file.write_text(json.dumps({
        "bags": f"WQ1|{name}|{realm}|{cfg['house']}|bags|{NOW + 16}|313605|{KITS},170;{WOOD},780",
    }))
    sibling_hold = next_task(db, cfg, NOW + 18, station="auction_house")["task"]
    assert sibling_hold["craft_gate"] == "waiting_for_evidence"
    assert sibling_hold["orders"][0]["progress"]["status"] == "verified"
    assert sibling_hold["orders"][1]["progress"]["status"] == "ambiguous"
    assert sibling_hold["orders"][0]["materials"]["status"] == "waiting_for_evidence"
    assert sibling_hold["orders"][0]["materials"]["can_craft_now"] is False
    assert sibling_hold["orders"][0]["materials"]["authorized_batches_now"] is None
    assert sibling_hold["orders"][0]["materials"]["ready_batches"] == 730
    assert "held pending claim evidence" in sibling_hold["reason"]
    assert "batches authorized" not in sibling_hold["reason"]
    with db:
        db.execute("DELETE FROM ledger WHERE id='cancel-stone'")

    # 2. Valid empty WQ1 bags map is known zero -> waiting_for_materials (prevents crafting before inputs arrive).
    # First post the 170 baseline Kits so baseline conservation holds (0 bags + 170 posted = 170 baseline).
    with db:
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("dep-base", NOW + 15, character, "deposit", KITS, 170, 170, 0, "recorded", json.dumps({"ah": "f"})),
        )
    state_file.write_text(json.dumps({
        "bags": f"WQ1|{name}|{realm}|{cfg['house']}|bags|{NOW + 20}|313605|",
    }))
    wait_mat = next_task(db, cfg, NOW + 22, station="auction_house")["task"]
    assert wait_mat["craft_gate"] == "waiting_for_materials"
    assert all(not o["materials"]["can_craft_now"] for o in wait_mat["orders"])
    assert wait_mat["orders"][0]["materials"]["status"] == "waiting_for_materials"
    assert wait_mat["orders"][0]["materials"]["authorized_batches_now"] == 0

    # 3. Stale (>25s old) or pre-mutation passive packet -> waiting_for_evidence, never authorizes crafting.
    stale = next_task(db, cfg, NOW + 50, station="auction_house")
    assert stale["task"]["craft_gate"] == "waiting_for_evidence"
    assert stale["account"]["bags_status"] == "BLOCKED"
    assert all(not o["materials"]["can_craft_now"] for o in stale["task"]["orders"])

    # Mutation cutoff: passive packet timestamp <= latest ledger deposit is rejected even if <25s old.
    state_file.write_text(json.dumps({
        "bags": f"WQ1|{name}|{realm}|{cfg['house']}|bags|{NOW + 15}|313605|{WOOD},900",
    }))
    pre_mut = next_task(db, cfg, NOW + 20, station="auction_house")
    assert pre_mut["task"]["craft_gate"] == "waiting_for_evidence"
    assert pre_mut["account"]["bags_status"] == "BLOCKED"


def test_craft_and_posting_paths_strip_manual_inventory_check_instructions(account_db):
    db, cfg = account_db
    save_account(db, cfg)
    save_book(db, cfg, KITS)
    save_book(db, cfg, WOOD)

    forbidden = (
        "once the materials are in bags",
        "verified in bags",
        "verify recipe, current reagents",
        "verify the exact bag quantity",
        "check what",
        "recount",
    )

    # finish_owned_craft
    save_report(db, cfg, raw_reviews=[{
        "status": "REVIEW", "recipe": "279981:1229737", "output_item": KITS,
        "output_name": "Basic Campfire Kit", "recommended_action": {
            "action": "finish_craft", "action_id": "finish-kit", "batches": 200,
            "quantity": 200, "owned_reagents": {WOOD: 200}, "missing_reagents": {},
            "maximum_new_cash_copper": 200, "paired_craft_minus_resale_copper": 2000,
        },
    }])
    finish = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert finish["kind"] == "finish_owned_craft"
    joined = " ".join(finish["checks"]).lower()
    assert not any(phrase in joined for phrase in forbidden)

    # post_stock
    with db:
        db.execute("DELETE FROM reports")
    save_report(db, cfg, reviews=[owned_kit_review(kit_post())])
    post = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert post["kind"] == "post_stock"
    joined_post = " ".join(post["checks"]).lower()
    assert not any(phrase in joined_post for phrase in forbidden)

    # continue_claim (stale/unverified legacy claim)
    with db:
        db.execute(
            "INSERT INTO craft_execution_claims VALUES (?,?,?,?,?,?,NULL)",
            ("legacy-strip", cfg["character"], cfg["house"], REPORT_TS, CRAFT_KEY, NOW - 5),
        )
    cont = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert cont["kind"] == "continue_claim"
    assert cont["craft_gate"] == "waiting_for_evidence"
    joined_cont = " ".join(cont["checks"]).lower()
    assert not any(phrase in joined_cont for phrase in forbidden)
    assert any("defer travel, reloads" in check for check in cont["checks"])


def _setup_after_scan_vendor_campfire(
    db, cfg, *, ask_price=77, book_at=None, bag_wood=0, bag_kits=0, bag_at=None,
    wallet_cash=313_303, vendor_override=None, scan_passed=True, book_complete=1,
    sale_delivery_at=None, extra_plan=(), extra_contract_tickets=(), report_ts=REPORT_TS,
    feed_ts=None,
):
    character = cfg["character"]
    short_name = character.split("-", 1)[0]
    save_account(db, cfg, wallet_cash=wallet_cash, sale_delivery_at=sale_delivery_at)
    cfg["npc_vendor_verifications"] = {
        str(WOOD): {
            "verified": True, "as_of": NOW - 1118, "merchant": "Thurman Mullby",
            "unit_cost_copper": 35, "pack_units": 1, "in_stock": True,
            "unlimited_stock": True, "extended_cost": False, "purchasable": True,
            **(vendor_override or {}),
        },
    }
    started_at = NOW - 33
    finished_at = NOW - 27
    book_ts = NOW - 31 if book_at is None else book_at
    bags_ts = NOW - 26 if bag_at is None else bag_at
    scan = {
        "house": cfg["house"], "character": short_name,
        "startedAt": started_at, "finishedAt": finished_at,
        "requested": 1, "complete": 1 if scan_passed else 0,
        "status": "finished",
        "items": {"1": KITS},
        "passed": {"1": KITS} if scan_passed else {},
        "failed": {} if scan_passed else {"1": KITS},
    }
    kit_book = {"ts": book_ts, "tiers": {"1": {"price": ask_price, "qty": 2229, "own": 0}}}
    with db:
        db.execute(
            "UPDATE personal SET payload=json_set(payload,'$.depthScan',json(?)) WHERE source='capture'",
            (json.dumps(scan),),
        )
        db.execute(
            "UPDATE personal SET payload=json_set(payload,?,?,?,json(?)) WHERE source='account'",
            (f'$.inventory."{character}".at.bags', bags_ts,
             f'$.inventory."{character}".places.bags',
             json.dumps({str(WOOD): bag_wood, str(KITS): bag_kits})),
        )
        db.execute(
            "INSERT OR REPLACE INTO depth VALUES (?,?,?,?,?,?,?,?)",
            (f"book-{KITS}", book_ts, book_ts, cfg["house"], KITS, "commodity",
             book_complete, json.dumps(kit_book)),
        )
    campfire = {
        "key": CRAFT_KEY, "item": KITS, "name": "Basic Campfire Kit", "strategy": "craft",
        "recipe": "1229737", "output": 1, "quantity": 806, "batches": 806,
        "inputs": {str(WOOD): 1}, "input_prices": {str(WOOD): 38},
        "input_names": {str(WOOD): "Simple Wood"},
        "cost": 38.0, "deposit": 1, "target": 75, "listing_hours": 24,
        "fill_probability": 0.707196, "robust_pnl": 20.185998667091408,
        "expected_pnl": 16269.914925675674, "expected_daily_pnl": 16269.914925675674,
        "leave_one_ticket_out_robust_pnl": 16269.914925675672,
        "operational_reserve": 806.0, "minutes": 0.15,
        "forecast": {
            "execution_mode": "continuous",
            "pricing_rule": "relative_discount",
            "modeled_competing_ask": 79,
            "price_ratio_to_competing_ask": 75 / 79,
            "capital_turns_per_day": 1.0,
            "daily_robust_pnl": 20.185998667091408,
            "craft_purchase_to_post_lag_hours": 1.9414,
            "allocation_checks": [],
            "vendor_input_sources": {
                str(WOOD): {
                    "merchant": "general supplies merchant",
                    "vendor_unit_cost_copper": 38,
                    "vendor_pack_units": 1,
                    "modeled_unit_cost_copper": 38,
                    "manual_verification_required": True,
                },
            },
        },
    }
    blocked_contract = {
        "schema": CRAFT_SCHEMA, "report_ts": report_ts, "character": character,
        "house": cfg["house"], "status": "BLOCKED",
        "inventory_observed_at": report_ts - 64, "inventory_fingerprint": "old-fp",
        "locked_units": {},
        "tickets": [{
            "ticket_key": CRAFT_KEY, "status": "BLOCKED", "item": KITS,
            "name": "Basic Campfire Kit", "target_output_units": 806,
            "owned_output_units": 0, "craft_batches": 806, "craft_output_units": 806,
            "ingredients": [{
                "item": WOOD, "name": "Simple Wood", "gross_requirement": 806,
                "craft_requirement": 806, "reserve_from_bags": 0, "net_buy_quantity": 806,
            }],
            "purchases": [], "new_input_cash_copper": 28210,
            "quoted_new_input_cash_copper": 28210, "post_deposit_copper": 806,
            "blockers": ["refresh output depth and confirm competing asks"],
            "target_copper": 75, "listing_hours": 24,
        }, *extra_contract_tickets],
    }
    payload = {
        "ts": report_ts, "feed_ts": (report_ts - 9) if feed_ts is None else feed_ts,
        "model": "test", "config": cfg,
        "balance_sheet": {"receivables": 0, "blocking_reasons": []},
        "plan": [campfire, *extra_plan],
        "execution_contract": blocked_contract,
        "owned_inventory_reviews": {"finished_stock": [], "raw_materials": []},
        "inventory": [],
    }
    with db:
        db.execute("INSERT OR REPLACE INTO reports VALUES (?,?,?)", (report_ts, "test", json.dumps(payload)))
    return started_at


@pytest.mark.parametrize(("station", "scan_seconds_left"), [("auction_house", 272), ("mailbox", 134)])
def test_vendor_departure_requires_current_scan_through_travel_and_checkout(account_db, station, scan_seconds_left):
    db, cfg = account_db
    _setup_after_scan_vendor_campfire(db, cfg, book_at=NOW - 124, bag_at=NOW - 67)
    finished_at = NOW - cfg["max_depth_age_minutes"] * 60 + scan_seconds_left
    with db:
        db.execute(
            """UPDATE personal SET payload=json_set(payload,'$.depthScan.startedAt',?,'$.depthScan.finishedAt',?)
                 WHERE source='capture'""",
            (finished_at - 3, finished_at),
        )
    before = next_task(db, cfg, NOW, station=station, include_compact=True)
    task = before["task"]
    assert task["kind"] == "refresh_books"
    assert task["station"] == "auction_house"
    assert task["game_command"] == f"/wqscan {KITS}"
    assert task["ticket_keys"] == [CRAFT_KEY]
    assert before["compact_decision"]["action"] != "open_merchant_window"

    at_merchant = next_task(db, cfg, NOW, station="unknown", vendor_at="Thurman Mullby")["task"]
    assert at_merchant["kind"] == "claim_craft"
    assert at_merchant["recheck_by"] == NOW + scan_seconds_left


def test_after_scan_vendor_craft_hands_off_to_prepare_vendor_and_claims_at_real_merchant(account_db):
    from wowquant.craft_execution import claim_craft, release_craft

    db, cfg = account_db
    started_at = _setup_after_scan_vendor_campfire(db, cfg)
    changes = db.total_changes

    # 1. At AH (no --vendor-at): must offer prepare_vendor with real verified merchant, never claim.
    prep = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert prep["kind"] == "prepare_vendor"
    assert prep["merchant"] == "Thurman Mullby"
    assert prep["ticket_key"] == CRAFT_KEY
    assert prep["batches"] == 806
    assert prep["estimated_net_buy_units"] == 806
    assert prep["quoted_new_input_cash_copper"] == 28210
    assert prep["maximum_new_input_cash_copper"] == 28210
    assert prep["post_deposit_copper"] == 806
    assert prep["target_copper"] == 73
    assert prep["after_scan"] == started_at
    assert NOW < prep["merchant_depart_by"] < prep["recheck_by"]
    assert "command_argv" not in prep
    assert db.total_changes == changes

    # 2. Wrong merchant name: still offers prepare_vendor for Thurman Mullby, never claim_craft.
    wrong = next_task(db, cfg, NOW, station="unknown", vendor_at="General Supplies Vendor")["task"]
    assert wrong["kind"] == "prepare_vendor"
    assert wrong["merchant"] == "Thurman Mullby"
    assert "command_argv" not in wrong

    # 3. Truthful --vendor-at "Thurman Mullby": offers claim_craft with --after-scan.
    ready = next_task(db, cfg, NOW, station="unknown", vendor_at="Thurman Mullby")["task"]
    assert ready["kind"] == "claim_craft"
    assert ready["ticket_key"] == CRAFT_KEY
    assert ready["batches"] == 806
    assert ready["estimated_net_buy_units"] == 806
    assert ready["target_copper"] == 73
    assert ready["command_argv"] == [
        "./wowq", "craft-claim", "--report-ts", str(REPORT_TS),
        "--ticket", CRAFT_KEY, "--after-scan", str(started_at),
    ]
    assert db.total_changes == changes

    # 4. Execute claim with after_scan -> CLAIMED, then next_task -> continue_claim, no duplicate claim.
    claimed = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW, after_scan=started_at)
    assert claimed["status"] == "CLAIMED"
    assert claimed["after_scan"] == started_at
    assert claimed["craft_batches"] == 806
    assert claimed["target_copper"] == 73
    assert claimed["new_input_cash_copper"] == 28210
    assert claimed["post_deposit_copper"] == 806
    assert claimed["purchases"][0]["merchant"] == "Thurman Mullby"
    assert claimed["purchases"][0]["quantity"] == 806
    assert claimed["purchases"][0]["maximum_total_cost_copper"] == 28210

    dup = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW + 1, after_scan=started_at)
    assert dup["status"] == "BLOCKED"
    assert dup["active_claim"]["id"] == claimed["claim_id"]

    cont = next_task(db, cfg, NOW + 1, station="unknown", vendor_at="Thurman Mullby")["task"]
    assert cont["kind"] == "continue_claim"
    assert cont["claim"]["id"] == claimed["claim_id"]

    # 5. Release after fresh bags & wallet, run a NEW scan on the SAME report -> consumed ticket must NOT re-offer.
    character = cfg["character"]
    short_name = character.split("-", 1)[0]
    with db:
        db.execute(
            "UPDATE personal SET payload=json_set(payload,?,?) WHERE source='account'",
            (f'$.inventory."{character}".at.bags', NOW + 5),
        )
        db.execute(
            "UPDATE personal SET payload=json_set(payload,?,?) WHERE source='capture'",
            (f'$.wallets."{short_name}".at', NOW + 5),
        )
    assert release_craft(db, cfg, claimed["claim_id"], NOW + 6)["status"] == "RELEASED"

    new_scan = {
        "house": cfg["house"], "character": short_name,
        "startedAt": NOW + 8, "finishedAt": NOW + 9,
        "requested": 1, "complete": 1, "status": "finished",
        "items": {"1": KITS}, "passed": {"1": KITS}, "failed": {},
    }
    with db:
        db.execute(
            "UPDATE personal SET payload=json_set(payload,'$.depthScan',json(?)) WHERE source='capture'",
            (json.dumps(new_scan),),
        )
    after_release = next_task(db, cfg, NOW + 10, station="auction_house")["task"]
    assert after_release["kind"] == "wait"
    reclaim = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW + 10, after_scan=NOW + 8)
    assert reclaim["status"] == "BLOCKED"
    assert "already claimed" in reclaim["blockers"][0]


@pytest.mark.parametrize(("bag_wood", "bag_kits", "exp_batches", "exp_buy", "exp_cash"), [
    (100, 0, 806, 706, 24710),
    (0, 200, 606, 606, 21210),
    (0, 806, 0, 0, 0),
])
def test_after_scan_vendor_craft_nets_changed_bags(account_db, bag_wood, bag_kits, exp_batches, exp_buy, exp_cash):
    from wowquant.craft_execution import claim_craft

    db, cfg = account_db
    started_at = _setup_after_scan_vendor_campfire(db, cfg, bag_wood=bag_wood, bag_kits=bag_kits)

    task = next_task(db, cfg, NOW, station="auction_house")["task"]
    if exp_batches == 0:
        assert task["kind"] == "wait"
        blocked = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW, after_scan=started_at)
        assert blocked["status"] == "BLOCKED"
        return

    assert task["kind"] == "prepare_vendor"
    assert task["merchant"] == "Thurman Mullby"
    assert task["batches"] == exp_batches
    assert task["estimated_net_buy_units"] == exp_buy
    assert task["maximum_new_input_cash_copper"] == exp_cash

    claimed = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW, after_scan=started_at)
    assert claimed["status"] == "CLAIMED"
    assert claimed["craft_batches"] == exp_batches
    assert claimed["owned_output_units"] == bag_kits
    assert claimed["purchases"][0]["quantity"] == exp_buy
    assert claimed["new_input_cash_copper"] == exp_cash


def test_after_scan_vendor_craft_honestly_blocks_when_lower_output_fails_economics(account_db):
    from wowquant.craft_execution import claim_craft

    db, cfg = account_db
    # Competing ask drops to 50c -> live_target=47, live_net=44, price_delta=-27 -> live_cycle_robust_pnl < 0.
    started_at = _setup_after_scan_vendor_campfire(db, cfg, ask_price=50)

    task = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert task["kind"] == "wait"
    campfire_row = next(row for row in task["craft_readiness"] if row["name"] == "Basic Campfire Kit")
    assert campfire_row["live_status"] == "BLOCKED"
    assert any("risk hurdle" in reason for reason in campfire_row["live_blockers"])

    at_vendor = next_task(db, cfg, NOW, station="unknown", vendor_at="Thurman Mullby")["task"]
    assert at_vendor["kind"] == "wait"
    blocked = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW, after_scan=started_at)
    assert blocked["status"] == "BLOCKED"


@pytest.mark.parametrize("bad_vendor", [
    {"as_of": NOW - 90_000},
    {"unit_cost_copper": 39},
    {"pack_units": 5},
    {"unlimited_stock": False, "available_units": 500},
    {"extended_cost": True},
    {"purchasable": False},
    {"in_stock": False},
])
def test_after_scan_vendor_craft_rejects_invalid_or_stale_source_quotes(account_db, bad_vendor):
    from wowquant.craft_execution import claim_craft

    db, cfg = account_db
    started_at = _setup_after_scan_vendor_campfire(db, cfg, vendor_override=bad_vendor)

    task = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert task["kind"] == "wait"
    campfire_row = next(row for row in task["craft_readiness"] if row["name"] == "Basic Campfire Kit")
    assert campfire_row["live_status"] == "BLOCKED"
    assert campfire_row["live_blockers"]

    blocked = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW, after_scan=started_at)
    assert blocked["status"] == "BLOCKED"


def test_after_scan_vendor_craft_rejects_failed_scan_incomplete_or_expiring_output_and_insufficient_cash(account_db):
    from wowquant.craft_execution import claim_craft

    db, cfg = account_db
    # 1. Failed output item in scan.
    started_at = _setup_after_scan_vendor_campfire(db, cfg, scan_passed=False)
    assert next_task(db, cfg, NOW, station="auction_house")["task"]["kind"] == "wait"
    assert claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW, after_scan=started_at)["status"] == "BLOCKED"

    # 2. Incomplete output book.
    started_at = _setup_after_scan_vendor_campfire(db, cfg, book_complete=0)
    assert next_task(db, cfg, NOW, station="auction_house")["task"]["kind"] == "wait"
    assert claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW, after_scan=started_at)["status"] == "BLOCKED"

    # 3. Output book expiring within checkout window (<= 55s left): must NOT trigger a second scan or offer vendor.
    started_at = _setup_after_scan_vendor_campfire(db, cfg, book_at=NOW - 865)
    assert next_task(db, cfg, NOW, station="auction_house")["task"]["kind"] == "wait"
    assert next_task(db, cfg, NOW, station="unknown", vendor_at="Thurman Mullby")["task"]["kind"] == "wait"

    # 4. Feed/report 2h window expiring within checkout window: must NOT offer vendor or claim.
    started_at = _setup_after_scan_vendor_campfire(db, cfg, feed_ts=NOW - 7160)
    assert next_task(db, cfg, NOW, station="auction_house")["task"]["kind"] == "wait"
    assert next_task(db, cfg, NOW, station="unknown", vendor_at="Thurman Mullby")["task"]["kind"] == "wait"

    # 5a. Truly insufficient cash (cannot fund even 1 batch after active deposit reserve): must block.
    started_at = _setup_after_scan_vendor_campfire(db, cfg, wallet_cash=100)
    assert next_task(db, cfg, NOW, station="auction_house")["task"]["kind"] == "wait"
    assert claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW, after_scan=started_at)["status"] == "BLOCKED"

    # 5b. Partial cash (covers input+deposit+reserves for a partial lot, not full 806 batches):
    # harness should downsize to an affordable partial lot instead of sitting idle.
    started_at = _setup_after_scan_vendor_campfire(db, cfg, wallet_cash=29_500)
    partial_task = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert partial_task["kind"] == "prepare_vendor"
    assert 0 < partial_task["batches"] < 806
    partial_claim = claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW, after_scan=started_at)
    assert partial_claim["status"] == "CLAIMED"
    assert 0 < partial_claim["craft_batches"] < 806
    with db:
        db.execute("UPDATE craft_execution_claims SET released_at=?", (NOW,))

    # 6. Mismatched after_scan timestamp.
    started_at = _setup_after_scan_vendor_campfire(db, cfg)
    assert claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW, after_scan=started_at - 1)["status"] == "BLOCKED"


def test_after_scan_vendor_craft_respects_unsynced_receivables_and_ah_batch_priority(account_db):
    from wowquant.craft_execution import claim_craft

    db, cfg = account_db
    # 1. Unsynced receivables -> inspect_mail at AH (not prepare_vendor), and claim_craft BLOCKED.
    started_at = _setup_after_scan_vendor_campfire(db, cfg, sale_delivery_at=NOW + 250)
    short_name = cfg["character"].split("-", 1)[0]
    with db:
        db.execute(
            "UPDATE personal SET payload=json_set(payload,?,?,?,?) WHERE source='capture'",
            (f'$.wallets."{short_name}".amount', 313_403,
             f'$.wallets."{short_name}".revision', 65),
        )
    rec = next_task(db, cfg, NOW, station="auction_house")
    assert rec["account"]["funding_blockers"]
    assert rec["task"]["kind"] == "inspect_mail"
    assert rec["task"]["station"] == "mailbox"
    assert claim_craft(db, cfg, REPORT_TS, CRAFT_KEY, NOW, after_scan=started_at)["status"] == "BLOCKED"

    # 2. When an AH craft IS executable after scan alongside Campfire Kit, AH batch wins and excludes vendor craft.
    ah_item, ah_input = 7964, 2835
    ah_key = f"craft:{ah_item}:9918"
    ah_trade = {
        "key": ah_key, "item": ah_item, "name": "Solid Sharpening Stone", "strategy": "craft",
        "recipe": "9918", "output": 1, "quantity": 50, "batches": 50,
        "inputs": {str(ah_input): 1}, "input_prices": {str(ah_input): 15},
        "input_names": {str(ah_input): "Rough Stone"},
        "cost": 15.0, "deposit": 1, "target": 49, "listing_hours": 24,
        "robust_pnl": 6.0, "expected_pnl": 300.0, "leave_one_ticket_out_robust_pnl": 300.0,
        "forecast": {"execution_mode": "continuous", "pricing_rule": "one_copper_undercut",
                     "capital_turns_per_day": 1.0, "daily_robust_pnl": 6.0, "allocation_checks": []},
    }
    started_at = _setup_after_scan_vendor_campfire(db, cfg, extra_plan=[ah_trade])
    with db:
        db.execute(
            "INSERT OR REPLACE INTO depth VALUES (?,?,?,?,?,?,?,?)",
            (f"book-{ah_item}", NOW - 31, NOW - 31, cfg["house"], ah_item, "commodity", 1,
             json.dumps({"ts": NOW - 31, "tiers": {"1": {"price": 50, "qty": 100}}})),
        )
        db.execute(
            "INSERT OR REPLACE INTO depth VALUES (?,?,?,?,?,?,?,?)",
            (f"book-{ah_input}", NOW - 31, NOW - 31, cfg["house"], ah_input, "commodity", 1,
             json.dumps({"ts": NOW - 31, "tiers": {"1": {"price": 12, "qty": 100}}})),
        )
    batch_task = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert batch_task["kind"] == "claim_craft_batch"
    assert batch_task["ticket_keys"] == [ah_key]
    assert CRAFT_KEY not in batch_task["ticket_keys"]


def test_more_profitable_mailbox_funded_craft_preempts_cheaper_wallet_craft(account_db):
    db, cfg = account_db
    # Wallet has 5,000c (enough for Basic Campfire Kit, NOT enough for Solid Sharpening Stone at 15,000c).
    # Mailbox already holds 20,000c of arrived AH proceeds.
    save_account(db, cfg, mailbox_total=1, mail_cash=20_000, wallet_cash=5_000)
    solid_item, solid_stone = 7964, 7912
    solid_key = f"craft:{solid_item}:9918"
    save_book(db, cfg, KITS)
    save_book(db, cfg, WOOD)
    save_book(db, cfg, solid_item)
    save_book(db, cfg, solid_stone)
    camp_trade = {
        "key": CRAFT_KEY, "item": KITS, "name": "Basic Campfire Kit", "strategy": "craft",
        "recipe": "1229737", "output": 1, "quantity": 100, "batches": 100,
        "inputs": {WOOD: 1}, "input_prices": {WOOD: 38}, "deposit": 1, "target": 49,
        "expected_pnl": 500, "operational_reserve": 0, "listing_hours": 8,
    }
    solid_trade = {
        "key": solid_key, "item": solid_item, "name": "Solid Sharpening Stone", "strategy": "craft",
        "recipe": "9918", "output": 1, "quantity": 100, "batches": 100,
        "inputs": {solid_stone: 1}, "input_prices": {solid_stone: 145}, "deposit": 5, "target": 49,
        "expected_pnl": 10_000, "operational_reserve": 0, "listing_hours": 8,
    }
    from wowquant.craft_execution import current_bag_stock
    bag_fp = current_bag_stock(db, cfg, NOW)["fingerprint"]
    contract = {
        "schema": "wowquant.craft_execution.v1", "report_ts": REPORT_TS,
        "character": cfg["character"], "house": cfg["house"], "status": "CHECK_REQUIRED",
        "inventory_observed_at": OWNED_AT, "inventory_fingerprint": bag_fp,
        "locked_units": {},
        "tickets": [
            {
                "ticket_key": CRAFT_KEY, "status": "CHECK_REQUIRED", "item": KITS,
                "name": "Basic Campfire Kit", "target_output_units": 100, "owned_output_units": 0,
                "craft_batches": 100, "craft_output_units": 100, "unfilled_target_output_units": 0,
                "ingredients": [{"item": WOOD, "name": "Simple Wood", "gross_requirement": 100,
                                 "craft_requirement": 100, "reserve_from_bags": 0, "net_buy_quantity": 100}],
                "purchases": [{"item": WOOD, "name": "Simple Wood", "quantity": 100,
                               "source": "auction_house", "quote_valid_until": NOW + 600,
                               "maximum_unit_price_copper": 38, "quoted_worst_unit_price_copper": 35,
                               "quoted_total_cost_copper": 3500, "maximum_total_cost_copper": 3800}],
                "new_input_cash_copper": 3800, "quoted_new_input_cash_copper": 3500,
                "post_deposit_copper": 100, "blockers": [], "target_copper": 49, "listing_hours": 8,
            },
            {
                "ticket_key": solid_key, "status": "CHECK_REQUIRED", "item": solid_item,
                "name": "Solid Sharpening Stone", "target_output_units": 100, "owned_output_units": 0,
                "craft_batches": 100, "craft_output_units": 100, "unfilled_target_output_units": 0,
                "ingredients": [{"item": solid_stone, "name": "Solid Stone", "gross_requirement": 100,
                                 "craft_requirement": 100, "reserve_from_bags": 0, "net_buy_quantity": 100}],
                "purchases": [{"item": solid_stone, "name": "Solid Stone", "quantity": 100,
                               "source": "auction_house", "quote_valid_until": NOW + 600,
                               "maximum_unit_price_copper": 145, "quoted_worst_unit_price_copper": 145,
                               "quoted_total_cost_copper": 14500, "maximum_total_cost_copper": 14500}],
                "new_input_cash_copper": 14500, "quoted_new_input_cash_copper": 14500,
                "post_deposit_copper": 500, "blockers": [], "target_copper": 49, "listing_hours": 8,
            },
        ],
    }
    save_report(db, cfg, plan=[camp_trade, solid_trade], contract=contract)

    result = next_task(db, cfg, NOW, station="auction_house")
    task = result["task"]
    assert result["account"]["arrived_mailbox_cash_copper"] == 20_000
    assert result["account"]["effective_cash_copper"] == 25_000
    assert task["kind"] == "collect_mail"
    assert task["item"] == solid_item
    assert task["ticket_key"] == solid_key
    assert task["cash_shortfall_copper"] == 10_000


def test_partial_craft_trade_selected_when_full_lot_exceeds_cash(account_db):
    from wowquant.craft_execution import claim_craft

    db, cfg = account_db
    # Only 5,000c in wallet, 0c in mailbox. Solid Sharpening Stone full lot needs 15,000c,
    # but a 33-batch partial lot (33 * (145 + 5) = 4,950c) is far more profitable than Basic Campfire Kit.
    save_account(db, cfg, mailbox_total=0, mail_cash=0, wallet_cash=5_000)
    solid_item, solid_stone = 7964, 7912
    solid_key = f"craft:{solid_item}:9918"
    save_book(db, cfg, KITS)
    save_book(db, cfg, WOOD)
    save_book(db, cfg, solid_item)
    with db:
        db.execute(
            "INSERT OR REPLACE INTO depth VALUES (?,?,?,?,?,?,?,?)",
            (f"book-{solid_stone}", BOOK_AT, BOOK_AT, cfg["house"], solid_stone, "commodity", 1,
             json.dumps({"ts": BOOK_AT, "tiers": {"1": {"price": 145, "qty": 200}}})),
        )
    camp_trade = {
        "key": CRAFT_KEY, "item": KITS, "name": "Basic Campfire Kit", "strategy": "craft",
        "recipe": "1229737", "output": 1, "quantity": 100, "batches": 100,
        "inputs": {WOOD: 1}, "input_prices": {WOOD: 38}, "deposit": 1, "target": 49,
        "expected_pnl": 500, "operational_reserve": 0, "listing_hours": 8,
    }
    solid_trade = {
        "key": solid_key, "item": solid_item, "name": "Solid Sharpening Stone", "strategy": "craft",
        "recipe": "9918", "output": 1, "quantity": 100, "batches": 100,
        "inputs": {solid_stone: 1}, "input_prices": {solid_stone: 145},
        "input_names": {solid_stone: "Solid Stone"},
        "cost": 145, "deposit": 5, "target": 49,
        "expected_pnl": 10_000, "operational_reserve": 0, "listing_hours": 8,
    }
    from wowquant.craft_execution import current_bag_stock
    bag_fp = current_bag_stock(db, cfg, NOW)["fingerprint"]
    contract = {
        "schema": "wowquant.craft_execution.v1", "report_ts": REPORT_TS,
        "character": cfg["character"], "house": cfg["house"], "status": "CHECK_REQUIRED",
        "inventory_observed_at": OWNED_AT, "inventory_fingerprint": bag_fp,
        "locked_units": {},
        "tickets": [
            {
                "ticket_key": CRAFT_KEY, "status": "CHECK_REQUIRED", "item": KITS,
                "name": "Basic Campfire Kit", "target_output_units": 100, "owned_output_units": 0,
                "craft_batches": 100, "craft_output_units": 100, "unfilled_target_output_units": 0,
                "ingredients": [{"item": WOOD, "name": "Simple Wood", "gross_requirement": 100,
                                 "craft_requirement": 100, "reserve_from_bags": 0, "net_buy_quantity": 100}],
                "purchases": [{"item": WOOD, "name": "Simple Wood", "quantity": 100,
                               "source": "auction_house", "quote_valid_until": NOW + 600,
                               "maximum_unit_price_copper": 38, "quoted_worst_unit_price_copper": 35,
                               "quoted_total_cost_copper": 3500, "maximum_total_cost_copper": 3800}],
                "new_input_cash_copper": 3800, "quoted_new_input_cash_copper": 3500,
                "post_deposit_copper": 100, "blockers": [], "target_copper": 49, "listing_hours": 8,
            },
            {
                "ticket_key": solid_key, "status": "CHECK_REQUIRED", "item": solid_item,
                "name": "Solid Sharpening Stone", "target_output_units": 100, "owned_output_units": 0,
                "craft_batches": 100, "craft_output_units": 100, "unfilled_target_output_units": 0,
                "ingredients": [{"item": solid_stone, "name": "Solid Stone", "gross_requirement": 100,
                                 "craft_requirement": 100, "reserve_from_bags": 0, "net_buy_quantity": 100}],
                "purchases": [{"item": solid_stone, "name": "Solid Stone", "quantity": 100,
                               "source": "auction_house", "quote_valid_until": NOW + 600,
                               "maximum_unit_price_copper": 145, "quoted_worst_unit_price_copper": 145,
                               "quoted_total_cost_copper": 14500, "maximum_total_cost_copper": 14500}],
                "new_input_cash_copper": 14500, "quoted_new_input_cash_copper": 14500,
                "post_deposit_copper": 500, "blockers": [], "target_copper": 49, "listing_hours": 8,
            },
        ],
    }
    save_report(db, cfg, plan=[camp_trade, solid_trade], contract=contract)

    task = next_task(db, cfg, NOW, station="auction_house")["task"]
    assert task["kind"] == "claim_craft"
    assert task["item"] == solid_item
    assert task["batches"] == 33
    assert task["partial_batches"] == 33
    assert "--max-batches" in task["command_argv"]
    assert "33" in task["command_argv"]

    claimed = claim_craft(db, cfg, REPORT_TS, solid_key, NOW, max_batches=33)
    assert claimed["status"] == "CLAIMED"
    assert claimed["craft_batches"] == 33
    assert claimed["post_deposit_copper"] == 165
    assert claimed["quoted_new_input_cash_copper"] == 4785
