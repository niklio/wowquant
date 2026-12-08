import json

from test_next_task import (
    BRONZE,
    NOW,
    account_db,
    owned_kit_review,
    save_account,
    save_book,
    save_report,
)

from wowquant.next_task import next_task


IRON = "craft:7071:8768"
STONE = "craft:7964:9918"


def craft(key, item, name, material, reagent, value, batches):
    trade = {"key": key, "strategy": "craft", "expected_pnl": value, "minutes": 0.05}
    ticket = {
        "ticket_key": key, "item": item, "name": name, "status": "BLOCKED", "craft_batches": batches,
        "ingredients": [{"item": material, "name": reagent, "net_buy_quantity": batches}],
    }
    return trade, ticket


def save_deployments(db, cfg, *, owned_review=False, stone_checked=False):
    iron, stone = [
        craft(IRON, 7071, "Iron Buckle", 3575, "Iron Bar", 3156, 157),
        craft(STONE, 7964, "Solid Sharpening Stone", 7912, "Solid Stone", 9062, 463),
    ]
    reviews = []
    if owned_review:
        reviews.append({**owned_kit_review(), "item": BRONZE, "name": "Bronze Bar", "quantity": 68})
    if stone_checked:
        stone[1]["status"] = "CHECK_REQUIRED"
    save_report(db, cfg, reviews=reviews, plan=[iron[0], stone[0]],
                contract={"status": "BLOCKED", "tickets": [iron[1], stone[1]]})


def test_collects_deployment_books_together_before_repricing_unreviewed_owned_lot(account_db):
    db, cfg = account_db
    save_account(db, cfg)
    save_deployments(db, cfg, owned_review=True)
    save_book(db, cfg, BRONZE, NOW - 2)

    task = next_task(db, cfg, NOW, station="auction_house")["task"]

    assert task["kind"] == "refresh_books"
    assert task["ticket_keys"] == [STONE, IRON]
    assert [row["item"] for row in task["items"]] == [7964, 7912, 7071, 3575]
    assert task["game_command"] == "/wqscan 7964 7912 7071 3575"


def test_reprices_coherent_fresh_bundle_while_lower_priority_bundle_is_missing(account_db):
    db, cfg = account_db
    save_account(db, cfg)
    save_deployments(db, cfg)
    save_book(db, cfg, 7964, NOW - 3)
    save_book(db, cfg, 7912, NOW - 2)

    task = next_task(db, cfg, NOW, station="auction_house")["task"]

    assert task["kind"] == "refresh_report"
    assert task["ticket_keys"] == [STONE]


def test_capture_limit_does_not_split_a_deployment_bundle(account_db):
    db, cfg = account_db
    cfg["max_depth_age_minutes"] = 3
    save_account(db, cfg)
    save_deployments(db, cfg)

    task = next_task(db, cfg, NOW, station="auction_house")["task"]

    assert task["kind"] == "refresh_books"
    assert task["ticket_keys"] == [STONE]
    assert [row["item"] for row in task["items"]] == [7964, 7912]


def test_recaptures_a_dependency_that_would_expire_during_repricing(account_db):
    db, cfg = account_db
    save_account(db, cfg)
    save_deployments(db, cfg)
    save_book(db, cfg, 7912, NOW - cfg["max_depth_age_minutes"] * 60 + 45)

    task = next_task(db, cfg, NOW, station="auction_house")["task"]

    assert task["kind"] == "refresh_books"
    assert [row["item"] for row in task["items"]][:2] == [7964, 7912]


def test_first_scan_refreshes_checked_lot_that_would_expire_during_another_capture(account_db):
    db, cfg = account_db
    save_account(db, cfg)
    save_deployments(db, cfg, stone_checked=True)
    age = cfg["max_depth_age_minutes"] * 60
    save_book(db, cfg, 7964, NOW - age + 30)
    save_book(db, cfg, 7912, NOW - age + 30)

    task = next_task(db, cfg, NOW, station="auction_house")["task"]

    assert task["game_command"] == "/wqscan 7964 7912 7071 3575"


def test_completed_scan_can_recover_omitted_checked_books_without_repeating_old_ones(account_db):
    db, cfg = account_db
    save_account(db, cfg)
    save_deployments(db, cfg, stone_checked=True)
    scan = {"house": cfg["house"], "character": cfg["character"].split("-")[0],
            "startedAt": NOW - 7, "finishedAt": NOW - 2, "items": {"1": 7071, "2": 3575},
            "passed": {"1": 7071, "2": 3575}}
    with db:
        db.execute("UPDATE personal SET payload=json_set(payload,'$.depthScan',json(?)) WHERE source='capture'",
                   (json.dumps(scan),))

    task = next_task(db, cfg, NOW, station="auction_house")["task"]

    assert task["game_command"] == "/wqscan 7964 7912"
    assert task["ticket_keys"] == [STONE]


def test_expired_scan_does_not_repeat_blocked_lot_for_same_report(account_db):
    db, cfg = account_db
    save_account(db, cfg)
    save_deployments(db, cfg, stone_checked=True)
    age = cfg["max_depth_age_minutes"] * 60
    report_ts = NOW - age - 20
    scan = {"house": cfg["house"], "character": cfg["character"].split("-")[0],
            "startedAt": report_ts + 5, "finishedAt": report_ts + 10, "items": {"1": 7071, "2": 3575},
            "passed": {"1": 7071, "2": 3575}}
    with db:
        db.execute("UPDATE reports SET ts=?, payload=json_set(payload,'$.ts',?)", (report_ts, report_ts))
        db.execute("UPDATE personal SET payload=json_set(payload,'$.depthScan',json(?)) WHERE source='capture'",
                   (json.dumps(scan),))

    task = next_task(db, cfg, NOW, station="auction_house")["task"]

    assert task["game_command"] == "/wqscan 7964 7912"
    assert task["ticket_keys"] == [STONE]
