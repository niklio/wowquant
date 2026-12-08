import json
from types import SimpleNamespace

from wowquant.forecasts import Recipe
from wowquant.owned_inventory import _listing_path, _raw_review, owned_inventory_reviews, score_owned_stock
from wowquant.store import connect
from wowquant.tape import HOUR, Quote, Tape


NOW = 30 * 24 * HOUR


def setup_session(*, price=287, opening_price=None, vendor=10, sold=70):
    days = [24, 48, 72, 96, 120]
    tape_rows = {}
    for day in days:
        for offset in range(25):
            ask = opening_price if offset == 0 and opening_price is not None else price
            tape_rows[day + offset] = Quote(
                (day + offset) * HOUR, ask, ask + 1, 100, 100,
                sure=sold, low_trade=price, sure_trades=((price, sold),) if sold else (),
            )
    return SimpleNamespace(
        tape=Tape({1: tape_rows}), days=days,
        cfg={"faction_cut": .05, "forecast_min_days": 5, "settlement_hours": 1,
             "default_deposit_rate_24h": .6, "character": "Test-?", "house": 1,
             "max_depth_age_minutes": 15, "craft_purchase_to_post_lag_hours": 1},
        infos={1: {"name": "Finished", "vendor": vendor}, 2: {"name": "Raw", "vendor": 2}},
        specs=[Recipe(1, "100", {2: 2}, 1, "test")],
    )


def book(*levels):
    return {"ts": NOW, "tiers": {str(i): {"price": price, "qty": quantity, "own": own}
                                  for i, (price, quantity, own) in enumerate(levels)}}


def test_thin_tier_above_floor_compares_executable_queue_without_old_basis():
    session = setup_session()
    result = score_owned_stock(session, item=1, quantity=57, now=NOW,
                              book=book((200, 23, 0), (287, 100, 0)),
                              cash_copper=1000, other_owned_listings=[(250, 14)])
    chosen = result["selected"]
    assert chosen["target_copper"] == 286
    assert chosen["action"] == "post"
    assert chosen["queue_ahead_units"] == 37
    assert chosen["mean_sold_units"] == 57
    assert result["book_price_at_lot_depth_copper"] == 287
    assert chosen["target_copper"] > result["book_floor_copper"]
    assert chosen["mean_cash_release_hours"] > 2
    assert chosen["maximum_new_cash_copper"] == chosen["new_deposit_copper"]


def test_one_hour_delay_needs_paired_improvement_and_recheck_price():
    session = setup_session(price=300, opening_price=200)
    result = score_owned_stock(session, item=1, quantity=20, now=NOW,
                              book=book((200, 100, 0)), cash_copper=1000)
    chosen = result["selected"]
    assert chosen["action"] == "wait_recheck"
    assert chosen["delay_hours"] == 1
    assert chosen["requires_fresh_book_at_post"]
    assert chosen["target_copper"] is None
    assert chosen["paired_robust_gain_copper"] > 0
    flat = score_owned_stock(setup_session(price=200), item=1, quantity=20, now=NOW,
                             book=book((200, 100, 0)), cash_copper=1000)
    assert flat["selected"]["action"] == "post"


def test_auction_cancellation_is_delayed_and_can_forfeit_refund():
    session = setup_session(price=300, opening_price=200)
    listing = {"auction_id": 99, "target_copper": 350, "ends_at": NOW + 30 * HOUR,
               "deposit_exact": True, "deposit_copper": 20}
    arguments = {"item": 1, "quantity": 20, "now": NOW,
                 "book": book((200, 100, 0)), "cash_copper": 1000}
    result = score_owned_stock(session, listing=listing, **arguments)
    chosen = result["selected"]
    assert chosen["action"] == "cancel_relist"
    assert chosen["definite_forfeited_deposit_copper"] == 20
    assert chosen["target_copper"] is None
    assert chosen["delay_hours"] == 1
    uncertain = score_owned_stock(session, listing={**listing, "deposit_exact": False}, **arguments)
    assert uncertain["selected"]["action"] == "keep"
    assert {action["action"] for action in uncertain["actions"]} == {"keep"}


def test_unsold_deposit_is_charged_only_on_expiry_inside_the_horizon():
    session = setup_session(sold=0)
    quotes = list(session.tape.items[1].values())[:25]
    kwargs = {"quantity": 10, "limit": 300, "priced_limit": 300,
              "ahead": 0, "cash_settlement": 1, "terminal_mark": 100, "cut": .05,
              "rate_per_hour": 0, "current_mark": 100}
    expired = _listing_path(quotes, delay=0, duration=24, deposit=40, old_refund=0, **kwargs)
    still_active = _listing_path(quotes, delay=1, duration=24, deposit=40, old_refund=0, **kwargs)
    existing_active = _listing_path(quotes, delay=0, duration=30, deposit=0, old_refund=40, **kwargs)
    assert expired == (960, 0, 24)
    assert still_active == (1000, 0, 24)
    assert existing_active == (1040, 0, 24)


def test_raw_review_separates_resale_tickets_and_cost_to_finish():
    session = setup_session()
    recipe = session.specs[0]
    row = {"blockers": [], "status": "REVIEW", "continuation_options": []}
    calls = []

    def review(item, quantity, delay=0, spending=0):
        calls.append((item, quantity, delay, spending))
        return {"selected": {"action_id": str(item), "new_deposit_copper": 3,
                             "_paths": {day: 30 if item == 1 else 40 for day in session.days}}}

    _raw_review(row, recipe, {2: 2}, lambda item: None, review, session.cfg, 50)
    action = row["recommended_action"]
    assert action["action"] == "resell_reagents"
    assert action["paired_craft_minus_resale_copper"] == -10
    assert action["maximum_new_cash_copper"] == 3
    assert action["reagent_resale_actions"][0]["item"] == 2
    assert action["target_copper"] is None
    assert calls == [(2, 2, 0, 0), (1, 1, 1, 0)]


def test_absent_wallet_or_pending_item_cannot_generate_review_action(tmp_path):
    session = setup_session()
    account = {"inventory": {"Test-?": {"places": {"bags": {"1": 2}}, "at": {"bags": NOW}}}}
    db = connect(tmp_path / "owned.sqlite")
    db.execute("INSERT INTO personal VALUES(?,?,?,?)", ("account", NOW, NOW, json.dumps(account)))
    result = owned_inventory_reviews(db, session, [{"item": 1}], NOW)
    assert result["finished_stock"][0]["status"] == "BLOCKED"
    assert result["finished_stock"][0]["recommended_action"] is None
    pending = owned_inventory_reviews(db, session, [{"item": 1}], NOW, pending={1}, cash_copper=10)
    assert pending["finished_stock"] == []
