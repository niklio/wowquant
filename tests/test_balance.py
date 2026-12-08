from wowquant.store import config,connect,jdump
from wowquant.balance import RECEIVABLES_OUT_OF_SYNC, addon_balance
import pytest

def setup(db,account,capture=None):
    db.execute('INSERT OR REPLACE INTO personal VALUES (?,?,?,?)',('account',1000,1000,jdump(account)))
    if capture:db.execute('INSERT OR REPLACE INTO personal VALUES (?,?,?,?)',('capture',1000,1000,jdump(capture)))

def fixture():
    return {'ledger':{'goldLog':{'Steve-?':{1:{1:890,2:200000}}}},
            'auctionsByChar':{'Steve-?':{'f':{'at':890,'rows':{
                1:{1:10,2:2,3:1000,4:'sold',5:950,7:100},
                2:{1:11,2:3,3:2000,4:'lowest',5:4000,7:300},
                3:{1:12,2:1,3:1000,4:'sold',5:1500,7:50}}}}}}

def test_recorded_cash_mail_and_auctions_separate_no_double_count(tmp_path):
    db=connect(tmp_path/'d.sqlite');setup(db,fixture())
    h=[{'value':4000,'mark':1000,'places':{'ah':3,'bags':1}}]
    b=addon_balance(db,config(),h,1000)
    assert b['cash']==200000
    assert b['receivables']==3000 # 1900+100 +950+50
    assert b['active_gross']==6000
    assert b['refundable_deposits']==300
    assert b['risk_equity']==207300 # AH stock counted once through holdings
    assert b['auction_mark']==3000
    assert not b['blocking_reasons']

def test_complete_mailbox_replaces_arrived_sales_adds_only_pending(tmp_path):
    db=connect(tmp_path/'d.sqlite')
    cap={'mailboxes':{'Steve':{'at':1000,'house':111,'complete':True,'money':2000}},
         'wallets':{'Steve':{'at':1000,'house':111,'amount':210000}}}
    setup(db,fixture(),cap)
    b=addon_balance(db,config(),[],1100)
    assert b['cash']==210000
    assert b['receivables']==3000 # actual 2000 + not-yet-arrived 1000, NOT 5000
    assert not b['blocking_reasons']

def test_new_wallet_old_mail_blocks_mixed_snapshot(tmp_path):
    db=connect(tmp_path/'d.sqlite')
    setup(db,fixture(),{'wallets':{'Steve':{'at':3000,'house':111,'amount':230000}}})
    b=addon_balance(db,config(),[],3001)
    assert any('cash is newer' in r for r in b['blocking_reasons'])

def test_wrong_house_wallet_and_future_samples_ignored(tmp_path):
    db=connect(tmp_path/'d.sqlite');a=fixture()
    a['ledger']['goldLog']['Steve-?'][2]={1:10000,2:99999999}
    setup(db,a,{'wallets':{'Steve':{'at':950,'house':114,'amount':99999999}}})
    assert addon_balance(db,config(),[],1000)['cash']==200000

def test_partial_mail_does_not_erase_receivables(tmp_path):
    db=connect(tmp_path/'d.sqlite')
    setup(db,fixture(),{'mailboxes':{'Steve':{'at':1000,'house':111,'complete':False,'money':500}}})
    assert addon_balance(db,config(),[],1100)['receivables']==3000

def test_unchanged_wallet_reconfirmation_does_not_stale_mail(tmp_path):
    db=connect(tmp_path/'d.sqlite')
    cap={'wallets':{'Steve':{'at':1200,'house':111,'amount':200000,'revision':2}},
         'mailboxes':{'Steve':{'at':1000,'house':111,'complete':True,'money':2000,'wallet_cash':200000,'wallet_revision':2}}}
    setup(db,fixture(),cap)
    assert not addon_balance(db,config(),[],1250)['blocking_reasons']
    cap['wallets']['Steve']['revision']=3
    setup(db,fixture(),cap)
    assert any('cash is newer' in r for r in addon_balance(db,config(),[],1250)['blocking_reasons'])


@pytest.mark.parametrize(
    ("amount", "revision", "market", "contrary_payment", "delivery", "waived"),
    [
        (1, 65, "f", False, 1500, True),
        (2, 65, "f", False, 1500, False),
        (1, 66, "f", False, 1500, False),
        (1, 65, "bw", False, 1500, False),
        (1, 65, "f", True, 1500, False),
        (1, 66, "f", True, 1500, False),
        (1, 65, "f", False, None, False),
    ],
)
def test_recorded_listing_debit_keeps_pending_mail_separate(
    tmp_path, amount, revision, market, contrary_payment, delivery, waived,
):
    db = connect(tmp_path / "d.sqlite")
    account = fixture()
    auctions = account["auctionsByChar"]["Steve-?"]["f"]
    auctions["at"] = 1100
    auctions["rows"][3][5] = delivery
    capture = {
        "wallets": {"Steve": {"at": 1200, "house": 111, "amount": 199999, "revision": revision}},
        "mailboxes": {"Steve": {
            "at": 1000, "house": 111, "complete": True, "money": 0,
            "wallet_cash": 200000, "wallet_revision": 64,
        }},
    }
    setup(db, account, capture)
    db.execute(
        "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
        ("deposit", 1110, "Steve-?", "deposit", 11, 3, amount, 0, "recorded", jdump({"ah": market})),
    )
    if contrary_payment:
        db.execute(
            "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("sale", 1112, "Steve-?", "sale", 10, 2, 1900, 100, "recorded", jdump({"ah": "f"})),
        )

    balance = addon_balance(db, config(), [], 1250)

    assert balance["cash"] == 199999
    assert balance["has_unknown_sale_delivery"] == (delivery is None)
    if waived:
        assert not balance["blocking_reasons"]
        # The empty mailbox proves the earlier delivery is no longer outstanding.
        assert balance["receivables"] == 1000
        assert balance["receivables_at"] == 1000
    else:
        assert RECEIVABLES_OUT_OF_SYNC in balance["blocking_reasons"]

    if contrary_payment:
        balance = addon_balance(db, config(), [], 1250, allow_seller_invoice_reconciliation=True)
        assert balance["cash"] == 199999
        if revision == 65:
            assert RECEIVABLES_OUT_OF_SYNC not in balance["blocking_reasons"]
            assert balance["receivables"] == 1000
        else:
            assert RECEIVABLES_OUT_OF_SYNC in balance["blocking_reasons"]


@pytest.mark.parametrize(
    ("purchase_copper", "quality", "market", "revision", "blocked"),
    [
        (168, "recorded", "f", 66, False),
        (167, "recorded", "f", 66, True),
        (168, "suspect_commodity_invoice", "f", 66, True),
        (168, "recorded", "bw", 66, True),
        (168, "recorded", "f", 67, True),
    ],
)
def test_purchase_and_deposit_reconcile_only_when_wallet_matches(
    tmp_path, purchase_copper, quality, market, revision, blocked,
):
    db = connect(tmp_path / "d.sqlite")
    account = fixture()
    auctions = account["auctionsByChar"]["Steve-?"]["f"]
    auctions["at"] = 1100
    auctions["rows"][3][5] = 1500
    capture = {
        "wallets": {"Steve": {"at": 1200, "house": 111, "amount": 199831, "revision": revision}},
        "mailboxes": {"Steve": {
            "at": 1000, "house": 111, "complete": True, "money": 0,
            "wallet_cash": 200000, "wallet_revision": 64,
        }},
    }
    setup(db, account, capture)
    db.executemany(
        "INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
        [
            ("deposit", 1110, "Steve-?", "deposit", 11, 3, 1, 0, "recorded", jdump({"ah": "f"})),
            ("buy", 1112, "Steve-?", "buy", 159, 14, purchase_copper, 0, quality, jdump({"ah": market})),
        ],
    )

    balance = addon_balance(db, config(), [], 1250, allow_auction_purchase_reconciliation=True)

    assert balance["cash"] == 199831
    assert (RECEIVABLES_OUT_OF_SYNC in balance["blocking_reasons"]) is blocked
    assert RECEIVABLES_OUT_OF_SYNC in addon_balance(db, config(), [], 1250)["blocking_reasons"]
    if not blocked:
        assert balance["receivables"] == 1000
        assert balance["receivables_at"] == 1000


@pytest.mark.parametrize(
    ("amount", "quantity", "quality", "market", "revision", "blocked"),
    [
        (684, 20, "recorded", None, 66, False),
        (683, 20, "recorded", None, 66, True),
        (684, 0, "recorded", None, 66, True),
        (684, 20, "estimated", None, 66, True),
        (684, 20, "recorded", "bw", 66, True),
        (684, 20, "recorded", None, 67, True),
    ],
)
def test_recorded_vendor_purchase_reconciles_only_an_exact_wallet_debit(
    tmp_path, amount, quantity, quality, market, revision, blocked,
):
    db = connect(tmp_path / "vendor-wallet.sqlite")
    account = fixture()
    capture = {
        "wallets": {"Steve": {"at": 1200, "house": 111, "amount": 199315, "revision": revision}},
        "mailboxes": {"Steve": {
            "at": 1000, "house": 111, "complete": True, "money": 0,
            "wallet_cash": 200000, "wallet_revision": 64,
        }},
    }
    setup(db, account, capture)
    db.executemany("INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)", [
        ("deposit", 1110, "Steve-?", "deposit", 11, 3, 1, 0, "recorded", jdump({"ah": "f"})),
        ("vbuy", 1112, "Steve-?", "vbuy", 4470, quantity, amount, 0, quality, jdump({"ah": market})),
    ])
    assert RECEIVABLES_OUT_OF_SYNC in addon_balance(db, config(), [], 1250)["blocking_reasons"]
    assert RECEIVABLES_OUT_OF_SYNC in addon_balance(
        db, config(), [], 1250, allow_auction_purchase_reconciliation=True,
    )["blocking_reasons"]
    balance = addon_balance(db, config(), [], 1250, allow_vendor_purchase_reconciliation=True)
    assert (RECEIVABLES_OUT_OF_SYNC in balance["blocking_reasons"]) is blocked
    assert balance["cash"] == 199315
    if not blocked:
        assert balance["receivables"] == 1000
        assert balance["receivables_at"] == 1000


def test_arrived_mailbox_cash_separates_delivered_from_in_transit_sales(tmp_path):
    db = connect(tmp_path / "test.sqlite3")
    account = fixture()
    # One sale already matured (delivery_at=1050 <= now=1100), one still in transit (delivery_at=2000 > now).
    account["auctionsByChar"]["Steve-?"]["f"]["rows"]["2"] = {
        1: 2835, 2: 10, 3: 100, 4: "sold", 5: 1050, 6: 99, 7: 50,
    }
    account["auctionsByChar"]["Steve-?"]["f"]["rows"]["3"] = {
        1: 2835, 2: 10, 3: 100, 4: "sold", 5: 2000, 6: 100, 7: 50,
    }
    capture = {
        "wallets": {"Steve": {"at": 1000, "house": 111, "amount": 200000, "revision": 64}},
        "mailboxes": {"Steve": {
            "at": 1000, "house": 111, "complete": True, "money": 50000, "ahMoney": 50000,
            "wallet_cash": 200000, "wallet_revision": 64,
        }},
    }
    setup(db, account, capture)
    bal = addon_balance(db, config(), [], 1100)
    assert bal["blocking_reasons"] == []
    # Mailbox ahMoney (50000) + matured sale after mailbox observation (1000) = 51000 arrived.
    # In-transit sale (1000 at delivery_at=2000) stays in pending_delivery_receivables.
    assert bal["arrived_mailbox_cash"] == 51000
    assert bal["pending_delivery_receivables"] == 1000
    assert bal["receivables"] == 52000
    assert bal["effective_cash"] == 251000

    # Non-AH mail (ahMoney=0) must NOT count as arrived_mailbox_cash.
    capture["mailboxes"]["Steve"]["ahMoney"] = 0
    setup(db, account, capture)
    bal_non_ah = addon_balance(db, config(), [], 1100)
    assert bal_non_ah["arrived_mailbox_cash"] == 1000
    assert bal_non_ah["effective_cash"] == 201000

    # Out-of-sync wallet/mailbox must credit 0c arrived_mailbox_cash to avoid double-counting.
    capture["mailboxes"]["Steve"]["ahMoney"] = 50000
    capture["wallets"]["Steve"] = {"at": 1090, "house": 111, "amount": 210000, "revision": 65}
    setup(db, account, capture)
    bal_unsync = addon_balance(db, config(), [], 1100)
    assert RECEIVABLES_OUT_OF_SYNC in bal_unsync["blocking_reasons"]
    assert bal_unsync["arrived_mailbox_cash"] == 0
    assert bal_unsync["effective_cash"] == 210000
