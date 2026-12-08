"""Reconstruct the addon's balance sheet without spending receivables twice."""
import math
from .character_identity import (
    query_ledger_rows,
    resolve_auctions_by_char,
    resolve_character_identities,
    resolve_gold_log_latest,
)
from .store import saved,table_get


CASH_MISSING = 'character gold not recorded'
CASH_STALE = 'character gold observation is stale'
OWNED_AUCTIONS_MISSING = 'owned auctions have not been recorded'
OWNED_AUCTIONS_STALE = 'auction/mail balance observation is stale'
OWNED_AUCTIONS_EXPIRED = 'some formerly active auctions have passed their recorded expiry; refresh My Auctions'
RECEIVABLES_OUT_OF_SYNC = 'cash is newer than mail/auction receivables; verify which proceeds are still pending'
IDENTITY_ALIAS_INVALID = 'character identity alias validation failed'
COMPLETE_MAIL_SOURCE = 'Complete mailbox observation plus not-yet-deliverable recorded sales; no overlap counted'


def _verified_wallet_debits(db, cfg, account, mailbox, wallet, now, max_age, *,
                            allow_auction_purchases, allow_vendor_purchases, allow_seller_invoices):
    """Match every wallet revision and copper debit to a recorded outflow."""
    mail_at = mailbox['at']
    previous_cash = mailbox.get('wallet_cash')
    current_cash = wallet.get('amount')
    previous_revision = mailbox.get('wallet_revision')
    current_revision = wallet.get('revision')
    if (not 0 <= now - mail_at <= max_age
            or any(type(value) is not int for value in (
                previous_cash, current_cash, previous_revision, current_revision,
            ))
            or not 0 <= current_cash < previous_cash
            or not 0 <= previous_revision < current_revision
            or not mail_at < wallet['at']
            or (mailbox.get('realm') and wallet.get('realm') and mailbox['realm'] != wallet['realm'])):
        return False

    resolution, debits = query_ledger_rows(
        db, cfg, account=account, after_ts=mail_at, until_ts=wallet['at'],
    )
    if not resolution.valid:
        return False
    markets = {'deposit': 'f'}
    if allow_auction_purchases:
        markets['buy'] = 'f'
    if allow_vendor_purchases:
        markets['vbuy'] = None
    count = total = 0
    for debit in debits:
        if debit['kind'] in ('cancelled', 'expired') and debit['amount'] == debit['refund'] == 0:
            continue
        amount = debit['amount']
        refund = debit['refund']
        # A recorded AH seller invoice is emitted on inbox scan. Only actual wallet
        # revisions can prove collection, so the debit total and count must still match.
        if (allow_seller_invoices and debit['kind'] == 'sale' and debit['quality'] == 'recorded'
                and debit['market'] == 'f' and type(debit['item']) is int and debit['item'] > 0
                and type(amount) in (int, float) and math.isfinite(amount) and amount > 0 and int(amount) == amount
                and type(refund) in (int, float) and math.isfinite(refund) and 0 <= refund <= amount
                and int(refund) == refund):
            continue
        if (debit['kind'] not in markets or debit['quality'] != 'recorded'
                or debit['market'] != markets[debit['kind']]
                or debit['refund'] != 0 or type(amount) not in (int, float)
                or not math.isfinite(amount) or amount <= 0 or int(amount) != amount):
            return False
        if debit['kind'] in ('buy', 'vbuy'):
            quantity = debit['qty']
            if (type(debit['item']) is not int or debit['item'] <= 0
                    or type(quantity) not in (int, float) or not math.isfinite(quantity)
                    or quantity <= 0 or int(quantity) != quantity):
                return False
        count += 1
        total += int(amount)
    return count == current_revision - previous_revision and total == previous_cash - current_cash


def _active_deposit_upper_bound(account, db, item, qty, house_key, cfg, raw_deposit):
    """Conservative upper bound on one 24h relist deposit, or None if unbounded."""
    if raw_deposit is not None and (
        isinstance(raw_deposit, bool)
        or not isinstance(raw_deposit, (int, float))
        or not math.isfinite(raw_deposit)
        or raw_deposit < 0
    ):
        return None
    if isinstance(qty, bool) or not isinstance(qty, (int, float)) or not math.isfinite(qty) or qty <= 0:
        return None
    vendor = None
    info = account.get('itemCache', {}).get(str(item))
    if isinstance(info, (dict, list)):
        cached = table_get(info, 6)
        if not isinstance(cached, bool) and isinstance(cached, (int, float)) and math.isfinite(cached) and cached >= 0:
            vendor = float(cached)
    if vendor is None:
        row = db.execute('SELECT vendor FROM items WHERE item=?', (item,)).fetchone()
        if row is not None and row[0] is not None and not isinstance(row[0], bool):
            val = float(row[0])
            if math.isfinite(val) and val >= 0:
                vendor = val
    if vendor is None:
        return None
    rates = account.get('depositRates') or {}
    base_24h = float(cfg['default_deposit_rate_24h'])
    if house_key == 'bw':
        learned = rates.get('bw3')
        learned_rate = float(learned) if not isinstance(learned, bool) and isinstance(learned, (int, float)) and math.isfinite(learned) and learned > 0 else 0.0
        max_rate = max(5.0 * base_24h, learned_rate)
    else:
        learned = rates.get('f3')
        learned_rate = float(learned) if not isinstance(learned, bool) and isinstance(learned, (int, float)) and math.isfinite(learned) and learned > 0 else 0.0
        max_rate = max(base_24h, learned_rate)
    upper_24h = max(1, math.ceil(vendor * max_rate)) * math.ceil(qty)
    recorded_est = math.ceil(raw_deposit) if raw_deposit is not None else 0
    return max(upper_24h, recorded_est)


def addon_balance(db,cfg,holdings,now, *, allow_auction_purchase_reconciliation=False,
                  allow_vendor_purchase_reconciliation=False, allow_seller_invoice_reconciliation=False):
    a=saved(db);char=cfg['character'];short=char.split('-')[0]
    resolution=resolve_character_identities(cfg,a)
    latest=resolve_gold_log_latest(a,cfg,now) if resolution.valid else {}
    cash=table_get(latest,2,0);cash_at=table_get(latest,1,0);cash_source='Profiteer ledger goldLog'
    capture=saved(db,'capture')
    wallet=capture.get('wallets',{}).get(short,{})
    if resolution.valid and cash_at <= wallet.get('at',0) <= now and wallet.get('amount',-1)>=0 and wallet.get('house')==cfg['house']:
        cash=wallet['amount'];cash_at=wallet['at'];cash_source='Passive addon wallet observation'
    totals={'active_gross':0,'active_deposits':0,'sold_net':0,'sold_deposit_refunds':0}
    sales=[];auction_times=[];unresolved=0
    estimated_deposits=0;unbounded_estimated_deposits=0;estimated_active_reserve_upper=0
    _, resolved_lists = resolve_auctions_by_char(a, cfg, now) if resolution.valid else (None, None)
    lists = resolved_lists or {}
    for house_key,snapshot in lists.items():
        if not snapshot:continue
        observed=snapshot.get('at',0)
        if observed>now:continue
        auction_times.append(observed)
        cut=cfg['neutral_cut'] if house_key=='bw' else cfg['faction_cut']
        for row in snapshot.get('rows',{}).values():
            item,qty,each,status=[table_get(row,i) for i in (1,2,3,4)]
            if not qty or each is None:continue
            raw_deposit=table_get(row,7)
            estimated=(raw_deposit is None) or bool(table_get(row,8,False))
            if estimated:
                estimated_deposits+=1
            deposit=raw_deposit
            if deposit is None:
                info=a.get('itemCache',{}).get(str(item),{})
                vendor=table_get(info,6,0)
                deposit=math.floor(vendor*qty*cfg['default_deposit_rate_24h'])
            if status=='sold':
                if estimated:
                    unbounded_estimated_deposits+=1
                net=math.floor(qty*each*(1-cut))
                totals['sold_net']+=net;totals['sold_deposit_refunds']+=deposit
                delivery=table_get(row,5,0)
                sales.append({'net':net+deposit,'delivery_at':delivery if type(delivery) is int else 0})
            elif status!='expired':
                totals['active_gross']+=qty*each
                if estimated:
                    upper=_active_deposit_upper_bound(a,db,item,qty,house_key,cfg,raw_deposit)
                    if upper is None:
                        unbounded_estimated_deposits+=1
                    else:
                        estimated_active_reserve_upper+=upper
                else:
                    totals['active_deposits']+=deposit
                if table_get(row,5,now+1)<now:unresolved+=1
    outstanding=totals['sold_net']+totals['sold_deposit_refunds']
    mailbox=capture.get('mailboxes',{}).get(short,{})
    mail_source='Profiteer sold-auction snapshot; includes pending delivery, not a live mailbox count'
    mail_at=min(auction_times,default=0)
    complete_mail=(mailbox.get('complete') and mailbox.get('house')==cfg['house']
                   and type(mailbox.get('at')) is int and 0<mailbox['at']<=now)
    has_unknown_delivery=any(s['net']>0 and s['delivery_at']<=0 for s in sales)
    if complete_mail and mailbox['at']>=max(auction_times,default=0):
        # Actual mail replaces matured sold-auction receivables. Only sales whose
        # known delivery time was AFTER that mailbox observation are additional.
        pending=sum(s['net'] for s in sales if s['delivery_at']>mailbox['at'])
        outstanding=mailbox.get('money',0)+pending
        mail_at=mailbox['at']
        mail_source=COMPLETE_MAIL_SOURCE
    reasons=[]
    if not resolution.valid:
        reasons.append(IDENTITY_ALIAS_INVALID)
    maxage=cfg.get('max_balance_age_hours',2)*3600
    if not cash_at:reasons.append(CASH_MISSING)
    elif now-cash_at>maxage:reasons.append(CASH_STALE)
    if not auction_times:reasons.append(OWNED_AUCTIONS_MISSING)
    elif now-min(auction_times)>maxage:reasons.append(OWNED_AUCTIONS_STALE)
    if unresolved:reasons.append(OWNED_AUCTIONS_EXPIRED)
    # Different refresh times can count a collection in cash while still retaining
    # it as an old mail receivable. Report the mixed snapshot, block new tickets.
    unchanged_since_mail=(mailbox.get('complete') and mailbox.get('house')==cfg['house']
                          and mailbox.get('wallet_cash')==cash and 'wallet_revision' in mailbox
                          and mailbox['wallet_revision']==wallet.get('revision')
                          and cash_source=='Passive addon wallet observation')
    verified_wallet_debits = False
    if outstanding>0 and cash_at>mail_at and not unchanged_since_mail:
        if (resolution.valid and complete_mail and cash_source=='Passive addon wallet observation' and not has_unknown_delivery
                and _verified_wallet_debits(
                    db,cfg,a,mailbox,wallet,now,maxage,
                    allow_auction_purchases=allow_auction_purchase_reconciliation,
                    allow_vendor_purchases=allow_vendor_purchase_reconciliation,
                    allow_seller_invoices=allow_seller_invoice_reconciliation,
                )):
            verified_wallet_debits = True
            # Recorded outflows account for every money change since this mail
            # observation. Keep pending payments separate from spendable cash.
            pending=sum(s['net'] for s in sales if s['delivery_at']>mailbox['at'])
            outstanding=mailbox.get('money',0)+pending
            mail_at=mailbox['at']
            mail_source=COMPLETE_MAIL_SOURCE
        else:
            reasons.append(RECEIVABLES_OUT_OF_SYNC)
    # Compute cash that has already arrived in the mailbox and is proven not yet
    # collected into character wallet cash. Future in-transit sales stay pending,
    # and any out-of-sync snapshot credits 0c to avoid double-counting.
    arrived_mailbox_cash = 0
    if (RECEIVABLES_OUT_OF_SYNC not in reasons and resolution.valid
            and not has_unknown_delivery and outstanding > 0):
        fresh_mail = complete_mail and 0 <= now - mailbox['at'] <= maxage
        if fresh_mail and (mailbox['at'] >= max(auction_times, default=0) or verified_wallet_debits):
            raw_mail_money = mailbox.get('ahMoney') if 'ahMoney' in mailbox else mailbox.get('money', 0)
            mail_money = (max(0, int(raw_mail_money))
                          if type(raw_mail_money) in (int, float) and math.isfinite(raw_mail_money) else 0)
            matured_after_mail = sum(s['net'] for s in sales if mailbox['at'] < s['delivery_at'] <= now)
            arrived_mailbox_cash = max(0, min(outstanding, mail_money + matured_after_mail))
        elif auction_times and 0 <= now - min(auction_times) <= maxage and cash_at <= mail_at:
            matured_sales = sum(s['net'] for s in sales if 0 < s['delivery_at'] <= now)
            arrived_mailbox_cash = max(0, min(outstanding, matured_sales))
    pending_delivery_receivables = max(0, outstanding - arrived_mailbox_cash)
    effective_cash = cash + arrived_mailbox_cash
    inventory_value=sum(h['value'] for h in holdings)
    ah_mark=sum(h['mark']*h['places'].get('ah',0) for h in holdings)
    held=totals['active_deposits']
    equity=cash+outstanding+held+inventory_value
    return dict(totals,character=char,cash=cash,cash_at=cash_at,cash_source=cash_source,
                arrived_mailbox_cash=arrived_mailbox_cash,
                pending_delivery_receivables=pending_delivery_receivables,
                effective_cash=effective_cash,
                receivables=outstanding,receivables_at=mail_at,receivables_source=mail_source,
                has_unknown_sale_delivery=has_unknown_delivery,
                auction_at=min(auction_times,default=0),inventory_mark=inventory_value,auction_mark=ah_mark,
                other_inventory_mark=inventory_value-ah_mark,refundable_deposits=held,
                estimated_active_deposit_reserve_upper_bound=estimated_active_reserve_upper,
                active_relist_deposit_basis=held+estimated_active_reserve_upper,
                risk_equity=equity,listing_value_total=cash+outstanding+held+totals['active_gross'],
                estimated_deposit_rows=estimated_deposits,
                unbounded_estimated_deposit_rows=unbounded_estimated_deposits,
                blocking_reasons=reasons,
                **({"verified_wallet_debits": verified_wallet_debits} if allow_seller_invoice_reconciliation else {}),
                note='Recorded values have component-specific timestamps. Active listing prices are not guaranteed proceeds; wallet cash plus already-arrived mailbox cash funds trade sizing, while physical spend requires collecting arrived mail first.')


def reconcile_executor_seller_invoices(db, cfg, now, balance):
    """Retry an executor-only wallet hold using exact recorded listing debits."""
    if balance["blocking_reasons"] == [RECEIVABLES_OUT_OF_SYNC]:
        reconciled = addon_balance(db, cfg, [], now, allow_seller_invoice_reconciliation=True)
        if reconciled["verified_wallet_debits"]:
            return reconciled
    return balance
