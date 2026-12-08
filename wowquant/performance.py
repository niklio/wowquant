"""Measured NAV returns and signal validation are deliberately separate."""
import json
import math
import numpy as np

def nav_performance(db, min_days=21):
    rows = [dict(r) for r in db.execute("SELECT * FROM marks ORDER BY day")]
    returns = []
    for a, b in zip(rows, rows[1:]):
        if int((np.datetime64(b["day"])-np.datetime64(a["day"]))/np.timedelta64(1,"D")) != 1:
            continue
        previous = sum(a[k] for k in ("cash", "inventory", "deposits", "receivables"))
        current = sum(b[k] for k in ("cash", "inventory", "deposits", "receivables"))
        if previous > 0:
            returns.append((current-b["external_flow"])/previous-1)
    result = {"daily_marks":len(rows),"consecutive_daily_returns":len(returns),"realized_daily_sharpe":None,
              "note":"Requires reconciled strategy NAV, external flows and consecutive daily marks; ledger cash flow is not P&L."}
    if len(returns) < min_days:
        result["reason"] = f"Need at least {min_days} consecutive daily returns; have {len(returns)}"
        return result
    r = np.asarray(returns)
    centered = r-r.mean()
    lags = min(5,len(r)//4)
    variance = float(np.dot(centered,centered)/len(r))
    for k in range(1,lags+1):
        variance += 2*(1-k/(lags+1))*float(np.dot(centered[k:],centered[:-k])/len(r))
    result.update(mean_daily_return=float(r.mean()), hac_daily_volatility=math.sqrt(max(variance,0)),
                  realized_daily_sharpe=float(r.mean()/math.sqrt(variance)) if variance>1e-12 else None,
                  hac_lags=lags)
    # Circular moving-block bootstrap preserves some short-run dependence.
    rng=np.random.default_rng(7321); boot=[]; n=len(r); block=min(5,n)
    for _ in range(1000):
        idx=np.concatenate([(start+np.arange(block))%n for start in rng.integers(0,n,size=math.ceil(n/block))])[:n]
        sample=r[idx]
        if sample.std(ddof=1)>1e-9:
            boot.append(float(sample.mean()/sample.std(ddof=1)))
    result["unadjusted_daily_sharpe_block_bootstrap_95_interval"] = np.quantile(boot,[.025,.975]).tolist() if boot else None
    result["note"] += " Primary Sharpe uses Newey-West long-run variance; interval is for unadjusted daily Sharpe. No annualization."
    return result

def ledger_summary(db):
    by_type = [dict(r) for r in db.execute("SELECT kind,quality,count(*) AS records,sum(amount) AS copper,sum(refund) AS refunds FROM ledger GROUP BY kind,quality")]
    result={"groups":by_type,"warning":"Partial historical cash flows, NOT strategy profit: opening inventory/cost basis, crafted inputs and pending settlements are incomplete."}
    good={r["kind"]:r for r in by_type if r["quality"]=="recorded"}
    sales=good.get("sale",{}).get("copper",0)
    buys=good.get("buy",{}).get("copper",0)
    deposits=good.get("deposit",{}).get("copper",0)
    result["recorded_ah_cashflow_gold"]=(sales-buys-deposits)/10000
    result["sale_proceeds_excluding_deposit_refunds_gold"]=(sales-good.get("sale",{}).get("refunds",0))/10000
    result["suspect_records"]=sum(r["records"] for r in by_type if r["quality"]!="recorded")
    return result

def walk_forward(db,cfg,now):
    """Keep actual contemporaneous evidence separate from retrospective history."""
    from .history import closing_panel, signal_pairs, signal_diagnostics, universe
    items=universe(db,cfg,now)
    def evaluate(live):
        panel=closing_panel(db,cfg,items,now,contemporaneous_only=live)
        per_item={i:signal_diagnostics(signal_pairs(rows),cfg) for i,rows in panel.items()}
        n=sum(d['evaluations'] for d in per_item.values())
        days=set()
        for rows in panel.values():
            pairs=signal_pairs(rows)
            days.update(p[0] for p in pairs[cfg['minimum_history_days']:])
        return {'status':'signal_diagnostics_only' if n else 'insufficient_history',
                'observations':n,'distinct_evaluation_days':len(days),
                'items_with_closes':len(panel),
                'max_training_pairs':max((d['training_pairs'] for d in per_item.values()),default=0),
                'items_passing_signal_diagnostic':sum(d['validated'] for d in per_item.values()),
                'model_mse':sum(d.get('model_mse',0)*d['evaluations'] for d in per_item.values())/n if n else None,
                'zero_return_benchmark_mse':sum(d.get('baseline_mse',0)*d['evaluations'] for d in per_item.values())/n if n else None}
    live=evaluate(True)
    archival=evaluate(False)
    live['retrospective_archive']=archival
    live['note']='Top-level results use quotes actually observed by each historical day end. The separate archive study uses retrieved history and a universe selected today; source revisions/selection bias remain. Causal trailing references and earlier training outcomes only. Item-day observations are correlated across assets. Neither study is an execution backtest or realized Sharpe.'
    return live
