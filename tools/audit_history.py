"""Compare model versions on one snapshot and write their recorded funding scenarios."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from wowquant.report import publish
from wowquant.model import legacy_research, research
from wowquant.store import ROOT, config, connect


def metrics(result):
    keys=("existing_inventory_sd_gold","total_book_cvar95_gold","robust_expected_new_pnl_gold")
    return {"snapshot":result["feed_ts"],"allocations":len(result["plan"]),
            **{k:result["risk"].get(k) for k in keys}}


def main():
    db=connect()
    cfg=config()
    now=int(time.time())
    previous={**cfg,"min_profit_gold":.01}
    model=research(db,cfg,now)
    result={"ts":now,"model":model["model"],
            "original_without_price_history":metrics(legacy_research(db,{**previous,"history_enabled":False},now)),
            "original_with_price_history":metrics(legacy_research(db,previous,now)),
            "current_portfolio":metrics(model),"collect_all_recorded_receivables":model["after_mail"],
            "unresolved_postings":model["unresolved_postings"]}
    path=ROOT/"reports/history-impact.json"
    publish(path,json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(path)


if __name__=="__main__":
    main()
