"""Point-in-time scans and matchup prices for the resident quote tape."""

from collections import defaultdict
import json

from .history import PROVIDER
from .store import market_sales
from .tape import HOUR, LEVELS, Quote


_CURVE_FIELDS = ("min_buyout","quantity","buy_avg_20","buy_avg_100")
_MISSING_FIELD = object()


def _curve_field(values,index):
    value=values[index]
    if value is _MISSING_FIELD:
        raise KeyError(_CURVE_FIELDS[index])
    return value


class AuxiliaryTape:
    def __init__(self):
        self.scope = None
        self.start = self.asof = None
        self.revision = None
        self.history_watermark = self.price_watermark = 0
        self.local_snapshots = {}
        self.items = set()
        self.local = {}
        self.supplementary = {}
        self.supplementary_ranks = {}
        self.levels = {}
        self.sales = {}
        self.curves = {}
        self.curve_times = {}

    def update(self, db, cfg, start, asof, quotes, quote_changes):
        region, house = cfg.get("region", "us"), cfg["house"]
        revision_row = db.execute("SELECT revision FROM tape_aux_revision WHERE id=1").fetchone()
        revision = revision_row[0] if revision_row else 0
        history_watermark = db.execute("SELECT max(rowid) FROM history_points").fetchone()[0] or 0
        price_watermark = db.execute("SELECT max(rowid) FROM prices").fetchone()[0] or 0
        snapshots = dict(db.execute("""SELECT ts,observed_at FROM snapshots WHERE
                       house=? AND ts BETWEEN ? AND ? AND observed_at<=?""",
                                   (house,start,asof,asof)))
        if (self.scope != (region, house) or self.revision != revision
                or quote_changes is None or self.asof is None or asof < self.asof
                or start < self.start or history_watermark < self.history_watermark
                or price_watermark < self.price_watermark
                or any(snapshots.get(ts) != seen for ts, seen in self.local_snapshots.items())
                or not self.items.issubset(quotes)):
            self.__init__()
            self.scope = region, house
            self.revision = revision

        self._update_history(db,region,house,start,asof,quotes,quote_changes)
        self._update_prices(db,house,snapshots,quotes,quote_changes,price_watermark)
        self.local_snapshots = snapshots
        self.items = set(quotes)
        self.start,self.asof = start,asof
        self.history_watermark,self.price_watermark = history_watermark,price_watermark
        return self.curves,self.supplementary,self.levels,self.sales

    def _update_history(self,db,region,house,start,asof,quotes,quote_changes):
        base = f"""SELECT provider,item,ts,observed_at,rowid,price,CASE WHEN provider='{LEVELS}' THEN payload END FROM history_points
               WHERE region=? AND house=? AND provider IN ('{PROVIDER}','{LEVELS}')
                 AND ts BETWEEN ? AND ? AND observed_at<=?"""
        params = region,house,start,asof,asof
        if self.asof is None:
            queries = [db.execute(base,params)]
        else:
            queries = [
                db.execute(base+" AND observed_at>?",(*params,self.asof)),
                db.execute(base+" AND observed_at<=? AND rowid>?",(*params,self.asof,self.history_watermark)),
                db.execute(base+" AND observed_at<=? AND rowid<=? AND ts>? AND ts>observed_at",
                           (*params,self.asof,self.history_watermark,self.asof)),
            ]
        for item,hour in quote_changes or ():
            if hour in quotes.get(item,{}):
                continue
            # At the left edge a public quote can expire before a later
            # supplementary observation for that same hour.
            queries.append(db.execute(base+" AND provider=? AND item=? AND ts BETWEEN ? AND ?",
                                      (*params,PROVIDER,item,hour*HOUR,(hour+1)*HOUR-1)))
        supplementary = dict(self.supplementary)
        levels = dict(self.levels)
        new_levels = defaultdict(list)
        for query in queries:
            for provider,item,ts,seen,rowid,price,payload in query:
                if provider==LEVELS:
                    new_levels[item,ts].append((seen,json.loads(payload)))
                    continue
                hour=ts//HOUR
                if hour in quotes.get(item,{}):
                    continue
                key=item,hour
                rank=ts,seen,rowid
                if rank>self.supplementary_ranks.get(key,()):
                    supplementary[key]=Quote(ts,price or 0,None,0,0)
                    self.supplementary_ranks[key]=rank
        for key in quote_changes or ():
            if key[1] in quotes.get(key[0],{}):
                supplementary.pop(key,None)
                self.supplementary_ranks.pop(key,None)
        for key,versions in new_levels.items():
            by_observation=dict(levels.get(key,()))
            by_observation.update(versions)
            levels[key]=sorted(by_observation.items())
        if self.start is not None and start>self.start:
            expired=[key for key,quote in supplementary.items() if quote.ts<start]
            for key in expired:
                del supplementary[key],self.supplementary_ranks[key]
            levels={key:value for key,value in levels.items() if key[1]>=start}
        self.supplementary,self.levels=supplementary,levels

    @staticmethod
    def _price_rows(db,house,items,snapshots,watermark=None):
        if not items or not snapshots:
            return ()
        item_terms = ",".join("?" for _ in items)
        time_terms = ",".join("?" for _ in snapshots)
        rowid_filter = " AND rowid>?" if watermark is not None else ""
        args=(house,*snapshots,*items)
        if watermark is not None:
            args+=watermark,
        return db.execute(f"""SELECT ts,item,payload FROM prices WHERE house=?
                  AND ts IN ({time_terms}) AND item IN ({item_terms}){rowid_filter}""",args)

    def _update_prices(self,db,house,snapshots,quotes,quote_changes,price_watermark):
        new_items=quotes.keys()-self.items
        new_snapshots=snapshots.keys()-self.local_snapshots.keys()
        queries=[
            self._price_rows(db,house,new_items,snapshots),
            self._price_rows(db,house,self.items,new_snapshots),
        ]
        if self.asof is not None and self.price_watermark<price_watermark:
            queries.append(self._price_rows(db,house,self.items,self.local_snapshots,self.price_watermark))
        changes=set(quote_changes or ())
        for query in queries:
            for ts,item,payload in query:
                value=json.loads(payload)
                sales=market_sales(value)
                group=self.local.setdefault((item,ts//HOUR),{})
                curve=tuple(value.get(field,_MISSING_FIELD) for field in _CURVE_FIELDS)
                group[ts]=(snapshots[ts],curve,sales)
                changes.add((item,ts//HOUR))
        sales=dict(self.sales)
        curves=dict(self.curves)
        for key in changes:
            old=self.curve_times.pop(key,None)
            if old is not None:
                curves.pop((key[0],old),None)
            group=self.local.get(key)
            if not group:
                continue
            item,hour=key
            quote=quotes.get(item,{}).get(hour)
            ts=max(group)
            last=group[ts]
            sales[key]=ts,last[0],last[-1]
            if quote is not None:
                for stamp,(seen,curve,_) in sorted(group.items()):
                    if (abs(quote.ts-stamp)<=60 and quote.ask==_curve_field(curve,0)
                            and quote.listed==_curve_field(curve,1)):
                        curves[item,quote.ts]=(seen,*(_curve_field(curve,index) for index in range(4)))
                        self.curve_times[key]=quote.ts
        self.sales,self.curves=sales,curves
