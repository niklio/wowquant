"""Causal in-memory revisions of the public hourly order book."""

import json

from .tape import BOOK,FLOW,HOUR,Quote


class QuotePanel:
    """Follow appended revisions and rebuild after corrections or a rewind."""

    def __init__(self):
        self.scope=None
        self.revision=None
        self.quotes={}
        self.ranks={}
        self.overview_times=set()
        self.start=None
        self.asof=None
        self.watermark=0
        self.changed_keys=None

    def update(self,db,cfg,start,asof):
        region,house=cfg.get("region","us"),cfg["house"]
        revision=db.execute(
            "SELECT revision FROM public_quote_mutations WHERE region=? AND house=?",
            (region,house),
        ).fetchone()
        revision=int(revision[0]) if revision else 0
        end_watermark=db.execute("SELECT max(rowid) FROM history_points").fetchone()[0] or 0
        pending=[]
        if (self.scope!=(region,house) or self.revision!=revision or self.asof is None
                or asof<self.asof or start<self.start or end_watermark<self.watermark):
            self.scope=region,house
            self.revision=revision
            self.quotes={}
            self.ranks={}
            self.overview_times=set()
            self.start=None
            self.asof=None
        query=f"""SELECT provider,item,ts,observed_at,rowid,payload FROM history_points
                  WHERE region=? AND house=? AND provider IN ('{BOOK}','{FLOW}')
                    AND ts BETWEEN ? AND ? AND observed_at<=?"""
        params=(region,house,start,asof,asof)
        if self.asof is None:
            pending.append(db.execute(query,params))
        else:
            pending.extend([
                db.execute(query+" AND observed_at>?",(*params,self.asof)),
                db.execute(query+" AND observed_at<=? AND rowid>?",(*params,self.asof,self.watermark)),
                db.execute(query+" AND observed_at<=? AND rowid<=? AND ts>? AND ts>observed_at",
                           (*params,self.asof,self.watermark,self.asof)),
            ])
        changes={}
        for cursor in pending:
            for provider,item,ts,seen,rowid,payload in cursor:
                if provider==BOOK:
                    self.overview_times.add(ts)
                key=item,ts//HOUR
                rank=ts,provider==FLOW,seen,rowid
                if rank>self.ranks.get(key,()):
                    self.ranks[key]=rank
                    changes[key]=payload

        self.changed_keys=set(changes) if self.asof is not None else None
        previous=self.quotes
        if changes or (self.start is not None and start>self.start):
            current=dict(previous)
            revised={}
            for (item,hour),payload in changes.items():
                if item not in revised:
                    revised[item]=dict(previous.get(item,{}))
                revised[item][hour]=Quote(**json.loads(payload))
            if self.start is not None and start>self.start:
                for item,series in previous.items():
                    for hour in range(self.start//HOUR,start//HOUR+1):
                        old=series.get(hour)
                        if old is None or old.ts>=start:
                            continue
                        if item not in revised:
                            revised[item]=dict(series)
                        expired=revised[item].get(hour)
                        if expired is not None and expired.ts<start:
                            del revised[item][hour]
                            del self.ranks[item,hour]
                            self.changed_keys.add((item,hour))
                self.overview_times={ts for ts in self.overview_times if ts>=start}
            for item,series in revised.items():
                if series:
                    current[item]=series
                else:
                    current.pop(item,None)
            self.quotes=current
        self.start,self.asof,self.watermark=start,asof,end_watermark
        return self.quotes,{ts//HOUR for ts in self.overview_times}
