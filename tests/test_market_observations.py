from contextlib import closing

from wowquant.history import PROVIDER
from wowquant.quote_panel import QuotePanel
from wowquant.store import connect,jdump
from wowquant.tape import BOOK,FLOW,HOUR,LEVELS,Tape
from wowquant.market_observations import AuxiliaryTape

CFG={"region":"us","house":111}
H=120*HOUR

def add_history(db,provider,item,stamp,seen,price,payload=None):
    if payload is None:
        payload={"ts":stamp,"ask":price,"second":None,"listed":5,"depth":3}
    db.execute("INSERT INTO history_points VALUES (?,?,?,?,?,?,?,?,?)",
               (provider,"us",111,item,stamp,seen,str(price),price,jdump(payload)))

def add_local(db,stamp,seen,item,ask):
    db.execute("INSERT OR IGNORE INTO snapshots VALUES (111,?,?,0,'')",(stamp,seen))
    value={"min_buyout":ask,"quantity":5,"buy_avg_20":ask+10,"buy_avg_100":ask+20,
           "sell_rate_7d":67,"sold_per_day_7d":25,"sales_days_7d":4}
    db.execute("INSERT INTO prices VALUES (111,?,?,?)",(stamp,item,jdump(value)))

def snapshot(db,panel,aux,start,now):
    rows,_=panel.update(db,CFG,start,now)
    return aux.update(db,CFG,start,now,rows,panel.changed_keys)

def independent(db,start,now):
    cfg={**CFG,"max_history_days":(now-start)/(24*HOUR)}
    tape=Tape.load(db,cfg,now)
    return tape.curves,tape.supplementary,tape.levels,tape.sales

def test_aux_tape_newly_known_and_backfilled_evidence(tmp_path):
    with closing(connect(tmp_path/"aux.sqlite")) as db:
        with db:
            add_history(db,BOOK,1,H+4,H+10,20)
            add_history(db,PROVIDER,2,H+5,H+12,51)
            add_history(db,LEVELS,1,H+4,H+10,20,[[20,5,1]])
            add_local(db,H+4,H+10,1,20)
            add_local(db,H+15,H+31,1,25)
            add_local(db,H+17,H+20,2,51)
        panel,aux=QuotePanel(),AuxiliaryTape()
        old=snapshot(db,panel,aux,H,H+25)
        assert old==independent(db,H,H+25)
        assert old[0][1,H+4]==(H+10,20,5,30,40)
        assert (2,120) in old[1]
        with db:
            # Same hour with earlier observation time, committed later.
            add_history(db,PROVIDER,3,H+6,H+12,52)
            add_history(db,BOOK,2,H+17,H+36,51)
            add_history(db,LEVELS,1,H+4,H+9,20,[[20,3,1]])
        second=snapshot(db,panel,aux,H,H+40)
        assert second==independent(db,H,H+40)
        assert (2,120) not in second[1] and (3,120) in second[1]
        assert second[0][1,H+4]==old[0][1,H+4]
        assert second[3][1,120][0]==H+15
        assert second[2][1,H+4][0][0]==H+9
        assert old[2][1,H+4][0][0]==H+10
        with db:
            db.execute("UPDATE OR REPLACE history_points SET payload=? WHERE provider=? AND observed_at=?",
                       (jdump([[20,4,1]]),LEVELS,H+9))
            db.execute("INSERT OR REPLACE INTO history_points VALUES (?,?,?,?,?,?,?,?,?)",
                       (LEVELS,"us",111,1,H+4,H+10,"rev",20,jdump([[20,6,2]])))
        corrected=snapshot(db,panel,aux,H,H+41)
        assert corrected==independent(db,H,H+41)
        assert corrected[2][1,H+4][-1][1]==[[20,6,2]]
        with db:
            db.execute("INSERT OR REPLACE INTO history_points VALUES (?,?,?,?,?,?,?,?,?)",
                       (LEVELS,"us",111,1,H+4,H+10,"rev2",20,jdump([[20,7,2]])))
        assert snapshot(db,panel,aux,H,H+42)==independent(db,H,H+42)
        with db:
            db.execute("DELETE FROM history_points WHERE provider=? AND item=2",(BOOK,))
            db.execute("DELETE FROM prices WHERE item=1 AND ts=?",(H+15,))
        assert snapshot(db,panel,aux,H,H+45)==independent(db,H,H+45)
        assert snapshot(db,panel,aux,H,H+20)==independent(db,H,H+20)

def test_aux_tape_restores_supplement_when_early_public_quote_expires(tmp_path):
    with closing(connect(tmp_path/"edge.sqlite")) as db:
        with db:
            add_history(db,BOOK,1,H+4,H+9,20)
            add_history(db,BOOK,1,H+HOUR+4,H+HOUR+10,21)
            add_history(db,PROVIDER,1,H+9,H+20,22)
            add_history(db,LEVELS,1,H+4,H+9,20,[[20,5,1]])
        panel,aux=QuotePanel(),AuxiliaryTape()
        first=snapshot(db,panel,aux,H,H+HOUR+20)
        assert first==independent(db,H,H+HOUR+20)
        assert not first[1]
        second=snapshot(db,panel,aux,H+5,H+HOUR+22)
        assert second==independent(db,H+5,H+HOUR+22)
        assert second[1][1,120].ask==22
        assert not second[2]
