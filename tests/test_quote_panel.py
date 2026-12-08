"""The resident quote panel must match the independent causal book loader."""

from contextlib import closing

from wowquant.quote_panel import QuotePanel
from wowquant.store import connect,jdump
from wowquant.tape import BOOK,FLOW,HOUR,Tape


def test_quote_panel_tracks_revisions_and_retains_frozen_quotes(tmp_path):
    with closing(connect(tmp_path/"quotes.sqlite")) as db:
        cfg={"region":"us","house":111}
        base=21*HOUR

        def write(provider,item,ts,observed_at,ask):
            payload=jdump({"ts":ts,"ask":ask,"second":None,"listed":25,"depth":3})
            db.execute("INSERT INTO history_points VALUES (?,?,?,?,?,?,?,?,?)",
                       (provider,"us",111,item,ts,observed_at,str(ask),ask,payload))

        with db:
            write(BOOK,1,base+5,base+40,50)
            write(FLOW,1,base+5,base+20,44)
            write(BOOK,2,base+5,base+40,66)
            write(FLOW,1,base+8,base+60,47)
            # A future archive timestamp cannot enter an earlier query even
            # when its raw receipt was already present.
            write(BOOK,3,base+90,base+42,98)

        panel=QuotePanel()
        older,_=panel.update(db,cfg,base,base+50)
        assert older[1][21].ask==44
        assert older==Tape._auction_quotes(db,cfg,base,base+50)[0]

        with db:
            write(FLOW,2,base+7,base+50,61)
        newer,hours=panel.update(db,cfg,base,base+100)
        assert (newer,hours)==Tape._auction_quotes(db,cfg,base,base+100)
        assert newer[1][21].ask==47 and newer[2][21].ask==61 and newer[3][21].ask==98
        assert older[1][21].ask==44 and older[2][21].ask==66

        with db:
            db.execute("DELETE FROM history_points WHERE item=1 AND ts=?",(base+8,))
            db.execute("UPDATE history_points SET payload=? WHERE item=2 AND provider=?",
                       (jdump({"ts":base+7,"ask":62,"second":None,"listed":25,"depth":3}),FLOW))
        corrected,hours=panel.update(db,cfg,base,base+102)
        assert (corrected,hours)==Tape._auction_quotes(db,cfg,base,base+102)
        assert corrected[1][21].ask==44 and corrected[2][21].ask==62

        rewound,hours=panel.update(db,cfg,base,base+45)
        assert (rewound,hours)==Tape._auction_quotes(db,cfg,base,base+45)
