"""Experimental resident market fits with separate account revalidation."""

from copy import deepcopy
import math

from .forecasts import DEFAULT_OPERATIONS_PATH, Session, catalog
from .market_observations import AuxiliaryTape
from .quote_panel import QuotePanel
from .tape import BOOK, HOUR

# Account values with dedicated allocation-time checks. The fitted market
# keeps the original equity-dependent merchant curve and deposit assumptions.
_ACCOUNT_ONLY = {"liquid_gold", "equity_gold", "capital_as_of"}


def _recipe_rows(specs):
    return {(spec.item, spec.key):spec for spec in specs}


def _market_inputs(cfg):
    return {key:value for key,value in cfg.items()
            if key not in _ACCOUNT_ONLY and not key.endswith("_relist_reserve_gold")
            and not key.startswith(("operational_reserve_", "staged_initial_",
                                   "unresolved_book_", "unlisted_book_"))}


def _book_timestamp(db,cfg,now):
    return db.execute(
        """SELECT max(ts) FROM history_points WHERE provider=? AND region=? AND house=?
           AND ts<=? AND observed_at<=?""",
        (BOOK,cfg.get("region","us"),cfg["house"],now,now),
    ).fetchone()[0]


class PreparedMarket:
    """Keep one immutable forecast generation in a single report process."""

    def __init__(self):
        self.session=None
        self.identity=None
        self.sizing=None
        self.sizing_hits=0
        self.flat_sizes=None
        self.merchant_cash_required=0
        self.quotes=QuotePanel()
        self.auxiliary=AuxiliaryTape()

    def _identity(self,db,cfg,now):
        try:
            operations_stamp=DEFAULT_OPERATIONS_PATH.stat().st_mtime_ns
        except FileNotFoundError:
            operations_stamp=None
        return _book_timestamp(db,cfg,now),operations_stamp

    @staticmethod
    def _merchant_cash_coverage(session):
        from .capacity import BY_ITEM

        required=0
        available={}
        for spec in session.specs:
            if spec.strategy!="craft":
                continue
            merchants=[
                (BY_ITEM[item],units) for item,units in spec.inputs.items()
                if item in BY_ITEM and BY_ITEM[item].pack==1
            ]
            if not merchants:
                continue
            if spec.item not in available:
                days=session.past_windows(spec.item)
                available[spec.item]=max((units for _,units in days),default=0)
            if not available[spec.item]:
                continue
            # Every scalable lot is bounded by observed 24h buyer volume.
            # The extra batch keeps the numerical merchant cap outside both
            # lot selection and the model's saturation indicators.
            upper=max(1,math.floor(available[spec.item]/spec.output))+1
            for offer,units in merchants:
                required=max(required,upper*units*int(offer.cost))
        return required

    def remember(self,db,session,asof):
        self.session=session
        self.identity=self._identity(db,session.cfg,asof)
        self.inputs=deepcopy(_market_inputs(session.cfg))
        self.merchant_cash_required=self._merchant_cash_coverage(session)
        self.sizing=None
        self.flat_sizes=None

    def restore(self,db,cfg,infos,now):
        old=self.session
        if old is None:
            return None
        epoch,_=self.identity
        published=db.execute(
            """SELECT 1 FROM reports WHERE ts=?
               AND ts NOT IN (SELECT ts FROM account_only_report_vintages)""",
            (old.decision_time,),
        ).fetchone()
        if published is None:
            return None
        old_equity=old.cfg["equity_gold"]
        new_equity=cfg["equity_gold"]
        if old_equity!=new_equity and (min(old_equity,new_equity)*10000 < self.merchant_cash_required):
            return None
        if (epoch is None or now<old.decision_time
                or now>old.decision_time+30*60
                or now-epoch>cfg["max_feed_age_hours"]*HOUR
                or self.identity!=self._identity(db,cfg,now)
                or self.inputs!=_market_inputs(cfg)
                or infos!=old.infos
                or _recipe_rows(catalog(db,cfg))!=_recipe_rows(old.specs)):
            return None
        restored=Session(old.tape,cfg,infos,old.specs,old.hour,old.decision_time,
                         external_priors=old.external_priors,operations=old.operations)
        for attr in ("calendar","crowding","upstream","forecasts"):
            setattr(restored,attr,getattr(old,attr))
        restored.spread_index=old.spread_index
        restored._prices=old._prices.copy()
        restored.exclusions.update(old.exclusions)
        return restored

    def allocate(self, compute, session, cfg, holdings, cash, equity, pending, receivables,
                 workers, alpha_check):
        holdings=sorted(holdings,key=lambda h:(h["item"],h["cluster"],h["qty"],h["value"]))
        key=(tuple((h["item"],h["cluster"],h["qty"],h["value"]) for h in holdings),
             cash,equity,frozenset(pending),receivables,
             {name:value for name,value in cfg.items() if name!="capital_as_of"})
        if self.sizing is not None and key==self.sizing[0]:
            self.sizing_hits+=1
            return (*deepcopy(self.sizing[1]),alpha_check())
        sized=compute(session,cfg,holdings,cash,equity,pending,receivables,workers,alpha_check,
                      cached_flat=self.flat_sizes)
        self.sizing=(deepcopy(key),deepcopy(sized[:-1]))
        if self.flat_sizes is None:
            self.flat_sizes=deepcopy(sized[1])
        return sized
