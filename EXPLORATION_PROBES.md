# Known-craft exploration probes

The exploration sleeve asks a narrow question that the production model cannot
answer from the present archive: can one minimal recipe lot of a known craft
with positive current full-sale economics actually fill for this character?
It is an experiment, not an alpha claim or deployment capacity.

## Isolation contract

`wowquant.exploration` never constructs production candidates or trades. Probe
rows are excluded from the production forecast family and FDR, portfolio
allocator, official alpha/Sharpe/deployment/turnover metrics, production plan,
and `trade_sheet.csv`. Profiteer's faction-wide sale rate and units/day rank
which unanswered questions are most useful; they do not establish house-111
flow, a personal fill, or repeated capital turns.

A public nomination requires all of the following:

- the recorded character knows the recipe;
- at least the configured number of complete conservative daily windows exists
  and every one has zero confirmed `sure` purchases;
- the current synchronized public output quote and every input curve can fund
  one minimal recipe lot;
- a 24-hour one-copper undercut has positive fee-net full-sale economics; and
- Profiteer reports a positive sale rate and at least one inferred recipe lot
  per day.

Only one recipe is retained per output-liquidity question. The public frontier
remains blocked. Before a row can be labeled `READY_FOR_MANUAL_EXPERIMENT`, the
live gate reprices the exact lot from fresh, complete addon books for the output
and every input, excludes own output tiers, confirms the fee-net spread remains
positive, verifies current wallet telemetry and available funding after
production reserves, and rejects any output already held, posted, selected by
production, unresolved, or scheduled.

## Downside budget and exact frontier

For each one-lot, 24-hour experiment:

```text
funding = exact input sweep + 24h posting deposit
guaranteed downside = max(0, funding - exact NPC output salvage)
```

This is the expiry case: nothing sells, the deposit is lost, and every produced
unit is sold to an NPC. The total downside budget is the selected production
book's robust expected new P&L over its 24-hour horizon, converted down to whole
copper. It is not a percentage of NAV.

An exact deterministic 0/1 knapsack maximizes the predeclared information
priority score under that downside budget. The score is Profiteer sale rate ×
inferred recipe lots/day × one-lot funding. It ranks the economic scale of the
question to validate; it is explicitly not expected P&L. Ties prefer less total
downside and then stable item/recipe order.

## Cross-sleeve marginal evidence queue

`./wowq acquisition` also reads the latest immutable production report and
emits a bounded research-only queue spanning two unanswered questions:

- known crafts with 9–14 complete days but zero confirmed flow, limited to at
  most three complete-book refreshes or one-lot probes; and
- unknown-recipe acquisition families just outside their isolated FDR cutoff
  (`level < q <= 1.25 × level`), limited to at most five paired-flow and unlock/
  operation-metadata collection tasks.

The queue has at most eight rows. Its marginal priority score is
`turnover information opportunity × resolution-weight proxy × (1 + edge-quality proxy)`.
For a known craft, opportunity is exactly one minimal 24-hour probe lot and the
resolution weight is Profiteer's sell rate. For acquisition, opportunity is the
already-reported verified operational turnover when available, otherwise the
market turnover upper bound, and the weight is `FDR level / q`. The latter is
threshold proximity, not a probability that one more day will pass FDR.

Accordingly, the exported `marginal_turnover_information_gain_proxy_gold_per_day`
is a ranking quantity—not expected deployable turnover, alpha, Sharpe, or
additive capacity. It cannot change a recipe's known flag, production
eligibility, either FDR universe, or the allocator. A known-craft capital probe
is marked ready only after the existing live exploration gate passes; an
acquisition row can request data and metadata research but never authorizes a
recipe purchase or trade.

## Current public frontier

At the latest 2026-11-29 v24 decision, nine known crafts met the public
nomination rules. Their combined one-lot funding was 4.3287g and combined
guaranteed downside 3.0860g. The selected production book supplied a 0.8082g
information-risk budget. The exact public research frontier selected Copper
Axe, Pearl-handled Dagger, Heavy Copper Maul, Silver Rod, and Truesilver Rod:
1.1870g of one-lot funding with 0.8063g total guaranteed downside and 0.0019g
budget headroom.

All five rows are still public nominations, not executable tickets. The live
check currently selects zero: the addon wallet/auction observations are stale
and the required complete addon input/output books are absent. A later report
must rebuild the frontier from exact current addon books and pass the wallet,
inventory, ordinary-book, unresolved-position, and scheduled-position checks.
Repricing may select a different subset or no subset.

## Prospective personal evidence

If a user manually runs a ready experiment, each action should be recorded with
the probe report timestamp:

```bash
./wowq fill --strategy exploration_probe --report-ts REPORT_TS \
  --item ITEM_ID --side craft --qty OUTPUT_UNITS --price INPUT_COST_PER_UNIT_GOLD \
  --note "one-lot information experiment"
```

Use the same strategy, report timestamp, and item for the later post, sale,
cancel, or expiry records. `probe_lifecycle_evidence()` limits candidate
owned-auction events to the latest report's logged-post window. The execution
schema does not yet retain an auction ID, so those same-item events remain
explicitly ambiguous and are not counted as matched lifecycle evidence. They
cannot promote the probe into production alpha. If a direct AH-to-NPC vendor
sweep is READY, it has first use of the residual wallet; probes remain blocked
until that sweep completes and a fresh wallet observation is recorded.

