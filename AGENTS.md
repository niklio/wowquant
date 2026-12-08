# AGENTS.md — Onboarding Guide for Antigravity (`agy`)

This file helps an AI coding agent quickly understand **WoW Quant** and adapt it for a new user's realm, character, professions, and installed addons.

## What This Repo Contains

- **Core forecasting & portfolio allocator** (`wowquant/`):
  - `wowquant/forecasts.py` — per-item fill-rate, queue-competition, and net P&L replay across price discounts (`ask-1c`, 1%, 2%, 5%, 10%, 15%), posting durations (2h/8h/24h), lot sizes, and rolling-first-ask policies.
  - `wowquant/model.py` — integer portfolio optimizer (exact grouped enumeration + MILP fallback), relist deposit reserve accounting, shared-ingredient ladder pooling, paired-day covariance/CVaR, and Benjamini–Yekutieli FDR haircuts.
  - `wowquant/report.py` — generates `reports/latest.md`, `reports/latest.json`, `reports/trade_sheet.csv`, and `reports/execution_plan.json`.
  - `wowquant/store.py` & `wowquant/history.py` — SQLite schema (`data/research.sqlite3`), SavedVariables ingestion, and public market-feed collection.
  - `wowquant/balance.py` & `wowquant/owned_inventory.py` — automatic capital sizing from addon wallet, mailbox receivables, held deposits, and conservatively marked inventory.
- **Execution harness & live capture** (`wowquant/`):
  - `wowquant/__main__.py` — CLI entry point (`./wowq <subcommand>`).
  - `wowquant/next_task.py` & `wowquant/executor_decision.py` — decides the next scan, checkout, craft, posting, or mail-collection action.
  - `wowquant/craft_execution.py` & `wowquant/craft_batch.py` — inventory-netted craft claim/release workflow (`craft-claim`, `craft-release`).
  - `wowquant/live.py`, `live_quote.py`, `live_inventory.py`, `live_auctions.py`, `live_bank.py`, `live_mail.py`, `live_ledger.py`, `live_vendor.py` — live SavedVariables checkpoint readers.
  - `wowquant/executor_handoff.py` — manual handoff queue (set `WOWQUANT_DASHBOARD_URL` if using a local dashboard).
- **Research & evaluation modules**:
  - `wowquant/backtest.py`, `wowquant/forward.py`, `wowquant/acquisition.py`, `wowquant/crowding.py`, `wowquant/upstream.py`, `wowquant/vendor_arbitrage.py`, `wowquant/exploration.py`.
- **Companion WoW addon**:
  - `addon/WowQuantCapture/` — passive Lua observer (`Capture.lua`, `CommodityQuote.lua`, `BankCheckpoint.lua`, `MailboxCheckpoint.lua`, `LedgerCheckpoint.lua`).
- **Native replay accelerator**:
  - `native/forecast/replay.c` + `build.sh` (optional; Python fallback works automatically when `replay.dylib` is not built or `native_forecast_replay` is `false`).

## Onboarding Checklist for a New User

When helping a new user get started on their own machine:

1. **Inspect their WoW installation & SavedVariables**
   - Locate their WoW root (`_forever_`, `_classic_era_`, `_classic_`, etc.), `WTF/Account/<ACCOUNT_ID>/`, realm, faction, and character name.
   - Check which addons they actually have installed in `Interface/AddOns/` (e.g., `WowQuantCapture`, Forever Profiteer, TradeSkillMaster, Auctionator, etc.).
2. **Create `config.json` from `config.example.json`**
   - Set `wow_root`, `account`, `house`, `collect_houses`, `faction`, `character`, `timezone`.
   - Keep `restedxp_fallback_items: []`, `npc_vendor_verifications: {}`, `character_identity_aliases: {}` unless the user needs them.
   - If the user doesn't want to compile `native/forecast/replay.c` immediately, set `"native_forecast_replay": false` (or run `./native/forecast/build.sh`).
3. **Adapt for their addons & market feeds**
   - Always install `addon/WowQuantCapture` into `<wow_root>/Interface/AddOns/WowQuantCapture`.
   - If the user does **not** have Forever Profiteer installed:
     - Check `wowquant/store.py` and `wowquant/balance.py` for any assumptions that read Forever Profiteer SavedVariables (`ForeverProfiteer.lua`) for overview snapshots, known recipes, or fallback gold logs.
     - Wire in either public feeds (see `DATA_FEEDS.md`), `WowQuantCapture`-only state, or an adapter for their installed AH/profession addon (e.g. TSM/Auctionator).
   - Check `addon/WowQuantCapture/Capture.lua` if the user's client interface version or faction-capital map IDs differ from Classic/Forever.
4. **Adapt for their professions**
   - Crafts are driven by saved known-recipe records, not hardcoded professions.
   - If their character has no crafting professions yet (or while setting up recipe ingestion), `"strategies": ["flip", "overnight", "weekday_weekend"]` lets them start immediately with non-craft trading.
   - Use `./wowq acquisition` to evaluate unknown recipes for their target professions.
5. **Verify locally**
   - Run `.venv/bin/pytest tests/test_core.py` to confirm the environment is healthy.
   - Run `./wowq status` and `./wowq run` to generate the initial `data/research.sqlite3` and `reports/latest.md`.

## Core Invariants to Preserve

- **Passive / read-only capture**: Never modify other addons' SavedVariables or automate protected game actions.
- **Honest accounting**: Never fabricate fills, liquidity, or cost basis. Stale balances, stale quotes (>15m), or unresolved postings must fail closed (`BLOCKED`), not silently trade.
- **Relist deposit reserve**: Keep enough liquid gold ring-fenced for the next listing deposit on active and planned auctions.
- **Research vs. production isolation**: `acquisition`, `working_inventory`, `exploration_probes`, and `vendor_arbitrage` research sleeves must not leak into production execution tickets or FDR families unless explicitly promoted.
