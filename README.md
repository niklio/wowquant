# WoW Quant

A continuous, fee-aware auction house forecasting, integer portfolio optimization, and execution harness for World of Warcraft (built and battle-tested on Classic / Forever).

It ingests public auction feeds and passive in-game captures, forecasts per-cycle fill rates and net P&L across posting prices/durations/lot sizes (accounting for AH cuts, lost deposits, queue competition, settlement delay, and full-ladder input slippage), and allocates capital on the attainable integer frontier with strict multiple-testing (FDR/BY) controls.

> **Note:** This repo is the core forecasting engine, execution harness, and companion capture addon extracted for sharing and adaptation. It is **not** a turn-key bot or guaranteed-profit script — expect to adapt `config.json`, data-feed wiring, and addon inputs to your own realm, character, and professions (Antigravity / `agy` makes that fast — see [`AGENTS.md`](AGENTS.md)).

---

## Quick Start

### 1. Create a Python environment

Requires Python 3.11+ (`numpy`, `scipy`, `Pillow`; `pytest` and `lupa` for tests).

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-dev.txt
```

Optional — compile the C forecast replay accelerator (`native/forecast/replay.c`) for much faster historical replays:

```sh
./native/forecast/build.sh
```

Verify the test suite runs:

```sh
.venv/bin/pytest tests/test_core.py
```

### 2. Create `config.json`

Copy `config.example.json` to `config.json` and update the top fields for your setup:

```sh
cp config.example.json config.json
```

Key fields to edit first:
- `wow_root`: Path to your WoW install folder (e.g. `/Applications/World of Warcraft/_forever_` or `_classic_era_`, `_classic_`, etc.).
- `account`: Your WTF account folder name under `WTF/Account/` (e.g. `123456789#1`).
- `house` / `collect_houses`: Auction house ID for your realm/faction in the public feeds (see `DATA_FEEDS.md`).
- `faction`: `"Alliance"` or `"Horde"`.
- `character`: `"CharacterName-RealmName"` matching your SavedVariables key.
- `timezone`: Your local IANA timezone (e.g. `"America/New_York"`).

### 3. Install the companion addon (`addon/WowQuantCapture`)

Copy `addon/WowQuantCapture` into `<wow_root>/Interface/AddOns/WowQuantCapture`, restart WoW, and enable **WoW Quant Capture**.

In-game slash commands:
- `/wq` — show capture status (market mapping, wallet, bags, auctions, mailbox).
- `/wqscan ITEM_ID ITEM_ID ...` — passively scan exact AH price ladders for specific items.

---

## Adapting to Your Professions & Addons

You do **not** need the original character's professions or full addon stack to use this repo:

### Different Professions (or No Crafting)
- **Known crafts are discovered dynamically** from your saved profession/recipe records — nothing in the core optimizer hardcodes a specific profession.
- **No crafting professions yet?** Ordinary flips (`flip`), overnight/calendar resales (`overnight`, `weekday_weekend`), and vendor arbitrage (`vendor_arbitrage_enabled`) work independently of crafting.
- **Evaluating recipes to learn next:** `./wowq acquisition` researches unknown recipes separately (read-only, never generates executable orders) and can optionally incorporate `data/recipe_unlocks.json` and `data/recipe_operations.json`.

### Missing Addons Out of the Box
- **`WowQuantCapture` (included in `addon/WowQuantCapture`)**: Handles passive AH depth ladders, wallet, bags, bank, mailbox, and auction ledger checkpoints. Start here.
- **Forever Profiteer (optional)**: Originally used alongside `WowQuantCapture` for full-AH market overviews, known-recipe exports, and gold logs. If you don't have it (or play a different WoW flavor), you can still pull public market history/books (`DATA_FEEDS.md`) and use `agy` to adapt `wowquant/store.py` / `wowquant/balance.py` to read from TSM, Auctionator, or `WowQuantCapture` alone.
- **RestedXP (`restedxp_fallback_items`)**: Completely optional quest/leveling item protection list. Leave it as `[]` in `config.json` if you don't use RestedXP.
- **TSM public data**: Controlled by `tsm_enabled` in `config.json`; used as a research-only fair-value prior and can be toggled off anytime.

---

## Getting Started with Antigravity (`agy`)

This repo includes an [`AGENTS.md`](AGENTS.md) written specifically to onboard an AI coding agent (`agy`) to the codebase. Open this repo in Antigravity and start with a prompt like:

> "Read `AGENTS.md` and `config.example.json`. Help me set up `config.json` for my character on `<realm/faction>` with `<my professions>`. I currently have `<list addons you have>` installed — check what needs to be adapted in `wowquant/store.py` or `addon/WowQuantCapture` so `./wowq run` works for my setup."

---

## Core CLI Commands

```sh
./wowq run          # ingest saved data/feeds and generate reports/latest.md + execution plan
./wowq status       # collection age, retained snapshots, ledger count, capture status
./wowq next-task    # pick the next capture/scan/execution step and emit /wqscan commands
./wowq history      # refresh public price and market-flow archives
./wowq backtest     # historical replay, forecast errors, and benchmarks
./wowq forward      # frozen prospective out-of-sample research ledger (Champion vs Challenger)
./wowq acquisition  # research unknown recipes (research-only; never creates execution tickets)
./wowq mark --from-addon --external-flow 0 --note "Daily NAV mark"
./wowq fill --item 2836 --side buy --qty 10 --price 0.005 --strategy craft --report-ts 1234567890
```

Background collection can be scheduled via `tools/tick.py` (which uses file locking and only regenerates the full portfolio report when new overview data or decision-relevant wallet/book/ledger changes arrive).

---

## Repository Layout

| Path | Purpose |
| --- | --- |
| `wowquant/` | Core Python package: forecasting (`forecasts.py`), portfolio optimization (`model.py`), reporting (`report.py`), data store & ingestion (`store.py`, `history.py`, `tsm.py`), execution harness (`next_task.py`, `executor_decision.py`, `craft_execution.py`, `live*.py`), backtesting (`backtest.py`, `forward.py`), and CLI (`__main__.py`). |
| `addon/WowQuantCapture/` | Passive in-game Lua addon for AH price ladders, wallet, bags, bank, mailbox, and auction ledger capture. |
| `native/forecast/` | Optional C accelerator (`replay.c`) for fast historical state-machine replay. |
| `tools/` | Scheduled collector (`tick.py`), local addon/launchd installer (`install_local.py`), and history audit utilities. |
| `tests/` | Unit & contract tests for forecasting, allocator modes, microstructure, craft claims, and live capture reconciliation. |
| `MODEL.md` | Mathematical & microstructure specification (price frontiers, rolling-first-ask, deposit reserves, FDR/BY corrections). |
| `DATA_FEEDS.md` | Feed hierarchy, cadence, provenance, and research-vs-production boundaries. |
| `EXPLORATION_PROBES.md` | One-lot known-craft exploration experiment contract. |
