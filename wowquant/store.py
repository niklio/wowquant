import contextlib
import hashlib
import json
import math
import sqlite3
import time
from pathlib import Path
from .lua_data import array, load, loads, read_source

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["min_buyout", "quantity", "auctions", "market_value", "normal_7d", "sold_per_day_7d",
          "market_avg_14d", "days_7d", "region_avg_14d", "sales_days_7d", "sell_rate_7d",
          "price_trend_7d", "supply_trend_7d", "buy_avg_20", "buy_avg_100", "normal_30d",
          "low_24h", "sweep_at", "sweep_from"]

def config(path=None):
    cfg_path = Path(path) if path is not None else ROOT / "config.json"
    if path is None and not cfg_path.exists():
        example_path = ROOT / "config.example.json"
        if example_path.exists():
            cfg_path = example_path
    c = json.loads(cfg_path.read_text())
    if c.get("execution_mode", "daily") not in ("daily", "continuous"):
        raise ValueError("execution_mode must be daily or continuous")
    for key in ("decision_interval_minutes", "optimizer_horizon_hours"):
        value = c.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid positive setting: {key}")
    craft_lag = c.get("craft_purchase_to_post_lag_hours", 0)
    if (type(craft_lag) is not int or not 0 <= craft_lag <= 23
            or craft_lag >= c["optimizer_horizon_hours"]):
        raise ValueError(
            "craft_purchase_to_post_lag_hours must be an integer from 0 to 23 "
            "and smaller than the optimizer horizon"
        )
    for key in ("session_minutes", "max_trades"):
        value = c.get(key)
        if value is not None and (not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0):
            raise ValueError(f"{key} must be positive or null")
    craft_minutes = c.get("craft_queue_minutes")
    if craft_minutes is not None and (isinstance(craft_minutes, bool)
            or not isinstance(craft_minutes, (int, float)) or not math.isfinite(craft_minutes)
            or not 0 <= craft_minutes <= 60 * c["optimizer_horizon_hours"]):
        raise ValueError("craft_queue_minutes must be between zero and the optimizer horizon in minutes, or null")
    queue = c.get("fresh_undercut_queue_multiple", 0)
    if not isinstance(queue, (int, float)) or not math.isfinite(queue) or queue < 0:
        raise ValueError("fresh_undercut_queue_multiple must be finite and nonnegative")
    if c.get("portfolio_objective", "net_pnl") not in ("net_pnl", "net_sharpe"):
        raise ValueError("portfolio_objective must be net_pnl or net_sharpe")
    if c.get("portfolio_target_role", "mandate") not in ("mandate", "diagnostic"):
        raise ValueError("portfolio_target_role must be mandate or diagnostic")
    if not isinstance(c.get("joint_target_attainment", False), bool):
        raise ValueError("joint_target_attainment must be true or false")
    exact_grouped_state_limit=c.get("exact_grouped_state_limit",1_000_000)
    if type(exact_grouped_state_limit) is not int or exact_grouped_state_limit<1:
        raise ValueError("exact_grouped_state_limit must be a positive integer")
    # Materialize the default so callers loading an older configuration see
    # the same explicit optimization boundary as the allocator.
    c["exact_grouped_state_limit"]=exact_grouped_state_limit
    turnover = c.get("minimum_daily_equity_turnover", 0)
    if not isinstance(turnover, (int, float)) or not math.isfinite(turnover) or turnover < 0:
        raise ValueError("minimum_daily_equity_turnover must be finite and nonnegative")
    if not isinstance(c.get("price_frontier_enabled", False), bool):
        raise ValueError("price_frontier_enabled must be true or false")
    if not isinstance(c.get("price_frontier_adaptive_breakpoints", False), bool):
        raise ValueError("price_frontier_adaptive_breakpoints must be true or false")
    if not isinstance(c.get("price_frontier_adaptive_research_enabled", False), bool):
        raise ValueError(
            "price_frontier_adaptive_research_enabled must be true or false"
        )
    if not isinstance(c.get("rolling_first_ask_enabled", False), bool):
        raise ValueError("rolling_first_ask_enabled must be true or false")
    rolling_latency=c.get("rolling_cancel_mail_latency_hours",1)
    if (not isinstance(rolling_latency,(int,float))
            or not math.isfinite(rolling_latency) or rolling_latency<1):
        raise ValueError(
            "rolling_cancel_mail_latency_hours must be finite and at least one"
        )
    discounts = c.get("price_discount_grid", [])
    if (not isinstance(discounts, list) or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not 0 < value < 1
            for value in discounts)):
        raise ValueError("price_discount_grid must contain finite fractions between zero and one")
    if discounts != sorted(set(discounts)):
        raise ValueError("price_discount_grid must be strictly increasing without duplicates")
    for key, default in (("price_frontier_max_evaluated_lots", 160),
                         ("price_frontier_max_lot_states", 12),
                         ("price_frontier_max_states_per_item", 48)):
        frontier_states = c.get(key, default)
        if type(frontier_states) is not int or frontier_states < 1:
            raise ValueError(f"{key} must be a positive integer")
    utilization = c.get("minimum_deployed_equity_fraction", 0)
    if (not isinstance(utilization, (int, float)) or not math.isfinite(utilization)
            or not 0 <= utilization <= 1):
        raise ValueError("minimum_deployed_equity_fraction must be between zero and one")
    relists=c.get("relist_reserve_cycles",1)
    if not isinstance(relists,(int,float)) or not math.isfinite(relists) or relists < 0:
        raise ValueError("relist_reserve_cycles must be finite and nonnegative")
    correlation = c.get("repeat_cycle_correlation", 1)
    if not isinstance(correlation, (int, float)) or not math.isfinite(correlation) or not 0 <= correlation <= 1:
        raise ValueError("repeat_cycle_correlation must be between zero and one")
    release = c.get("capital_release_quantile", .75)
    if not isinstance(release, (int, float)) or not math.isfinite(release) or not .5 <= release <= 1:
        raise ValueError("capital_release_quantile must be between 0.5 and one")
    discovery = c.get("ordinary_forecast_fdr", .10)
    if not isinstance(discovery, (int, float)) or not math.isfinite(discovery) or not 0 < discovery <= 1:
        raise ValueError("ordinary_forecast_fdr must be positive and at most one")
    microstructure_days = c.get("microstructure_min_days", 5)
    if type(microstructure_days) is not int or microstructure_days <= 0:
        raise ValueError("microstructure_min_days must be a positive integer")
    support_hours = c.get("confirmed_trade_support_hours", 24)
    if type(support_hours) is not int or support_hours <= 0:
        raise ValueError(
            "confirmed_trade_support_hours must be a positive integer"
        )
    microstructure_retention = c.get("microstructure_unknown_capacity_retention", .50)
    if (not isinstance(microstructure_retention, (int, float))
            or not math.isfinite(microstructure_retention)
            or not 0 < microstructure_retention <= 1):
        raise ValueError("microstructure_unknown_capacity_retention must be positive and at most one")
    microstructure_queue = c.get("microstructure_unknown_queue_multiple", 1.)
    if (not isinstance(microstructure_queue, (int, float))
            or not math.isfinite(microstructure_queue) or microstructure_queue < 0):
        raise ValueError("microstructure_unknown_queue_multiple must be finite and nonnegative")
    if not isinstance(c.get("require_prospective_alpha", False), bool):
        raise ValueError("require_prospective_alpha must be true or false")
    if not isinstance(c.get("rolling_first_ask_production_enabled", True), bool):
        raise ValueError(
            "rolling_first_ask_production_enabled must be true or false"
        )
    if not isinstance(c.get("tsm_enabled", False), bool):
        raise ValueError("tsm_enabled must be true or false")
    for key, default in (("tsm_realm_refresh_hours", 3), ("tsm_region_refresh_hours", 24)):
        value = c.get(key, default)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
    reserve_universe=c.get("history_reserve_universe_limit",240)
    if type(reserve_universe) is not int or reserve_universe < 0:
        raise ValueError("history_reserve_universe_limit must be a nonnegative integer")
    acquisition_universe=c.get("history_acquisition_universe_limit",60)
    if type(acquisition_universe) is not int or acquisition_universe < 0:
        raise ValueError(
            "history_acquisition_universe_limit must be a nonnegative integer"
        )
    paired_limit=c.get("paired_feed_completion_limit",8)
    if type(paired_limit) is not int or paired_limit<0:
        raise ValueError(
            "paired_feed_completion_limit must be a nonnegative integer"
        )
    paired_expiry=c.get("paired_feed_completion_expiry_hours",72)
    if (isinstance(paired_expiry,bool)
            or not isinstance(paired_expiry,(int,float))
            or not math.isfinite(paired_expiry) or paired_expiry<=0):
        raise ValueError(
            "paired_feed_completion_expiry_hours must be finite and positive"
        )
    for key, default in (("book_refresh_requests_per_tick", 8),
                         ("book_refresh_universe_limit", 48),
                         ("flow_history_requests_per_tick", 12)):
        value = c.get(key, default)
        if type(value) is not int or value < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    vendor_check_age=c.get("npc_vendor_verification_max_age_hours",24)
    if (isinstance(vendor_check_age,bool)
            or not isinstance(vendor_check_age,(int,float))
            or not math.isfinite(vendor_check_age) or vendor_check_age<=0):
        raise ValueError(
            "npc_vendor_verification_max_age_hours must be finite and positive"
        )
    vendor_checks=c.get("npc_vendor_verifications",{})
    if not isinstance(vendor_checks,dict):
        raise ValueError("npc_vendor_verifications must be an object")
    for item,check in vendor_checks.items():
        try:
            normalized=str(int(item))
        except (TypeError,ValueError):
            normalized=""
        if normalized!=str(item) or int(item)<=0 or not isinstance(check,dict):
            raise ValueError(
                "npc_vendor_verifications keys must be positive item IDs"
            )
        if not isinstance(check.get("verified",False),bool):
            raise ValueError(
                "npc_vendor_verifications verified flags must be boolean"
            )
        if not check.get("verified",False):
            continue
        for key in ("unit_cost_copper","pack_units","as_of"):
            if type(check.get(key)) is not int or check[key]<=0:
                raise ValueError(
                    f"npc_vendor_verifications {key} must be a positive integer"
                )
        for key in ("in_stock","unlimited_stock"):
            if not isinstance(check.get(key),bool):
                raise ValueError(
                    f"npc_vendor_verifications {key} must be boolean"
                )
        available=check.get("available_units")
        if (not check["unlimited_stock"]
                and (type(available) is not int or available<0)):
            raise ValueError(
                "finite npc_vendor_verifications require nonnegative available_units"
            )
    probe_window=c.get("exploration_probe_evidence_window_hours",48)
    if (isinstance(probe_window,bool)
            or not isinstance(probe_window,(int,float))
            or not math.isfinite(probe_window) or probe_window<=0):
        raise ValueError(
            "exploration_probe_evidence_window_hours must be finite and positive"
        )
    if not isinstance(c.get("vendor_arbitrage_enabled", True), bool):
        raise ValueError("vendor_arbitrage_enabled must be true or false")
    vendor_limit=c.get("vendor_arbitrage_universe_limit",80)
    if type(vendor_limit) is not int or vendor_limit < 0:
        raise ValueError("vendor_arbitrage_universe_limit must be a nonnegative integer")
    vendor_atom_limit=c.get("vendor_arbitrage_public_atom_limit",3)
    if type(vendor_atom_limit) is not int or vendor_atom_limit<0:
        raise ValueError(
            "vendor_arbitrage_public_atom_limit must be a nonnegative integer"
        )
    vendor_atom_refresh=c.get(
        "vendor_arbitrage_public_atom_refresh_minutes",60
    )
    if (isinstance(vendor_atom_refresh,bool)
            or not isinstance(vendor_atom_refresh,(int,float))
            or not math.isfinite(vendor_atom_refresh)
            or vendor_atom_refresh<=0):
        raise ValueError(
            "vendor_arbitrage_public_atom_refresh_minutes must be finite and positive"
        )
    vendor_age=c.get(
        "vendor_arbitrage_public_book_max_age_minutes",
        float(c.get("max_feed_age_hours",2))*60,
    )
    if (isinstance(vendor_age,bool) or not isinstance(vendor_age,(int,float))
            or not math.isfinite(vendor_age) or vendor_age<=0):
        raise ValueError(
            "vendor_arbitrage_public_book_max_age_minutes must be finite and positive"
        )
    operations_age=c.get("vendor_arbitrage_operations_max_age_hours",24)
    if (isinstance(operations_age,bool)
            or not isinstance(operations_age,(int,float))
            or not math.isfinite(operations_age) or operations_age<=0):
        raise ValueError(
            "vendor_arbitrage_operations_max_age_hours must be finite and positive"
        )
    vendor_exclusions=c.get("vendor_arbitrage_exclusions",[])
    if (not isinstance(vendor_exclusions,list)
            or any(type(item) is not int or item<=0 for item in vendor_exclusions)
            or len(set(vendor_exclusions))!=len(vendor_exclusions)):
        raise ValueError("vendor_arbitrage_exclusions must contain unique positive item IDs")
    operations=c.get("vendor_arbitrage_operations",{})
    if not isinstance(operations,dict) or not isinstance(operations.get("verified",False),bool):
        raise ValueError("vendor_arbitrage_operations must contain a boolean verified flag")
    if operations.get("verified"):
        from .vendor_arbitrage import operational_gate
        if not operational_gate(c,10000,int(time.time()))["verified"]:
            raise ValueError(
                "verified vendor_arbitrage_operations require p75 mail/service times, "
                "matched cycles, observed daily turnover and an as-of timestamp"
            )
    if c.get("capital_mode") != "addon":
        for k in ("equity_gold", "liquid_gold"):
            if not isinstance(c[k], (float, int)) or c[k] < 0:
                raise ValueError(f"Invalid {k}")
        if c["liquid_gold"] > c["equity_gold"] or c["equity_gold"] <= 0:
            raise ValueError("Invalid capital values")
    for k in ("cash_reserve_fraction","max_input_market_share","faction_cut","buy_buffer","sell_buffer"):
        if not isinstance(c[k],(float,int)) or not 0 <= c[k] < 1:
            raise ValueError(f"Invalid fraction: {k}")
    # A value of one explicitly disables the old sub-NAV concentration
    # ceiling. Keep these controls configurable for research and emergency
    # policies, but production relies on empirical impact capacity and the
    # correlated scenario/CVaR model rather than arbitrary round percentages.
    for k in ("max_item_equity_fraction","max_cluster_equity_fraction"):
        if not isinstance(c[k],(float,int)) or not 0 <= c[k] <= 1:
            raise ValueError(f"Invalid fraction: {k}")
    thin_rate=c.get("thin_lot_min_sell_rate",.40)
    if (type(thin_rate) not in (int,float) or not math.isfinite(thin_rate)
            or not 0 < thin_rate <= 1):
        raise ValueError("thin_lot_min_sell_rate must be positive and at most one")
    if c["house"] not in (111, 114):
        raise ValueError("Choose a supported faction auction house (111 or 114)")
    if any(type(c.get(k,v)) is not int or c.get(k,v)<2 for k,v in
           (("seasonal_min_nights",7),("seasonal_min_weeks",5),("seasonal_lookback_weeks",26))):
        raise ValueError("Seasonal sample lengths must be integers of at least two cycles")
    if not 0<c.get("seasonal_fdr",.1)<=1:
        raise ValueError("The seasonal false discovery level must be positive and at most one")
    threshold=c.get("crowding_roi",.5)
    if type(threshold) not in (int,float) or not math.isfinite(threshold) or threshold<=0:
        raise ValueError("The crafting spread threshold must be finite and positive")
    if type(c.get("crowding_min_events",5)) is not int or c.get("crowding_min_events",5)<2:
        raise ValueError("The reagent forecast needs at least two matched historical events")
    if c.get('require_live_depth') is not True:
        raise ValueError('An execution ticket requires fresh depth observations')
    if c.get('max_drawdown_stop') is not None:
        raise ValueError('Automatic drawdown stops are not implemented; current mandate has none')
    if not isinstance(c.get("native_forecast_replay", False), bool):
        raise ValueError("native_forecast_replay must be true or false")
    if not isinstance(c.get("prepared_forecast_service", False), bool):
        raise ValueError("prepared_forecast_service must be true or false")
    workers = c.get("live_forecast_workers", 1)
    if type(workers) is not int or not 1 <= workers <= 5:
        raise ValueError("live_forecast_workers must be an integer from 1 through 5")
    canaries = c.get("executor_decision_canaries")
    if "executor_quote_pass_enabled" in c and not isinstance(c["executor_quote_pass_enabled"], bool):
        raise ValueError("executor_quote_pass_enabled must be true or false")
    if canaries is not None:
        allowed_canary_keys = {"enabled", "craft_claim", "checkout", "posting", "mailbox"}
        if not isinstance(canaries, dict):
            raise ValueError("executor_decision_canaries must be an object")
        unknown = sorted(set(canaries) - allowed_canary_keys)
        if unknown:
            raise ValueError(f"Unknown executor_decision_canaries keys: {', '.join(unknown)}")
        for k, v in canaries.items():
            if not isinstance(v, bool):
                raise ValueError(f"executor_decision_canaries.{k} must be true or false")
    from .character_identity import validate_character_identity_aliases
    validate_character_identity_aliases(c)
    return c

# Keep the immutable-vintage selector separate from the large report payload.
FORWARD_REPORT_INDEX = """
CREATE TABLE IF NOT EXISTS forward_report_index(
    ts INTEGER PRIMARY KEY, model TEXT, has_shadow INTEGER NOT NULL, policy_id TEXT
);
CREATE TABLE IF NOT EXISTS account_only_report_vintages(
    ts INTEGER PRIMARY KEY, market_fit_origin_at INTEGER NOT NULL
);
CREATE TRIGGER IF NOT EXISTS remove_account_only_vintage AFTER DELETE ON reports BEGIN
    DELETE FROM account_only_report_vintages WHERE ts=OLD.ts;
END;
CREATE VIEW IF NOT EXISTS forward_report_headers AS
WITH report_data AS (
    SELECT ts, json_extract(payload, '$.model') model,
           json_extract(payload, '$.shadow') shadow
    FROM reports
), arms AS (
    SELECT ts, model, shadow, json_extract(shadow, '$.diagnostic_net_sharpe_challenger') challenger
    FROM report_data
)
SELECT ts, model,
       CASE WHEN json_type(shadow, '$.research_only') = 'true'
              AND json_type(shadow, '$.plan') = 'array'
              AND json_type(shadow, '$.spread_plan') = 'array' THEN 1 ELSE 0 END has_shadow,
       CASE WHEN json_type(shadow, '$.research_only') = 'true'
              AND json_type(challenger, '$.research_only') = 'true'
              AND json_type(challenger, '$.immutable') = 'true'
              AND json_type(challenger, '$.official_metrics_inclusion') = 'false'
              AND json_type(challenger, '$.portfolio_policy_id') = 'text'
              AND json_extract(challenger, '$.portfolio_policy_id') != ''
              AND json_extract(challenger, '$.portfolio_policy_id') =
                  json_extract(challenger, '$.forward_evidence.evidence_namespace')
              AND json_type(challenger, '$.plan') = 'array'
              AND json_type(challenger, '$.paired_champion_plan') = 'array'
              AND json_extract(challenger, '$.portfolio_policy_config.forecast_model') = model
            THEN json_extract(challenger, '$.portfolio_policy_id') END policy_id
FROM arms;
CREATE TRIGGER IF NOT EXISTS forward_report_index_add AFTER INSERT ON reports BEGIN
    INSERT OR REPLACE INTO forward_report_index SELECT * FROM forward_report_headers WHERE ts=NEW.ts;
END;
CREATE TRIGGER IF NOT EXISTS forward_report_index_update AFTER UPDATE ON reports BEGIN
    DELETE FROM forward_report_index WHERE ts=OLD.ts;
    INSERT OR REPLACE INTO forward_report_index SELECT * FROM forward_report_headers WHERE ts=NEW.ts;
END;
CREATE TRIGGER IF NOT EXISTS forward_report_index_remove AFTER DELETE ON reports BEGIN
    DELETE FROM forward_report_index WHERE ts=OLD.ts;
END;
INSERT OR IGNORE INTO forward_report_index
SELECT * FROM forward_report_headers WHERE ts NOT IN (SELECT ts FROM forward_report_index);
"""


# Normalize the recipe knowledge projection once per observation. The raw
# account snapshots remain authoritative and are available to older clients.
RECIPE_HISTORY_INDEX = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS recipe_knowledge_history(
    digest TEXT, item TEXT, spell TEXT, alias TEXT, observed_at INTEGER NOT NULL,
    PRIMARY KEY(digest, item, spell, alias)
);
CREATE INDEX IF NOT EXISTS recipe_knowledge_alias ON recipe_knowledge_history(alias, item, spell, observed_at);
CREATE VIEW IF NOT EXISTS recipe_knowledge_observations AS
SELECT h.digest, output.key item, recipe.key spell, name.key alias, h.observed_at
FROM personal_history h, json_each(h.payload, '$.crafts') output,
     json_each(CASE output.type WHEN 'object' THEN output.value ELSE '{}' END) recipe,
     json_each(CASE recipe.type WHEN 'object' THEN recipe.value ELSE '{}' END, '$.known') name
WHERE h.source='account'
AND json_type(CASE recipe.type WHEN 'object' THEN recipe.value ELSE '{}' END, '$.known')='object'
AND CASE name.type
    WHEN 'true' THEN 1
    WHEN 'integer' THEN name.value != 0
    WHEN 'real' THEN name.value != 0
    WHEN 'text' THEN length(name.value) > 0
    WHEN 'array' THEN json_array_length(name.value) > 0
    WHEN 'object' THEN EXISTS (SELECT 1 FROM json_each(name.value))
    ELSE 0
END;
CREATE TRIGGER IF NOT EXISTS recipe_knowledge_add AFTER INSERT ON personal_history WHEN NEW.source='account' BEGIN
    INSERT OR REPLACE INTO recipe_knowledge_history
    SELECT * FROM recipe_knowledge_observations WHERE digest=NEW.digest;
END;
CREATE TRIGGER IF NOT EXISTS recipe_knowledge_update AFTER UPDATE ON personal_history BEGIN
    DELETE FROM recipe_knowledge_history WHERE OLD.source='account' AND digest=OLD.digest;
    INSERT OR REPLACE INTO recipe_knowledge_history
    SELECT * FROM recipe_knowledge_observations WHERE NEW.source='account' AND digest=NEW.digest;
END;
CREATE TRIGGER IF NOT EXISTS recipe_knowledge_remove AFTER DELETE ON personal_history WHEN OLD.source='account' BEGIN
    DELETE FROM recipe_knowledge_history WHERE digest=OLD.digest;
END;
INSERT OR IGNORE INTO recipe_knowledge_history SELECT * FROM recipe_knowledge_observations;
COMMIT;
"""


def connect(path=None):
    path = Path(path or ROOT / "data/research.sqlite3")
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS snapshots(house INTEGER, ts INTEGER, observed_at INTEGER,
      written INTEGER, digest TEXT, PRIMARY KEY(house,ts));
    CREATE TABLE IF NOT EXISTS prices(house INTEGER, ts INTEGER, item INTEGER, payload TEXT,
      PRIMARY KEY(house,ts,item));
    CREATE INDEX IF NOT EXISTS price_item ON prices(house,item,ts);
    CREATE TABLE IF NOT EXISTS daily(house INTEGER, day TEXT, item INTEGER, ts INTEGER,
      observed_at INTEGER, price REAL, payload TEXT, PRIMARY KEY(house,day,item));
    CREATE TABLE IF NOT EXISTS items(item INTEGER PRIMARY KEY, name TEXT, quality INTEGER,
      vendor REAL, class INTEGER, subclass INTEGER, stack INTEGER, bind_type INTEGER);
    CREATE TABLE IF NOT EXISTS personal(source TEXT PRIMARY KEY, observed_at INTEGER,
      file_mtime INTEGER, payload TEXT);
    CREATE TABLE IF NOT EXISTS personal_history(source TEXT,digest TEXT,observed_at INTEGER,
      file_mtime INTEGER,payload TEXT,PRIMARY KEY(source,digest));
    CREATE TABLE IF NOT EXISTS personal_auction_events(
      id TEXT PRIMARY KEY, event_ts INTEGER NOT NULL, observed_at INTEGER NOT NULL,
      epoch INTEGER NOT NULL, seq INTEGER NOT NULL, character TEXT NOT NULL,
      realm TEXT, house INTEGER, kind TEXT NOT NULL, auction_id INTEGER,
      item INTEGER, quantity INTEGER, unit_price INTEGER, payload TEXT NOT NULL);
    CREATE INDEX IF NOT EXISTS personal_auction_event_time
      ON personal_auction_events(character,house,event_ts,observed_at);
    CREATE TABLE IF NOT EXISTS ledger(id TEXT PRIMARY KEY, ts INTEGER, character TEXT,
      kind TEXT, item INTEGER, qty REAL, amount REAL, refund REAL, quality TEXT, payload TEXT);
    CREATE TABLE IF NOT EXISTS depth(id TEXT PRIMARY KEY, ts INTEGER, observed_at INTEGER,
      house INTEGER, item INTEGER, kind TEXT, complete INTEGER, payload TEXT);
    CREATE INDEX IF NOT EXISTS depth_item ON depth(house,item,ts);
    CREATE TABLE IF NOT EXISTS reports(ts INTEGER PRIMARY KEY, digest TEXT, payload TEXT);
    CREATE TABLE IF NOT EXISTS marks(day TEXT PRIMARY KEY, ts INTEGER, cash REAL,
      inventory REAL, deposits REAL, receivables REAL, external_flow REAL, note TEXT);
    CREATE TABLE IF NOT EXISTS executions(id TEXT PRIMARY KEY, ts INTEGER, report_ts INTEGER,
      strategy TEXT, item INTEGER, side TEXT, qty REAL, unit_price REAL, fee REAL,
      deposit REAL, note TEXT);
    CREATE TABLE IF NOT EXISTS execution_schedules(
      id TEXT PRIMARY KEY REFERENCES executions(id), post_hour INTEGER);
    CREATE TABLE IF NOT EXISTS craft_execution_claims(
      id TEXT PRIMARY KEY, character TEXT NOT NULL, house INTEGER NOT NULL,
      report_ts INTEGER NOT NULL, ticket_key TEXT NOT NULL, claimed_at INTEGER NOT NULL,
      released_at INTEGER, UNIQUE(character,house,report_ts,ticket_key));
    CREATE UNIQUE INDEX IF NOT EXISTS one_open_craft_claim
      ON craft_execution_claims(character,house) WHERE released_at IS NULL;
    CREATE TABLE IF NOT EXISTS craft_execution_claim_members(
      claim_id TEXT NOT NULL REFERENCES craft_execution_claims(id),
      ticket_key TEXT NOT NULL, PRIMARY KEY(claim_id,ticket_key));
    CREATE TABLE IF NOT EXISTS craft_execution_claim_orders(
      claim_id TEXT NOT NULL REFERENCES craft_execution_claims(id),
      ticket_key TEXT NOT NULL,
      item INTEGER NOT NULL,
      name TEXT NOT NULL,
      target_output_units INTEGER NOT NULL,
      owned_output_units INTEGER NOT NULL,
      craft_batches INTEGER NOT NULL,
      craft_output_units INTEGER NOT NULL,
      inventory_observed_at INTEGER NOT NULL,
      baseline_bag_output_units INTEGER NOT NULL,
      baseline_listed_output_units INTEGER,
      baseline_auction_ids TEXT,
      PRIMARY KEY(claim_id,ticket_key));
    CREATE TABLE IF NOT EXISTS craft_execution_claim_posting_receipts(
      id TEXT PRIMARY KEY,
      claim_id TEXT NOT NULL,
      ticket_key TEXT NOT NULL,
      character TEXT NOT NULL,
      house INTEGER NOT NULL,
      item INTEGER NOT NULL,
      auction_id INTEGER NOT NULL,
      posted_at INTEGER NOT NULL,
      quantity INTEGER NOT NULL,
      unit_price_copper INTEGER NOT NULL,
      listing_hours INTEGER NOT NULL,
      deposit_copper INTEGER NOT NULL,
      wallet_before_copper INTEGER NOT NULL,
      wallet_after_copper INTEGER NOT NULL,
      receipt_path TEXT NOT NULL,
      receipt_sha256 TEXT NOT NULL,
      evidence_source TEXT NOT NULL,
      recorded_at INTEGER NOT NULL,
      note TEXT NOT NULL,
      UNIQUE(claim_id,auction_id),
      FOREIGN KEY(claim_id,ticket_key) REFERENCES craft_execution_claim_orders(claim_id,ticket_key));
    CREATE INDEX IF NOT EXISTS craft_claim_posting_receipt_lookup
      ON craft_execution_claim_posting_receipts(claim_id,ticket_key,posted_at);
    CREATE TRIGGER IF NOT EXISTS craft_claim_single_ticket_unique
      BEFORE INSERT ON craft_execution_claims
      WHEN EXISTS (
        SELECT 1
          FROM craft_execution_claims previous
          JOIN craft_execution_claim_members member ON member.claim_id=previous.id
         WHERE previous.character=NEW.character AND previous.house=NEW.house
           AND previous.report_ts=NEW.report_ts AND member.ticket_key=NEW.ticket_key
      )
      BEGIN
        SELECT RAISE(ABORT, 'craft ticket already claimed');
      END;
    CREATE TRIGGER IF NOT EXISTS craft_claim_batch_ticket_unique
      BEFORE INSERT ON craft_execution_claim_members
      WHEN EXISTS (
        SELECT 1
          FROM craft_execution_claims owner
          JOIN craft_execution_claims previous
            ON previous.character=owner.character AND previous.house=owner.house
           AND previous.report_ts=owner.report_ts AND previous.id<>owner.id
         WHERE owner.id=NEW.claim_id
           AND (previous.ticket_key=NEW.ticket_key OR EXISTS (
             SELECT 1 FROM craft_execution_claim_members member
              WHERE member.claim_id=previous.id AND member.ticket_key=NEW.ticket_key
           ))
      )
      BEGIN
        SELECT RAISE(ABORT, 'craft ticket already claimed');
      END;
    CREATE TABLE IF NOT EXISTS history_points(
      provider TEXT, region TEXT, house INTEGER, item INTEGER, ts INTEGER,
      observed_at INTEGER, digest TEXT, price REAL, payload TEXT,
      PRIMARY KEY(provider,region,house,item,ts,observed_at));
    CREATE INDEX IF NOT EXISTS history_item ON history_points(region,house,item,ts,observed_at);
    CREATE INDEX IF NOT EXISTS history_public_quote_observed
      ON history_points(region,house,provider,observed_at,ts)
      WHERE provider IN ('auctionhouse-tk-overview','auctionhouse-tk-hourly');
    CREATE INDEX IF NOT EXISTS history_public_quote_future_ts
      ON history_points(region,house,ts)
      WHERE provider IN ('auctionhouse-tk-overview','auctionhouse-tk-hourly') AND ts>observed_at;
    CREATE INDEX IF NOT EXISTS history_market_aux_observed
      ON history_points(region,house,provider,observed_at,ts)
      WHERE provider IN ('forever-ah','auctionhouse-tk-ask-levels');
    CREATE INDEX IF NOT EXISTS history_market_aux_future
      ON history_points(region,house,ts)
      WHERE provider IN ('forever-ah','auctionhouse-tk-ask-levels') AND ts>observed_at;
    CREATE TABLE IF NOT EXISTS tape_aux_revision(id INTEGER PRIMARY KEY, revision INTEGER NOT NULL);
    CREATE TRIGGER IF NOT EXISTS invalidate_tape_aux_price_update AFTER UPDATE ON prices BEGIN
        INSERT INTO tape_aux_revision VALUES (1,1)
        ON CONFLICT(id) DO UPDATE SET revision=revision+1;
    END;
    CREATE TRIGGER IF NOT EXISTS invalidate_tape_aux_price_delete AFTER DELETE ON prices BEGIN
        INSERT INTO tape_aux_revision VALUES (1,1)
        ON CONFLICT(id) DO UPDATE SET revision=revision+1;
    END;
    CREATE TRIGGER IF NOT EXISTS invalidate_tape_aux_history_update AFTER UPDATE ON history_points
    WHEN OLD.provider IN ('forever-ah','auctionhouse-tk-ask-levels')
      OR NEW.provider IN ('forever-ah','auctionhouse-tk-ask-levels') BEGIN
        INSERT INTO tape_aux_revision VALUES (1,1)
        ON CONFLICT(id) DO UPDATE SET revision=revision+1;
    END;
    CREATE TRIGGER IF NOT EXISTS invalidate_tape_aux_history_delete AFTER DELETE ON history_points
    WHEN OLD.provider IN ('forever-ah','auctionhouse-tk-ask-levels') BEGIN
        INSERT INTO tape_aux_revision VALUES (1,1)
        ON CONFLICT(id) DO UPDATE SET revision=revision+1;
    END;
    CREATE TABLE IF NOT EXISTS public_quote_mutations(
        region TEXT, house INTEGER, revision INTEGER NOT NULL, PRIMARY KEY(region,house));
    CREATE TRIGGER IF NOT EXISTS mark_public_quote_delete AFTER DELETE ON history_points
    WHEN OLD.provider IN ('auctionhouse-tk-overview','auctionhouse-tk-hourly') BEGIN
        INSERT INTO public_quote_mutations VALUES (OLD.region,OLD.house,1)
        ON CONFLICT(region,house) DO UPDATE SET revision=revision+1;
    END;
    CREATE TRIGGER IF NOT EXISTS mark_public_quote_update AFTER UPDATE ON history_points
    WHEN OLD.provider IN ('auctionhouse-tk-overview','auctionhouse-tk-hourly')
        OR NEW.provider IN ('auctionhouse-tk-overview','auctionhouse-tk-hourly') BEGIN
        INSERT INTO public_quote_mutations VALUES (OLD.region,OLD.house,1)
        ON CONFLICT(region,house) DO UPDATE SET revision=revision+1;
        INSERT INTO public_quote_mutations VALUES (NEW.region,NEW.house,1)
        ON CONFLICT(region,house) DO UPDATE SET revision=revision+1;
    END;
    CREATE TABLE IF NOT EXISTS history_requests(
      id INTEGER PRIMARY KEY, provider TEXT, region TEXT, house INTEGER, item INTEGER,
      fetched_at INTEGER, url TEXT, digest TEXT, raw_path TEXT, points INTEGER,
      added INTEGER, status TEXT, error TEXT);
    CREATE INDEX IF NOT EXISTS history_request_item ON history_requests(provider,region,house,item,fetched_at);
    CREATE TABLE IF NOT EXISTS tsm_prices(
      scope TEXT,item INTEGER,updated_at INTEGER,fetched_at INTEGER,payload TEXT,
      PRIMARY KEY(scope,item,updated_at));
    CREATE INDEX IF NOT EXISTS tsm_price_item ON tsm_prices(item,scope,updated_at,fetched_at);
    """)
    db.executescript(FORWARD_REPORT_INDEX)
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='recipe_knowledge_history'").fetchone() is None:
        db.executescript(RECIPE_HISTORY_INDEX)
    return db

def _has_craft_claim_members(db):
    # Read-only clients may open a pre-batch database before connect migrates it.
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='craft_execution_claim_members'"
    ).fetchone() is not None

def _has_craft_claim_orders(db):
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='craft_execution_claim_orders'"
    ).fetchone() is not None

def _has_craft_claim_posting_receipts(db):
    # Read-only clients may open an older database before connect migrates it.
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='craft_execution_claim_posting_receipts'"
    ).fetchone() is not None

def ensure_craft_claim_posting_receipts_table(db):
    if _has_craft_claim_posting_receipts(db):
        return
    db.execute("""CREATE TABLE IF NOT EXISTS craft_execution_claim_posting_receipts(
      id TEXT PRIMARY KEY,
      claim_id TEXT NOT NULL,
      ticket_key TEXT NOT NULL,
      character TEXT NOT NULL,
      house INTEGER NOT NULL,
      item INTEGER NOT NULL,
      auction_id INTEGER NOT NULL,
      posted_at INTEGER NOT NULL,
      quantity INTEGER NOT NULL,
      unit_price_copper INTEGER NOT NULL,
      listing_hours INTEGER NOT NULL,
      deposit_copper INTEGER NOT NULL,
      wallet_before_copper INTEGER NOT NULL,
      wallet_after_copper INTEGER NOT NULL,
      receipt_path TEXT NOT NULL,
      receipt_sha256 TEXT NOT NULL,
      evidence_source TEXT NOT NULL,
      recorded_at INTEGER NOT NULL,
      note TEXT NOT NULL,
      UNIQUE(claim_id,auction_id),
      FOREIGN KEY(claim_id,ticket_key) REFERENCES craft_execution_claim_orders(claim_id,ticket_key))""")
    db.execute("""CREATE INDEX IF NOT EXISTS craft_claim_posting_receipt_lookup
      ON craft_execution_claim_posting_receipts(claim_id,ticket_key,posted_at)""")

def save_craft_claim_posting_receipt(db, receipt):
    """Persist one immutable claim-bound posting reconciliation receipt."""
    ensure_craft_claim_posting_receipts_table(db)
    db.execute(
        """INSERT INTO craft_execution_claim_posting_receipts
               (id,claim_id,ticket_key,character,house,item,auction_id,posted_at,
                quantity,unit_price_copper,listing_hours,deposit_copper,
                wallet_before_copper,wallet_after_copper,receipt_path,receipt_sha256,
                evidence_source,recorded_at,note)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            str(receipt["id"]),
            str(receipt["claim_id"]),
            str(receipt["ticket_key"]),
            str(receipt["character"]),
            int(receipt["house"]),
            int(receipt["item"]),
            int(receipt["auction_id"]),
            int(receipt["posted_at"]),
            int(receipt["quantity"]),
            int(receipt["unit_price_copper"]),
            int(receipt["listing_hours"]),
            int(receipt["deposit_copper"]),
            int(receipt["wallet_before_copper"]),
            int(receipt["wallet_after_copper"]),
            str(receipt["receipt_path"]),
            str(receipt["receipt_sha256"]),
            str(receipt["evidence_source"]),
            int(receipt["recorded_at"]),
            str(receipt["note"]),
        ),
    )

def craft_claim_posting_receipts(db, claim_id, ticket_key=None):
    """Return immutable reconciled posting receipts for a claim (optionally one order)."""
    if not _has_craft_claim_posting_receipts(db):
        return []
    if ticket_key is None:
        rows = db.execute(
            """SELECT id,claim_id,ticket_key,character,house,item,auction_id,posted_at,
                      quantity,unit_price_copper,listing_hours,deposit_copper,
                      wallet_before_copper,wallet_after_copper,receipt_path,receipt_sha256,
                      evidence_source,recorded_at,note
                 FROM craft_execution_claim_posting_receipts
                WHERE claim_id=?
                ORDER BY posted_at ASC, auction_id ASC, id ASC""",
            (claim_id,),
        ).fetchall()
    else:
        rows = db.execute(
            """SELECT id,claim_id,ticket_key,character,house,item,auction_id,posted_at,
                      quantity,unit_price_copper,listing_hours,deposit_copper,
                      wallet_before_copper,wallet_after_copper,receipt_path,receipt_sha256,
                      evidence_source,recorded_at,note
                 FROM craft_execution_claim_posting_receipts
                WHERE claim_id=? AND ticket_key=?
                ORDER BY posted_at ASC, auction_id ASC, id ASC""",
            (claim_id, ticket_key),
        ).fetchall()
    return [dict(row) for row in rows]

def save_craft_claim_orders(db, claim_id, orders):
    """Persist exact authorized order sizes and claim-time output baselines."""
    if not orders:
        return
    if not _has_craft_claim_orders(db):
        db.execute("""CREATE TABLE IF NOT EXISTS craft_execution_claim_orders(
          claim_id TEXT NOT NULL REFERENCES craft_execution_claims(id),
          ticket_key TEXT NOT NULL,
          item INTEGER NOT NULL,
          name TEXT NOT NULL,
          target_output_units INTEGER NOT NULL,
          owned_output_units INTEGER NOT NULL,
          craft_batches INTEGER NOT NULL,
          craft_output_units INTEGER NOT NULL,
          inventory_observed_at INTEGER NOT NULL,
          baseline_bag_output_units INTEGER NOT NULL,
          baseline_listed_output_units INTEGER,
          baseline_auction_ids TEXT,
          PRIMARY KEY(claim_id,ticket_key))""")
    db.executemany(
        """INSERT INTO craft_execution_claim_orders
               (claim_id,ticket_key,item,name,target_output_units,owned_output_units,
                craft_batches,craft_output_units,inventory_observed_at,
                baseline_bag_output_units,baseline_listed_output_units,baseline_auction_ids)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        [(
            claim_id,
            row["ticket_key"],
            int(row["item"]),
            str(row["name"]),
            int(row["target_output_units"]),
            int(row["owned_output_units"]),
            int(row["craft_batches"]),
            int(row["craft_output_units"]),
            int(row["inventory_observed_at"]),
            int(row["baseline_bag_output_units"]),
            None if row.get("baseline_listed_output_units") is None else int(row["baseline_listed_output_units"]),
            None if row.get("baseline_auction_ids") is None else jdump(sorted(int(aid) for aid in row["baseline_auction_ids"])),
        ) for row in orders],
    )

def craft_claim_orders(db, claim_id):
    """Return persisted authorized order snapshots keyed by ticket_key."""
    if not _has_craft_claim_orders(db):
        return {}
    rows = db.execute(
        """SELECT ticket_key,item,name,target_output_units,owned_output_units,
                  craft_batches,craft_output_units,inventory_observed_at,
                  baseline_bag_output_units,baseline_listed_output_units,baseline_auction_ids
             FROM craft_execution_claim_orders WHERE claim_id=?""",
        (claim_id,),
    ).fetchall()
    result = {}
    for row in rows:
        item = dict(row)
        raw_ids = item.get("baseline_auction_ids")
        if raw_ids is not None:
            try:
                parsed = json.loads(raw_ids)
                item["baseline_auction_ids"] = set(parsed) if isinstance(parsed, list) else None
            except ValueError:
                item["baseline_auction_ids"] = None
        result[item["ticket_key"]] = item
    return result

def claimed_craft_ticket_keys(db, character, house, report_ts):
    """Return spent ticket keys for both single and batch claims."""
    scope = (character, house, report_ts)
    keys = {row[0] for row in db.execute(
        """SELECT ticket_key FROM craft_execution_claims
            WHERE character=? AND house=? AND report_ts=?""", scope,
    )}
    if _has_craft_claim_members(db):
        keys.update(row[0] for row in db.execute(
            """SELECT member.ticket_key
                 FROM craft_execution_claims claim
                 JOIN craft_execution_claim_members member ON member.claim_id=claim.id
                WHERE claim.character=? AND claim.house=? AND claim.report_ts=?""", scope,
        ))
    return keys

def craft_claim_ticket_keys(db, claim_id):
    """Return a lease's ticket keys, including a legacy single ticket."""
    claim = db.execute(
        "SELECT ticket_key FROM craft_execution_claims WHERE id=?", (claim_id,),
    ).fetchone()
    if claim is None:
        return []
    keys = [claim[0]]
    if _has_craft_claim_members(db):
        keys.extend(row[0] for row in db.execute(
            """SELECT ticket_key FROM craft_execution_claim_members
                WHERE claim_id=? AND ticket_key<>? ORDER BY ticket_key""", (claim_id, claim[0]),
        ))
    return keys

CRAFT_CLAIM_GRANT_SCHEMA = "wowquant.craft_claim_grant.v1"
CRAFT_CLAIM_GRANT_META_PREFIX = "craft_claim_grant:"


def save_craft_claim_grant(db, claim_id, grant):
    """Persist one write-once immutable craft claim grant in the existing meta table."""
    db.execute(
        "INSERT INTO meta VALUES (?,?)",
        (f"{CRAFT_CLAIM_GRANT_META_PREFIX}{claim_id}", jdump(grant)),
    )


def craft_claim_grant(db, claim_id):
    """Return (found, parsed_grant) for a persisted craft claim grant."""
    row = db.execute(
        "SELECT value FROM meta WHERE key=?",
        (f"{CRAFT_CLAIM_GRANT_META_PREFIX}{claim_id}",),
    ).fetchone()
    if row is None:
        return False, None
    try:
        parsed = json.loads(row[0])
    except (TypeError, ValueError):
        return True, None
    return True, parsed if isinstance(parsed, dict) else None


def jdump(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)

def record_live_personal(db, source, value, observed_at):
    """Commit a validated projection and retain its first external observation."""
    payload = jdump(value)
    cursor = db.execute("UPDATE personal SET payload=?, observed_at=? WHERE source=?",
                        (payload, observed_at, source))
    if cursor.rowcount != 1:
        raise ValueError(f"A baseline {source} capture is required")
    db.execute("INSERT OR IGNORE INTO personal_history VALUES (?,?,?,?,?)",
               (source, hashlib.sha256(payload.encode()).hexdigest(), observed_at, observed_at, payload))


def insert_depth_book(db, book, observed_at):
    """Retain the first observation of a book across live and SavedVariables ingestion."""
    identity = (book["house"], book["item"], book["ts"], book["kind"], int(book.get("complete", False)))
    existing = db.execute(
        "SELECT payload FROM depth WHERE house=? AND item=? AND ts=? AND kind=? AND complete=?", identity,
    )
    if any(json.loads(row[0]) == book for row in existing):
        return 0
    payload = jdump(book)
    row_id = hashlib.sha256(payload.encode()).hexdigest()
    house, item, stamp, kind, complete = identity
    cursor = db.execute("INSERT OR IGNORE INTO depth VALUES (?,?,?,?,?,?,?,?)",
                        (row_id, stamp, observed_at, house, item, kind, complete, payload))
    return cursor.rowcount


def native_ledger_identity(tx):
    return jdump([tx.get(k) for k in ("t", "char", "type", "itemID", "qty", "ah")])


def ingest_native_ledger(db, rows, *, first_row=0):
    # Stable identifying content and a duplicate ordinal preserve genuinely
    # identical transactions without reimporting them on each checkpoint.
    added = 0
    occurrences = {}
    if getmeta(db, "ledger_identity_version") != 2:
        db.execute("DELETE FROM ledger")
        setmeta(db, "ledger_identity_version", 2)
        first_row = 0
    for index, tx in enumerate(rows):
        base = native_ledger_identity(tx)
        occurrences[base] = occurrences.get(base, 0) + 1
        if index < first_row:
            continue
        ident = hashlib.sha256((base + str(occurrences[base])).encode()).hexdigest()
        quality = "recorded"
        if tx.get("type") in ("buy", "sale") and tx.get("qty", 0) > 0 and tx.get("amount", 0) <= tx["qty"]:
            quality = "suspect_commodity_invoice"
        prev = db.execute("SELECT 1 FROM ledger WHERE id=?", (ident,)).fetchone()
        db.execute("INSERT OR REPLACE INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
                   (ident, tx.get("t"), tx.get("char"), tx.get("type"), tx.get("itemID"), tx.get("qty", 0),
                    tx.get("amount", 0), tx.get("refund", 0), quality, jdump(tx)))
        added += int(prev is None)
    return added


def setmeta(db, key, value):
    db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, jdump(value)))

def getmeta(db, key, default=None):
    row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else default

def saved(db, key="account"):
    row = db.execute("SELECT payload FROM personal WHERE source=?", (key,)).fetchone()
    return json.loads(row[0]) if row else {}

def table_get(t, k, default=None):
    return t.get(str(k), t.get(k, default))

def market_sales(price):
    """Profiteer's faction-wide seven-day estimates. A missing rate is encoded as -1."""
    rate = price.get("sell_rate_7d", -1)
    daily = price.get("sold_per_day_7d", -1)
    if price.get("sales_days_7d", 0) < .5 or not 0 <= rate <= 100 or daily < 0:
        return None
    return rate / 100, daily

def _market_feed_for_collection(db, path, houses, now):
    source = read_source(path)
    identity = {"digest": hashlib.sha256(source.encode()).hexdigest(), "houses": houses, "fields": FIELDS}
    previous = getmeta(db, "market_feed_collection_v1") or {}
    if previous.get("identity") == identity and all(
        ts <= now + 120 and db.execute("SELECT 1 FROM snapshots WHERE house=? AND ts=?", (house, ts)).fetchone()
        for house, ts in previous["snapshots"]
    ):
        return None, previous
    feed = loads(source)["ForeverProfiteerServerData"]
    if feed.get("format") != 1:
        raise ValueError("Unknown feed version; refusing to reinterpret fields")
    if not set(FIELDS).issubset(array(feed["fields"])):
        raise ValueError("Required price fields missing")
    snapshots = [(house, int(data["snapshot"])) for house, data in feed["houses"].items() if house in houses]
    return feed, {"identity": identity, "snapshots": snapshots, "written": feed["written"]}


def _collection_sources(cfg):
    root = Path(cfg["wow_root"])
    account = root / "WTF" / "Account" / cfg["account"]
    personal = [("account", account / "SavedVariables/ForeverProfiteer.lua", "ForeverProfiteerDB")]
    personal += [(str(path.relative_to(account)), path, "ForeverProfiteerCharDB")
                 for path in sorted(account.glob("*/*/SavedVariables/ForeverProfiteer.lua"))]
    return (root / "Interface/AddOns/ForeverProfiteer_Data/Data.lua", personal,
            account / "SavedVariables/WowQuantCapture.lua")


def _collection_signature(cfg, sources):
    feed, personal, capture = sources
    files = {}
    for key, path in [("market", feed), ("capture", capture), *((key, path) for key, path, _ in personal)]:
        try:
            stat = path.stat()
        except FileNotFoundError:
            files[key] = None
        except OSError:
            return None
        else:
            files[key] = [str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    return {
        "scope": [str(cfg["wow_root"]), str(cfg["account"]), cfg["house"], cfg["character"], cfg["faction"],
                  list(cfg.get("collect_houses", [cfg["house"]])), list(FIELDS)],
        "files": files,
    }


def matching_collection_commit(db, cfg):
    """Reuse only a complete committed collection of the same local inputs."""
    commit = getmeta(db, "collector_commit_v1")
    signature = _collection_signature(cfg, _collection_sources(cfg))
    if signature is None or not isinstance(commit, dict) or commit.get("signature") != signature:
        return None
    for key, identity in signature["files"].items():
        if key != "market" and identity is not None and not db.execute(
            "SELECT 1 FROM personal WHERE source=? AND observed_at=?", (key, commit["at"]),
        ).fetchone():
            return None
    if any(not db.execute("SELECT 1 FROM snapshots WHERE house=? AND ts=?", (house, observed)).fetchone()
           for house, observed in commit["market_snapshots"]):
        return None
    return commit["counts"]


def collect(db, cfg, now=None):
    now = int(now or time.time())
    sources = _collection_sources(cfg)
    market_path, personal_paths, depth_path = sources
    input_signature = _collection_signature(cfg, sources)
    houses = cfg.get("collect_houses", [cfg["house"]])
    feed, feed_collection = _market_feed_for_collection(db, market_path, houses, now)
    counts = {"new_snapshots": 0, "new_prices": 0, "ledger_added": 0,
              "depth_added": 0, "personal_changed": 0, "auction_events_added": 0}
    with db:
        fields = array(feed["fields"]) if feed is not None else ()
        for house, ts in feed_collection["snapshots"] if feed is not None else ():
            h = feed["houses"][house]
            if ts > now + 120:
                raise ValueError("Feed snapshot is in the future")
            existing = db.execute("SELECT 1 FROM snapshots WHERE house=? AND ts=?", (house, ts)).fetchone()
            if existing:
                continue
            payload = jdump(h)
            db.execute("INSERT INTO snapshots VALUES (?,?,?,?,?)", (house, ts, now, feed["written"], hashlib.sha256(payload.encode()).hexdigest()))
            counts["new_snapshots"] += 1
            for item, values in h["items"].items():
                p = {field: values.get(i + 1, 0) for i, field in enumerate(fields)}
                if any(not isinstance(p[f], (float, int)) or not math.isfinite(p[f]) for f in FIELDS):
                    raise ValueError("Non-numeric price data")
                if min(p["min_buyout"], p["quantity"], p["auctions"]) < 0:
                    raise ValueError("Negative market data")
                db.execute("INSERT INTO prices VALUES (?,?,?,?)", (house, ts, item, jdump(p)))
                # UTC daily close, updated only forward. Observation-time is retained for walk-forward replay.
                day = time.strftime("%Y-%m-%d", time.gmtime(ts))
                if p["min_buyout"] > 0:
                    db.execute("""INSERT INTO daily VALUES (?,?,?,?,?,?,?) ON CONFLICT(house,day,item)
                      DO UPDATE SET ts=excluded.ts, observed_at=excluded.observed_at,
                      price=excluded.price,payload=excluded.payload WHERE excluded.ts>daily.ts""",
                      (house, day, item, ts, now, p["min_buyout"], jdump(p)))
                counts["new_prices"] += 1
        setmeta(db, "last_collection", now)
        setmeta(db, "feed_written", feed_collection["written"])
        if feed is not None:
            setmeta(db, "market_feed_collection_v1", feed_collection)
        for key, path, variable in personal_paths:
            if not path.exists():
                continue
            parsed = load(path).get(variable, {})
            if key == "account":
                from .live_auctions import preserve_live_account_auctions
                from .live_bank import preserve_live_account_bank
                from .live_inventory import preserve_live_account_bags
                from .live_ledger import preserve_live_ledger
                from .live_mail import preserve_live_account_mail

                current = saved(db)
                parsed = preserve_live_account_mail(parsed, current, cfg)
                parsed = preserve_live_account_bags(parsed, current, cfg)
                parsed = preserve_live_account_auctions(parsed, current, cfg)
                parsed = preserve_live_account_bank(parsed, current, cfg)
                parsed = preserve_live_ledger(parsed, current, int(path.stat().st_mtime))
            payload=jdump(parsed)
            digest=hashlib.sha256(payload.encode()).hexdigest()
            changed=db.execute("INSERT OR IGNORE INTO personal_history VALUES (?,?,?,?,?)", (key,digest,now,int(path.stat().st_mtime),payload))
            counts['personal_changed']+=changed.rowcount
            db.execute("INSERT OR REPLACE INTO personal VALUES (?,?,?,?)", (key, now, int(path.stat().st_mtime), payload))
            if key != "account":
                continue
            for item, info in parsed.get("itemCache", {}).items():
                db.execute("INSERT OR REPLACE INTO items VALUES (?,?,?,?,?,?,?,?)", (item, info.get(1, str(item)), info.get(2), info.get(6, 0), info.get(7), info.get(8), info.get(9, 1), info.get(10)))
            counts["ledger_added"] += ingest_native_ledger(db, array(parsed.get("ledger", {}).get("tx", {})))
        if depth_path.exists():
            from .live_auction_journal import preserve_auction_journal
            from .live_auctions import preserve_live_capture_auctions
            from .live_inventory import preserve_live_capture_bags
            from .live_mail import preserve_live_capture_mail
            from .live_quote import preserve_live_scan

            previous = saved(db, "capture")
            data = preserve_live_scan(load(depth_path).get("WowQuantDB", {}), previous)
            data = preserve_live_capture_mail(data, previous, cfg)
            data = preserve_live_capture_bags(data, previous, cfg)
            data = preserve_live_capture_auctions(data, previous, cfg)
            data = preserve_auction_journal(data, previous)
            payload=jdump(data)
            digest=hashlib.sha256(payload.encode()).hexdigest()
            changed=db.execute("INSERT OR IGNORE INTO personal_history VALUES (?,?,?,?,?)",('capture',digest,now,int(depth_path.stat().st_mtime),payload))
            counts['personal_changed']+=changed.rowcount
            db.execute("INSERT OR REPLACE INTO personal VALUES (?,?,?,?)",('capture',now,int(depth_path.stat().st_mtime),jdump(data)))
            # Normalize the addon's immutable journal while retaining the raw
            # SavedVariables version above. Event time and first external
            # observation time remain separate for causal replay.
            from .personal_telemetry import ingest_auction_events
            counts["auction_events_added"] += ingest_auction_events(db, data, now)
            for book in data.get("books", {}).values():
                if (book.get("faction") != cfg["faction"] or book.get("market") != "faction"
                    or book.get("house") != cfg["house"] or book.get("character") != cfg["character"].split("-")[0]):
                    continue
                counts["depth_added"] += insert_depth_book(db, book, now)
            setmeta(db, "capture_status", {
                "saved_at": int(depth_path.stat().st_mtime),
                "version": data.get("version"),
                "depth_scan_version": data.get("depthScanVersion"),
                "depth_scan": data.get("depthScan"),
                "money": data.get("money"),
                "observed_at": data.get("at"),
                "auction_events": len(array(data.get("auctionEvents", {}))),
            })
        # Keep 30 days of hourly data; daily closes are retained indefinitely.
        cutoff = now - 30 * 86400
        db.execute("DELETE FROM prices WHERE ts<?", (cutoff,))
        db.execute("DELETE FROM snapshots WHERE ts<?", (cutoff,))
        db.execute("DELETE FROM personal_history WHERE observed_at<?",(cutoff,))
        stable = input_signature is not None and input_signature == _collection_signature(cfg, _collection_sources(cfg))
        setmeta(db, "collector_commit_v1", {
            "at": now, "signature": input_signature, "market_snapshots": feed_collection["snapshots"], "counts": counts,
        } if stable else None)
    return counts

def market(db, house, asof=None):
    asof = int(asof or time.time())
    snap = db.execute("SELECT * FROM snapshots WHERE house=? AND ts<=? AND observed_at<=? ORDER BY ts DESC LIMIT 1", (house, asof, asof)).fetchone()
    if not snap:
        return 0, {}
    rows = db.execute("SELECT item,payload FROM prices WHERE house=? AND ts=?", (house, snap["ts"]))
    return snap["ts"], {r["item"]: json.loads(r["payload"]) for r in rows}

def item_map(db):
    return {r["item"]: dict(r) for r in db.execute("SELECT * FROM items")}
