"""Fail-closed character-identity compatibility resolver for account snapshots and ledger reads.

Preserves canonical config/claim/capture identities while resolving explicitly
verified addon character key migrations (e.g., ForeverProfiteer 0.5.10 migrating
from first-only ``Name-Realm`` to full ``First Second-Realm``). Never guesses
by prefix, never sums inventory/auctions/balances across aliases, and fails
closed on unverified, false, colliding, or ambiguous aliases.
"""

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math

from .store import saved, table_get


@dataclass(frozen=True)
class CharacterIdentityResolution:
    canonical: str
    identities: tuple[str, ...]
    short_names: tuple[str, ...]
    valid: bool
    error: str | None = None


def _split_character_key(value):
    if type(value) is not str or "-" not in value:
        return None
    name, realm = value.split("-", 1)
    if not name or not realm or name.strip() != name or realm.strip() != realm:
        return None
    return name, realm


def _whole_positive(value):
    if type(value) is int and value > 0:
        return value
    if type(value) is float and math.isfinite(value) and value.is_integer() and value > 0:
        return int(value)
    return None


def _valid_timestamp(value, now=None):
    stamp = _whole_positive(value)
    if stamp is None:
        return None
    if now is not None and stamp > now:
        return None
    return stamp


def validate_character_identity_aliases(cfg):
    """Validate optional ``character_identity_aliases`` in configuration.

    Returns a normalized mapping ``{canonical: [entry, ...]}`` or raises
    ``ValueError`` on malformed, colliding, or inconsistent verified entries.
    Unverified entries (``verified: false``) are permitted and remain inactive.
    """
    if not isinstance(cfg, Mapping):
        raise ValueError("configuration must be an object")
    raw = cfg.get("character_identity_aliases")
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("character_identity_aliases must be an object")

    configured_account = cfg.get("account")
    configured_character = cfg.get("character")
    normalized = {}
    seen_aliases = {}

    for canonical, entries in raw.items():
        canon_parts = _split_character_key(canonical)
        if canon_parts is None:
            raise ValueError(
                "character_identity_aliases keys must use exact 'Name-Realm' format"
            )
        _, canon_realm = canon_parts
        if not isinstance(entries, list):
            raise ValueError(
                f"character_identity_aliases[{canonical!r}] must be a list"
            )
        local_seen = set()
        normalized_entries = []
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise ValueError(
                    "character_identity_aliases entries must be objects"
                )
            verified = entry.get("verified")
            if type(verified) is not bool:
                raise ValueError(
                    "character_identity_aliases verified flags must be boolean"
                )
            alias = entry.get("character")
            alias_parts = _split_character_key(alias)
            if alias_parts is None:
                raise ValueError(
                    "character_identity_aliases character must use exact 'Name-Realm' format"
                )
            _, alias_realm = alias_parts
            if alias == canonical:
                raise ValueError(
                    "character_identity_aliases entry cannot alias a character to itself"
                )
            if alias in local_seen:
                raise ValueError(
                    f"duplicate character_identity_aliases entry for {alias!r}"
                )
            if alias in seen_aliases:
                raise ValueError(
                    f"colliding character_identity_aliases target {alias!r} across canonical characters"
                )
            local_seen.add(alias)
            seen_aliases[alias] = canonical

            if not verified:
                normalized_entries.append({"character": alias, "verified": False})
                continue

            account_id = entry.get("account")
            if type(account_id) is not str or not account_id or account_id.strip() != account_id:
                raise ValueError(
                    "verified character_identity_aliases entries require a non-empty account"
                )
            if type(configured_account) is str and configured_account and account_id != configured_account:
                raise ValueError(
                    f"verified character_identity_aliases account {account_id!r} does not match configured account"
                )

            realm = entry.get("realm")
            if type(realm) is not str or not realm or realm.strip() != realm:
                raise ValueError(
                    "verified character_identity_aliases entries require a non-empty realm"
                )
            if realm != canon_realm or alias_realm != canon_realm:
                raise ValueError(
                    f"verified character_identity_aliases realm mismatch for {canonical!r} -> {alias!r}"
                )

            char_class = entry.get("class")
            if (type(char_class) is not str or not char_class
                    or not char_class.isascii() or not char_class.isalpha()
                    or not char_class.isupper()):
                raise ValueError(
                    "verified character_identity_aliases entries require an uppercase WoW class token"
                )

            normalized_entries.append({
                "character": alias,
                "verified": True,
                "account": account_id,
                "realm": realm,
                "class": char_class,
            })
        normalized[canonical] = normalized_entries

    for alias, owner in seen_aliases.items():
        if alias in normalized:
            raise ValueError(
                f"character_identity_aliases alias {alias!r} collides with canonical key"
            )
        if configured_character == alias and owner != configured_character:
            raise ValueError(
                f"configured character {configured_character!r} collides with alias of {owner!r}"
            )
    return normalized


def _recorded_classes(account, character_key):
    """Return observed class values for ``character_key`` across account tables.

    Returns ``(present_in_class_tables, classes_list, has_invalid_class)``.
    """
    if not isinstance(account, Mapping):
        return False, [], False
    classes = []
    saw_invalid = False
    inv = account.get("inventory")
    if isinstance(inv, Mapping) and isinstance(inv.get(character_key), Mapping):
        raw_cls = inv[character_key].get("class")
        if raw_cls is not None:
            if type(raw_cls) is str and raw_cls:
                classes.append(raw_cls)
            else:
                saw_invalid = True
    ledger = account.get("ledger")
    if isinstance(ledger, Mapping):
        chars = ledger.get("chars")
        if isinstance(chars, Mapping) and isinstance(chars.get(character_key), Mapping):
            raw_cls = chars[character_key].get("class")
            if raw_cls is not None:
                if type(raw_cls) is str and raw_cls:
                    classes.append(raw_cls)
                else:
                    saw_invalid = True
    return bool(classes or saw_invalid), classes, saw_invalid


def resolve_character_identities(cfg, account=None):
    """Resolve canonical and verified alias keys for ``cfg['character']``.

    Fails closed (``valid=False, identities=()``) when the alias map is
    malformed, colliding, or fails exact account/realm/class validation.
    Unverified aliases or aliases not class-corroborated in ``account`` are
    never activated.
    """
    if not isinstance(cfg, Mapping):
        return CharacterIdentityResolution("", (), (), False, "invalid configuration")
    canonical = cfg.get("character")
    if type(canonical) is not str or not canonical:
        return CharacterIdentityResolution("", (), (), False, "missing configured character")

    raw_aliases = cfg.get("character_identity_aliases")
    if not raw_aliases:
        if raw_aliases is not None and not isinstance(raw_aliases, Mapping):
            return CharacterIdentityResolution(
                canonical, (), (), False, "character_identity_aliases must be an object"
            )
        short = canonical.split("-", 1)[0]
        return CharacterIdentityResolution(canonical, (canonical,), (short,), True)

    try:
        alias_map = validate_character_identity_aliases(cfg)
    except ValueError as exc:
        return CharacterIdentityResolution(canonical, (), (), False, str(exc))

    entries = alias_map.get(canonical, [])
    if not entries:
        short = canonical.split("-", 1)[0]
        return CharacterIdentityResolution(canonical, (canonical,), (short,), True)

    configured_account = cfg.get("account")
    canon_parts = _split_character_key(canonical)
    if canon_parts is None:
        return CharacterIdentityResolution(
            canonical, (), (), False, "canonical character must use 'Name-Realm' format"
        )
    _, canon_realm = canon_parts

    _, canon_classes, canon_invalid_cls = _recorded_classes(account, canonical)
    if canon_invalid_cls:
        return CharacterIdentityResolution(
            canonical, (), (), False, "malformed class metadata on canonical character"
        )

    active = [canonical]
    for entry in entries:
        if not entry.get("verified"):
            continue
        alias = entry["character"]
        if type(configured_account) is not str or not configured_account or entry["account"] != configured_account:
            return CharacterIdentityResolution(
                canonical, (), (), False,
                f"alias {alias!r} account does not match configured account",
            )
        alias_parts = _split_character_key(alias)
        if alias_parts is None or entry["realm"] != canon_realm or alias_parts[1] != canon_realm:
            return CharacterIdentityResolution(
                canonical, (), (), False,
                f"alias {alias!r} realm does not match canonical realm",
            )
        expected_class = entry["class"]
        if canon_classes and any(cls != expected_class for cls in canon_classes):
            return CharacterIdentityResolution(
                canonical, (), (), False,
                f"canonical character class disagrees with alias {alias!r} expected class {expected_class}",
            )
        has_class_meta, alias_classes, alias_invalid_cls = _recorded_classes(account, alias)
        if alias_invalid_cls:
            return CharacterIdentityResolution(
                canonical, (), (), False,
                f"malformed class metadata on alias {alias!r}",
            )
        if has_class_meta:
            if any(cls != expected_class for cls in alias_classes):
                return CharacterIdentityResolution(
                    canonical, (), (), False,
                    f"alias {alias!r} recorded class disagrees with expected {expected_class}",
                )
            active.append(alias)
        # If alias has no class corroboration in ``account`` (e.g., pre-migration
        # canonical-only snapshot, or uncorroborated record), do not activate it.

    identities = tuple(active)
    short_names = tuple(dict.fromkeys(key.split("-", 1)[0] for key in identities))
    return CharacterIdentityResolution(canonical, identities, short_names, True)


def _select_latest_unique(candidates):
    """Select the single candidate with the strictly largest timestamp.

    ``candidates`` is a list of ``(key, value, timestamp)``. If multiple
    candidates exist and tie at the maximum timestamp (or none have a valid
    timestamp), fail closed and return ``(None, None)``.
    """
    if not candidates:
        return None, None
    if len(candidates) == 1:
        key, value, _ = candidates[0]
        return key, value
    dated = [(key, value, ts) for key, value, ts in candidates if ts is not None]
    if not dated:
        return None, None
    max_ts = max(ts for _, _, ts in dated)
    winners = [(key, value) for key, value, ts in dated if ts == max_ts]
    if len(winners) != 1:
        return None, None
    return winners[0]


def resolve_inventory_entry(account, cfg, now=None, *, place=None):
    """Return ``(selected_key, inventory_mapping)`` for the latest authoritative snapshot.

    Never sums across aliases. Fails closed ``(None, None)`` on invalid/colliding
    aliases or ambiguous timestamp ties.
    """
    if not isinstance(account, Mapping):
        return None, None
    res = resolve_character_identities(cfg, account)
    if not res.valid:
        return None, None
    inventories = account.get("inventory")
    if not isinstance(inventories, Mapping):
        return None, None

    candidates = []
    for key in res.identities:
        entry = inventories.get(key)
        if not isinstance(entry, Mapping):
            continue
        clocks = entry.get("at")
        ts = None
        if isinstance(clocks, Mapping):
            if place is not None:
                ts = _whole_positive(clocks.get(place))
            else:
                stamps = [_whole_positive(v) for v in clocks.values()]
                stamps = [s for s in stamps if s is not None]
                ts = max(stamps) if stamps else None
        candidates.append((key, entry, ts))
    return _select_latest_unique(candidates)


def resolve_auctions_by_char(account, cfg, now=None, *, market_key=None):
    """Return ``(selected_key, snapshot_or_markets_mapping)`` for the latest authoritative auction snapshot.

    When ``market_key`` is provided (e.g. ``'f'``), selects the latest snapshot
    for that market across verified identities. When ``market_key`` is ``None``,
    selects the single character's ``auctionsByChar[key]`` mapping with the
    strictly newest valid snapshot timestamp. Never merges or sums rows across
    aliases; fails closed ``(None, None)`` on ties or invalid aliases.
    """
    if not isinstance(account, Mapping):
        return None, None
    res = resolve_character_identities(cfg, account)
    if not res.valid:
        return None, None
    all_auctions = account.get("auctionsByChar")
    if not isinstance(all_auctions, Mapping):
        return None, None

    candidates = []
    for key in res.identities:
        char_markets = all_auctions.get(key)
        if not isinstance(char_markets, Mapping):
            continue
        if market_key is not None:
            snap = char_markets.get(market_key)
            if not isinstance(snap, Mapping):
                continue
            ts = _valid_timestamp(snap.get("at"), now)
            candidates.append((key, snap, ts))
        else:
            stamps = [
                _valid_timestamp(snap.get("at"), now)
                for snap in char_markets.values()
                if isinstance(snap, Mapping)
            ]
            stamps = [s for s in stamps if s is not None]
            ts = max(stamps) if stamps else None
            candidates.append((key, char_markets, ts))
    return _select_latest_unique(candidates)


def resolve_gold_log_latest(account, cfg, now):
    """Return the latest valid ``goldLog`` sample across verified identities.

    Fails closed (returns ``{}``) on invalid aliases or ambiguous timestamp ties
    across distinct character keys. Never sums gold across aliases.
    """
    if not isinstance(account, Mapping):
        return {}
    res = resolve_character_identities(cfg, account)
    if not res.valid:
        return {}
    ledger = account.get("ledger")
    gold_logs = ledger.get("goldLog") if isinstance(ledger, Mapping) else None
    if not isinstance(gold_logs, Mapping):
        return {}

    candidates = []
    for key in res.identities:
        raw_samples = gold_logs.get(key)
        if not isinstance(raw_samples, Mapping):
            continue
        samples = [
            s for s in raw_samples.values()
            if 0 <= table_get(s, 1, 0) <= now
            and isinstance(table_get(s, 2), (int, float))
            and not isinstance(table_get(s, 2), bool)
        ]
        if not samples:
            continue
        latest = max(samples, key=lambda s: table_get(s, 1))
        candidates.append((key, latest, table_get(latest, 1, 0)))

    if not candidates:
        return {}
    if len(candidates) == 1:
        return candidates[0][1]
    max_ts = max(ts for _, _, ts in candidates)
    winners = [sample for _, sample, ts in candidates if ts == max_ts]
    if len(winners) != 1:
        return {}
    return winners[0]


def resolve_char_profs(account, cfg):
    """Return the latest authoritative ``charProfs`` mapping across verified identities."""
    if not isinstance(account, Mapping):
        return None
    res = resolve_character_identities(cfg, account)
    if not res.valid:
        return None
    rows = account.get("charProfs")
    if not isinstance(rows, Mapping):
        return None

    candidates = []
    for key in res.identities:
        profs = rows.get(key)
        if not isinstance(profs, Mapping):
            continue
        stamps = [
            _whole_positive(row.get("scannedAt"))
            for row in profs.values()
            if isinstance(row, Mapping)
        ]
        stamps = [s for s in stamps if s is not None]
        ts = max(stamps) if stamps else None
        candidates.append((key, profs, ts))
    _, selected = _select_latest_unique(candidates)
    return selected


def resolve_cooldown_recipes(account, cfg):
    """Return excluded cooldown recipe IDs across verified identities."""
    if not isinstance(account, Mapping):
        return set()
    res = resolve_character_identities(cfg, account)
    if not res.valid:
        return set()
    cooldowns = account.get("cooldowns")
    if not isinstance(cooldowns, Mapping):
        return set()
    excluded = set()
    for key in res.identities:
        char_entry = cooldowns.get(key)
        if not isinstance(char_entry, Mapping):
            continue
        entries = char_entry.get("list")
        if not isinstance(entries, Mapping):
            continue
        for entry in entries.values():
            if not isinstance(entry, Mapping):
                continue
            opts = entry.get("opts")
            if isinstance(opts, Mapping):
                excluded.update(str(recipe) for recipe in opts)
            elif isinstance(opts, (list, tuple, set)):
                excluded.update(str(recipe) for recipe in opts)
    return excluded


def is_known_recipe(recipe_data, short_names):
    """Return True if ``recipe_data['known']`` is set for any resolved short name."""
    if not isinstance(recipe_data, Mapping):
        return False
    known = recipe_data.get("known")
    if not isinstance(known, Mapping):
        return False
    if type(short_names) is str:
        return bool(known.get(short_names))
    return any(bool(known.get(name)) for name in short_names)


def _normalize_number(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return value


def _normalize_ledger_payload(payload):
    if type(payload) is not str:
        return payload
    try:
        parsed = json.loads(payload)
    except ValueError:
        return payload
    if isinstance(parsed, dict):
        cleaned = {k: v for k, v in parsed.items() if k != "char"}
        return json.dumps(cleaned, sort_keys=True, separators=(",", ":"))
    return payload


def dedupe_ledger_rows(rows, *, canonical=None):
    """Deduplicate immutable ledger receipts across verified aliases.

    1. Deduplicates identical immutable ``id`` values.
    2. Ordinal-aligns identical transaction content (ignoring ``char``) across
       distinct aliases so historical transactions migrated from canonical to
       alias are counted once, while genuinely distinct same-second receipts
       within the same character identity are preserved.
    """
    unique_by_id = []
    seen_ids = set()
    for raw in rows:
        row = dict(raw) if not isinstance(raw, dict) else raw
        ident = row.get("id")
        if ident is not None:
            if ident in seen_ids:
                continue
            seen_ids.add(ident)
        unique_by_id.append(row)

    # Order deterministically with canonical character first so canonical wins ties
    # when the exact same receipt exists under both canonical and migrated alias.
    unique_by_id.sort(key=lambda r: (
        0 if canonical is not None and r.get("character") == canonical else 1,
        str(r.get("character") or ""),
        r.get("ts") if type(r.get("ts")) is int else 0,
        str(r.get("id") or ""),
    ))

    per_char_ordinal = {}
    seen_aligned = set()
    result = []
    for row in unique_by_id:
        char_key = row.get("character")
        content_sig = (
            row.get("ts"),
            row.get("kind"),
            row.get("item"),
            _normalize_number(row.get("qty")),
            _normalize_number(row.get("amount")),
            _normalize_number(row.get("refund")),
            row.get("quality"),
            _normalize_ledger_payload(row.get("payload")),
        )
        char_sig = (char_key, content_sig)
        ordinal = per_char_ordinal.get(char_sig, 0) + 1
        per_char_ordinal[char_sig] = ordinal
        aligned_key = (content_sig, ordinal)
        if aligned_key in seen_aligned:
            continue
        seen_aligned.add(aligned_key)
        result.append(row)

    result.sort(key=lambda r: (
        r.get("ts") if type(r.get("ts")) is int else 0,
        str(r.get("id") or ""),
    ))
    return result


def query_ledger_rows(
    db,
    cfg,
    *,
    account=None,
    after_ts=None,
    until_ts=None,
    item=None,
    kinds=None,
    positive_item=False,
    positive_amount=False,
):
    """Query and deduplicate ledger receipts across verified character identities.

    Returns ``(resolution, rows)``. On invalid/colliding alias config, fails
    closed with ``(resolution, [])``.
    """
    acct = saved(db) if account is None else account
    res = resolve_character_identities(cfg, acct)
    if not res.valid or not res.identities:
        return res, []

    placeholders = ",".join("?" for _ in res.identities)
    clauses = [f"character IN ({placeholders})"]
    params = list(res.identities)

    if after_ts is not None:
        clauses.append("ts>?")
        params.append(after_ts)
    if until_ts is not None:
        clauses.append("ts<=?")
        params.append(until_ts)
    if item is not None:
        clauses.append("item=?")
        params.append(item)
    if positive_item:
        clauses.append("item>0")
    if positive_amount:
        clauses.append("amount>0")
    if kinds:
        kind_list = list(kinds)
        kind_placeholders = ",".join("?" for _ in kind_list)
        clauses.append(f"kind IN ({kind_placeholders})")
        params.extend(kind_list)

    sql = (
        "SELECT id, ts, character, kind, item, qty, amount, refund, quality, payload, "
        "CASE WHEN json_valid(payload) THEN json_extract(payload, '$.ah') END AS market "
        f"FROM ledger WHERE {' AND '.join(clauses)} ORDER BY ts ASC, id ASC"
    )
    fetched = db.execute(sql, params).fetchall()
    return res, dedupe_ledger_rows(fetched, canonical=res.canonical)
