"""Inventory protection based on item metadata and local RestedXP guide markers."""

import re
import sqlite3
import zlib
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree

from .lua_data import loads


_QUEST_MARKER = re.compile(
    r"^\s*\.(?:(?P<explicit>addquestitem)\s+(?P<item>\d+)\s*,\s*(?P<quest>\d+)"
    r"|collect\s+(?P<collection>\d+)\s*,\s*[^,|<>\n]*,\s*(?P<collection_quest>\d+)\s*,\s*(?P<objective>\d+))",
    re.MULTILINE,
)
_CLASSES = (
    "death knight", "demon hunter", "druid", "evoker", "hunter", "mage",
    "monk", "paladin", "priest", "rogue", "shaman", "warlock", "warrior",
)
_GROUP = re.compile(r"^\s*#group\s+(.+)$", re.MULTILINE)


def marker_items(guide, faction="", player_class=""):
    """Read explicit quest items and quest-linked collection objectives."""
    result = set()
    step_applies = True
    for line in guide.splitlines():
        text = line.partition("--")[0].partition(">>")[0].strip()
        condition = text.partition("<<")[2]
        if text == "step" or text.startswith("step ") or text.startswith("step\t"):
            step_applies = _applicable(condition, faction, player_class)
        if not step_applies or not _applicable(condition, faction, player_class):
            continue
        marker = _QUEST_MARKER.match(text)
        if not marker:
            continue
        if marker["explicit"] and int(marker["quest"]) > 0:
            result.add(int(marker["item"]))
        elif not marker["explicit"] and int(marker["collection_quest"]) > 0 and int(marker["objective"]) > 0:
            result.add(int(marker["collection"]))
    return result - {0}


def _applicable(text, faction, player_class):
    # Ignore unfamiliar conditions conservatively. A known exclusion or an
    # unambiguous faction/class restriction is enough to omit a guide.
    text = text.casefold()
    if not text or any(ch in text for ch in "|()/"):
        return True
    if faction:
        opposing = {"alliance": "horde", "horde": "alliance"}.get(faction)
        if opposing and (re.search(rf"(?<![!\w]){opposing}\b", text) or f"!{faction}" in text):
            return False
    if not player_class:
        return True
    if re.search(rf"!{re.escape(player_class)}\b", text):
        return False
    allowed = {kind for kind in _CLASSES if re.search(rf"(?<![!\w]){re.escape(kind)}\b", text)}
    return not allowed or player_class in allowed


def _group_applies(group, faction):
    if faction == "alliance" and re.search(r"\(H\)", group, re.IGNORECASE):
        return False
    if faction == "horde" and re.search(r"\(A\)", group, re.IGNORECASE):
        return False
    return _applicable(group, faction, "")


def _stat(path):
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


@lru_cache(maxsize=8)
def _installed_sources(root, manifest_stamp):
    manifest = root / "Guides/GuideList-forever.xml"
    return tuple(root / node.attrib["file"] for node in ElementTree.parse(manifest).iter()
                 if node.tag.rsplit("}", 1)[-1] == "Script" and "file" in node.attrib)


@lru_cache(maxsize=128)
def _installed_items(path, stamp, faction, player_class):
    # RegisterGuide sources use Lua long strings. Consider each guide
    # individually so an unrelated route in the same file cannot mark stock.
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    result = set()
    for guide in re.split(r"(?m)^\s*#group\s+", text):
        group = guide.splitlines()[0] if guide else ""
        if not _group_applies(group, faction):
            continue
        default = re.search(r"(?m)^\s*#defaultfor\s+(.+)$", guide, re.IGNORECASE)
        if default and not _applicable(default[1], faction, player_class):
            continue
        result.update(marker_items(guide, faction, player_class))
    return frozenset(result)


@lru_cache(maxsize=8)
def _saved_items(path, stamp, names, faction, player_class):
    # SavedVariables contains bytes, including ordinary raw-DEFLATE guide
    # cache entries that RestedXP has already imported for this account.
    # Latin-1 preserves the original Lua string bytes for decompression.
    raw = path.read_bytes()
    if _stat(path) != stamp:
        raise ValueError("RestedXP settings changed while reading")
    db = loads(raw.decode("latin-1")).get("RXPDB") or {}
    profiles = db.get("profiles") or {}
    matching = {profile for key, profile in (db.get("profileKeys") or {}).items()
                if isinstance(key, str) and key.partition(" - ")[0].casefold() in names}
    result = set()
    for profile in matching or {"global"}:
        for entry in (profiles.get(profile, {}).get("guides") or {}).values():
            metadata = entry.get("metadata") or {}
            group = metadata.get("group") or str(entry.get("key") or "").partition("|")[0]
            if not (_group_applies(group, faction) and _applicable(entry.get("enabledFor") or "", faction, player_class)
                    and _applicable(metadata.get("defaultFor") or "", faction, player_class)):
                continue
            compressed = entry.get("groupOrContent")
            if not isinstance(compressed, str):
                continue
            try:
                inflater = zlib.decompressobj(-zlib.MAX_WBITS)
                guide = inflater.decompress(compressed.encode("latin-1"), max_length=2_000_000)
                if not inflater.eof:
                    raise ValueError("Incomplete or oversized RestedXP guide cache")
            except (ValueError, zlib.error):
                # Keep valid neighboring guides and fail over to the
                # protected snapshot when an entry is unreadable.
                result.update(marker_items(compressed, faction, player_class))
                continue
            result.update(marker_items(guide.decode("utf-8", errors="replace"), faction, player_class))
    return frozenset(result)


def restedxp_items(cfg):
    root = cfg.get("wow_root")
    if not root:
        return frozenset(cfg.get("restedxp_fallback_items", ()))
    root = Path(root)
    faction = cfg.get("faction", "").casefold()
    character = cfg.get("character", "")
    aliases = (cfg.get("character_identity_aliases") or {}).get(character, [])
    names = {character.partition("-")[0].casefold()}
    player_class = str(cfg.get("character_class") or next(
        (row.get("class") for row in aliases if row.get("verified") and row.get("class")), "",
    )).casefold().replace("_", " ")
    names.update(row["character"].partition("-")[0].casefold() for row in aliases if row.get("verified"))
    addon = root / "Interface/AddOns/RXPGuides"
    manifest = _stat(addon / "Guides/GuideList-forever.xml")
    result = set(cfg.get("restedxp_fallback_items", ()))
    if manifest:
        try:
            for path in _installed_sources(addon, manifest):
                stamp = _stat(path)
                if stamp:
                    result.update(_installed_items(path, stamp, faction, player_class))
        except (OSError, ElementTree.ParseError):
            pass
    if cfg.get("account"):
        path = root / "WTF/Account" / str(cfg["account"]) / "SavedVariables/RXPGuides.lua"
        stamp = _stat(path)
        if stamp:
            try:
                result.update(_saved_items(path, stamp, frozenset(names), faction, player_class))
            except (OSError, ValueError):
                pass
    return frozenset(result)


def protected_items(db, cfg):
    result = set(cfg.get("inventory_exclusions", ())) | restedxp_items(cfg)
    if db is not None:
        try:
            result.update(row[0] for row in db.execute("SELECT item FROM items WHERE class=12 OR bind_type=4"))
        except sqlite3.OperationalError as exc:
            if "no such table: items" not in str(exc):
                raise
    return result


def trade_uses_protected_item(trade, protected):
    return trade.get("item") in protected or any(int(item) in protected for item in trade.get("inputs", {}))
