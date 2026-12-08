"""Import ordered native auction events while retaining their original sequence."""

import json
from pathlib import Path
import time

from .live_quote import MAX_PACKET_BYTES, array, parse_integers
from .personal_telemetry import EVENT_KINDS, ingest_auction_events

KIND = "auction_journal_v1"
REPLAY_KIND = "auction_journal_replay_v1"
MAX_EVENTS = 2000
MAX_REPLAY_ROWS = 48
MAX_REPLAY_ROW_BYTES = 6000


def format_replay_command(epoch, first, last):
    return f"/wqcheckpoint journal {epoch} {first} {last}"


class AuctionJournalGapError(ValueError):
    """Typed ValueError surfacing the earliest missing sequence range and replay command."""

    def __init__(self, *, epoch, first, last, committed_seq, checkpoint_seq):
        self.epoch = epoch
        self.first = first
        self.last = last
        self.missing_range = (first, last)
        self.committed_seq = committed_seq
        self.checkpoint_seq = checkpoint_seq
        self.replay_command = format_replay_command(epoch, first, last)
        super().__init__(
            "Native auction journal is missing a sequence after the last committed event "
            f"(epoch {epoch}, missing {first}..{last}; run `{self.replay_command}` "
            "or an ordinary idle save if evicted)"
        )


def _decode_auction_packet(packet, *, expected_kind, character, realm, house, now, maximum_age):
    if not 0 < len(packet) <= MAX_PACKET_BYTES:
        raise ValueError("Invalid auction journal checkpoint size")
    header, *records = packet.decode("utf-8").split("\n")
    version, name, observed_realm, market, kind, clock, details = header.split("|")
    market, stamp = parse_integers(f"{market},{clock}")
    if ((version, name, observed_realm, market, kind) != ("WQ1", character, realm, house, expected_kind)
            or not 0 < stamp <= now or now - stamp > maximum_age):
        raise ValueError("Unknown, stale, or wrong-scope auction journal checkpoint")
    epoch, first, last = parse_integers(details)
    if not epoch or not 0 < first <= last or not 1 <= len(records) == last - first + 1 <= MAX_REPLAY_ROWS:
        raise ValueError("Auction journal range does not match its records")
    if (expected_kind == REPLAY_KIND
            and sum(len(record.encode("utf-8")) + 1 for record in records) > MAX_REPLAY_ROW_BYTES):
        raise ValueError("Auction journal replay exceeds wire size limit")
    rows = []
    previous_at = 0
    for seq, record in enumerate(records, first):
        row = json.loads(record)
        if (type(row) is not dict or "epoch" in row or "seq" in row or type(row.get("kind")) is not str
                or row["kind"] not in EVENT_KINDS or type(row.get("at")) is not int
                or not max(1, previous_at) <= row["at"] <= stamp):
            raise ValueError("Malformed native auction event")
        if expected_kind == REPLAY_KIND and "currentScope" in row and type(row["currentScope"]) is not bool:
            raise ValueError("Auction event has an invalid scope flag")
        if row.pop("currentScope", False) is True:
            if {"character", "realm", "house"} & row.keys():
                raise ValueError("Auction event has a conflicting scope")
            row.update(character=character, realm=realm, house=house)
        row.update(epoch=epoch, seq=seq)
        previous_at = row["at"]
        rows.append(row)
    result = {"stamp": stamp, "epoch": epoch, "first": first, "last": last, "events": rows}
    if expected_kind == REPLAY_KIND:
        result["kind"] = REPLAY_KIND
    return result


def decode_auction_checkpoint(packet, *, character, realm, house, now, maximum_age):
    return _decode_auction_packet(
        packet,
        expected_kind=KIND,
        character=character,
        realm=realm,
        house=house,
        now=now,
        maximum_age=maximum_age,
    )


def decode_auction_replay(packet, *, character, realm, house, now, maximum_age):
    return _decode_auction_packet(
        packet,
        expected_kind=REPLAY_KIND,
        character=character,
        realm=realm,
        house=house,
        now=now,
        maximum_age=maximum_age,
    )


def merge_auction_checkpoints(checkpoints, replays=()):
    if not checkpoints:
        raise ValueError("A normal auction journal checkpoint is required")
    if any(type(checkpoint) is not dict or checkpoint.get("kind") == REPLAY_KIND for checkpoint in checkpoints):
        raise ValueError("Historical auction journal replay cannot replace normal checkpoints")
    latest = max(checkpoints, key=lambda checkpoint: (checkpoint["stamp"], checkpoint["last"]))
    normal_epoch, normal_stamp, normal_head = latest["epoch"], latest["stamp"], latest["last"]
    events = {}
    for checkpoint in checkpoints:
        if checkpoint["epoch"] != normal_epoch:
            continue
        for row in checkpoint["events"]:
            prior = events.setdefault(row["seq"], row)
            if prior != row:
                raise ValueError("Conflicting events share one native sequence")
    merged_replay = False
    for replay in replays:
        if type(replay) is not dict or replay.get("kind") != REPLAY_KIND:
            raise ValueError("Invalid auction journal replay packet")
        if replay.get("epoch") != normal_epoch:
            continue
        replay_events = replay.get("events")
        if type(replay_events) is not list:
            raise ValueError("Invalid auction journal replay events")
        for row in replay_events:
            if (type(row) is not dict or row.get("epoch") != normal_epoch
                    or type(row.get("seq")) is not int or type(row.get("at")) is not int):
                raise ValueError("Malformed auction journal replay event")
            if row["seq"] > normal_head:
                continue
            if not 1 <= row["at"] <= normal_stamp:
                raise ValueError("Replay auction event timestamp exceeds normal checkpoint")
            prior = events.setdefault(row["seq"], row)
            if prior != row:
                raise ValueError("Conflicting events share one native sequence")
            merged_replay = True
    ordered = [events[key] for key in sorted(events)]
    if merged_replay:
        previous_at = 0
        for row in ordered:
            if row["seq"] <= normal_head:
                if not previous_at <= row["at"] <= normal_stamp:
                    raise ValueError("Merged auction journal events moved backwards in time")
                previous_at = row["at"]
    return {**latest, "events": ordered}


def load_auction_checkpoint_cache(cache, *, character, realm, house, now, maximum_age=2400):
    raw_checkpoints = cache.get("_auction_checkpoints", [])
    if not isinstance(raw_checkpoints, list):
        raw_checkpoints = []
    keys = [*raw_checkpoints[-32:], cache.get(KIND)]
    checkpoints = []
    for packet in dict.fromkeys(key for key in keys if isinstance(key, str)):
        try:
            checkpoints.append(decode_auction_checkpoint(packet.encode(), character=character, realm=realm,
                              house=house, now=now, maximum_age=maximum_age))
        except (UnicodeError, ValueError):
            continue
    if not checkpoints:
        return None
    raw_replays = cache.get("_auction_journal_replays", [])
    replays = []
    if isinstance(raw_replays, list):
        for packet in dict.fromkeys(key for key in raw_replays[-32:] if isinstance(key, str)):
            try:
                replays.append(decode_auction_replay(packet.encode(), character=character, realm=realm,
                              house=house, now=now, maximum_age=maximum_age))
            except (UnicodeError, ValueError):
                continue
    return merge_auction_checkpoints(checkpoints, replays)


def await_auction_checkpoint(cfg, after, wait_seconds=45):
    """Wait for the journal behind owned-auction and ledger packets on the live feed."""
    from .craft_execution import DEFAULT_PASSIVE_CHARACTER_STATE

    filename = cfg.get("passive_character_state_path", DEFAULT_PASSIVE_CHARACTER_STATE)
    if not filename:
        return None
    path = Path(filename)
    character, _, realm = cfg["character"].partition("-")
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            cache = json.loads(path.read_bytes())
            now = int(time.time())
            latest = load_auction_checkpoint_cache(
                cache,
                character=character,
                realm=realm,
                house=cfg["house"],
                now=now,
                maximum_age=2400,
            )
            if latest is not None and latest["stamp"] >= after:
                return latest
        except (OSError, UnicodeError, ValueError, TypeError, AttributeError, KeyError):
            pass
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(0.2, remaining))


def project_auction_journal(db, capture, checkpoint, observed_at):
    """Validate continuity and append data in an existing ingestion transaction."""
    if checkpoint.get("kind") == REPLAY_KIND:
        raise ValueError("Historical auction journal replay requires a fresh normal checkpoint")
    stamp, epoch = checkpoint["stamp"], checkpoint["epoch"]
    if not 0 < stamp <= observed_at:
        raise ValueError("Auction journal was observed after its collection")
    prior_epoch = capture.get("telemetryEpoch")
    first_observation = not prior_epoch and (
        checkpoint["first"] == 1
        or (bool(checkpoint["events"]) and checkpoint["events"][0]["seq"] == 1)
    )
    if prior_epoch != epoch and not first_observation:
        raise ValueError("Native auction journal epoch changed since the committed anchor")
    old = array(capture.get("auctionEvents") or {})
    old_high, new_high = capture.get("auctionSeq", 0), checkpoint["last"]
    if new_high < old_high:
        raise ValueError("A newer native auction event history is already committed")
    if new_high - old_high > MAX_EVENTS:
        raise ValueError("Live auction journal no longer includes the last committed window")
    if old_high and (not old or old[-1]["seq"] != old_high):
        raise ValueError("Committed native journal has no final anchor")
    events = {row["seq"]: row for row in old}
    for row in checkpoint["events"]:
        if row.get("epoch") != epoch or row["seq"] > new_high:
            raise ValueError("Auction journal contains an out-of-range or wrong-epoch event")
        existing = events.setdefault(row["seq"], row)
        if existing != row:
            raise ValueError("Native auction event contradicts the committed history")
    new = [events[seq] for seq in range(old_high + 1, new_high + 1) if seq in events]
    if len(new) != new_high - old_high:
        missing_first = None
        missing_last = None
        for seq in range(old_high + 1, new_high + 1):
            if seq not in events:
                if missing_first is None:
                    missing_first = seq
                missing_last = seq
            elif missing_first is not None:
                break
        raise AuctionJournalGapError(
            epoch=epoch,
            first=missing_first,
            last=missing_last,
            committed_seq=old_high,
            checkpoint_seq=new_high,
        )
    previous_at = old[-1]["at"] if old else 0
    for row in new:
        if not previous_at <= row["at"] <= stamp:
            raise ValueError("Native auction events moved backwards in time")
        previous_at = row["at"]
    if not new:
        return 0
    added = ingest_auction_events(db, {"auctionEvents": new}, observed_at)
    updated = [events[key] for key in sorted(events)[-MAX_EVENTS:]]
    capture["auctionEvents"] = {str(i): event for i, event in enumerate(updated, 1)}
    capture["auctionSeq"] = new_high
    capture["telemetryEpoch"] = epoch
    capture["liveAuctionJournalAt"] = stamp
    return added


def preserve_auction_journal(disk, current):
    stamp = current.get("liveAuctionJournalAt")
    if (type(stamp) is not int or disk.get("telemetryEpoch") != current.get("telemetryEpoch")
            or disk.get("auctionSeq", 0) >= current.get("auctionSeq", 0)):
        return disk
    for key in ("auctionEvents", "auctionSeq", "telemetryEpoch", "liveAuctionJournalAt"):
        disk[key] = current[key]
    return disk
