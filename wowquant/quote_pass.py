"""Deterministic concise plan and status for standard scan/reprice tasks.

Consumes the existing ``wowquant.next_task`` decision without altering
scheduler rankings, inventing markets, or replacing forecasts. Preserves
owner-handoff preflight/dashboard steps, suppresses duplicate scans when
authenticated in-flight or completed scan evidence matches, retains short
grouped ``/wqscan`` passes and independent per-item quote coverage, and fails
closed on unsafe queue or unauthenticated scan states.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .executor_decision import BAG_CAPTURE_COMMAND
from .executor_handoff import SCAN_COMMAND_CHARS, STEPS as HANDOFF_STEPS, handoff_status
from .model import depth_book
from .next_task import (
    IDLE_BOOK_RESCAN_SECONDS,
    MARKET_CAPTURE_SECONDS,
    MAX_EXECUTOR_WAIT_SECONDS,
    STATIONS,
)
from .store import config as load_config, saved
from .strict_json import DuplicateJSONKeyError, strict_json_loads


SCHEMA = "wowquant.quote_pass.v1"
DEFAULT_MAX_DEPTH_AGE_SECONDS = 15 * 60
DEFAULT_MAX_ITEMS_PER_PASS = 6
HANDOFF_TASK_KINDS = frozenset({"owner_control", *(step[0] for step in HANDOFF_STEPS)})
STANDARD_QUOTE_TASK_KINDS = frozenset({"refresh_books", "refresh_report", "wait"})
IN_FLIGHT_SCAN_STATUSES = frozenset({"running", "scanning", "in_progress", "started"})


def selected_quote_task(decision):
    """Use the compact claim's approved scan without replacing its legacy task."""
    task = decision.get("task") or {}
    compact = decision.get("compact_decision") or {}
    if (isinstance(task, Mapping) and isinstance(compact, Mapping)
            and task.get("kind") == "continue_claim" and compact.get("workflow") == "craft_claim"
            and compact.get("status") == "ready" and compact.get("action") == "refresh_books"):
        limits = compact.get("limits")
        ids = compact.get("ids")
        return {
            "kind": "refresh_books",
            "station": "auction_house",
            "scan_purpose": "funded_claim",
            "items": limits.get("items", []) if isinstance(limits, Mapping) else [],
            "ticket_keys": ids.get("ticket_keys", []) if isinstance(ids, Mapping) else [],
            "navigate_argv": compact.get("navigate_argv"),
        }
    return task


def _extract_item_ids(raw: Any) -> list[int]:
    """Normalize a Lua list or 1-indexed table of integer item IDs."""
    if raw is None:
        return []
    if isinstance(raw, Mapping):
        try:
            ordered = sorted(raw.items(), key=lambda pair: int(pair[0]))
        except (TypeError, ValueError):
            ordered = list(raw.items())
        values = [value for _, value in ordered]
    elif isinstance(raw, (list, tuple)):
        values = list(raw)
    else:
        return []
    result: list[int] = []
    for value in values:
        if type(value) is int and value > 0:
            result.append(value)
    return result


def _short_character(character: object) -> str | None:
    if not isinstance(character, str) or not character.strip():
        return None
    return character.split("-", 1)[0].strip()


def _requested_items(task: Mapping[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
    raw_items = task.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        return [], "refresh_books task has no explicit requested items"
    seen: set[int] = set()
    normalized: list[dict[str, Any]] = []
    for entry in raw_items:
        if not isinstance(entry, Mapping):
            return [], "refresh_books contains a non-object item entry"
        item_id = entry.get("item")
        if type(item_id) is not int or item_id <= 0:
            return [], "refresh_books contains an invalid item ID"
        if item_id in seen:
            continue
        seen.add(item_id)
        raw_name = entry.get("name")
        name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else str(item_id)
        normalized.append({"item": item_id, "name": name})
    if not normalized:
        return [], "refresh_books has no valid requested items"
    return normalized, None


def _normalize_books(
    books: Mapping[Any, Any] | None,
    *,
    expected_house: int | None,
    expected_short_char: str | None,
) -> dict[int, dict[str, Any]]:
    """Normalize per-item depth book evidence keyed by exact item ID."""
    result: dict[int, dict[str, Any]] = {}
    if not isinstance(books, Mapping):
        return result
    for raw_key, raw_value in books.items():
        if isinstance(raw_value, Mapping):
            item_id = raw_value.get("item")
            if type(item_id) is not int:
                try:
                    item_id = int(raw_key)
                except (TypeError, ValueError):
                    continue
            if type(item_id) is not int or item_id <= 0:
                continue
            if expected_house is not None and raw_value.get("house") not in (None, expected_house):
                continue
            if (
                expected_short_char is not None
                and raw_value.get("character") not in (None, expected_short_char)
            ):
                continue
            if raw_value.get("market") not in (None, "faction"):
                continue
            ts = raw_value.get("ts")
            complete = raw_value.get("complete", True)
            if type(ts) is not int or ts <= 0 or type(complete) is not bool:
                continue
            previous = result.get(item_id)
            if previous is None or ts > previous["ts"]:
                result[item_id] = {"ts": ts, "complete": complete}
        elif type(raw_value) is int and raw_value > 0:
            try:
                item_id = int(raw_key)
            except (TypeError, ValueError):
                continue
            if item_id > 0:
                result[item_id] = {"ts": raw_value, "complete": True}
    return result


def _group_scan_passes(
    items: Sequence[Mapping[str, Any]],
    *,
    max_items_per_pass: int,
    max_command_chars: int = SCAN_COMMAND_CHARS,
) -> list[dict[str, Any]]:
    """Chunk exact requested items into short, ordered ``/wqscan`` passes."""
    passes: list[dict[str, Any]] = []
    current: list[Mapping[str, Any]] = []
    command = "/wqscan"

    def flush() -> None:
        nonlocal current, command
        if not current:
            return
        passes.append({
            "pass_index": len(passes) + 1,
            "items": [int(row["item"]) for row in current],
            "item_names": [str(row["name"]) for row in current],
            "game_command": command,
            "estimated_seconds": len(current) * MARKET_CAPTURE_SECONDS,
            "collect_after_pass": True,
        })
        current = []
        command = "/wqscan"

    for row in items:
        word = f" {row['item']}"
        if current and (len(current) >= max_items_per_pass or len(command) + len(word) > max_command_chars):
            flush()
        command += word
        current.append(row)
    flush()
    return passes


def _parse_scan_record(
    record: Mapping[str, Any] | None,
    *,
    expected_short_char: str | None,
    expected_house: int | None,
    now: int,
    source_name: str,
) -> dict[str, Any] | None:
    if not isinstance(record, Mapping) or not record:
        return None
    char_raw = record.get("character")
    short_char = _short_character(char_raw)
    house = record.get("house")
    started = record.get("startedAt", record.get("started_at"))
    finished = record.get("finishedAt", record.get("finished_at"))
    status = record.get("status")
    items = _extract_item_ids(record.get("items"))
    passed = _extract_item_ids(record.get("passed"))
    failed = _extract_item_ids(record.get("failed"))

    authenticated = (
        expected_short_char is not None
        and short_char == expected_short_char
        and expected_house is not None
        and house == expected_house
        and type(started) is int
        and 0 < started <= now
        and bool(items)
    )
    in_flight = (
        finished is None
        or (isinstance(status, str) and status.lower() in IN_FLIGHT_SCAN_STATUSES)
    )
    if not in_flight:
        if type(started) is not int or type(finished) is not int or not started <= finished <= now:
            authenticated = False
    stopped_early = isinstance(status, str) and status.lower().startswith("stopped")
    max_in_flight_s = max(90, len(items) * MARKET_CAPTURE_SECONDS + 45)
    timed_out = (
        in_flight
        and type(started) is int
        and 0 < started <= now
        and (now - started) > max_in_flight_s
    )
    return {
        "source": source_name,
        "authenticated": authenticated,
        "in_flight": in_flight,
        "timed_out": timed_out,
        "stopped_early": stopped_early,
        "status": status if isinstance(status, str) else ("in_flight" if in_flight else "finished"),
        "started_at": started if type(started) is int else None,
        "finished_at": finished if type(finished) is int else None,
        "items": items,
        "passed": passed,
        "failed": failed,
        "max_in_flight_seconds": max_in_flight_s,
    }


def _handoff_blocks_quote_pass(
    task: Mapping[str, Any],
    owner_handoff: Mapping[str, Any] | None,
) -> tuple[bool, str | None, str | None]:
    kind = task.get("kind")
    if kind in HANDOFF_TASK_KINDS:
        return True, str(kind), task.get("task_id") if isinstance(task.get("task_id"), str) else None
    if isinstance(owner_handoff, Mapping):
        state = (
            handoff_status(dict(owner_handoff))
            if "tasks" in owner_handoff and "phase" not in owner_handoff
            else owner_handoff
        )
        phase = state.get("phase")
        if phase == "owner":
            return True, "owner_control", None
        next_handoff = state.get("next_task")
        if isinstance(next_handoff, Mapping):
            hk = str(next_handoff.get("kind") or "owner_handoff")
            tid = next_handoff.get("id") if isinstance(next_handoff.get("id"), str) else None
            return True, hk, tid
    return False, None, None


def plan_quote_pass(
    decision: Mapping[str, Any],
    *,
    capture: Mapping[str, Any] | None = None,
    books: Mapping[Any, Any] | None = None,
    recent_scans: Sequence[Mapping[str, Any]] | None = None,
    runtime_state: Mapping[str, Any] | None = None,
    owner_handoff: Mapping[str, Any] | None = None,
    now: int | None = None,
    max_depth_age_seconds: int = DEFAULT_MAX_DEPTH_AGE_SECONDS,
    max_items_per_pass: int | None = None,
    enabled: bool = True,
) -> dict[str, Any]:
    """Produce one deterministic plan/status for standard scan/reprice tasks.

    Preserves scheduler rankings and owner handoff preflight/dashboard tasks.
    When ``enabled=False``, acts as a backwards-compatible no-op.
    """
    decision_as_of = decision.get("as_of") if isinstance(decision, Mapping) else None
    if now is None:
        now = decision_as_of if type(decision_as_of) is int and decision_as_of > 0 else int(time.time())
    if not enabled:
        return {
            "schema": SCHEMA,
            "enabled": False,
            "handled": False,
            "as_of": now,
            "status": "disabled",
            "action": "pass_through",
            "reason": "Quote/reprice deterministic pass is disabled.",
        }

    if not isinstance(decision, Mapping) or not isinstance(decision.get("task"), Mapping):
        return {
            "schema": SCHEMA,
            "enabled": True,
            "handled": True,
            "as_of": now,
            "status": "invalid_decision",
            "action": "exception",
            "reason": "Scheduler decision payload is missing its task object.",
            "checks": ["Inspect the next-task payload via the existing exception path."],
        }

    task = selected_quote_task(decision)
    task_kind = task.get("kind")
    report_ts = decision.get("report_ts") if type(decision.get("report_ts")) is int else None
    as_of = decision_as_of if type(decision_as_of) is int and decision_as_of > 0 else now
    station = decision.get("station", "unknown")
    character = decision.get("character")
    short_char = _short_character(character)
    house = decision.get("house") if type(decision.get("house")) is int else None
    account = decision.get("account") if isinstance(decision.get("account"), Mapping) else {}
    rstate = runtime_state if isinstance(runtime_state, Mapping) else {}

    if type(max_depth_age_seconds) is not int or max_depth_age_seconds <= 0:
        max_depth_age_seconds = DEFAULT_MAX_DEPTH_AGE_SECONDS
    capture_budget = max(1, max_depth_age_seconds // (3 * MARKET_CAPTURE_SECONDS))
    effective_pass_limit = (
        max(1, min(int(max_items_per_pass), capture_budget))
        if type(max_items_per_pass) is int and max_items_per_pass > 0
        else min(DEFAULT_MAX_ITEMS_PER_PASS, capture_budget)
    )

    # 1. Preserve owner handoff preflight/dashboard unconditionally.
    handoff_blocked, handoff_kind, handoff_task_id = _handoff_blocks_quote_pass(task, owner_handoff)
    if handoff_blocked:
        return {
            "schema": SCHEMA,
            "enabled": True,
            "handled": False,
            "as_of": now,
            "task_kind": task_kind,
            "handoff_kind": handoff_kind,
            "handoff_task_id": handoff_task_id,
            "status": "handoff_preserved",
            "action": "preserve_handoff",
            "reason": f"Owner handoff step ({handoff_kind}) takes precedence; quote pass will not override preflight/dashboard.",
            "checks": ["Follow the active owner handoff step before ordinary market scans or repricing."],
        }

    # 2. Only handle standard scan/reprice tasks; pass everything else through untouched.
    if task_kind not in STANDARD_QUOTE_TASK_KINDS:
        return {
            "schema": SCHEMA,
            "enabled": True,
            "handled": False,
            "as_of": now,
            "task_kind": task_kind,
            "status": "non_quote_task",
            "action": "pass_through",
            "reason": f"Task kind {task_kind!r} is outside the standard scan/reprice pass; leaving scheduler decision unchanged.",
        }

    # 3. Safe queue & transit gates.
    if rstate.get("native_trip_in_flight"):
        return {
            "schema": SCHEMA,
            "enabled": True,
            "handled": True,
            "as_of": now,
            "task_kind": task_kind,
            "status": "blocked_transit_in_flight",
            "action": "wait_for_safe_queue",
            "recheck_at": now + 15,
            "reason": "Native station trip is in flight; defer scan/reprice until transit completes.",
            "checks": ["Wait for the active native trip to finish before running scans, reloads, or reports."],
        }

    queue_status = rstate.get("queue_status")
    if queue_status is not None and queue_status != "idle":
        return {
            "schema": SCHEMA,
            "enabled": True,
            "handled": True,
            "as_of": now,
            "task_kind": task_kind,
            "queue_status": str(queue_status),
            "status": "blocked_unsafe_queue",
            "action": "wait_for_safe_queue",
            "recheck_at": now + 15,
            "reason": f"Executor queue is not idle ({queue_status}); defer scan/reprice to a safe stopping point.",
            "checks": [
                "Keep active profession/checkout work uninterrupted until queue_status returns to idle.",
            ],
        }

    # 4. Inspect authenticated in-flight and completed scan records.
    capture_map = capture if isinstance(capture, Mapping) else {}
    depth_scan_raw = capture_map.get("depthScan")
    runtime_in_flight_raw = rstate.get("in_flight_scan")
    runtime_completed_raw = rstate.get("completed_scan")
    collected_at = rstate.get("collected_at") if type(rstate.get("collected_at")) is int else None

    active_in_flight: dict[str, Any] | None = None
    if runtime_in_flight_raw is not None:
        parsed_rt = _parse_scan_record(
            runtime_in_flight_raw if isinstance(runtime_in_flight_raw, Mapping) else {},
            expected_short_char=short_char,
            expected_house=house,
            now=now,
            source_name="runtime_in_flight_scan",
        )
        if parsed_rt is None or not parsed_rt["authenticated"]:
            return {
                "schema": SCHEMA,
                "enabled": True,
                "handled": True,
                "as_of": now,
                "task_kind": task_kind,
                "status": "unauthenticated_in_flight_scan",
                "action": "exception",
                "reason": "Runtime reported an in-flight scan whose character, house, items, or timestamp could not be authenticated.",
                "checks": ["Inspect live WoW scan state before issuing another /wqscan command."],
            }
        if parsed_rt["timed_out"]:
            return {
                "schema": SCHEMA,
                "enabled": True,
                "handled": True,
                "as_of": now,
                "task_kind": task_kind,
                "status": "scan_in_flight_timed_out",
                "action": "exception",
                "reason": "Authenticated in-flight depth scan exceeded its bounded duration without completing.",
                "checks": [
                    "Check whether the AH window closed or a browse scan interrupted /wqscan before retrying.",
                ],
            }
        if parsed_rt["in_flight"]:
            active_in_flight = parsed_rt

    saved_scan = _parse_scan_record(
        depth_scan_raw if isinstance(depth_scan_raw, Mapping) else None,
        expected_short_char=short_char,
        expected_house=house,
        now=now,
        source_name="capture_depth_scan",
    )
    if active_in_flight is None and saved_scan is not None and saved_scan["authenticated"] and saved_scan["in_flight"]:
        if saved_scan["timed_out"]:
            return {
                "schema": SCHEMA,
                "enabled": True,
                "handled": True,
                "as_of": now,
                "task_kind": task_kind,
                "status": "scan_in_flight_timed_out",
                "action": "exception",
                "reason": "Saved depthScan record shows an unfinished scan past its bounded completion window.",
                "checks": ["Verify live AH scan status via the existing exception path before scanning again."],
            }
        active_in_flight = saved_scan

    completed_scans: list[dict[str, Any]] = []
    for source_name, raw_scan in (
        ("runtime_completed_scan", runtime_completed_raw),
        ("capture_depth_scan", depth_scan_raw),
    ):
        parsed = _parse_scan_record(
            raw_scan if isinstance(raw_scan, Mapping) else None,
            expected_short_char=short_char,
            expected_house=house,
            now=now,
            source_name=source_name,
        )
        if parsed is not None and parsed["authenticated"] and not parsed["in_flight"]:
            completed_scans.append(parsed)
    for idx, raw_scan in enumerate(recent_scans or ()):
        parsed = _parse_scan_record(
            raw_scan if isinstance(raw_scan, Mapping) else None,
            expected_short_char=short_char,
            expected_house=house,
            now=now,
            source_name=f"history_scan_{idx}",
        )
        if parsed is not None and parsed["authenticated"] and not parsed["in_flight"]:
            completed_scans.append(parsed)
    completed_scans.sort(key=lambda row: row["finished_at"] or 0, reverse=True)
    latest_completed = completed_scans[0] if completed_scans else None

    normalized_books = _normalize_books(
        books if books is not None else capture_map.get("books"),
        expected_house=house,
        expected_short_char=short_char,
    )

    # 5. Handle ``refresh_report``.
    if task_kind == "refresh_report":
        if rstate.get("report_in_flight") is True:
            return {
                "schema": SCHEMA,
                "enabled": True,
                "handled": True,
                "as_of": now,
                "task_kind": task_kind,
                "status": "report_in_flight",
                "action": "wait_for_report",
                "duplicate_suppressed": True,
                "recheck_at": now + 15,
                "reason": "A portfolio report build is already in flight; avoid launching a duplicate ./wowq report.",
                "checks": ["Wait for the active ./wowq report process to finish, then request next-task."],
            }
        if active_in_flight is not None:
            est_end = active_in_flight["started_at"] + max(
                MARKET_CAPTURE_SECONDS, len(active_in_flight["items"]) * MARKET_CAPTURE_SECONDS
            )
            recheck = min(now + MAX_EXECUTOR_WAIT_SECONDS, max(now + 10, est_end))
            return {
                "schema": SCHEMA,
                "enabled": True,
                "handled": True,
                "as_of": now,
                "task_kind": task_kind,
                "status": "scan_in_flight",
                "action": "wait_for_scan",
                "duplicate_suppressed": True,
                "recheck_at": recheck,
                "in_flight_items": active_in_flight["items"],
                "scan_started_at": active_in_flight["started_at"],
                "reason": "An authenticated depth scan is in flight; wait for it to finish before building a report.",
                "checks": ["Wait for the active depth scan, save/collect addon state, then recheck."],
            }
        latest_book_ts = max(
            (b["ts"] for b in normalized_books.values() if b["complete"] and b["ts"] <= now),
            default=0,
        )
        latest_scan_ts = (latest_completed["finished_at"] or 0) if latest_completed else 0
        latest_evidence_ts = max(latest_book_ts, latest_scan_ts)
        if (
            report_ts is not None
            and 0 <= now - report_ts < max_depth_age_seconds
            and latest_evidence_ts > 0
            and report_ts >= latest_evidence_ts
            and rstate.get("report_rebuilt_at", 0) >= as_of
        ):
            return {
                "schema": SCHEMA,
                "enabled": True,
                "handled": True,
                "as_of": now,
                "task_kind": task_kind,
                "status": "report_already_current",
                "action": "recheck_next_task",
                "duplicate_suppressed": True,
                "command_argv": ["./wowq", "next-task", "--station", str(station)],
                "reason": "Report already incorporates the latest collected evidence; skip duplicate report build.",
                "checks": ["Request the next task from the already-current report."],
            }
        raw_argv = task.get("command_argv")
        command_argv = (
            list(raw_argv)
            if isinstance(raw_argv, list) and all(isinstance(x, str) for x in raw_argv) and raw_argv
            else ["./wowq", "report"]
        )
        if command_argv == ["./wowq", "report"]:
            command_argv.extend(["--receipt", "--station", str(station)])
        return {
            "schema": SCHEMA,
            "enabled": True,
            "handled": True,
            "as_of": now,
            "task_kind": task_kind,
            "status": "ready_to_reprice",
            "action": "run_report",
            "duplicate_suppressed": False,
            "command_argv": command_argv,
            "ticket_keys": list(task.get("ticket_keys") or []),
            "reason": str(task.get("reason") or "Run the scheduler-requested report refresh."),
            "checks": [
                "Run command_argv once and use its terminal receipt.",
            ],
        }

    # 6. Handle ``wait``.
    if task_kind == "wait":
        recheck_at = task.get("recheck_at")
        if type(recheck_at) is not int or recheck_at <= 0:
            return {
                "schema": SCHEMA,
                "enabled": True,
                "handled": True,
                "as_of": now,
                "task_kind": task_kind,
                "status": "invalid_wait_task",
                "action": "exception",
                "reason": "Scheduler wait task is missing a valid recheck_at timestamp.",
                "checks": ["Re-request next-task via the existing exception path."],
            }
        if active_in_flight is not None:
            est_end = active_in_flight["started_at"] + max(
                MARKET_CAPTURE_SECONDS, len(active_in_flight["items"]) * MARKET_CAPTURE_SECONDS
            )
            return {
                "schema": SCHEMA,
                "enabled": True,
                "handled": True,
                "as_of": now,
                "task_kind": task_kind,
                "status": "scan_in_flight",
                "action": "wait_for_scan",
                "duplicate_suppressed": True,
                "recheck_at": min(recheck_at, max(now + 10, est_end)),
                "in_flight_items": active_in_flight["items"],
                "scan_started_at": active_in_flight["started_at"],
                "reason": "An authenticated depth scan is already in flight during the wait window.",
                "checks": ["Wait for the in-flight scan to finish and collect state before requesting next-task."],
            }

        watch_items = task.get("watch_items") if isinstance(task.get("watch_items"), list) else []
        changed_watch_items: list[int] = []
        watch_coverage: list[dict[str, Any]] = []
        earliest_refresh: int | None = None
        for row in watch_items:
            if not isinstance(row, Mapping) or type(row.get("item")) is not int:
                continue
            item_id = row["item"]
            prev_ts = row.get("book_observed_at") if type(row.get("book_observed_at")) is int else 0
            refresh_at = row.get("refresh_at") if type(row.get("refresh_at")) is int else None
            if refresh_at is not None:
                earliest_refresh = refresh_at if earliest_refresh is None else min(earliest_refresh, refresh_at)
            live_book = normalized_books.get(item_id)
            live_ts = live_book["ts"] if live_book and live_book["complete"] else prev_ts
            if live_ts > prev_ts:
                changed_watch_items.append(item_id)
            valid_until = (live_ts + max_depth_age_seconds) if live_ts > 0 else refresh_at
            watch_coverage.append({
                "item": item_id,
                "name": str(row.get("name") or item_id),
                "book_observed_at": live_ts or None,
                "quote_valid_until": valid_until,
                "remaining_valid_seconds": max(0, valid_until - now) if type(valid_until) is int else None,
            })

        new_scan_after_decision = (
            latest_completed is not None
            and (latest_completed["finished_at"] or 0) > as_of
        )
        if now >= recheck_at or changed_watch_items or new_scan_after_decision:
            return {
                "schema": SCHEMA,
                "enabled": True,
                "handled": True,
                "as_of": now,
                "task_kind": task_kind,
                "status": "recheck_due",
                "action": "recheck_next_task",
                "recheck_at": now,
                "wait_seconds": 0,
                "changed_watch_items": changed_watch_items,
                "command_argv": ["./wowq", "next-task", "--station", str(station)],
                "reason": (
                    "Watched market evidence updated; recheck next-task now."
                    if changed_watch_items or new_scan_after_decision
                    else "Recheck timestamp reached; request next-task now."
                ),
                "checks": ["Run ./wowq collect if fresh addon saves exist, then request next-task."],
            }

        wait_seconds = min(MAX_EXECUTOR_WAIT_SECONDS, max(1, recheck_at - now))
        nav_argv = task.get("navigate_argv")
        wait_extra = (
            {"navigate_argv": list(nav_argv)}
            if isinstance(nav_argv, list) and all(isinstance(x, str) for x in nav_argv) and nav_argv
            else {}
        )
        return {
            "schema": SCHEMA,
            "enabled": True,
            "handled": True,
            "as_of": now,
            "task_kind": task_kind,
            "status": "waiting",
            "action": "wait_until_recheck",
            "recheck_at": recheck_at,
            "wait_seconds": wait_seconds,
            "earliest_watch_refresh_at": earliest_refresh,
            "watch_coverage": watch_coverage,
            **wait_extra,
            "reason": str(task.get("reason") or "Wait until recheck_at while keeping AH open."),
            "checks": [
                f"Wait {wait_seconds}s until recheck_at ({recheck_at}), then request next-task.",
            ],
        }

    # 7. Handle ``refresh_books``.
    requested, req_error = _requested_items(task)
    if req_error is not None:
        return {
            "schema": SCHEMA,
            "enabled": True,
            "handled": True,
            "as_of": now,
            "task_kind": task_kind,
            "status": "invalid_refresh_books",
            "action": "exception",
            "reason": req_error,
            "checks": ["Do not invent markets; re-request next-task via the existing exception path."],
        }

    requested_ids = [row["item"] for row in requested]
    requested_set = set(requested_ids)
    scan_purpose = task.get("scan_purpose")
    capture_bags_required = bool(
        task.get("capture_bags")
        or any("Capture complete current bags" in str(c) for c in (task.get("checks") or []))
    )

    # Check in-flight scan BEFORE station/open checks so we never emit a duplicate scan request.
    if active_in_flight is not None:
        in_flight_set = set(active_in_flight["items"])
        covered_in_flight = [item_id for item_id in requested_ids if item_id in in_flight_set]
        remaining_after_in_flight = [item_id for item_id in requested_ids if item_id not in in_flight_set]
        est_end = active_in_flight["started_at"] + max(
            MARKET_CAPTURE_SECONDS, len(active_in_flight["items"]) * MARKET_CAPTURE_SECONDS
        )
        recheck = min(now + MAX_EXECUTOR_WAIT_SECONDS, max(now + 10, est_end))
        full_cover = not remaining_after_in_flight
        return {
            "schema": SCHEMA,
            "enabled": True,
            "handled": True,
            "as_of": now,
            "task_kind": task_kind,
            "status": "scan_in_flight" if full_cover else "scan_in_flight_partial",
            "action": "wait_for_scan",
            "duplicate_suppressed": True,
            "recheck_at": recheck,
            "requested_items": requested_ids,
            "in_flight_items": active_in_flight["items"],
            "scan_started_at": active_in_flight["started_at"],
            "covered_items": covered_in_flight,
            "remaining_items": remaining_after_in_flight,
            "reason": (
                "Authenticated in-flight /wqscan already covers all requested items; suppressing duplicate."
                if full_cover
                else "Authenticated /wqscan is currently in flight; wait before queueing remaining items."
            ),
            "checks": [
                "Do not issue a duplicate /wqscan while the authenticated scan is in flight.",
                "After it finishes, save addon state, run ./wowq collect, and recheck.",
            ],
        }

    # Check concurrent whole-house browse scan.
    if rstate.get("browse_scan_in_flight") is True:
        return {
            "schema": SCHEMA,
            "enabled": True,
            "handled": True,
            "as_of": now,
            "task_kind": task_kind,
            "status": "blocked_browse_in_flight",
            "action": "wait_for_browse_scan",
            "recheck_at": now + 15,
            "requested_items": requested_ids,
            "reason": "A whole-house browse scan is in flight; let it finish before starting /wqscan.",
            "checks": ["Wait for the browse scan to complete so it does not abort /wqscan."],
        }

    # Evaluate authenticated completed scans & independent per-item quote coverage.
    passed_since_decision: set[int] = set()
    latest_pass_finished_at = 0
    failed_cooldown_map: dict[int, int] = {}
    stopped_early_scan = False
    for scan in completed_scans:
        fin = scan["finished_at"] or 0
        age = now - fin
        uncollected_fresh_scan = (
            collected_at is not None and fin > collected_at and age < max_depth_age_seconds
        )
        if age < max_depth_age_seconds and (fin >= as_of or uncollected_fresh_scan):
            passed_since_decision.update(scan["passed"])
            if set(scan["passed"]) & requested_set:
                latest_pass_finished_at = max(latest_pass_finished_at, fin)
            if scan["stopped_early"]:
                stopped_early_scan = True
        if age <= IDLE_BOOK_RESCAN_SECONDS:
            for item_id in scan["failed"]:
                failed_cooldown_map[item_id] = max(
                    failed_cooldown_map.get(item_id, 0), fin + IDLE_BOOK_RESCAN_SECONDS
                )

    item_coverage: list[dict[str, Any]] = []
    covered_fresh_ids: list[int] = []
    pending_collect_ids: list[int] = []
    cooldown_ids: list[int] = []
    needed_rows: list[dict[str, Any]] = []

    for row in requested:
        item_id = row["item"]
        name = row["name"]
        book = normalized_books.get(item_id)
        book_ts = book["ts"] if book else None
        book_complete = book["complete"] if book else False
        valid_until = (book_ts + max_depth_age_seconds) if type(book_ts) is int else None
        rem_valid = max(0, valid_until - now) if type(valid_until) is int else None
        book_fresh = (
            book is not None
            and book_complete
            and type(book_ts) is int
            and 0 <= now - book_ts < max_depth_age_seconds
        )
        satisfied_by_book = book_fresh and (
            book_ts >= as_of
            or (scan_purpose == "idle" and (now - book_ts) < IDLE_BOOK_RESCAN_SECONDS)
        )
        incomplete_since_scan = (
            book is not None
            and not book_complete
            and type(book_ts) is int
            and book_ts >= as_of
        )
        satisfied_by_scan = (item_id in passed_since_decision) and not incomplete_since_scan
        if satisfied_by_book and (
            not satisfied_by_scan or (collected_at is None or collected_at >= latest_pass_finished_at)
        ):
            status_label = "fresh"
            covered_fresh_ids.append(item_id)
        elif satisfied_by_scan:
            status_label = "scan_completed_pending_collect"
            pending_collect_ids.append(item_id)
        elif item_id in failed_cooldown_map:
            status_label = "failed_cooldown"
            cooldown_ids.append(item_id)
        elif book is None:
            status_label = "missing"
            needed_rows.append(row)
        elif not book_complete:
            status_label = "incomplete"
            needed_rows.append(row)
        else:
            status_label = "stale_or_refresh_requested"
            needed_rows.append(row)

        item_coverage.append({
            "item": item_id,
            "name": name,
            "status": status_label,
            "book_observed_at": book_ts,
            "complete": book_complete if book is not None else None,
            "quote_valid_until": valid_until,
            "remaining_valid_seconds": rem_valid,
            **({"cooldown_until": failed_cooldown_map[item_id]} if item_id in failed_cooldown_map else {}),
        })

    # All requested items already satisfied by authenticated completed scan or fresh post-decision books!
    if not needed_rows and not cooldown_ids:
        completed_live = next((scan for scan in completed_scans
                               if not scan["stopped_early"] and not scan["failed"]
                               and scan["items"] == scan["passed"]
                               and any(item in pending_collect_ids for item in scan["items"])), None)
        if capture_bags_required and account.get("bags_status") != "VERIFIED":
            return {
                "schema": SCHEMA,
                "enabled": True,
                "handled": True,
                "as_of": now,
                "task_kind": task_kind,
                "status": "scan_completed_needs_bags",
                "action": "capture_bags_and_collect",
                "duplicate_suppressed": True,
                "completed_scan": completed_live if pending_collect_ids else None,
                "requested_items": requested_ids,
                "covered_items": covered_fresh_ids + pending_collect_ids,
                "missing_items": [],
                "item_coverage": item_coverage,
                "reason": "Requested books are already covered by authenticated evidence; capture current bags and collect instead of rescanning.",
                "checks": ["Capture current bags, save addon state, run ./wowq collect, and request next-task."],
            }
        if pending_collect_ids or (collected_at is not None and latest_pass_finished_at > collected_at):
            return {
                "schema": SCHEMA,
                "enabled": True,
                "handled": True,
                "as_of": now,
                "task_kind": task_kind,
                "status": "scan_completed_collect_state",
                "action": "collect_and_recheck",
                "duplicate_suppressed": True,
                "completed_scan": completed_live if pending_collect_ids else None,
                "requested_items": requested_ids,
                "covered_items": covered_fresh_ids + pending_collect_ids,
                "missing_items": [],
                "item_coverage": item_coverage,
                "command_argv": ["./wowq", "collect"],
                "reason": "Authenticated completed scan matches all requested items; save/collect state instead of sending a duplicate /wqscan.",
                "checks": ["Save addon state once, run ./wowq collect, then request next-task."],
            }
        any_newer_than_report = any(
            (normalized_books.get(item_id) or {}).get("ts", 0) > (report_ts or 0)
            for item_id in requested_ids
        )
        if scan_purpose == "funded_claim":
            next_argv = ["./wowq", "next-decision", "--station", str(station)]
        elif any_newer_than_report and report_ts is not None:
            next_argv = ["./wowq", "report", "--receipt", "--station", str(station)]
        else:
            next_argv = ["./wowq", "next-task", "--station", str(station)]
        return {
            "schema": SCHEMA,
            "enabled": True,
            "handled": True,
            "as_of": now,
            "task_kind": task_kind,
            "status": "quotes_already_fresh",
            "action": "reprice_or_recheck",
            "duplicate_suppressed": True,
            "requested_items": requested_ids,
            "covered_items": covered_fresh_ids,
            "missing_items": [],
            "item_coverage": item_coverage,
            "command_argv": next_argv,
            "reason": "All requested items already have fresh complete independent quotes; suppressing duplicate /wqscan.",
            "checks": ["Proceed directly to reprice/next-task without issuing another /wqscan."],
        }

    # Only failed-cooldown items remain -> wait until cooldown expires instead of spamming /wqscan.
    if not needed_rows and cooldown_ids:
        cooldown_until = min(failed_cooldown_map[item_id] for item_id in cooldown_ids)
        return {
            "schema": SCHEMA,
            "enabled": True,
            "handled": True,
            "as_of": now,
            "task_kind": task_kind,
            "status": "scan_failed_cooldown",
            "action": "wait_recheck",
            "duplicate_suppressed": True,
            "recheck_at": cooldown_until,
            "wait_seconds": max(1, cooldown_until - now),
            "requested_items": requested_ids,
            "covered_items": covered_fresh_ids + pending_collect_ids,
            "cooldown_items": cooldown_ids,
            "missing_items": [],
            "item_coverage": item_coverage,
            "reason": "Remaining requested items failed in a recent authenticated scan and are inside the 60s retry cooldown.",
            "checks": [
                f"Wait until {cooldown_until} before retrying failed items; do not spam duplicate /wqscan commands.",
            ],
        }

    # Station readiness checks for actually issuing a /wqscan pass.
    if station not in STATIONS or station == "unknown":
        return {
            "schema": SCHEMA,
            "enabled": True,
            "handled": True,
            "as_of": now,
            "task_kind": task_kind,
            "status": "station_unverified",
            "action": "exception",
            "requested_items": requested_ids,
            "missing_items": [row["item"] for row in needed_rows],
            "item_coverage": item_coverage,
            "reason": "Current station is unknown; verify Auction House position before issuing /wqscan.",
            "checks": ["Verify station location before attempting any Auction House scan."],
        }

    if station != "auction_house":
        nav_argv = task.get("navigate_argv")
        if isinstance(nav_argv, list) and all(isinstance(x, str) for x in nav_argv) and nav_argv:
            return {
                "schema": SCHEMA,
                "enabled": True,
                "handled": True,
                "as_of": now,
                "task_kind": task_kind,
                "status": "needs_station_travel",
                "action": "navigate_first",
                "navigate_argv": list(nav_argv),
                "requested_items": requested_ids,
                "missing_items": [row["item"] for row in needed_rows],
                "item_coverage": item_coverage,
                "reason": f"Character is at {station}; travel to Auction House using the scheduler's navigate_argv first.",
                "checks": ["Complete verified navigation to auction_house before opening AH or running /wqscan."],
            }
        return {
            "schema": SCHEMA,
            "enabled": True,
            "handled": True,
            "as_of": now,
            "task_kind": task_kind,
            "status": "station_mismatch_no_route",
            "action": "exception",
            "requested_items": requested_ids,
            "missing_items": [row["item"] for row in needed_rows],
            "item_coverage": item_coverage,
            "reason": f"Task requires auction_house from {station} but no navigate_argv was provided.",
            "checks": ["Escalate via the existing exception path; do not invent a navigation route."],
        }

    if rstate.get("auction_house_open") is False:
        return {
            "schema": SCHEMA,
            "enabled": True,
            "handled": True,
            "as_of": now,
            "task_kind": task_kind,
            "status": "auction_house_closed",
            "action": "open_auction_house",
            "requested_items": requested_ids,
            "missing_items": [row["item"] for row in needed_rows],
            "item_coverage": item_coverage,
            "reason": "Character is at auction_house but the Auction House window is not open yet.",
            "checks": ["Open the Auction House panel first, then execute the grouped /wqscan pass."],
        }

    # Build short grouped /wqscan passes for ONLY the remaining uncovered requested items.
    passes = _group_scan_passes(needed_rows, max_items_per_pass=effective_pass_limit)
    first_pass = passes[0]
    partial_resume = bool(covered_fresh_ids or pending_collect_ids or cooldown_ids or stopped_early_scan)
    ticket_keys = list(task.get("ticket_keys") or [])
    capture_bags_before_save = capture_bags_required or (
        task_kind == "refresh_books" and scan_purpose is None and bool(ticket_keys)
    )
    checks = [
        f"With the Auction House open, run {first_pass['game_command']} once and wait for completion.",
    ]
    if capture_bags_before_save:
        checks.append(f"Run {BAG_CAPTURE_COMMAND} after the scan and before saving.")
    checks.append("Save addon state once, run ./wowq collect, then request the next task.")
    if len(passes) > 1:
        checks.append(
            f"Retain short grouped passes ({len(passes)} passes of <= {effective_pass_limit} items); "
            "collect after pass 1 before deciding whether pass 2 is still needed."
        )

    return {
        "schema": SCHEMA,
        "enabled": True,
        "handled": True,
        "as_of": now,
        "task_kind": task_kind,
        "scan_purpose": scan_purpose,
        "status": "ready_to_scan_remaining" if partial_resume else "ready_to_scan",
        "action": "run_scan_pass",
        "duplicate_suppressed": False,
        "capture_bags": capture_bags_before_save,
        **({"bag_capture_game_command": BAG_CAPTURE_COMMAND} if capture_bags_before_save else {}),
        "ticket_keys": ticket_keys,
        "requested_items": requested_ids,
        "covered_items": covered_fresh_ids + pending_collect_ids,
        "cooldown_items": cooldown_ids,
        "missing_items": [row["item"] for row in needed_rows],
        "next_game_command": first_pass["game_command"],
        "pass_count": len(passes),
        "max_items_per_pass": effective_pass_limit,
        "passes": passes,
        "item_coverage": item_coverage,
        "reason": (
            f"Run short grouped scan pass 1/{len(passes)} for {len(first_pass['items'])} uncovered item(s)"
            + (" (skipping already-fresh/cooldown items)." if partial_resume else ".")
        ),
        "checks": checks,
    }


def plan_quote_pass_from_db(
    db: sqlite3.Connection,
    cfg: Mapping[str, Any],
    decision: Mapping[str, Any],
    *,
    runtime_state: Mapping[str, Any] | None = None,
    owner_handoff: Mapping[str, Any] | None = None,
    now: int | None = None,
    max_items_per_pass: int | None = None,
    enabled: bool = True,
) -> dict[str, Any]:
    """Read-only DB convenience wrapper extracting only exact requested items."""
    as_of = now if type(now) is int and now > 0 else (
        decision.get("as_of") if isinstance(decision, Mapping) and type(decision.get("as_of")) is int else int(time.time())
    )
    if not enabled:
        return plan_quote_pass(decision, now=as_of, enabled=False)

    max_age = int(cfg.get("max_depth_age_minutes", 15) * 60)
    capture = saved(db, "capture")
    house = cfg.get("house")
    task = selected_quote_task(decision) if isinstance(decision, Mapping) else {}
    query_items: set[int] = set()
    if isinstance(task, Mapping):
        for field in ("items", "watch_items"):
            for entry in task.get(field) or ():
                if isinstance(entry, Mapping) and type(entry.get("item")) is int and entry["item"] > 0:
                    query_items.add(entry["item"])

    books: dict[int, dict[str, Any]] = {}
    cursor = db.cursor()
    cursor.row_factory = sqlite3.Row
    for item_id in sorted(query_items):
        book = depth_book(cursor, cfg, item_id, as_of)
        if book is not None and type(book.get("ts")) is int:
            books[item_id] = {"item": item_id, "ts": book["ts"], "complete": True, "house": house}

    cutoff = as_of - IDLE_BOOK_RESCAN_SECONDS
    recent_scans: list[dict[str, Any]] = []
    try:
        rows = db.execute(
            """SELECT json_extract(payload, '$.depthScan') FROM personal_history
                WHERE source='capture' AND observed_at>? AND observed_at<=?""",
            (cutoff, as_of),
        ).fetchall()
        for (raw_scan,) in rows:
            if raw_scan:
                parsed = json.loads(raw_scan)
                if isinstance(parsed, dict):
                    recent_scans.append(parsed)
    except sqlite3.OperationalError:
        pass

    result = plan_quote_pass(
        decision,
        capture=capture,
        books=books,
        recent_scans=recent_scans,
        runtime_state=runtime_state,
        owner_handoff=owner_handoff,
        now=as_of,
        max_depth_age_seconds=max_age,
        max_items_per_pass=max_items_per_pass,
        enabled=True,
    )
    if (cfg.get("executor_live_quote_enabled") and cfg.get("executor_live_bags_enabled")
            and result.get("action") == "collect_and_recheck" and not result.get("completed_scan")):
        # A partial or interrupted scan has no complete wire packet. Plan
        # from materialized books and let the scheduler request the missing ones.
        state = {**(runtime_state or {}), "completed_scan": None}
        result = plan_quote_pass(
            decision, capture={**capture, "depthScan": None}, books=books,
            runtime_state=state, owner_handoff=owner_handoff, now=as_of,
            max_depth_age_seconds=max_age, max_items_per_pass=max_items_per_pass, enabled=True,
        )

    explicit_bag_capture = bool(task.get("capture_bags") or any(
        "Capture complete current bags" in str(check) for check in task.get("checks") or ()
    ))
    needs_live_bags = explicit_bag_capture or result.get("capture_bags") or (
        (decision.get("account") or {}).get("bags_status") != "VERIFIED"
    )
    if cfg.get("executor_live_quote_enabled"):
        live_bags = cfg.get("executor_live_bags_enabled")
        action = result.get("action")
        if action == "navigate_first":
            result["on_completed_arrival_argv"] = ["./wowq", "next-decision", "--station", "auction_house"]
            result["checks"].append(
                "After verified arrival, run on_completed_arrival_argv for the current scan and its live collection command."
            )
            result["capture_transport"] = "passive_character_feed"
            return result
        if action == "run_scan_pass":
            after, items = as_of, result["passes"][0]["items"]
        elif action == "wait_for_scan":
            after, items = result.get("scan_started_at"), result.get("in_flight_items")
        else:
            scan = result.get("completed_scan") or {}
            after, items = scan.get("started_at"), scan.get("items")
        if after and items and (live_bags or not needs_live_bags):
            argv = ["./wowq", "collect", "--receipt", "--station", "auction_house", "--live-scan-after", str(after)]
            for item in items:
                argv.extend(["--scan-item", str(item)])
            if needs_live_bags:
                argv.extend(["--live-bags-after", str(as_of)])
            result["after_completed_scan_argv"] = argv
            result["capture_transport"] = "passive_character_feed"
            result["collects_live_bags"] = bool(needs_live_bags)
            result["capture_bags"] = False
            result.pop("bag_capture_game_command", None)
            observation = "books and bags" if needs_live_bags else "books"
            check = f"After the complete scan, run after_completed_scan_argv to collect the live {observation}."
            if action in ("collect_and_recheck", "capture_bags_and_collect"):
                result["command_argv"] = argv
                result["checks"] = [f"Run command_argv to collect the live {observation} and recheck."]
                result["reason"] = "Collect the authenticated completed live scan and recheck."
            elif action == "wait_for_scan":
                result["checks"] = [check]
            else:
                result["checks"] = [result["checks"][0], check]
        elif live_bags and action == "capture_bags_and_collect":
            result["command_argv"] = [
                "./wowq", "collect", "--receipt", "--station", str(decision["station"]),
                "--live-bags-after", str(as_of),
            ]
            result["capture_transport"] = "passive_character_feed"
            result["checks"] = ["Run command_argv for complete live bags and recheck."]

    return result


def _read_json(path: Path) -> Any:
    return strict_json_loads(path.read_text(encoding="utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="wowq quote-pass",
        description="Deterministic concise plan/status for standard scan and reprice tasks.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--enable-quote-pass",
        action="store_true",
        default=False,
        help="Enable the deterministic quote/reprice pass (default: off / no-op).",
    )
    mode.add_argument(
        "--disable-quote-pass",
        action="store_true",
        default=False,
        help="Explicitly disable the quote/reprice pass (no-op).",
    )
    parser.add_argument("--decision", type=Path, required=True, help="JSON output from wowq next-task")
    parser.add_argument("--capture", type=Path, help="JSON capture object (e.g. saved capture payload)")
    parser.add_argument("--books", type=Path, help="JSON map of item_id -> book observation")
    parser.add_argument("--runtime-state", type=Path, help="JSON executor runtime/safe-queue state")
    parser.add_argument("--handoff-queue", type=Path, help="JSON manual-queue.json or handoff status")
    parser.add_argument("--db", type=Path, help="Optional read-only SQLite database path")
    parser.add_argument("--config", type=Path, help="Optional config.json path (used with --db)")
    parser.add_argument("--now", type=int, help="Override Unix timestamp for offline replay")
    parser.add_argument("--max-depth-age-seconds", type=int, default=DEFAULT_MAX_DEPTH_AGE_SECONDS)
    parser.add_argument("--max-items-per-pass", type=int)
    args = parser.parse_args(argv)

    enabled = bool(args.enable_quote_pass and not args.disable_quote_pass)
    try:
        decision = _read_json(args.decision)
        runtime_state = _read_json(args.runtime_state) if args.runtime_state else None
        owner_handoff = _read_json(args.handoff_queue) if args.handoff_queue else None
        if args.db is not None:
            cfg = load_config(str(args.config) if args.config else None)
            uri = args.db.expanduser().resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as db:
                db.row_factory = sqlite3.Row
                result = plan_quote_pass_from_db(
                    db,
                    cfg,
                    decision,
                    runtime_state=runtime_state,
                    owner_handoff=owner_handoff,
                    now=args.now,
                    max_items_per_pass=args.max_items_per_pass,
                    enabled=enabled,
                )
        else:
            capture = _read_json(args.capture) if args.capture else None
            books = _read_json(args.books) if args.books else None
            result = plan_quote_pass(
                decision,
                capture=capture,
                books=books,
                runtime_state=runtime_state,
                owner_handoff=owner_handoff,
                now=args.now,
                max_depth_age_seconds=args.max_depth_age_seconds,
                max_items_per_pass=args.max_items_per_pass,
                enabled=enabled,
            )
    except (OSError, ValueError, sqlite3.Error, DuplicateJSONKeyError) as exc:
        print(json.dumps({"schema": SCHEMA, "error": str(exc)}, separators=(",", ":")))
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
