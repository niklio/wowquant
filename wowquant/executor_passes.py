"""Independently toggleable adapter for deterministic route and quote passes.

Both passes default to OFF (backwards-compatible no-op) so callers can wire
this adapter into the executor loop and enable or disable each pass
independently via Python flags or CLI options.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Mapping, Sequence

from navigation.route_recovery import (
    MAX_AUTO_RETRIES_CEILING,
    recommend_route_recovery,
)
from .quote_pass import (
    DEFAULT_MAX_DEPTH_AGE_SECONDS,
    HANDOFF_TASK_KINDS,
    plan_quote_pass,
    plan_quote_pass_from_db,
)
from .store import config as load_config
from .strict_json import DuplicateJSONKeyError, strict_json_loads


SCHEMA = "wowquant.executor_pass_decision.v1"
ROUTE_BLOCKING_NEXT_STEPS = frozenset({
    "wait_in_flight",
    "refresh_focus_or_telemetry",
    "retry_same_route",
    "exception_path",
})


@dataclass(frozen=True)
class PassFlags:
    route_pass_enabled: bool = False
    quote_pass_enabled: bool = False
    max_route_retries: int | None = None
    max_quote_items_per_pass: int | None = None
    max_depth_age_seconds: int = DEFAULT_MAX_DEPTH_AGE_SECONDS


def _bounded_retry_context(
    retry_context: Mapping[str, Any] | None,
    max_route_retries: int | None,
) -> Mapping[str, Any] | None:
    if retry_context is None or max_route_retries is None:
        return retry_context
    if not isinstance(retry_context, Mapping):
        return retry_context
    updated = dict(retry_context)
    existing = updated.get("max_retries")
    if type(existing) is int and existing >= 1:
        updated["max_retries"] = min(existing, max_route_retries, MAX_AUTO_RETRIES_CEILING)
    elif max_route_retries <= 0:
        updated["allow_auto_retry"] = False
    return updated


def _evaluate_route(
    route_evidence: Mapping[str, Any] | None,
    *,
    flags: PassFlags,
    now_epoch_ms: int | None,
) -> dict[str, Any] | None:
    if not flags.route_pass_enabled or route_evidence is None:
        return None
    retry_ctx = _bounded_retry_context(
        route_evidence.get("retry_context"),
        flags.max_route_retries,
    )
    return recommend_route_recovery(
        events=route_evidence.get("events"),
        handoff_dir=route_evidence.get("handoff_dir"),
        handoff_receipts=route_evidence.get("handoff_receipts"),
        actuator_status=route_evidence.get("actuator_status"),
        telemetry_jsonl=route_evidence.get("telemetry_jsonl"),
        pose=route_evidence.get("pose"),
        cached_leg=route_evidence.get("cached_leg"),
        binary=route_evidence.get("binary"),
        runner_state=route_evidence.get("runner_state"),
        retry_context=retry_ctx,
        now_epoch_ms=(
            route_evidence.get("now_epoch_ms")
            if now_epoch_ms is None
            else now_epoch_ms
        ),
        enabled=True,
    )


def _evaluate_quote(
    decision: Mapping[str, Any] | None,
    quote_evidence: Mapping[str, Any] | None,
    *,
    flags: PassFlags,
    now: int | None,
) -> dict[str, Any] | None:
    if not flags.quote_pass_enabled or decision is None:
        return None
    qev = quote_evidence if isinstance(quote_evidence, Mapping) else {}
    effective_now = qev.get("now") if now is None else now
    if qev.get("db") is not None and qev.get("cfg") is not None:
        return plan_quote_pass_from_db(
            qev["db"],
            qev["cfg"],
            decision,
            runtime_state=qev.get("runtime_state"),
            owner_handoff=qev.get("owner_handoff"),
            now=effective_now,
            max_items_per_pass=flags.max_quote_items_per_pass,
            enabled=True,
        )
    return plan_quote_pass(
        decision,
        capture=qev.get("capture"),
        books=qev.get("books"),
        recent_scans=qev.get("recent_scans"),
        runtime_state=qev.get("runtime_state"),
        owner_handoff=qev.get("owner_handoff"),
        now=effective_now,
        max_depth_age_seconds=flags.max_depth_age_seconds,
        max_items_per_pass=flags.max_quote_items_per_pass,
        enabled=True,
    )


def resolve_routine_decision(
    decision: Mapping[str, Any] | None = None,
    *,
    flags: PassFlags = PassFlags(),
    route_evidence: Mapping[str, Any] | None = None,
    quote_evidence: Mapping[str, Any] | None = None,
    now: int | None = None,
    now_epoch_ms: int | None = None,
) -> dict[str, Any]:
    """Return one compact structured executor decision honoring safety precedence.

    Defaults to a backwards-compatible no-op when both passes are disabled.
    """
    enabled_map = {
        "route": bool(flags.route_pass_enabled),
        "quote": bool(flags.quote_pass_enabled),
    }
    if not flags.route_pass_enabled and not flags.quote_pass_enabled:
        return {
            "schema": SCHEMA,
            "mode": "disabled",
            "handled": False,
            "source": "none",
            "action": "pass_through",
            "passes_enabled": enabled_map,
            "reason": "Both deterministic executor passes are disabled (no-op default).",
        }

    route_rec = _evaluate_route(route_evidence, flags=flags, now_epoch_ms=now_epoch_ms)
    quote_rec = _evaluate_quote(decision, quote_evidence, flags=flags, now=now)

    # 1. Safety-critical route outcomes (in-flight, focus/telemetry, bounded retry, exception) take precedence.
    if route_rec is not None and route_rec.get("next_step") in ROUTE_BLOCKING_NEXT_STEPS:
        return {
            "schema": SCHEMA,
            "mode": "active",
            "handled": True,
            "source": "route_pass",
            "action": route_rec["next_step"],
            "outcome": route_rec["outcome"],
            "passes_enabled": enabled_map,
            "reason": route_rec["reason"],
            "checks": route_rec.get("checks", []),
            "route_recommendation": route_rec,
            **({"quote_pass": quote_rec} if quote_rec is not None else {}),
        }

    # 2. Preserve owner handoff preflight/dashboard strictly.
    task_kind = (
        decision.get("task", {}).get("kind")
        if isinstance(decision, Mapping) and isinstance(decision.get("task"), Mapping)
        else None
    )
    if (quote_rec is not None and quote_rec.get("status") == "handoff_preserved") or (
        task_kind in HANDOFF_TASK_KINDS
    ):
        return {
            "schema": SCHEMA,
            "mode": "active",
            "handled": False,
            "source": "handoff",
            "action": "preserve_handoff",
            "outcome": "handoff_preserved",
            "task_kind": task_kind,
            "passes_enabled": enabled_map,
            "reason": (
                quote_rec["reason"]
                if quote_rec is not None
                else f"Owner handoff task ({task_kind}) preserved without override."
            ),
            **({"route_recommendation": route_rec} if route_rec is not None else {}),
            **({"quote_pass": quote_rec} if quote_rec is not None else {}),
        }

    # 3. Standard scan/reprice deterministic plan/status.
    if quote_rec is not None and quote_rec.get("handled") is True:
        return {
            "schema": SCHEMA,
            "mode": "active",
            "handled": True,
            "source": "quote_pass",
            "action": quote_rec["action"],
            "outcome": quote_rec["status"],
            "task_kind": quote_rec.get("task_kind"),
            "passes_enabled": enabled_map,
            "reason": quote_rec["reason"],
            "checks": quote_rec.get("checks", []),
            "quote_pass": quote_rec,
            **({"route_recommendation": route_rec} if route_rec is not None else {}),
        }

    # 4. Verified destination arrival when no quote pass handled the task.
    if route_rec is not None and route_rec.get("next_step") == "proceed_at_destination":
        return {
            "schema": SCHEMA,
            "mode": "active",
            "handled": True,
            "source": "route_pass",
            "action": "proceed_at_destination",
            "outcome": route_rec["outcome"],
            "passes_enabled": enabled_map,
            "reason": route_rec["reason"],
            "checks": route_rec.get("checks", []),
            "route_recommendation": route_rec,
            **({"quote_pass": quote_rec} if quote_rec is not None else {}),
        }

    # 5. Routine pass-through for non-scan/reprice tasks (craft/checkout/mail/etc.).
    return {
        "schema": SCHEMA,
        "mode": "active",
        "handled": False,
        "source": "scheduler",
        "action": "pass_through",
        "outcome": "pass_through",
        "task_kind": task_kind,
        "passes_enabled": enabled_map,
        "reason": "No enabled pass claimed this task; follow the existing scheduler decision unchanged.",
        **({"route_recommendation": route_rec} if route_rec is not None else {}),
        **({"quote_pass": quote_rec} if quote_rec is not None else {}),
    }


def attach_executor_passes(
    decision: Mapping[str, Any],
    *,
    flags: PassFlags = PassFlags(),
    route_evidence: Mapping[str, Any] | None = None,
    quote_evidence: Mapping[str, Any] | None = None,
    now: int | None = None,
    now_epoch_ms: int | None = None,
) -> dict[str, Any]:
    """Attach optional additive pass results to a scheduler decision without mutating it.

    When both passes are disabled (default), returns an exact shallow copy of
    ``decision`` with no extra keys.
    """
    output = dict(decision)
    if not flags.route_pass_enabled and not flags.quote_pass_enabled:
        return output
    resolved = resolve_routine_decision(
        decision,
        flags=flags,
        route_evidence=route_evidence,
        quote_evidence=quote_evidence,
        now=now,
        now_epoch_ms=now_epoch_ms,
    )
    if "route_recommendation" in resolved:
        output["route_recommendation"] = resolved["route_recommendation"]
    if "quote_pass" in resolved:
        output["quote_pass"] = resolved["quote_pass"]
    output["routine_decision"] = {
        key: value
        for key, value in resolved.items()
        if key not in ("route_recommendation", "quote_pass")
    }
    return output


def _read_optional_json(path: Path | None) -> Any:
    if path is None:
        return None
    return strict_json_loads(path.read_text(encoding="utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="wowq executor-passes",
        description="Toggleable deterministic route-recovery and scan/reprice adapter.",
    )
    route_group = parser.add_mutually_exclusive_group()
    route_group.add_argument(
        "--enable-route-pass",
        action="store_true",
        default=False,
        help="Enable the read-side route recommendation pass (default: off).",
    )
    route_group.add_argument(
        "--disable-route-pass",
        action="store_true",
        default=False,
        help="Explicitly disable the route recommendation pass.",
    )
    quote_group = parser.add_mutually_exclusive_group()
    quote_group.add_argument(
        "--enable-quote-pass",
        action="store_true",
        default=False,
        help="Enable the deterministic scan/reprice pass (default: off).",
    )
    quote_group.add_argument(
        "--disable-quote-pass",
        action="store_true",
        default=False,
        help="Explicitly disable the scan/reprice pass.",
    )
    parser.add_argument(
        "--mode",
        choices=("routine", "attach"),
        default="routine",
        help="Emit compact routine decision or attach pass fields to --decision.",
    )
    parser.add_argument("--decision", type=Path, help="JSON file containing wowq next-task output")
    parser.add_argument("--route-events", type=Path, help="JSONL file of signed native runner events")
    parser.add_argument("--handoff-dir", type=Path, help="Private station handoff directory")
    parser.add_argument("--actuator-status", type=Path, help="Trusted actuator status JSON file")
    parser.add_argument("--telemetry", type=Path, help="JSONL stationary Q20 telemetry observations")
    parser.add_argument("--runner-state", type=Path, help="JSON runner in-flight/exit/lock state")
    parser.add_argument("--retry-context", type=Path, help="JSON route provenance and retry budget")
    parser.add_argument("--max-route-retries", type=int, help="Optional upper bound on auto retries")
    parser.add_argument("--capture", type=Path, help="JSON capture payload (WowQuantDB)")
    parser.add_argument("--books", type=Path, help="JSON map of item_id -> book observation")
    parser.add_argument("--runtime-state", type=Path, help="JSON executor queue/scan runtime state")
    parser.add_argument("--handoff-queue", type=Path, help="JSON manual-queue.json or handoff status")
    parser.add_argument("--db", type=Path, help="Optional read-only SQLite database path")
    parser.add_argument("--config", type=Path, help="Optional config.json path (used with --db)")
    parser.add_argument("--max-depth-age-seconds", type=int, default=DEFAULT_MAX_DEPTH_AGE_SECONDS)
    parser.add_argument("--max-quote-items-per-pass", type=int)
    parser.add_argument("--now", type=int, help="Override Unix timestamp in seconds")
    parser.add_argument("--now-epoch-ms", type=int, help="Override Unix timestamp in milliseconds")
    parser.add_argument("--compact", action="store_true", help="Emit single-line compact JSON")
    args = parser.parse_args(argv)

    flags = PassFlags(
        route_pass_enabled=bool(args.enable_route_pass and not args.disable_route_pass),
        quote_pass_enabled=bool(args.enable_quote_pass and not args.disable_quote_pass),
        max_route_retries=args.max_route_retries,
        max_quote_items_per_pass=args.max_quote_items_per_pass,
        max_depth_age_seconds=args.max_depth_age_seconds,
    )

    try:
        decision = _read_optional_json(args.decision)
        if args.mode == "attach" and decision is None:
            raise ValueError("--mode attach requires --decision")

        route_evidence: dict[str, Any] | None = None
        if any(
            value is not None
            for value in (
                args.route_events,
                args.handoff_dir,
                args.actuator_status,
                args.telemetry,
                args.runner_state,
                args.retry_context,
            )
        ):
            route_evidence = {
                "events": args.route_events.read_text(encoding="utf-8") if args.route_events else None,
                "handoff_dir": args.handoff_dir,
                "actuator_status": _read_optional_json(args.actuator_status),
                "telemetry_jsonl": args.telemetry.read_text(encoding="utf-8") if args.telemetry else None,
                "runner_state": _read_optional_json(args.runner_state),
                "retry_context": _read_optional_json(args.retry_context),
            }

        quote_evidence: dict[str, Any] = {
            "capture": _read_optional_json(args.capture),
            "books": _read_optional_json(args.books),
            "runtime_state": _read_optional_json(args.runtime_state),
            "owner_handoff": _read_optional_json(args.handoff_queue),
        }

        def run(q_evidence: Mapping[str, Any]) -> dict[str, Any]:
            if args.mode == "attach":
                assert decision is not None
                return attach_executor_passes(
                    decision,
                    flags=flags,
                    route_evidence=route_evidence,
                    quote_evidence=q_evidence,
                    now=args.now,
                    now_epoch_ms=args.now_epoch_ms,
                )
            return resolve_routine_decision(
                decision,
                flags=flags,
                route_evidence=route_evidence,
                quote_evidence=q_evidence,
                now=args.now,
                now_epoch_ms=args.now_epoch_ms,
            )

        if args.db is not None and flags.quote_pass_enabled:
            cfg = load_config(str(args.config) if args.config else None)
            uri = args.db.expanduser().resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as db:
                db.row_factory = sqlite3.Row
                quote_evidence["db"] = db
                quote_evidence["cfg"] = cfg
                output = run(quote_evidence)
        else:
            output = run(quote_evidence)
    except (OSError, ValueError, sqlite3.Error, DuplicateJSONKeyError) as exc:
        print(json.dumps({"schema": SCHEMA, "error": str(exc)}, separators=(",", ":")))
        return 2

    if args.compact:
        print(json.dumps(output, separators=(",", ":"), sort_keys=True, allow_nan=False))
    else:
        print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
