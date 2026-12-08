#!/usr/bin/env python3
"""Replay game screenshots through the actuator-free 10 Hz locomotion loop."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wowquant.locomotion_hotpath import (
    CapturedFrame,
    LOCOMOTION_ACTIONS,
    ModelChoice,
    OpenAIHotPathDecisionModel,
    ShadowLocomotionLoop,
)
from wowquant.openai_decisions import (
    OpenAIDecisionsTransport,
    PersistentDecisionsPoster,
    load_decisions_api_key,
)


class ReplayFrames:
    def __init__(self, paths: list[Path]):
        if not paths:
            raise ValueError("at least one replay frame is required")
        self._jpegs = [path.read_bytes() for path in paths]
        if any(not value for value in self._jpegs):
            raise ValueError("replay frames must not be empty")
        self.schedule_jitter_ms: list[float] = []

    def capture(self, sequence: int, scheduled_at: float) -> CapturedFrame:
        captured_at = time.monotonic()
        self.schedule_jitter_ms.append((captured_at - scheduled_at) * 1000.0)
        return CapturedFrame.from_jpeg(
            sequence=sequence,
            captured_at=captured_at,
            jpeg=self._jpegs[sequence % len(self._jpegs)],
        )


class FixedDelayModel:
    def __init__(self, delay_ms: float, action: str):
        self.delay_seconds = delay_ms / 1000.0
        self.action = action

    def decide(self, frame, *, goal, allowed_actions, previous_action):
        time.sleep(self.delay_seconds)
        return ModelChoice(self.action, 1.0)


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * fraction)]


def _frame_paths(values: list[str]) -> list[Path]:
    paths: list[Path] = []
    for value in values:
        path = Path(value).expanduser()
        if path.is_dir():
            paths.extend(sorted(path.glob("*.jpg")))
            paths.extend(sorted(path.glob("*.jpeg")))
        elif path.is_file():
            paths.append(path)
        else:
            raise ValueError(f"replay path does not exist: {path}")
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Replay screenshots at 10 Hz and emit only JSON shadow records; "
            "this program has no actuator or key mapping."
        )
    )
    parser.add_argument("frames", nargs="+", help="JPEG files or directories")
    parser.add_argument("--goal", required=True)
    parser.add_argument("--ticks", type=int, default=50)
    parser.add_argument("--max-in-flight", type=int, default=3)
    parser.add_argument("--provider", choices=("mock", "openai"), default="mock")
    parser.add_argument("--mock-delay-ms", type=float, default=20.0)
    parser.add_argument("--mock-action", choices=LOCOMOTION_ACTIONS, default="forward")
    parser.add_argument(
        "--allow-billable-openai",
        action="store_true",
        help="required acknowledgement for live endpoint-locked Decisions requests",
    )
    args = parser.parse_args()
    if args.ticks < 1:
        parser.error("--ticks must be positive")
    try:
        source = ReplayFrames(_frame_paths(args.frames))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    poster = None
    if args.provider == "openai":
        if not args.allow_billable_openai:
            parser.error("--provider openai requires --allow-billable-openai")
        # Resolve the dedicated credential once. The endpoint lock and the
        # persistent $100 spend guard remain inside OpenAIDecisionsTransport.
        key = load_decisions_api_key()
        poster = PersistentDecisionsPoster()
        transport = OpenAIDecisionsTransport(
            key_provider=lambda: key,
            post=poster,
            timeout_seconds=5,
        )
        model = OpenAIHotPathDecisionModel(transport)
    else:
        if not 0 <= args.mock_delay_ms <= 10_000:
            parser.error("--mock-delay-ms must be between 0 and 10000")
        model = FixedDelayModel(args.mock_delay_ms, args.mock_action)

    loop = ShadowLocomotionLoop(
        frame_source=source,
        model=model,
        goal=args.goal,
        max_in_flight=args.max_in_flight,
    )
    started_at = time.monotonic()
    try:
        records = loop.run(args.ticks)
    finally:
        loop.close()
        if poster is not None:
            poster.close()
    wall_ms = (time.monotonic() - started_at) * 1000.0
    latencies = [item.latency_ms for item in records if item.latency_ms is not None]
    model_records = [item for item in records if item.model_backed]
    result = {
        "schema_version": 1,
        "mode": "actuator_free_shadow_replay",
        "provider": args.provider,
        "ticks": len(records),
        "target_hz": 10,
        "deadline_ms": 100,
        "wall_ms": round(wall_ms, 3),
        "model_backed_ticks": len(model_records),
        "deadline_pass_rate": round(len(model_records) / len(records), 6),
        "reasons": dict(sorted(Counter(item.reason for item in records).items())),
        "actions": dict(sorted(Counter(item.action for item in records).items())),
        "latency_ms": {
            "p50": round(_percentile(latencies, 0.50), 3) if latencies else None,
            "p95": round(_percentile(latencies, 0.95), 3) if latencies else None,
            "max": round(max(latencies), 3) if latencies else None,
        },
        "schedule_jitter_ms": {
            "p50": round(_percentile(source.schedule_jitter_ms, 0.50), 3),
            "p95": round(_percentile(source.schedule_jitter_ms, 0.95), 3),
            "max": round(max(source.schedule_jitter_ms), 3),
        },
        "actuation_available": False,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if len(model_records) == len(records) else 2


if __name__ == "__main__":
    sys.exit(main())
