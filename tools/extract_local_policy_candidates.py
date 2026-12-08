#!/usr/bin/env python3
"""Audit CUA locomotion receipts without copying screenshot bytes."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wowquant.local_policy_corpus import extract_codex_candidates, write_extraction


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", required=True)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--maximum-duration-ms", type=float, default=1_000)
    parser.add_argument("--maximum-frame-age-seconds", type=float, default=120)
    parser.add_argument("--episode-gap-seconds", type=float, default=180)
    parser.add_argument("--include-recovery", action="store_true")
    args = parser.parse_args()
    records, audit = extract_codex_candidates(
        args.session,
        maximum_duration_ms=args.maximum_duration_ms,
        maximum_frame_age_seconds=args.maximum_frame_age_seconds,
        episode_gap_seconds=args.episode_gap_seconds,
        include_recovery=args.include_recovery,
    )
    write_extraction(records, audit, args.candidates, args.audit)
    print(json.dumps(audit, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
