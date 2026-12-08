#!/usr/bin/env python3
"""Verify native shadow-policy episodes and merge them for offline training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wowquant.local_policy_episodes import merge_episodes
from wowquant.local_policy_training import LocalPolicyDataError


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Verify finalized ShadowPolicyDataset episodes and emit one chronological, "
            "trainer-ready JSONL with absolute frame paths."
        )
    )
    parser.add_argument(
        "--episode",
        action="append",
        required=True,
        help="Episode directory or its manifest.json; repeat for every episode.",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        summary = merge_episodes(args.episode, args.output)
    except LocalPolicyDataError as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps({"status": "ok", **summary}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
