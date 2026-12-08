#!/usr/bin/env python3
"""Validate native MobileCLIP embedding JSONL and compact it into NPZ."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wowquant.local_policy_training import EmbeddingCache, LocalPolicyDataError


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Convert actuator-free native embedding JSONL to the sample-keyed NPZ "
            "consumed by the offline trainer."
        )
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--maximum-records", type=int, default=50_000)
    args = parser.parse_args()
    try:
        cache = EmbeddingCache.from_jsonl(
            args.input, maximum_records=args.maximum_records
        )
        EmbeddingCache.write(args.output, cache.sample_ids, cache.crops)
    except LocalPolicyDataError as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}), file=sys.stderr)
        return 2
    print(
        json.dumps(
            {"status": "ok", "records": len(cache.sample_ids), "output": args.output},
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
