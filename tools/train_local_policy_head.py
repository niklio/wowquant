#!/usr/bin/env python3
"""Train and evaluate the actuator-free MobileCLIP locomotion head."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wowquant.local_policy_training import LocalPolicyDataError, run_training


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Train a 32-unit MobileCLIP locomotion head with chronological, "
            "whole-episode validation. No capture or game input is performed."
        )
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--output-head", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--identifier", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--confidence-threshold", type=float, default=0.55)
    parser.add_argument(
        "--allow-insufficient-data",
        action="store_true",
        help=(
            "Allow a non-deployable plumbing artifact after non-fatal gates fail. "
            "Every action must still occur in the training split."
        ),
    )
    args = parser.parse_args()
    try:
        report = run_training(
            args.manifest,
            args.embeddings,
            args.output_head,
            args.report,
            identifier=args.identifier,
            allow_insufficient_data=args.allow_insufficient_data,
            confidence_threshold=args.confidence_threshold,
            epochs=args.epochs,
            seed=args.seed,
        )
    except LocalPolicyDataError as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}), file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "status": report["status"],
                "deployment_eligible": report["deployment_eligible"],
                "head_exported": report["head_exported"],
                "report": args.report,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
