"""CLI entrypoint executing all practical use cases (``python -m use_cases``)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence

from . import USE_CASE_MODULES, run_all_use_cases


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="use_cases",
        description="Run deterministic offline practical use cases for lossless-transcript-auditor.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic PRNG seed (default: 42).",
    )
    parser.add_argument(
        "--case",
        choices=tuple(mod.SLUG for mod in USE_CASE_MODULES),
        default=None,
        help="Run a single practical use case by slug instead of all.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit full structured results as strict ASCII JSON.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.case is not None:
        selected = [m for m in USE_CASE_MODULES if m.SLUG == args.case][0]
        payload = {"use_cases": [selected.run_use_case(seed=args.seed)]}
    else:
        payload = run_all_use_cases(seed=args.seed)

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=True))
    else:
        print("=== Practical Use Cases: lossless-transcript-auditor ===")
        for entry in payload["use_cases"]:
            print(f"\n[{entry['slug']}] {entry['title']}")
            print(f"  Summary: {entry['summary']}")
            metrics = entry["metrics"]
            formatted = ", ".join(f"{k}={v}" for k, v in metrics.items())
            print(f"  Metrics: {formatted}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
