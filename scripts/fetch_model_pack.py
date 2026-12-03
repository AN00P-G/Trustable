#!/usr/bin/env python3
"""CLI wrapper around phishing_agent.src.model_pack.fetch (for CI + local use)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "phishing_agent" / "src"
sys.path.insert(0, str(SRC))

import model_pack  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download + verify + extract a Trustable model pack"
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=SRC,
        help="Extract into this phishing_agent/src-style directory",
    )
    parser.add_argument("--version", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--require",
        action="store_true",
        help="Exit non-zero if model is still missing",
    )
    args = parser.parse_args()
    model_pack.fetch(args.dest, version=args.version, force=args.force)
    if args.require and not model_pack.model_files_ok(args.dest):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
