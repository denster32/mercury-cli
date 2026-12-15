"""Unified subcommand CLI for the Mercury repair benchmark package."""

import argparse
import sys
from typing import Optional

from . import publisher, runner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m evals.repair_benchmark",
        description="Run or publish the Mercury repair benchmark.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="Run the Mercury repair benchmark over a manifest-selected corpus.",
        description="Run the Mercury repair benchmark over a manifest-selected corpus.",
    )
    runner.configure_parser(run_parser)

    publish_parser = subparsers.add_parser(
        "publish",
        help="Render the public Tier 1 Rust repair benchmark surface from aggregate reports.",
        description="Render the public Tier 1 Rust repair benchmark surface from aggregate benchmark reports.",
    )
    publisher.configure_parser(publish_parser)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        try:
            return runner.execute(args)
        except (ValueError, RuntimeError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
    if args.command == "publish":
        try:
            return publisher.execute(args)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
    raise SystemExit(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
