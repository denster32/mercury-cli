#!/usr/bin/env python3
import sys
from pathlib import Path

EVALS_ROOT = Path(__file__).resolve().parents[1]
if str(EVALS_ROOT) not in sys.path:
    sys.path.insert(0, str(EVALS_ROOT))

from common_runner import (
    HarnessConfig,
    run_harness,
    v1_bundle_writer,
    v1_console_reporter,
    v1_list_cases,
    v1_selection_metadata,
)

CONFIG = HarnessConfig(
    harness_root=Path(__file__).resolve().parent,
    default_suite="typescript-v1.0-seeded",
    default_timeout_seconds=60,
    marker_file="package.json",
    cli_description="Run Mercury TypeScript eval harness",
    strict_validation=True,
    timeout_flag="--timeout",
    restrict_stage_choices=True,
    validate_positive_cli_ints=True,
    resolve_output_dir=False,
    fail_on_empty_selection=False,
    catch_selection_value_error=False,
    env_hook=None,
    list_cases_hook=v1_list_cases,
    selection_metadata_hook=v1_selection_metadata,
    write_bundle_hook=v1_bundle_writer,
    report_console_hook=v1_console_reporter,
)


def main() -> int:
    return run_harness(CONFIG)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise
