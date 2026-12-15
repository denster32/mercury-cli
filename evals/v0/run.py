#!/usr/bin/env python3
import os
import sys
from pathlib import Path
from typing import Dict

EVALS_ROOT = Path(__file__).resolve().parents[1]
if str(EVALS_ROOT) not in sys.path:
    sys.path.insert(0, str(EVALS_ROOT))

from common_runner import (
    Case,
    HarnessConfig,
    run_harness,
    v0_bundle_writer,
    v0_console_reporter,
    v0_list_cases,
    v0_selection_metadata,
)


def _cargo_env(_case: Case, output_root: Path) -> Dict[str, str]:
    env = os.environ.copy()
    env.setdefault("CARGO_TARGET_DIR", str(output_root / "_cargo-target"))
    return env


CONFIG = HarnessConfig(
    harness_root=Path(__file__).resolve().parent,
    default_suite="rust-v0.3-seeded",
    default_timeout_seconds=120,
    marker_file="Cargo.toml",
    cli_description="Run Mercury eval harness v0",
    strict_validation=False,
    timeout_flag="--timeout-seconds",
    restrict_stage_choices=False,
    validate_positive_cli_ints=False,
    resolve_output_dir=True,
    fail_on_empty_selection=True,
    catch_selection_value_error=True,
    env_hook=_cargo_env,
    list_cases_hook=v0_list_cases,
    selection_metadata_hook=v0_selection_metadata,
    write_bundle_hook=v0_bundle_writer,
    report_console_hook=v0_console_reporter,
)


def main() -> int:
    return run_harness(CONFIG)


if __name__ == "__main__":
    raise SystemExit(main())
