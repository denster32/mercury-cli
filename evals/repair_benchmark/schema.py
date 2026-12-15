"""Shared schema constants and I/O helpers for the Mercury repair benchmark."""

import json
import re
from pathlib import Path
from typing import Any, Union

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_SCHEMA_VERSION = "mercury-repair-benchmark-v1"
DIFFICULTY_ORDER = ["easy", "medium", "hard", "unknown"]
TIER_ORDER = ["tier0", "tier1", "tier2", "unknown"]
FAILURE_CLASS_TO_TIER = {
    "test_assertion": "tier0",
    "logic_off_by_one": "tier0",
    "clippy_needless_return": "tier0",
    "clippy_identity_op": "tier0",
    "type_mismatch": "tier1",
    "missing_symbol": "tier1",
    "unknown_field": "tier1",
    "parser": "tier2",
    "trait_bound": "tier2",
    "panic_unwrap": "tier2",
}
VERIFIER_CLASS_ORDER = ["cargo_test", "cargo_check", "cargo_clippy", "unknown"]
CANDIDATE_LINEAGE_ORDER = [
    "apply_edit",
    "grounded_next_edit",
    "critique_retry",
    "exploratory_next_edit",
    "mixed",
    "unknown",
]
FAILURE_ATTRIBUTION_ORDER = [
    "baseline_not_reproduced",
    "missing_benchmark_run",
    "fix_failed",
    "rejected_allowlist",
    "patch_generation_failed",
    "candidate_failed_safety",
    "candidate_failed_verifier",
    "final_bundle_verification_failed",
    "no_patch_emitted",
    "accepted_patch_failed_independent_rerun",
    "mercury_verified_but_independent_rerun_failed",
    "runner_error",
]
EXECUTION_DIAGNOSTIC_FIELDS = [
    "generation_failures",
    "safety_failures",
    "candidate_verification_failures",
    "final_bundle_failures",
]
CANDIDATE_LINEAGE_FIELDS = {
    "apply_edit": ("apply_edit_attempts", "apply_edit_accepted_steps"),
    "grounded_next_edit": (
        "grounded_next_edit_attempts",
        "grounded_next_edit_accepted_steps",
    ),
    "critique_retry": ("critique_retry_attempts", "critique_retry_accepted_steps"),
    "exploratory_next_edit": (
        "exploratory_next_edit_attempts",
        "exploratory_next_edit_accepted_steps",
    ),
}
CANDIDATE_ATTEMPT_FIELDS = [fields[0] for fields in CANDIDATE_LINEAGE_FIELDS.values()]
CANDIDATE_ACCEPTED_FIELDS = [fields[1] for fields in CANDIDATE_LINEAGE_FIELDS.values()]
TIER_PATTERN = re.compile(r"tier[\s:_-]*([012])", re.IGNORECASE)


def normalize_text(content: Union[str, bytes, None, object]) -> str:
    if content is None:
        return ""
    if isinstance(content, bytes):
        return content.decode("utf-8", errors="replace")
    if isinstance(content, str):
        return content
    return str(content)


def write_text(path: Path, content: Union[str, bytes, None, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(normalize_text(content), encoding="utf-8")


def write_json(path: Path, payload: Any) -> None:
    write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
