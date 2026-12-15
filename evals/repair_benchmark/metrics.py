import json
import re
from pathlib import Path
from typing import Any, Optional, Union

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


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path: Path, content: Union[str, bytes, None, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(normalize_text(content), encoding="utf-8")


def write_json(path: Path, payload: Any) -> None:
    write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def numeric_count(value: Any) -> int:
    return int(value) if isinstance(value, (int, float)) else 0


def normalize_difficulty_label(value: Any) -> str:
    if isinstance(value, str) and value in {"easy", "medium", "hard"}:
        return value
    return "unknown"


def normalize_tier_label(value: Any) -> str:
    if isinstance(value, (int, float)) and int(value) in {0, 1, 2}:
        return f"tier{int(value)}"
    if isinstance(value, str):
        lowered = value.strip().lower()
        compact = lowered.replace(" ", "").replace("-", "").replace("_", "")
        if compact in {"tier0", "0"}:
            return "tier0"
        if compact in {"tier1", "1"}:
            return "tier1"
        if compact in {"tier2", "2"}:
            return "tier2"
        match = TIER_PATTERN.search(lowered)
        if match:
            return f"tier{match.group(1)}"
    return "unknown"


def derive_tier(
    case: dict[str, Any],
    suite_id: Optional[str] = None,
    manifest_path: Optional[Union[str, Path]] = None,
) -> str:
    explicit = normalize_tier_label(case.get("tier"))
    if explicit != "unknown":
        return explicit

    for tag in case.get("tags", []):
        normalized = normalize_tier_label(tag)
        if normalized != "unknown":
            return normalized

    failure_class = case.get("failure_class")
    if isinstance(failure_class, str):
        mapped = FAILURE_CLASS_TO_TIER.get(failure_class)
        if mapped is not None:
            return mapped

    for candidate in (
        suite_id,
        str(manifest_path) if manifest_path is not None else None,
        case.get("id"),
        case.get("path"),
        case.get("title"),
    ):
        normalized = normalize_tier_label(candidate)
        if normalized != "unknown":
            return normalized

    return "unknown"


def classify_verifier_command(argv: Any) -> str:
    parts: list[str] = []
    if isinstance(argv, list):
        parts = [part.lower() for part in argv if isinstance(part, str)]
    elif isinstance(argv, str):
        parts = argv.lower().split()

    for index, part in enumerate(parts):
        if part != "cargo" or index + 1 >= len(parts):
            continue
        subcommand = parts[index + 1]
        if subcommand == "test":
            return "cargo_test"
        if subcommand == "check":
            return "cargo_check"
        if subcommand == "clippy":
            return "cargo_clippy"
    return "unknown"


def normalized_execution_diagnostics(source: dict[str, Any]) -> dict[str, int]:
    return {field: numeric_count(source.get(field)) for field in EXECUTION_DIAGNOSTIC_FIELDS}


def normalized_candidate_lineage_counts(source: dict[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for attempt_field in CANDIDATE_ATTEMPT_FIELDS:
        counts[attempt_field] = numeric_count(source.get(attempt_field))
    for accepted_field in CANDIDATE_ACCEPTED_FIELDS:
        counts[accepted_field] = numeric_count(source.get(accepted_field))
    return counts


def candidate_lineage_label(source: dict[str, Any]) -> str:
    lineage_counts = normalized_candidate_lineage_counts(source)
    accepted_sources = [
        label
        for label, (_, accepted_field) in CANDIDATE_LINEAGE_FIELDS.items()
        if lineage_counts[accepted_field] > 0
    ]
    if len(accepted_sources) == 1:
        return accepted_sources[0]
    if len(accepted_sources) > 1:
        return "mixed"

    attempted_sources = [
        label
        for label, (attempt_field, _) in CANDIDATE_LINEAGE_FIELDS.items()
        if lineage_counts[attempt_field] > 0
    ]
    if len(attempted_sources) == 1:
        return attempted_sources[0]
    if len(attempted_sources) > 1:
        return "mixed"
    return "unknown"


def normalized_case_result(result: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(result)
    normalized["accepted_patch_bytes"] = numeric_count(normalized.get("accepted_patch_bytes"))
    normalized["tier"] = normalize_tier_label(normalized.get("tier"))
    verifier_class = normalized.get("verifier_class")
    normalized["verifier_class"] = (
        verifier_class
        if isinstance(verifier_class, str) and verifier_class in VERIFIER_CLASS_ORDER
        else "unknown"
    )
    normalized.update(normalized_execution_diagnostics(normalized))
    normalized.update(normalized_candidate_lineage_counts(normalized))
    normalized["candidate_lineage"] = candidate_lineage_label(normalized)
    return normalized


def compute_execution_diagnostics(results: list[dict[str, Any]]) -> dict[str, int]:
    totals = {field: 0 for field in EXECUTION_DIAGNOSTIC_FIELDS}
    for result in results:
        for field, value in normalized_execution_diagnostics(result).items():
            totals[field] += value
    return totals


def compute_repair_outcome_distribution(results: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for result in results:
        outcome = result.get("outcome")
        label = outcome if isinstance(outcome, str) and outcome else "unknown"
        counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))


def failure_attribution_label(result: dict[str, Any]) -> Optional[str]:
    if result.get("verified_repair"):
        return None

    explicit = result.get("failure_attribution")
    if isinstance(explicit, str) and explicit:
        return explicit

    outcome = result.get("outcome")
    if outcome == "accepted_patch_unverified":
        return "accepted_patch_failed_independent_rerun"
    if outcome == "baseline_not_reproduced":
        return "baseline_not_reproduced"
    if outcome == "false_green":
        return "mercury_verified_but_independent_rerun_failed"
    if outcome == "missing_benchmark_run":
        return "missing_benchmark_run"
    if outcome == "no_patch":
        return "no_patch_emitted"
    if outcome == "runner_error":
        return "runner_error"
    if isinstance(outcome, str) and outcome:
        return outcome
    return "unknown_failure"


def compute_failure_attribution(results: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for result in results:
        label = failure_attribution_label(result)
        if label is None:
            continue
        counts[label] = counts.get(label, 0) + 1

    ordered = [label for label in FAILURE_ATTRIBUTION_ORDER if label in counts]
    extras = sorted(label for label in counts if label not in FAILURE_ATTRIBUTION_ORDER)
    return {label: counts[label] for label in ordered + extras}


def bucket_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    attempted_cases = len(results)
    verified_repairs = sum(1 for result in results if result.get("verified_repair"))
    accepted_patches = sum(1 for result in results if result.get("accepted_patch"))
    false_greens = sum(1 for result in results if result.get("false_green"))
    return {
        "attempted_cases": attempted_cases,
        "verified_repairs": verified_repairs,
        "accepted_patches": accepted_patches,
        "false_greens": false_greens,
        "verified_repair_rate": verified_repairs / attempted_cases if attempted_cases else 0.0,
        "accepted_patch_rate": accepted_patches / attempted_cases if attempted_cases else 0.0,
        "false_green_rate": false_greens / attempted_cases if attempted_cases else 0.0,
        "repair_outcome_distribution": compute_repair_outcome_distribution(results),
    }


def compute_breakdown_by_label(
    results: list[dict[str, Any]],
    label_fn,
    order: list[str],
) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        label = label_fn(result)
        buckets.setdefault(label, []).append(result)

    ordered = [label for label in order if label in buckets]
    extras = sorted(label for label in buckets if label not in order)
    return {label: bucket_metrics(buckets[label]) for label in ordered + extras}


def compute_difficulty_breakdown(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return compute_breakdown_by_label(
        results,
        lambda result: normalize_difficulty_label(result.get("difficulty")),
        DIFFICULTY_ORDER,
    )


def compute_candidate_attempt_breakdown(results: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    breakdown: dict[str, dict[str, int]] = {}
    for label, (attempt_field, accepted_field) in CANDIDATE_LINEAGE_FIELDS.items():
        breakdown[label] = {
            "attempts": sum(numeric_count(result.get(attempt_field)) for result in results),
            "accepted_steps": sum(
                numeric_count(result.get(accepted_field)) for result in results
            ),
        }
    return breakdown


def compute_report_breakdowns(results: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "repair_outcome_distribution": compute_repair_outcome_distribution(results),
        "difficulty_breakdown": compute_difficulty_breakdown(results),
        "tier_breakdown": compute_breakdown_by_label(
            results,
            lambda result: normalize_tier_label(result.get("tier")),
            TIER_ORDER,
        ),
        "verifier_class_breakdown": compute_breakdown_by_label(
            results,
            lambda result: (
                result.get("verifier_class")
                if isinstance(result.get("verifier_class"), str)
                else "unknown"
            ),
            VERIFIER_CLASS_ORDER,
        ),
        "candidate_lineage_breakdown": compute_breakdown_by_label(
            results,
            lambda result: (
                result.get("candidate_lineage")
                if isinstance(result.get("candidate_lineage"), str)
                else "unknown"
            ),
            CANDIDATE_LINEAGE_ORDER,
        ),
        "candidate_attempt_breakdown": compute_candidate_attempt_breakdown(results),
        "failure_attribution": compute_failure_attribution(results),
        "execution_diagnostics": compute_execution_diagnostics(results),
    }
