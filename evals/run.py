#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
EVALS_ROOT = Path(__file__).resolve().parent
RUN_ID_FORMAT = "%Y%m%dT%H%M%SZ"
VALID_FAILURE_STAGES = {"parse", "compile", "test", "lint"}
VALID_DIFFICULTIES = {"easy", "medium", "hard"}
VALID_DEMO_TRACKS = {"docs", "extended", "none"}


@dataclass(frozen=True)
class SuiteConfig:
    name: str
    harness_root: Path
    project_file: str
    default_timeout_seconds: int
    default_provenance_suite: str
    use_shared_cargo_target_dir: bool
    strict_validation: bool

    @property
    def manifest_path(self) -> Path:
        return self.harness_root / "manifest.json"

    @property
    def default_report_dir(self) -> Path:
        return self.harness_root / "reports"


SUITES: Dict[str, SuiteConfig] = {
    "v0": SuiteConfig(
        name="v0",
        harness_root=EVALS_ROOT / "v0",
        project_file="Cargo.toml",
        default_timeout_seconds=120,
        default_provenance_suite="rust-v0.3-seeded",
        use_shared_cargo_target_dir=True,
        strict_validation=False,
    ),
    "v1_typescript": SuiteConfig(
        name="v1_typescript",
        harness_root=EVALS_ROOT / "v1_typescript",
        project_file="package.json",
        default_timeout_seconds=60,
        default_provenance_suite="typescript-v1.0-seeded",
        use_shared_cargo_target_dir=False,
        strict_validation=True,
    ),
}


def _default_provenance(suite: SuiteConfig) -> Dict[str, str]:
    return {
        "origin": "seeded",
        "suite": suite.default_provenance_suite,
        "variant": "seed",
        "generator": "manual-fixture",
    }


@dataclass(frozen=True)
class Case:
    id: str
    title: str
    path: str
    failure_class: str
    failure_stage: str
    verifier_command: List[str]
    expected_exit_codes: List[int]
    expected_patterns: List[str]
    source_files: List[str]
    provenance: Dict[str, Any] = field(default_factory=dict)
    difficulty: str = "medium"
    tags: List[str] = field(default_factory=list)
    timeout_seconds: int = 120
    demo_track: Optional[str] = None


@dataclass(frozen=True)
class Manifest:
    schema_version: str
    suite_id: str
    language: str
    version: int
    artifact_schema_version: str
    supported_modes: List[str]
    cases: List[Case]
    description: str = ""
    default_timeout_seconds: int = 120


def _require_keys(payload: Dict[str, Any], keys: List[str], label: str) -> None:
    missing = [key for key in keys if key not in payload]
    if missing:
        raise ValueError(f"{label} missing required keys: {', '.join(missing)}")


def _require_non_empty_strings(values: List[str], label: str) -> None:
    if not values or any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f"{label} must contain non-empty strings")


def _expected_variant(case_id: str) -> str:
    prefix, marker, suffix = case_id.rpartition("_v")
    if marker and prefix and suffix.isdigit():
        return f"v{suffix}"
    return "seed"


def _normalize_case(case_payload: Dict[str, Any], manifest: Dict[str, Any], suite: SuiteConfig) -> Case:
    _require_keys(
        case_payload,
        [
            "id",
            "title",
            "path",
            "failure_class",
            "failure_stage",
            "verifier_command",
            "expected_exit_codes",
            "expected_patterns",
            "source_files",
        ],
        f"case {case_payload.get('id', '<unknown>')}",
    )
    payload = dict(case_payload)
    payload.setdefault("provenance", _default_provenance(suite))
    payload.setdefault("difficulty", "medium")
    payload.setdefault("tags", [])
    payload.setdefault(
        "timeout_seconds",
        manifest.get("default_timeout_seconds", suite.default_timeout_seconds),
    )
    payload.setdefault("demo_track", None)
    case = Case(**payload)
    _validate_case(case, manifest, suite)
    return case


def _validate_case(case: Case, manifest: Dict[str, Any], suite: SuiteConfig) -> None:
    if case.failure_stage not in VALID_FAILURE_STAGES:
        raise ValueError(f"case {case.id} has unsupported failure_stage: {case.failure_stage}")
    if case.difficulty not in VALID_DIFFICULTIES:
        raise ValueError(f"case {case.id} has unsupported difficulty: {case.difficulty}")
    if case.demo_track is not None and case.demo_track not in VALID_DEMO_TRACKS:
        raise ValueError(f"case {case.id} has unsupported demo_track: {case.demo_track}")
    _require_non_empty_strings(case.verifier_command, f"case {case.id} verifier_command")
    _require_non_empty_strings(case.expected_patterns, f"case {case.id} expected_patterns")
    _require_non_empty_strings(case.source_files, f"case {case.id} source_files")
    if not case.expected_exit_codes or any(code < 0 for code in case.expected_exit_codes):
        raise ValueError(f"case {case.id} expected_exit_codes must contain non-negative integers")
    if case.timeout_seconds <= 0:
        raise ValueError(f"case {case.id} timeout_seconds must be positive")

    if not isinstance(case.provenance, dict):
        raise ValueError(f"case {case.id} provenance must be an object")
    for key in ("origin", "suite", "variant", "generator"):
        value = case.provenance.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"case {case.id} provenance.{key} must be a non-empty string")

    if not case.tags or any(not isinstance(tag, str) or not tag.strip() for tag in case.tags):
        raise ValueError(f"case {case.id} tags must contain non-empty strings")

    case_path = Path(case.path)
    if case_path.is_absolute():
        raise ValueError(f"case {case.id} path must be relative: {case.path}")
    case_dir = suite.harness_root / case_path
    if not case_dir.is_dir():
        raise ValueError(f"case {case.id} path does not exist: {case.path}")
    if not (case_dir / suite.project_file).is_file():
        raise ValueError(f"case {case.id} is missing {suite.project_file} under {case.path}")
    for source_file in case.source_files:
        source_path = case_dir / source_file
        if not source_path.is_file():
            raise ValueError(f"case {case.id} is missing source file: {source_file}")

    if suite.strict_validation:
        expected_variant = _expected_variant(case.id)
        if case.provenance["suite"] != manifest["suite_id"]:
            raise ValueError(
                f"case {case.id} provenance.suite must match manifest suite_id: {manifest['suite_id']}"
            )
        if case.provenance["variant"] != expected_variant:
            raise ValueError(
                f"case {case.id} provenance.variant must match explicit id suffix contract: {expected_variant}"
            )

        tag_set = set(case.tags)
        required_tags = {
            f"language:{manifest['language']}",
            f"stage:{case.failure_stage}",
            f"failure:{case.failure_class}",
            f"variant:{expected_variant}",
        }
        missing_tags = sorted(required_tags - tag_set)
        if missing_tags:
            raise ValueError(f"case {case.id} is missing required tags: {', '.join(missing_tags)}")

        if expected_variant == "seed":
            if "kind:seed" not in tag_set or "kind:variant" in tag_set:
                raise ValueError(f"case {case.id} seed ids must use kind:seed and omit kind:variant")
        elif "kind:variant" not in tag_set or "kind:seed" in tag_set:
            raise ValueError(f"case {case.id} variant ids must use kind:variant and omit kind:seed")


def _validate_manifest(payload: Dict[str, Any], cases: List[Case], suite: SuiteConfig) -> None:
    supported_modes = payload.get("supported_modes", [])
    if "baseline" not in supported_modes:
        raise ValueError("manifest supported_modes must include baseline")
    if payload.get("default_timeout_seconds", suite.default_timeout_seconds) <= 0:
        raise ValueError("manifest default_timeout_seconds must be positive")
    seen_ids = set()
    duplicates = []
    for case in cases:
        if case.id in seen_ids:
            duplicates.append(case.id)
        seen_ids.add(case.id)
    if duplicates:
        raise ValueError(f"manifest contains duplicate case ids: {', '.join(sorted(duplicates))}")


def _corpus_metadata(cases: List[Case]) -> Dict[str, Any]:
    fixture_paths = Counter(case.path for case in cases)
    return {
        "manifest_case_count": len(cases),
        "unique_fixture_paths": len(fixture_paths),
        "fixture_path_reuse": dict(sorted(fixture_paths.items())),
    }


def load_manifest(suite: SuiteConfig) -> Manifest:
    payload = json.loads(suite.manifest_path.read_text())
    _require_keys(
        payload,
        [
            "schema_version",
            "suite_id",
            "language",
            "version",
            "artifact_schema_version",
            "supported_modes",
            "cases",
        ],
        "manifest",
    )

    payload.setdefault("description", "")
    payload.setdefault("default_timeout_seconds", suite.default_timeout_seconds)
    cases = [_normalize_case(case_payload, payload, suite) for case_payload in payload["cases"]]
    _validate_manifest(payload, cases, suite)
    return Manifest(cases=cases, **{key: payload[key] for key in payload if key != "cases"})


def _select_cases(
    manifest: Manifest,
    case_ids: Optional[List[str]],
    stages: Optional[List[str]],
    failure_classes: Optional[List[str]],
    tags: Optional[List[str]],
    limit: Optional[int],
) -> List[Case]:
    selected = manifest.cases

    if case_ids:
        selected_ids = set(case_ids)
        selected = [case for case in selected if case.id in selected_ids]
        missing = sorted(selected_ids - {case.id for case in selected})
        if missing:
            raise ValueError(f"unknown case ids: {', '.join(missing)}")

    if stages:
        stage_set = set(stages)
        selected = [case for case in selected if case.failure_stage in stage_set]

    if failure_classes:
        class_set = set(failure_classes)
        selected = [case for case in selected if case.failure_class in class_set]

    if tags:
        tag_set = set(tags)
        selected = [case for case in selected if tag_set.intersection(case.tags)]

    if limit is not None:
        selected = selected[:limit]

    return selected


def run_case(
    case: Case,
    suite: SuiteConfig,
    output_dir: Path,
    shared_target_dir: Optional[Path],
    timeout_override: Optional[int],
) -> Dict[str, Any]:
    case_dir = suite.harness_root / case.path
    env = os.environ.copy()
    if shared_target_dir is not None:
        env.setdefault("CARGO_TARGET_DIR", str(shared_target_dir))
    timeout_seconds = timeout_override or case.timeout_seconds

    started = time.perf_counter()
    timed_out = False
    try:
        proc = subprocess.run(
            case.verifier_command,
            cwd=case_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        return_code = proc.returncode
        stdout = proc.stdout
        stderr = proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        return_code = None
        stdout = exc.stdout or ""
        stderr = (exc.stderr or "") + f"\nprocess timed out after {timeout_seconds} seconds\n"

    duration = round(time.perf_counter() - started, 3)
    combined = f"{stdout}\n{stderr}"
    matched_patterns = [pattern for pattern in case.expected_patterns if pattern in combined]
    baseline_ok = (
        not timed_out
        and return_code in case.expected_exit_codes
        and len(matched_patterns) == len(case.expected_patterns)
    )

    case_output_dir = output_dir / "cases" / case.id
    case_output_dir.mkdir(parents=True, exist_ok=True)
    (case_output_dir / "stdout.txt").write_text(stdout)
    (case_output_dir / "stderr.txt").write_text(stderr)

    result = {
        "id": case.id,
        "title": case.title,
        "path": case.path,
        "failure_class": case.failure_class,
        "failure_stage": case.failure_stage,
        "verifier_command": case.verifier_command,
        "expected_exit_codes": case.expected_exit_codes,
        "expected_patterns": case.expected_patterns,
        "source_files": case.source_files,
        "provenance": case.provenance,
        "difficulty": case.difficulty,
        "tags": case.tags,
        "timeout_seconds": timeout_seconds,
        "demo_track": case.demo_track,
        "exit_code": return_code,
        "duration_seconds": duration,
        "matched_patterns": matched_patterns,
        "timed_out": timed_out,
        "baseline_ok": baseline_ok,
    }
    (case_output_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def _selection_metadata(
    selected: List[Case],
    case_ids: Optional[List[str]],
    stages: Optional[List[str]],
    failure_classes: Optional[List[str]],
    tags: Optional[List[str]],
    limit: Optional[int],
) -> Dict[str, Any]:
    fixture_paths = Counter(case.path for case in selected)
    return {
        "requested_case_ids": case_ids or [],
        "requested_stages": stages or [],
        "requested_failure_classes": failure_classes or [],
        "requested_tags": tags or [],
        "limit": limit,
        "selected_case_ids": [case.id for case in selected],
        "selected_count": len(selected),
        "selected_unique_fixture_paths": len(fixture_paths),
        "selected_fixture_path_reuse": dict(sorted(fixture_paths.items())),
    }


def _summary_markdown(report: Dict[str, Any]) -> str:
    selection = report["selection"]
    totals = report["totals"]
    corpus = report["corpus"]
    manifest_meta = report["manifest"]

    lines = [
        f"# Mercury Eval Summary ({report['suite_id']})",
        "",
        f"- Run ID: `{report['run_id']}`",
        f"- Language: `{report['language']}`",
        f"- Mode: `{report['mode']}`",
        f"- Manifest Schema: `{manifest_meta['schema_version']}` (v{manifest_meta['version']})",
        f"- Artifact Schema: `{report['schema_version']}`",
        f"- Corpus Cases: `{corpus['manifest_case_count']}` (unique fixture paths: `{corpus['unique_fixture_paths']}`)",
        f"- Selected Cases: `{totals['cases']}`",
        f"- Baseline OK: `{totals['baseline_ok']}`",
        f"- Baseline Failed: `{totals['baseline_failed']}`",
        f"- Timed Out: `{totals['timed_out']}`",
        f"- Duration seconds: `{report['timing']['total_duration_seconds']}`",
        "",
        "## Selection",
        "",
        f"- Requested case ids: {', '.join(selection['requested_case_ids']) or '(all)'}",
        f"- Requested stages: {', '.join(selection['requested_stages']) or '(all)'}",
        f"- Requested failure classes: {', '.join(selection['requested_failure_classes']) or '(all)'}",
        f"- Requested tags: {', '.join(selection['requested_tags']) or '(all)'}",
        f"- Limit: {selection['limit'] if selection['limit'] is not None else '(none)'}",
        "",
        "## Stage Breakdown",
        "",
    ]
    for stage, counts in sorted(report["by_failure_stage"].items()):
        lines.append(
            f"- `{stage}`: cases=`{counts['cases']}`, baseline_ok=`{counts['baseline_ok']}`, baseline_failed=`{counts['baseline_failed']}`"
        )
    lines.extend(["", "## Failure Class Breakdown", ""])
    for failure_class, counts in sorted(report["by_failure_class"].items()):
        lines.append(
            f"- `{failure_class}`: cases=`{counts['cases']}`, baseline_ok=`{counts['baseline_ok']}`, baseline_failed=`{counts['baseline_failed']}`"
        )
    lines.extend(
        [
            "",
            "## Case Results",
            "",
            "| Case | Stage | Class | Exit | Baseline | Duration(s) | Tags |",
            "| --- | --- | --- | ---: | --- | ---: | --- |",
        ]
    )
    for result in report["results"]:
        lines.append(
            f"| {result['id']} | {result['failure_stage']} | {result['failure_class']} | "
            f"{result['exit_code'] if result['exit_code'] is not None else 'timeout'} | "
            f"{'PASS' if result['baseline_ok'] else 'FAIL'} | "
            f"{result['duration_seconds']:.3f} | "
            f"{', '.join(result['tags']) or '-'} |"
        )
    return "\n".join(lines) + "\n"


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")


def run_selected_cases(
    manifest: Manifest,
    suite: SuiteConfig,
    selected: List[Case],
    output_root: Path,
    run_id: str,
    timeout_override: Optional[int],
    selection_metadata: Dict[str, Any],
) -> tuple[Path, Dict[str, Any]]:
    run_dir = output_root / f"run-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    shared_target_dir = output_root / "_cargo-target" if suite.use_shared_cargo_target_dir else None

    run_started = datetime.now(timezone.utc)
    started = time.perf_counter()
    case_results = [
        run_case(case, suite, run_dir, shared_target_dir, timeout_override)
        for case in selected
    ]
    duration_seconds = round(time.perf_counter() - started, 3)

    totals = {
        "cases": len(case_results),
        "baseline_ok": sum(1 for result in case_results if result["baseline_ok"]),
        "baseline_failed": sum(1 for result in case_results if not result["baseline_ok"]),
        "timed_out": sum(1 for result in case_results if result["timed_out"]),
    }

    by_failure_stage: Dict[str, Dict[str, int]] = {}
    by_failure_class: Dict[str, Dict[str, int]] = {}
    for result in case_results:
        stage_counts = by_failure_stage.setdefault(
            result["failure_stage"],
            {"cases": 0, "baseline_ok": 0, "baseline_failed": 0},
        )
        stage_counts["cases"] += 1
        stage_counts["baseline_ok"] += int(result["baseline_ok"])
        stage_counts["baseline_failed"] += int(not result["baseline_ok"])

        class_counts = by_failure_class.setdefault(
            result["failure_class"],
            {"cases": 0, "baseline_ok": 0, "baseline_failed": 0},
        )
        class_counts["cases"] += 1
        class_counts["baseline_ok"] += int(result["baseline_ok"])
        class_counts["baseline_failed"] += int(not result["baseline_ok"])

    report = {
        "schema_version": manifest.artifact_schema_version,
        "suite_id": manifest.suite_id,
        "language": manifest.language,
        "mode": "baseline",
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest": {
            "schema_version": manifest.schema_version,
            "version": manifest.version,
            "supported_modes": manifest.supported_modes,
            "description": manifest.description,
            "default_timeout_seconds": manifest.default_timeout_seconds,
        },
        "corpus": _corpus_metadata(manifest.cases),
        "selection": selection_metadata,
        "timing": {
            "run_started_at": run_started.isoformat(),
            "total_duration_seconds": duration_seconds,
        },
        "totals": totals,
        "by_failure_stage": dict(sorted(by_failure_stage.items())),
        "by_failure_class": dict(sorted(by_failure_class.items())),
        "results": case_results,
    }

    _write_json(run_dir / "manifest.snapshot.json", asdict(manifest))
    _write_json(
        run_dir / "environment.json",
        {
            "repo_root": str(REPO_ROOT),
            "harness_root": str(suite.harness_root),
            "cwd": os.getcwd(),
            "platform": sys.platform,
            "python_version": sys.version,
        },
    )
    _write_json(run_dir / "selection.json", selection_metadata)
    _write_json(run_dir / "report.json", report)
    (run_dir / "summary.md").write_text(_summary_markdown(report))

    return run_dir, report


def _list_cases(cases: List[Case], json_output: bool) -> int:
    if json_output:
        print(json.dumps([asdict(case) for case in cases], indent=2))
        return 0

    for case in cases:
        print(f"{case.id}\t{case.failure_stage}\t{case.failure_class}\t{case.path}")
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Mercury baseline eval harness")
    parser.add_argument(
        "--suite",
        required=True,
        choices=sorted(SUITES.keys()),
        help="Evaluation suite to run",
    )
    parser.add_argument("--case", action="append", dest="case_ids", help="Run only selected case ids")
    parser.add_argument(
        "--stage",
        action="append",
        dest="stages",
        choices=sorted(VALID_FAILURE_STAGES),
        help="Filter by failure stage",
    )
    parser.add_argument(
        "--failure-class",
        action="append",
        dest="failure_classes",
        help="Filter by failure class",
    )
    parser.add_argument("--tag", action="append", dest="tags", help="Filter by case tag")
    parser.add_argument("--limit", type=int, help="Limit the number of selected cases")
    parser.add_argument("--list", action="store_true", help="List selected cases and exit")
    parser.add_argument("--list-json", action="store_true", help="List selected cases as JSON and exit")
    parser.add_argument("--run-id", help="Override the generated run id for a reproducible output path")
    parser.add_argument(
        "--timeout",
        "--timeout-seconds",
        dest="timeout_seconds",
        type=int,
        help="Override the timeout in seconds for each selected case",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for run bundle output (defaults to evals/<suite>/reports)",
    )
    parser.add_argument(
        "--clean-output",
        action="store_true",
        help="Remove an existing output directory before writing a new run bundle",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.limit is not None and args.limit <= 0:
        print("--limit must be positive", file=sys.stderr)
        return 2
    if args.timeout_seconds is not None and args.timeout_seconds <= 0:
        print("--timeout/--timeout-seconds must be positive", file=sys.stderr)
        return 2

    suite = SUITES[args.suite]
    manifest = load_manifest(suite)

    try:
        selected = _select_cases(
            manifest,
            case_ids=args.case_ids,
            stages=args.stages,
            failure_classes=args.failure_classes,
            tags=args.tags,
            limit=args.limit,
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.list or args.list_json:
        return _list_cases(selected, json_output=args.list_json)

    if not selected:
        print("no cases selected", file=sys.stderr)
        return 2

    output_root = (args.output_dir or suite.default_report_dir).resolve()
    if args.clean_output and output_root.exists():
        shutil.rmtree(output_root)

    resolved_run_id = args.run_id or datetime.now(timezone.utc).strftime(RUN_ID_FORMAT)
    selection = _selection_metadata(
        selected,
        case_ids=args.case_ids,
        stages=args.stages,
        failure_classes=args.failure_classes,
        tags=args.tags,
        limit=args.limit,
    )
    run_dir, report = run_selected_cases(
        manifest=manifest,
        suite=suite,
        selected=selected,
        output_root=output_root,
        run_id=resolved_run_id,
        timeout_override=args.timeout_seconds,
        selection_metadata=selection,
    )

    failing = [result["id"] for result in report["results"] if not result["baseline_ok"]]
    print(f"wrote run bundle: {run_dir}")
    if failing:
        print("baseline validation failed for:", file=sys.stderr)
        for case_id in failing:
            print(f"- {case_id}", file=sys.stderr)
        return 1

    print(f"baseline validation passed for {len(report['results'])} case(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
