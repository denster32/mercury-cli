# Mercury CLI Eval Harness v0

This is the v0.3 Rust eval harness for the runtime trust gate.

Contents:
- `manifest.json`: canonical 50-case Rust eval corpus contract
- `tier0-manifest.json`: 20-case Tier 0 Rust diagnostic manifest derived from the canonical corpus
- `tier1-manifest.json`: 35-case Tier 1 Rust repair beta manifest derived from the canonical corpus
- `tier2-manifest.json`: 15-case Tier 2 Rust diagnostic manifest derived from the canonical corpus
- `cases/*`: 10 canonical red fixture crates reused across 50 logical case ids
- `run.py`: thin forwarding shim that delegates to the unified `evals/run.py --suite v0` runner
- `reports/.gitkeep`: checked-in scaffold for CI artifact output

Usage (canonical unified CLI; `python3 evals/v0/run.py ...` remains a supported forwarding shim):
- `python3 evals/run.py --suite v0 --list`
- `python3 evals/run.py --suite v0 --list-json --stage lint --limit 2`
- `python3 evals/run.py --suite v0 --tag kind:variant --limit 5`
- `python3 evals/run.py --suite v0 --case rust_type_mismatch --output-dir evals/v0/reports/local`
- `python3 evals/run.py --suite v0 --case rust_type_mismatch_v5 --output-dir evals/v0/reports/local`
- `python3 evals/run.py --suite v0 --output-dir evals/v0/reports/ci`
- Both `--timeout <seconds>` and `--timeout-seconds <seconds>` are accepted as timeout override aliases.

Corpus shape:
- 50 manifest case ids across parse, compile, test, and lint failure stages
- stage distribution is fixed in v0.3: parse=5, compile=20, test=15, lint=10
- `evals/v0/tier0-manifest.json` isolates 20 trivial single-file assertion, logic, and clippy cases for diagnostic reporting
- `evals/v0/tier1-manifest.json` narrows the repair beta lane to 35 logical case ids across compile=15, test=10, and lint=10 by excluding parse, trait-bound, and panic-unwrap classes
- `evals/v0/tier2-manifest.json` isolates 15 parser, trait-bound, and panic-unwrap cases that remain harder or unsupported in the current beta
- 10 unique fixture directories under `cases/`
- each fixture family appears 5 times in the manifest: the seed case plus variants `v2` through `v5`
- only ids ending in an explicit `_v<digits>` suffix count as variants; ids with embedded `_v` elsewhere are treated as seed ids
- variants currently reuse the same on-disk crate path and are differentiated by case id, provenance metadata, and tags for selection/reporting

Run bundle layout:
- `run-<timestamp>/manifest.snapshot.json`
- `run-<timestamp>/environment.json`
- `run-<timestamp>/selection.json`
- `run-<timestamp>/report.json`
- `run-<timestamp>/summary.md`
- `run-<timestamp>/cases/<case-id>/result.json`
- `run-<timestamp>/cases/<case-id>/stdout.txt`
- `run-<timestamp>/cases/<case-id>/stderr.txt`
- `_cargo-target/` for Cargo build output during the run

Unified report schema notes for downstream `v0` consumers:
- `report.json` uses `by_failure_stage` (with `{cases, baseline_ok, baseline_failed}` counts per stage) instead of the legacy `by_stage` count map, and uses the same `{cases, baseline_ok, baseline_failed}` structure for `by_failure_class` alongside a `timing` object.
- `selection.json` (and `report.json["selection"]`) uses `limit` instead of `requested_limit`, and adds `selected_unique_fixture_paths` and `selected_fixture_path_reuse`.
- `environment.json` emits the unified keys `repo_root`, `harness_root`, `cwd`, `platform`, and `python_version`.

Current scope:
- baseline mode only
- validates that selected manifest cases fail in the expected way
- emits a reproducible run bundle with manifest snapshot, selection metadata, report JSON, and per-case stdout/stderr
- report JSON includes manifest schema/version metadata so downstream CI checks can prove which corpus contract produced the run
- intended to wire into CI as a reproducible artifact producer for the v0.3 runtime path

CI draft-PR workflow contract:
- `.github/workflows/repair.yml` is the v0.3 CI auto-repair entrypoint and builds `mercury-cli` from source in the workflow run.
- supported workflow inputs are: `failure_command` (required), `repair_goal`, `source_ref`, `base_ref`, `setup_command`, `lint_command`, `max_agents`, `max_cost`, `artifact_retention_days`, and `dry_run`.
- workflow-call secrets accepted by contract: `INCEPTION_API_KEY`, `MERCURY_API_KEY`, and `inception_api_key` (provider-first fallback order resolves to `INCEPTION_API_KEY` in runtime env).
- the workflow always uploads an evidence bundle and validates required files before summary/PR steps (`summary.md`, `decision.json`, `environment.json`, `pr-body.md`, `repair.diff`, `repair.diffstat.txt`, baseline logs).
- a draft PR is only eligible when all verification gates pass: baseline reproduced, final bundle verified, patch applied, post-repair verifier exits `0`, and a non-empty non-`.mercury` diff exists.
- `dry_run` runs the same isolation + evidence flow but skips branch push and draft PR creation.
- workflow terminal statuses `verified_patch_ready` and `repair_not_verified` are non-blocking; `baseline_not_reproduced`, `missing_api_key`, `setup_failed`, and `internal_error` still publish artifacts but fail the workflow.

Notes:
- this harness validates the red-state corpus contract and artifact reproducibility
- it does not execute the full repair runtime; CI repair orchestration lives in `.github/workflows/repair.yml`
- cases are currently 50 logical ids backed by 10 physical fixture crates; promote to 50 physical fixtures only if needed for future benchmarking
- `evals/v0/tier1-manifest.json` is the public Rust repair beta lane used by `evals/repair_benchmark/run.py` and the checked-in `docs/benchmarks/` report surface
- checked-in benchmark aggregates live at `docs/benchmarks/rust-v0-quality.report.json` and `docs/benchmarks/rust-v0-agent-sweep.report.json`
- `evals/v0/tier0-manifest.json` and `evals/v0/tier2-manifest.json` are diagnostic slices for release bundles and tiered benchmark analysis; they do not broaden the current public repair-quality promise beyond Tier 1
- this harness should be treated as baseline-failure validation infrastructure, not as published broad repair-success benchmarking
- the TypeScript lane has a parallel baseline harness at `evals/v1_typescript/`
