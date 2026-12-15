# Mercury CLI Eval Harness v1 TypeScript (scoped support lane)

This harness is the TypeScript scoped-support eval lane for the current `1.0.0-beta.1` pre-release branch contract. Mercury CLI's repair-quality story remains Rust-first; this lane hardens selected TypeScript support without claiming parity.

Contents:
- `manifest.json`: canonical 50-case TypeScript baseline corpus contract
- `cases/*`: 10 canonical failing fixtures reused across 50 logical case ids
- `run.py`: thin forwarding shim that delegates to the unified `evals/run.py --suite v1_typescript` runner
- `reports/.gitkeep`: checked-in scaffold for CI/local artifact output

Usage (canonical unified CLI; `python3 evals/v1_typescript/run.py ...` remains a supported forwarding shim):
- `python3 evals/run.py --suite v1_typescript --list`
- `python3 evals/run.py --suite v1_typescript --list-json --stage lint --limit 2`
- `python3 evals/run.py --suite v1_typescript --tag language:typescript --limit 5`
- `python3 evals/run.py --suite v1_typescript --case ts_type_mismatch --output-dir evals/v1_typescript/reports/local`
- `python3 evals/run.py --suite v1_typescript --output-dir evals/v1_typescript/reports/ci`
- Both `--timeout <seconds>` and `--timeout-seconds <seconds>` are accepted as timeout override aliases.

Corpus shape:
- 50 manifest case ids across parse, compile, test, and lint failure stages
- stage distribution is fixed in v1 lane: parse=5, compile=20, test=15, lint=10
- 10 unique fixture directories under `cases/`
- each fixture family appears 5 times in the manifest: seed plus variants `v2` through `v5`
- only ids ending in an explicit `_v<digits>` suffix count as variants; ids with embedded `_v` elsewhere are treated as seed ids
- variants currently reuse the same fixture path and are differentiated by case id, provenance metadata, and tags for selection/reporting

Run bundle layout:
- `run-<timestamp>/manifest.snapshot.json`
- `run-<timestamp>/environment.json`
- `run-<timestamp>/selection.json`
- `run-<timestamp>/report.json`
- `run-<timestamp>/summary.md`
- `run-<timestamp>/cases/<case-id>/result.json`
- `run-<timestamp>/cases/<case-id>/stdout.txt`
- `run-<timestamp>/cases/<case-id>/stderr.txt`

Current scope:
- baseline mode only
- validates TypeScript fixture red-state contract and report reproducibility
- emits schema/version metadata for downstream CI checks
- intended as corpus/evidence infrastructure for TypeScript scoped-support hardening

Known limits:
- this harness does not run the Mercury repair engine
- fixtures currently execute deterministic failing scripts; they do not install or run full `tsc`/eslint/jest toolchains
- passing harness runs do not prove end-to-end TypeScript repair success or parity with Rust repair quality
- public repair benchmark reporting, when published under `docs/benchmarks/` by a dedicated repair benchmark workflow, is a separate deliverable
