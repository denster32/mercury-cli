# Repository Agent Guide

This file documents the local validation commands and guardrails for contributors and coding agents working in `denster32/mercury-cli`.

## Local CI Checks

Run all commands below from the repository root before opening or updating a pull request. These commands mirror the jobs in `.github/workflows/ci.yml`.

### Rust (`check`, `fmt`, `clippy`, `test`)

CI sets `RUSTFLAGS=-Dwarnings` and `CARGO_TERM_COLOR=always`.

```bash
# Check
RUSTFLAGS=-Dwarnings cargo check --locked --all-features

# Format
cargo fmt --all -- --check

# Clippy
RUSTFLAGS=-Dwarnings cargo clippy --locked --all-targets --all-features -- -D warnings

# Test
RUSTFLAGS=-Dwarnings cargo test --locked --all-features --verbose
```

### Shell, Python, and Tier 1 Gate (`scripts`)

The `scripts` CI job runs on `ubuntu-24.04` with `actions/checkout@v4` (`fetch-depth: 0` so `scripts/check_tier1_gate.py` can inspect prior `v*` release tags).

```bash
# Shell syntax and lint (strict; do not suppress warnings)
bash -n scripts/install.sh
shellcheck scripts/install.sh

# Python syntax check across all automation and eval scripts
# PYTHONPYCACHEPREFIX keeps __pycache__ out of the git worktree
PYTHONPYCACHEPREFIX="${TMPDIR:-/tmp}/mercury-pycache" python3 -m py_compile \
  scripts/check_tier1_gate.py \
  evals/repair_benchmark/run.py \
  evals/repair_benchmark/publish.py \
  evals/v0/run.py \
  evals/v1_typescript/run.py

# Tier 1 benchmark report validation and release-notes rendering
# Write rendered notes outside the repository to keep the git worktree clean
python3 scripts/check_tier1_gate.py --release-notes-out "${TMPDIR:-/tmp}/release-notes.md"
```

## Guardrails

- Keep `.github/workflows/ci.yml` permissions read-only (`contents: read`).
- Do not weaken Cargo flags (`--locked`, `--all-features`, `--all-targets`, `-D warnings`) or suppress script errors with `|| true`, `continue-on-error`, or blanket ShellCheck exclusions.
- Keep `scripts/check_tier1_gate.py` release-notes output outside the repository (e.g. `${RUNNER_TEMP}/release-notes.md` in CI or `${TMPDIR:-/tmp}/release-notes.md` locally) so tracked files and the git worktree stay clean.
- When modifying `scripts/install.sh`, `scripts/check_tier1_gate.py`, `evals/**/*.py`, or checked-in Tier 1 reports under `docs/benchmarks/`, run the `scripts` checks above before committing.
