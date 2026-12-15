# AGENTS.md

This file defines the mandatory local verification workflow and strict CI parity rules for coding agents and contributors working in `mercury-cli`.

## Canonical Local CI Checks

CI (`.github/workflows/ci.yml`) runs with `RUSTFLAGS=-Dwarnings` globally and enforces four locked gates. Run the canonical check script from the repository root:

```sh
# Full CI parity (default; run before pushing or opening/updating a PR)
scripts/ci-check.sh --full

# Fast pre-commit checks (format + clippy)
scripts/ci-check.sh --fast
```

### Exact CI Parity Commands

`scripts/ci-check.sh` exports `RUSTFLAGS=-Dwarnings` and runs the exact commands from `.github/workflows/ci.yml`:

```sh
export RUSTFLAGS=-Dwarnings
cargo check --locked --all-features
cargo fmt --all -- --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked --all-features --verbose
```

- `--fast` runs:
  - `cargo fmt --all -- --check`
  - `cargo clippy --locked --all-targets --all-features -- -D warnings`
- `--full` (default) runs all four commands in order:
  1. `cargo check --locked --all-features`
  2. `cargo fmt --all -- --check`
  3. `cargo clippy --locked --all-targets --all-features -- -D warnings`
  4. `cargo test --locked --all-features --verbose`

### Windows (PowerShell)

When running on Windows without a POSIX shell, set `RUSTFLAGS=-Dwarnings` and run the four commands directly:

```powershell
$env:RUSTFLAGS = "-Dwarnings"
cargo check --locked --all-features
cargo fmt --all -- --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked --all-features --verbose
```

## Git Hooks

Install the tracked native git hooks once after cloning:

```sh
scripts/setup-hooks.sh
```

This configures `git config core.hooksPath .githooks` and ensures the hook scripts are executable:

- `.githooks/pre-commit` runs `scripts/ci-check.sh --fast` and blocks commits on formatting or clippy failures without mutating files.
- `.githooks/pre-push` runs `scripts/ci-check.sh --full` and blocks pushes on any CI gate failure.

## Strict Rules for Coding Agents

- **Always run `scripts/ci-check.sh --full` before pushing or finalizing a pull request.** Do not push if any check exits non-zero.
- **Never weaken or omit CI flags.** Always preserve `RUSTFLAGS=-Dwarnings`, `--locked`, `--all-features`, `--all-targets`, `-- --check`, and `-- -D warnings`.
- **Never bypass git hooks** (do not use `git commit --no-verify` or `git push --no-verify`).
- **Do not auto-mutate files inside `pre-commit` hooks.** Formatting checks must stay read-only (`cargo fmt --all -- --check`). Run `cargo fmt --all` explicitly if formatting needs to be fixed, then re-stage and re-verify.
- **Do not silence compiler or clippy warnings** with blanket `#[allow(...)]` attributes or weakened lint settings to hide regressions; fix the underlying issue.
- **Do not weaken, skip, or remove existing gates in `.github/workflows/ci.yml`.**
