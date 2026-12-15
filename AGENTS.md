# AGENTS.md

Instructions for developers and coding agents working in `denster32/mercury-cli`.

## Local Tool Prerequisites

- **Rust toolchain**: stable `cargo`, `rustfmt`, and `clippy` (via `rustup`).
- **Python**: Python 3.12+ (`python3`).
- **Ruff** (pinned to match CI):
  ```bash
  python3 -m pip install "ruff==0.17.6"
  # Or in an isolated virtualenv:
  # python3 -m venv .venv-lint && .venv-lint/bin/pip install "ruff==0.17.6"
  ```
- **ShellCheck**:
  - Ubuntu / Debian: `sudo apt-get install -y shellcheck`
  - macOS (Homebrew): `brew install shellcheck`

## Required Local Verification Suite

Run all checks below before opening or updating a pull request. These match `.github/workflows/ci.yml`.

### 1. Rust Cargo Checks

```bash
RUSTFLAGS=-Dwarnings cargo check --locked --all-features
cargo fmt --all -- --check
RUSTFLAGS=-Dwarnings cargo clippy --locked --all-targets --all-features -- -D warnings
RUSTFLAGS=-Dwarnings cargo test --locked --all-features --verbose
```

### 2. Python Static Linting (`ruff`)

Ruff rules are version-controlled in `ruff.toml` (Python 3.12 target, strict rule set `E4`, `E7`, `E9`, `F`, `W`, `B`).

```bash
ruff check \
  scripts/check_tier1_gate.py \
  evals/repair_benchmark/run.py \
  evals/repair_benchmark/publish.py \
  evals/v0/run.py \
  evals/v1_typescript/run.py
```

### 3. Shell Script Syntax & Static Analysis (`bash -n`, `shellcheck`)

```bash
bash -n scripts/install.sh scripts/test_install.sh
shellcheck --severity=style -x scripts/install.sh scripts/test_install.sh
```

### 4. Tier 1 Release Gate & Release-Notes Generation

Requires full git history (`git fetch --unshallow` if working from a shallow clone).

```bash
python3 scripts/check_tier1_gate.py --release-notes-out /tmp/mercury-release-notes.md
test -s /tmp/mercury-release-notes.md
```

### 5. Offline Installer Smoke Test

Verifies `scripts/install.sh` CLI flags (`--help`, `-h`, piped `bash -s -- --help`, invalid argument rejection), `normalize_tag`, `detect_archive_target`, and `install_binary` against a temporary local `.tar.gz` fixture archive without network calls.

```bash
bash scripts/test_install.sh
```
