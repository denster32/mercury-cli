#!/bin/sh
set -eu

usage() {
  cat <<'EOF'
Run local CI parity checks matching .github/workflows/ci.yml.

Usage:
  scripts/ci-check.sh [--fast | --full]

Modes:
  --fast   Run formatting and clippy checks (used by .githooks/pre-commit).
  --full   Run all CI gates: check, fmt, clippy, and test (default; used by .githooks/pre-push).
  -h, --help
           Show this help message.
EOF
}

mode="full"

if [ "$#" -gt 1 ]; then
  printf 'error: expected at most one argument\n\n' >&2
  usage >&2
  exit 2
fi

if [ "$#" -eq 1 ]; then
  case "$1" in
    --fast)
      mode="fast"
      ;;
    --full)
      mode="full"
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'error: unknown argument: %s\n\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
fi

if ! command -v cargo >/dev/null 2>&1; then
  printf 'error: cargo is required to run CI checks\n' >&2
  exit 1
fi

repo_root="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$repo_root"

export RUSTFLAGS=-Dwarnings

run_step() {
  printf '+ RUSTFLAGS=%s %s\n' "$RUSTFLAGS" "$*"
  status=0
  "$@" || status=$?
  if [ "$status" -ne 0 ]; then
    printf 'ci-check failed (exit %d): %s\n' "$status" "$*" >&2
    exit "$status"
  fi
}

case "$mode" in
  fast)
    run_step cargo fmt --all -- --check
    run_step cargo clippy --locked --all-targets --all-features -- -D warnings
    ;;
  full)
    run_step cargo check --locked --all-features
    run_step cargo fmt --all -- --check
    run_step cargo clippy --locked --all-targets --all-features -- -D warnings
    run_step cargo test --locked --all-features --verbose
    ;;
esac
