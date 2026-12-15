#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_SCRIPT="$SCRIPT_DIR/install.sh"

TMP_ROOT="$(mktemp -d)"
trap 'rm -rf "$TMP_ROOT"' EXIT

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

assert_eq() {
  local expected="$1"
  local actual="$2"
  local label="$3"
  if [[ "$expected" != "$actual" ]]; then
    fail "$label: expected '$expected', got '$actual'"
  fi
}

assert_contains() {
  local haystack="$1"
  local needle="$2"
  local label="$3"
  if [[ "$haystack" != *"$needle"* ]]; then
    fail "$label: expected output to contain '$needle', got: $haystack"
  fi
}

# 1. Direct --help and -h invocation
help_out="$(bash "$INSTALL_SCRIPT" --help)"
assert_contains "$help_out" "Install Mercury CLI from a GitHub release asset." "direct --help"

short_help_out="$(bash "$INSTALL_SCRIPT" -h)"
assert_contains "$short_help_out" "Usage:" "direct -h"

# 2. Piped stdin invocation (README curl | bash -s -- contract)
piped_help_out="$(bash -s -- --help < "$INSTALL_SCRIPT")"
assert_contains "$piped_help_out" "Install Mercury CLI from a GitHub release asset." "piped --help"

# 3. Invalid arguments must fail with clear diagnostics
if bad_flag_err="$(bash "$INSTALL_SCRIPT" --not-a-real-flag 2>&1)"; then
  fail "expected unknown flag to exit non-zero"
fi
assert_contains "$bad_flag_err" "unknown argument: --not-a-real-flag" "unknown flag error"

for flag in --version --bin-dir --repo; do
  if missing_val_err="$(bash "$INSTALL_SCRIPT" "$flag" 2>&1)"; then
    fail "expected $flag without a value to exit non-zero"
  fi
  assert_contains "$missing_val_err" "$flag requires a value" "$flag missing value error"
done

# 4. Source install.sh without running main
# shellcheck source=scripts/install.sh
source "$INSTALL_SCRIPT"

# 5. normalize_tag
assert_eq "v1.0.0" "$(normalize_tag "1.0.0")" "normalize_tag adds v prefix"
assert_eq "v1.0.0" "$(normalize_tag "v1.0.0")" "normalize_tag preserves v prefix"
assert_eq "v1.0.0-beta.1" "$(normalize_tag "1.0.0-beta.1")" "normalize_tag adds v prefix to prerelease"
assert_eq "v1.0.0-beta.1" "$(normalize_tag "v1.0.0-beta.1")" "normalize_tag preserves prerelease v prefix"

# 6. detect_archive_target across supported and unsupported OS/arch matrices
run_detect_with_uname() {
  local mock_os="$1"
  local mock_arch="$2"
  (
    uname() {
      case "${1:-}" in
        -s) printf '%s\n' "$mock_os" ;;
        -m) printf '%s\n' "$mock_arch" ;;
        *) command uname "$@" ;;
      esac
    }
    detect_archive_target
  )
}

assert_eq "x86_64-unknown-linux-gnu" "$(run_detect_with_uname Linux x86_64)" "detect Linux x86_64"
assert_eq "x86_64-unknown-linux-gnu" "$(run_detect_with_uname Linux amd64)" "detect Linux amd64"
assert_eq "aarch64-apple-darwin" "$(run_detect_with_uname Darwin arm64)" "detect Darwin arm64"
assert_eq "aarch64-apple-darwin" "$(run_detect_with_uname Darwin aarch64)" "detect Darwin aarch64"

if run_detect_with_uname Linux armv7l >/dev/null 2>&1; then
  fail "expected unsupported Linux arch to fail"
fi
if run_detect_with_uname Darwin x86_64 >/dev/null 2>&1; then
  fail "expected unsupported macOS arch to fail"
fi
if run_detect_with_uname FreeBSD x86_64 >/dev/null 2>&1; then
  fail "expected unsupported OS to fail"
fi

# 7. install_binary against a local fixture tar.gz archive (no network calls)
fixture_version="1.0.0-beta.1"
fixture_target="x86_64-unknown-linux-gnu"
package_root="mercury-${fixture_version}-${fixture_target}"
stage_dir="$TMP_ROOT/stage/$package_root"
mkdir -p "$stage_dir"

cat <<'EOF' > "$stage_dir/mercury-cli"
#!/usr/bin/env bash
echo "mercury-cli fixture ok"
EOF
chmod 0755 "$stage_dir/mercury-cli"

archive_path="$TMP_ROOT/${package_root}.tar.gz"
tar -czf "$archive_path" -C "$TMP_ROOT/stage" "$package_root"

extract_dir="$TMP_ROOT/extract"
bin_dir="$TMP_ROOT/bin"
mkdir -p "$extract_dir"
tar -xzf "$archive_path" -C "$extract_dir"

install_out="$(install_binary "$extract_dir/$package_root" "$bin_dir")"
assert_contains "$install_out" "installed mercury-cli to $bin_dir/mercury-cli" "install_binary output"

[[ -x "$bin_dir/mercury-cli" ]] || fail "expected $bin_dir/mercury-cli to be executable"
[[ -L "$bin_dir/mercury" ]] || fail "expected $bin_dir/mercury to be a symlink"
assert_eq "mercury-cli" "$(readlink "$bin_dir/mercury")" "mercury compatibility symlink target"
assert_eq "mercury-cli fixture ok" "$("$bin_dir/mercury-cli")" "installed mercury-cli execution"
assert_eq "mercury-cli fixture ok" "$("$bin_dir/mercury")" "installed mercury alias execution"

# 8. install_binary fallback when archive contains only 'mercury'
fallback_root="$TMP_ROOT/fallback-root"
fallback_bin="$TMP_ROOT/fallback-bin"
mkdir -p "$fallback_root"
cat <<'EOF' > "$fallback_root/mercury"
#!/usr/bin/env bash
echo "mercury fallback ok"
EOF
chmod 0755 "$fallback_root/mercury"

install_binary "$fallback_root" "$fallback_bin" >/dev/null
assert_eq "mercury fallback ok" "$("$fallback_bin/mercury-cli")" "fallback mercury-cli execution"
assert_eq "mercury fallback ok" "$("$fallback_bin/mercury")" "fallback mercury alias execution"

# 9. install_binary rejects archive missing both binaries
empty_root="$TMP_ROOT/empty-root"
mkdir -p "$empty_root"
if empty_err="$(install_binary "$empty_root" "$TMP_ROOT/empty-bin" 2>&1)"; then
  fail "expected install_binary to fail when archive has no binary"
fi
assert_contains "$empty_err" "release archive did not contain mercury-cli or mercury" "missing binary error"

echo "PASS: scripts/install.sh offline smoke tests succeeded"
