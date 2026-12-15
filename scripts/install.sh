#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Install Mercury CLI from a GitHub release asset.

Usage:
  install.sh [--version <tag-or-version>] [--bin-dir <dir>] [--repo <owner/name>] [--verify-provenance]

Examples:
  install.sh --version v1.0.0-beta.1
  install.sh --version 1.0.0 --bin-dir "$HOME/.local/bin"
  install.sh --version v1.0.0-beta.1 --verify-provenance

Notes:
  - Omitting --version installs the latest non-prerelease GitHub release.
  - Explicit prerelease installs require --version (for example v1.0.0-beta.1).
  - Official archives currently exist only for macOS arm64 and Linux x86_64.
  - Every downloaded archive is verified against its published .sha256 checksum before extraction.
  - Passing --verify-provenance additionally verifies GitHub build provenance using gh attestation verify.
EOF
}

require_command() {
  local name="$1"
  if ! command -v "$name" >/dev/null 2>&1; then
    echo "missing required command: $name" >&2
    exit 1
  fi
}

normalize_tag() {
  local value="$1"
  if [[ "$value" == v* ]]; then
    printf '%s\n' "$value"
  else
    printf 'v%s\n' "$value"
  fi
}

resolve_latest_release_tag() {
  local repo="$1"
  python3 - "$repo" <<'PY'
import json
import sys
import urllib.request

repo = sys.argv[1]
url = f"https://api.github.com/repos/{repo}/releases/latest"
with urllib.request.urlopen(url) as response:
    payload = json.load(response)

tag_name = payload.get("tag_name")
if not tag_name:
    raise SystemExit("GitHub latest release response did not include tag_name")

print(tag_name)
PY
}

detect_archive_target() {
  local os_name
  local arch_name
  os_name="$(uname -s)"
  arch_name="$(uname -m)"

  case "$os_name" in
    Darwin)
      case "$arch_name" in
        arm64|aarch64)
          printf '%s\n' "aarch64-apple-darwin"
          ;;
        *)
          echo "unsupported macOS architecture: $arch_name" >&2
          exit 1
          ;;
      esac
      ;;
    Linux)
      case "$arch_name" in
        x86_64|amd64)
          printf '%s\n' "x86_64-unknown-linux-gnu"
          ;;
        *)
          echo "unsupported Linux architecture: $arch_name" >&2
          exit 1
          ;;
      esac
      ;;
    *)
      echo "unsupported operating system: $os_name" >&2
      echo "use a source build on this platform" >&2
      exit 1
      ;;
  esac
}

download_release_asset() {
  local url="$1"
  local output="$2"

  if command -v curl >/dev/null 2>&1; then
    curl --fail --location --silent --show-error "$url" --output "$output"
    return
  fi

  if command -v wget >/dev/null 2>&1; then
    wget -qO "$output" "$url"
    return
  fi

  echo "missing required downloader: curl or wget" >&2
  exit 1
}

verify_archive_checksum() {
  local archive_path="$1"
  local checksum_path="$2"
  local expected_filename="$3"

  python3 - "$archive_path" "$checksum_path" "$expected_filename" <<'PY'
import hashlib
import hmac
import re
import sys
from pathlib import Path

archive_path = Path(sys.argv[1])
checksum_path = Path(sys.argv[2])
expected_filename = sys.argv[3]

try:
    raw = checksum_path.read_text(encoding="utf-8")
except UnicodeDecodeError as exc:
    raise SystemExit(f"invalid UTF-8 in checksum file {checksum_path.name}: {exc}")

lines = [line for line in raw.splitlines() if line.strip()]
if len(lines) != 1:
    raise SystemExit(
        f"invalid SHA-256 checksum format in {checksum_path.name}: expected a single '<hex>  <filename>' line"
    )

match = re.fullmatch(r"([0-9a-fA-F]{64})  (.+)", lines[0])
if not match:
    raise SystemExit(
        f"invalid SHA-256 checksum format in {checksum_path.name}: expected '<64-hex>  <filename>'"
    )

expected_digest, recorded_filename = match.group(1).lower(), match.group(2)
if recorded_filename != expected_filename:
    raise SystemExit(
        f"SHA-256 checksum filename mismatch: expected '{expected_filename}', found '{recorded_filename}'"
    )

hasher = hashlib.sha256()
with archive_path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(65536), b""):
        hasher.update(chunk)
actual_digest = hasher.hexdigest().lower()

if not hmac.compare_digest(actual_digest, expected_digest):
    raise SystemExit(
        f"SHA-256 checksum mismatch for {expected_filename}: expected {expected_digest}, got {actual_digest}"
    )
PY
}

verify_archive_provenance() {
  local archive_path="$1"
  local repo="$2"

  if ! gh attestation verify "$archive_path" --repo "$repo"; then
    echo "GitHub build provenance verification failed for $(basename "$archive_path") (repo: $repo)" >&2
    exit 1
  fi
}

install_binary() {
  local extracted_root="$1"
  local bin_dir="$2"
  local source_binary="$extracted_root/mercury-cli"
  local compat_binary="$bin_dir/mercury"
  local primary_binary="$bin_dir/mercury-cli"

  if [[ ! -f "$source_binary" ]]; then
    source_binary="$extracted_root/mercury"
  fi

  if [[ ! -f "$source_binary" ]]; then
    echo "release archive did not contain mercury-cli or mercury" >&2
    exit 1
  fi

  mkdir -p "$bin_dir"
  install -m 0755 "$source_binary" "$primary_binary"
  ln -sf "mercury-cli" "$compat_binary"

  echo "installed mercury-cli to $primary_binary"
  echo "compatibility alias available at $compat_binary"
}

main() {
  local repo="denster32/mercury-cli"
  local bin_dir="${HOME}/.local/bin"
  local requested_version=""
  local verify_provenance="false"

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --version)
        [[ $# -ge 2 ]] || {
          echo "--version requires a value" >&2
          exit 1
        }
        requested_version="$2"
        shift 2
        ;;
      --bin-dir)
        [[ $# -ge 2 ]] || {
          echo "--bin-dir requires a value" >&2
          exit 1
        }
        bin_dir="$2"
        shift 2
        ;;
      --repo)
        [[ $# -ge 2 ]] || {
          echo "--repo requires a value" >&2
          exit 1
        }
        repo="$2"
        shift 2
        ;;
      --verify-provenance)
        verify_provenance="true"
        shift
        ;;
      --help|-h)
        usage
        exit 0
        ;;
      *)
        echo "unknown argument: $1" >&2
        usage >&2
        exit 1
        ;;
    esac
  done

  require_command tar
  require_command install
  require_command python3
  if [[ "$verify_provenance" == "true" ]]; then
    require_command gh
  fi

  local tag
  if [[ -n "$requested_version" ]]; then
    tag="$(normalize_tag "$requested_version")"
  else
    tag="$(resolve_latest_release_tag "$repo")"
  fi

  local version="${tag#v}"
  local archive_target
  archive_target="$(detect_archive_target)"
  local archive_name="mercury-${version}-${archive_target}.tar.gz"
  local checksum_name="${archive_name}.sha256"
  local asset_url="https://github.com/${repo}/releases/download/${tag}/${archive_name}"
  local checksum_url="https://github.com/${repo}/releases/download/${tag}/${checksum_name}"

  TEMP_DIR="$(mktemp -d)"
  trap 'rm -rf "${TEMP_DIR:-}"' EXIT

  local archive_path="$TEMP_DIR/$archive_name"
  local checksum_path="$TEMP_DIR/$checksum_name"
  download_release_asset "$asset_url" "$archive_path"
  if ! download_release_asset "$checksum_url" "$checksum_path"; then
    echo "failed to download release checksum: $checksum_url" >&2
    exit 1
  fi

  verify_archive_checksum "$archive_path" "$checksum_path" "$archive_name"
  if [[ "$verify_provenance" == "true" ]]; then
    verify_archive_provenance "$archive_path" "$repo"
  fi

  tar -xzf "$archive_path" -C "$TEMP_DIR"
  install_binary "$TEMP_DIR/mercury-${version}-${archive_target}" "$bin_dir"

  cat <<EOF

Release tag: $tag
Archive target: $archive_target
Benchmark publication bundle, when present, is published separately as:
  mercury-benchmarks-${version}.tar.gz

Add $bin_dir to PATH if needed:
  export PATH="$bin_dir:\$PATH"
EOF
}

main "$@"
