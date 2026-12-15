#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Install the mercury CLI from a GitHub release asset (SHA-256 verified).

Usage:
  install.sh [--version <tag-or-version>] [--bin-dir <dir>] [--repo <owner/name>]

Examples:
  install.sh --version v2.0.0-alpha.1
  install.sh --version 1.0.0 --bin-dir "$HOME/.local/bin"

Notes:
  - Omitting --version installs the latest non-prerelease GitHub release.
  - Prerelease installs require an explicit --version (for example v2.0.0-alpha.1).
  - Release archives exist for macOS arm64, Linux x86_64 and Linux arm64.
  - Other platforms: cargo install --git https://github.com/denster32/mercury-cli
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
        arm64|aarch64)
          printf '%s\n' "aarch64-unknown-linux-gnu"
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

install_binary() {
  local extracted_root="$1"
  local bin_dir="$2"
  local source_binary="$extracted_root/mercury"
  local primary_binary="$bin_dir/mercury"
  local compat_binary="$bin_dir/mercury-cli"

  if [[ ! -f "$source_binary" ]]; then
    source_binary="$extracted_root/mercury-cli"
  fi

  if [[ ! -f "$source_binary" ]]; then
    echo "release archive did not contain mercury or mercury-cli" >&2
    exit 1
  fi

  mkdir -p "$bin_dir"
  install -m 0755 "$source_binary" "$primary_binary"
  ln -sf "mercury" "$compat_binary"

  echo "installed mercury to $primary_binary"
  echo "compatibility alias available at $compat_binary"
}

verify_checksum() {
  local archive_path="$1"
  local checksum_path="$2"
  local expected actual
  expected="$(awk '{print $1}' "$checksum_path")"
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$archive_path" | awk '{print $1}')"
  else
    actual="$(shasum -a 256 "$archive_path" | awk '{print $1}')"
  fi
  if [[ -z "$expected" || "$expected" != "$actual" ]]; then
    echo "checksum mismatch for $(basename "$archive_path"): expected '$expected', got '$actual'" >&2
    exit 1
  fi
  echo "verified SHA-256 $actual"
}

main() {
  local repo="denster32/mercury-cli"
  local bin_dir="${HOME}/.local/bin"
  local requested_version=""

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
  local asset_url="https://github.com/${repo}/releases/download/${tag}/${archive_name}"

  # Global (not local) so the EXIT trap can still see it after main returns.
  MERCURY_INSTALL_TMP="$(mktemp -d)"
  trap 'rm -rf "${MERCURY_INSTALL_TMP:-}"' EXIT
  local temp_dir="$MERCURY_INSTALL_TMP"

  local archive_path="$temp_dir/$archive_name"
  download_release_asset "$asset_url" "$archive_path"
  download_release_asset "${asset_url}.sha256" "${archive_path}.sha256"
  verify_checksum "$archive_path" "${archive_path}.sha256"
  tar -xzf "$archive_path" -C "$temp_dir"
  install_binary "$temp_dir/mercury-${version}-${archive_target}" "$bin_dir"

  cat <<EOF

Release tag: $tag
Archive target: $archive_target

Next steps:
  mercury doctor          # check providers
  claude mcp add mercury -- mercury mcp   # expose to Claude Code as tools

Add $bin_dir to PATH if needed:
  export PATH="$bin_dir:\$PATH"
EOF
}

main "$@"
