#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_SCRIPT="$SCRIPT_DIR/install.sh"

TMP_ROOT="$(mktemp -d)"
SERVER_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]]; then
    kill "$SERVER_PID" >/dev/null 2>&1 || true
    wait "$SERVER_PID" >/dev/null 2>&1 || true
  fi
  rm -rf "$TMP_ROOT"
}
trap cleanup EXIT

detect_target() {
  local os_name arch_name
  os_name="$(uname -s)"
  arch_name="$(uname -m)"
  case "$os_name" in
    Darwin)
      case "$arch_name" in
        arm64|aarch64) printf '%s\n' "aarch64-apple-darwin" ;;
        *) echo "unsupported macOS arch for test: $arch_name" >&2; exit 1 ;;
      esac
      ;;
    Linux)
      case "$arch_name" in
        x86_64|amd64) printf '%s\n' "x86_64-unknown-linux-gnu" ;;
        arm64|aarch64) printf '%s\n' "aarch64-unknown-linux-gnu" ;;
        *) echo "unsupported Linux arch for test: $arch_name" >&2; exit 1 ;;
      esac
      ;;
    *)
      echo "unsupported OS for test: $os_name" >&2
      exit 1
      ;;
  esac
}

TARGET="$(detect_target)"
ASSETS_DIR="$TMP_ROOT/assets"
mkdir -p "$ASSETS_DIR"

build_release_asset() {
  local version="$1"
  local tag="v${version#v}"
  local ver="${tag#v}"
  local root_name="mercury-${ver}-${TARGET}"
  local stage_dir="$TMP_ROOT/stage-${ver}"
  local archive_dir="$ASSETS_DIR/denster32/mercury-cli/releases/download/${tag}"

  mkdir -p "$stage_dir/$root_name" "$archive_dir"
  cat > "$stage_dir/$root_name/mercury" <<EOF
#!/usr/bin/env bash
echo "mercury ${ver}"
EOF
  chmod +x "$stage_dir/$root_name/mercury"

  local archive_path="$archive_dir/${root_name}.tar.gz"
  tar -czf "$archive_path" -C "$stage_dir" "$root_name"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$archive_path" > "${archive_path}.sha256"
  else
    shasum -a 256 "$archive_path" > "${archive_path}.sha256"
  fi
}

build_release_asset "2.0.0-alpha.2"
build_release_asset "2.0.0"

PORT_FILE="$TMP_ROOT/server.port"
HEADERS_LOG="$TMP_ROOT/headers.jsonl"
REQUESTS_LOG="$TMP_ROOT/requests.log"
API_MODE_FILE="$TMP_ROOT/api_mode"
printf '404' > "$API_MODE_FILE"

python3 - "$ASSETS_DIR" "$PORT_FILE" "$API_MODE_FILE" "$HEADERS_LOG" "$REQUESTS_LOG" <<'PY' &
import http.server
import json
import os
import sys

assets_dir, port_file, mode_file, headers_log, requests_log = sys.argv[1:6]


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        with open(requests_log, "a", encoding="utf-8") as fh:
            fh.write(self.path + "\n")

        if self.path.startswith("/repos/") and self.path.endswith("/releases/latest"):
            record = {
                "path": self.path,
                "user_agent": self.headers.get("User-Agent"),
                "accept": self.headers.get("Accept"),
                "authorization": self.headers.get("Authorization"),
            }
            with open(headers_log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")

            with open(mode_file, "r", encoding="utf-8") as fh:
                mode = fh.read().strip()

            if mode == "404":
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b'{"message":"Not Found"}')
            elif mode == "403":
                self.send_response(403)
                self.end_headers()
                self.wfile.write(b'{"message":"API rate limit exceeded"}')
            elif mode == "429":
                self.send_response(429)
                self.end_headers()
                self.wfile.write(b'{"message":"Too Many Requests"}')
            elif mode == "invalid_json":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"not-valid-json")
            elif mode == "missing_tag":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"name":"v2.0.0"}')
            elif mode == "ok":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"tag_name":"v2.0.0"}')
            else:
                self.send_response(500)
                self.end_headers()
            return

        rel_path = self.path.lstrip("/")
        file_path = os.path.join(assets_dir, rel_path)
        if os.path.isfile(file_path):
            with open(file_path, "rb") as fh:
                data = fh.read()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_response(404)
        self.end_headers()


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
with open(port_file, "w", encoding="utf-8") as fh:
    fh.write(str(server.server_address[1]))
server.serve_forever()
PY
SERVER_PID=$!

for _ in $(seq 1 50); do
  [[ -s "$PORT_FILE" ]] && break
  sleep 0.1
done
if [[ ! -s "$PORT_FILE" ]]; then
  echo "test server failed to start" >&2
  exit 1
fi

PORT="$(cat "$PORT_FILE")"
BASE_URL="http://127.0.0.1:${PORT}"

make_restricted_path() {
  local dir="$1"
  shift
  rm -rf "$dir"
  mkdir -p "$dir"
  local cmd resolved
  for cmd in "$@"; do
    resolved="$(command -v "$cmd" 2>/dev/null || true)"
    if [[ -n "$resolved" ]]; then
      ln -sf "$resolved" "$dir/$cmd"
    fi
  done
}

assert_contains() {
  local haystack="$1"
  local needle="$2"
  local label="$3"
  if [[ "$haystack" != *"$needle"* ]]; then
    echo "FAIL [$label]: expected output to contain: $needle" >&2
    echo "--- actual output ---" >&2
    echo "$haystack" >&2
    exit 1
  fi
}

assert_not_contains() {
  local haystack="$1"
  local needle="$2"
  local label="$3"
  if [[ "$haystack" == *"$needle"* ]]; then
    echo "FAIL [$label]: expected output NOT to contain: $needle" >&2
    echo "--- actual output ---" >&2
    echo "$haystack" >&2
    exit 1
  fi
}

BASE_CMDS=(bash cat tar gzip install awk mktemp rm mkdir ln uname basename)

# Test 1: Pinned install succeeds without python3 in PATH
echo "Running test 1: pinned install without python3"
NO_PY_PATH="$TMP_ROOT/path-no-py"
make_restricted_path "$NO_PY_PATH" "${BASE_CMDS[@]}" curl sha256sum
BIN_DIR_1="$TMP_ROOT/bin-1"
out="$(
  PATH="$NO_PY_PATH" \
  MERCURY_GITHUB_BASE_URL="$BASE_URL" \
  MERCURY_GITHUB_API_URL="$BASE_URL" \
  bash "$INSTALL_SCRIPT" --version v2.0.0-alpha.2 --bin-dir "$BIN_DIR_1" 2>&1
)"
[[ -x "$BIN_DIR_1/mercury" ]] || { echo "FAIL [test 1]: mercury not installed" >&2; exit 1; }
[[ -L "$BIN_DIR_1/mercury-cli" ]] || { echo "FAIL [test 1]: mercury-cli symlink missing" >&2; exit 1; }
assert_contains "$out" "Release tag: v2.0.0-alpha.2" "test 1 release tag"
assert_contains "$out" "mercury init --mcp <claude|codex|cursor>" "test 1 mcp guidance"
assert_not_contains "$out" "claude mcp add" "test 1 no hardcoded claude mcp add"
assert_contains "$out" "export PATH=\"$BIN_DIR_1:\$PATH\"" "test 1 path hint shown"

# Test 2: Unpinned install without python3 fails cleanly
echo "Running test 2: unpinned install without python3"
set +e
out="$(
  PATH="$NO_PY_PATH" \
  MERCURY_GITHUB_BASE_URL="$BASE_URL" \
  MERCURY_GITHUB_API_URL="$BASE_URL" \
  bash "$INSTALL_SCRIPT" --bin-dir "$TMP_ROOT/bin-2" 2>&1
)"
status=$?
set -e
[[ "$status" -ne 0 ]] || { echo "FAIL [test 2]: expected non-zero exit" >&2; exit 1; }
assert_contains "$out" "python3" "test 2 mentions python3"
assert_contains "$out" "--version <tag>" "test 2 suggests --version"
assert_not_contains "$out" "Traceback" "test 2 no traceback"

# Test 3: Missing checksum tools fails preflight before any download
echo "Running test 3: missing checksum tools"
: > "$REQUESTS_LOG"
NO_SHA_PATH="$TMP_ROOT/path-no-sha"
make_restricted_path "$NO_SHA_PATH" "${BASE_CMDS[@]}" curl
set +e
out="$(
  PATH="$NO_SHA_PATH" \
  MERCURY_GITHUB_BASE_URL="$BASE_URL" \
  MERCURY_GITHUB_API_URL="$BASE_URL" \
  bash "$INSTALL_SCRIPT" --version v2.0.0-alpha.2 --bin-dir "$TMP_ROOT/bin-3" 2>&1
)"
status=$?
set -e
[[ "$status" -ne 0 ]] || { echo "FAIL [test 3]: expected non-zero exit" >&2; exit 1; }
assert_contains "$out" "missing required checksum tool: sha256sum or shasum" "test 3 error msg"
[[ ! -s "$REQUESTS_LOG" ]] || { echo "FAIL [test 3]: should not download before checksum preflight" >&2; exit 1; }

# Test 4: Missing downloaders fails preflight
echo "Running test 4: missing downloaders"
NO_DL_PATH="$TMP_ROOT/path-no-dl"
make_restricted_path "$NO_DL_PATH" "${BASE_CMDS[@]}" sha256sum
set +e
out="$(
  PATH="$NO_DL_PATH" \
  MERCURY_GITHUB_BASE_URL="$BASE_URL" \
  MERCURY_GITHUB_API_URL="$BASE_URL" \
  bash "$INSTALL_SCRIPT" --version v2.0.0-alpha.2 --bin-dir "$TMP_ROOT/bin-4" 2>&1
)"
status=$?
set -e
[[ "$status" -ne 0 ]] || { echo "FAIL [test 4]: expected non-zero exit" >&2; exit 1; }
assert_contains "$out" "missing required downloader: curl or wget" "test 4 error msg"

# Test 5: HTTP 404 on /releases/latest (prerelease-only repo)
echo "Running test 5: HTTP 404 on /releases/latest"
printf '404' > "$API_MODE_FILE"
set +e
out="$(
  MERCURY_GITHUB_BASE_URL="$BASE_URL" \
  MERCURY_GITHUB_API_URL="$BASE_URL" \
  bash "$INSTALL_SCRIPT" --bin-dir "$TMP_ROOT/bin-5" 2>&1
)"
status=$?
set -e
[[ "$status" -ne 0 ]] || { echo "FAIL [test 5]: expected non-zero exit" >&2; exit 1; }
assert_contains "$out" "no stable release found" "test 5 404 message"
assert_contains "$out" "--version <tag>" "test 5 suggests --version"
assert_not_contains "$out" "Traceback" "test 5 no traceback"

# Test 6: HTTP 403 and 429 rate-limit errors + headers including GITHUB_TOKEN
echo "Running test 6: HTTP 403/429 rate-limit errors and API headers"
: > "$HEADERS_LOG"
printf '403' > "$API_MODE_FILE"
set +e
out="$(
  GITHUB_TOKEN="test-secret-token" \
  MERCURY_GITHUB_BASE_URL="$BASE_URL" \
  MERCURY_GITHUB_API_URL="$BASE_URL" \
  bash "$INSTALL_SCRIPT" --bin-dir "$TMP_ROOT/bin-6a" 2>&1
)"
status=$?
set -e
[[ "$status" -ne 0 ]] || { echo "FAIL [test 6a]: expected non-zero exit" >&2; exit 1; }
assert_contains "$out" "rate limit" "test 6a rate limit message"
assert_contains "$out" "GITHUB_TOKEN" "test 6a suggests GITHUB_TOKEN"
assert_contains "$out" "--version <tag>" "test 6a suggests --version"
assert_not_contains "$out" "Traceback" "test 6a no traceback"

header_line="$(tail -n 1 "$HEADERS_LOG")"
assert_contains "$header_line" '"user_agent": "mercury-cli-installer"' "test 6a User-Agent header"
assert_contains "$header_line" '"accept": "application/vnd.github+json"' "test 6a Accept header"
assert_contains "$header_line" '"authorization": "Bearer test-secret-token"' "test 6a Authorization header"

printf '429' > "$API_MODE_FILE"
set +e
out="$(
  MERCURY_GITHUB_BASE_URL="$BASE_URL" \
  MERCURY_GITHUB_API_URL="$BASE_URL" \
  bash "$INSTALL_SCRIPT" --bin-dir "$TMP_ROOT/bin-6b" 2>&1
)"
status=$?
set -e
[[ "$status" -ne 0 ]] || { echo "FAIL [test 6b]: expected non-zero exit" >&2; exit 1; }
assert_contains "$out" "HTTP 429" "test 6b HTTP 429 message"
assert_contains "$out" "GITHUB_TOKEN" "test 6b suggests GITHUB_TOKEN"
assert_not_contains "$out" "Traceback" "test 6b no traceback"

# Test 7: Malformed JSON and missing tag_name
echo "Running test 7: malformed JSON and missing tag_name"
printf 'invalid_json' > "$API_MODE_FILE"
set +e
out="$(
  MERCURY_GITHUB_BASE_URL="$BASE_URL" \
  MERCURY_GITHUB_API_URL="$BASE_URL" \
  bash "$INSTALL_SCRIPT" --bin-dir "$TMP_ROOT/bin-7a" 2>&1
)"
status=$?
set -e
[[ "$status" -ne 0 ]] || { echo "FAIL [test 7a]: expected non-zero exit" >&2; exit 1; }
assert_contains "$out" "invalid JSON" "test 7a invalid JSON message"
assert_not_contains "$out" "Traceback" "test 7a no traceback"

printf 'missing_tag' > "$API_MODE_FILE"
set +e
out="$(
  MERCURY_GITHUB_BASE_URL="$BASE_URL" \
  MERCURY_GITHUB_API_URL="$BASE_URL" \
  bash "$INSTALL_SCRIPT" --bin-dir "$TMP_ROOT/bin-7b" 2>&1
)"
status=$?
set -e
[[ "$status" -ne 0 ]] || { echo "FAIL [test 7b]: expected non-zero exit" >&2; exit 1; }
assert_contains "$out" "did not include tag_name" "test 7b missing tag_name message"
assert_not_contains "$out" "Traceback" "test 7b no traceback"

# Test 8: Conditional PATH hint (present in PATH, with and without trailing slashes)
echo "Running test 8: conditional PATH hint and trailing-slash normalization"
BIN_DIR_8="$TMP_ROOT/bin-8"
mkdir -p "$BIN_DIR_8"
out="$(
  PATH="${BIN_DIR_8}:${PATH}" \
  MERCURY_GITHUB_BASE_URL="$BASE_URL" \
  MERCURY_GITHUB_API_URL="$BASE_URL" \
  bash "$INSTALL_SCRIPT" --version v2.0.0-alpha.2 --bin-dir "$BIN_DIR_8" 2>&1
)"
assert_not_contains "$out" "export PATH=" "test 8a omits PATH hint when already on PATH"

out="$(
  PATH="${BIN_DIR_8}:${PATH}" \
  MERCURY_GITHUB_BASE_URL="$BASE_URL" \
  MERCURY_GITHUB_API_URL="$BASE_URL" \
  bash "$INSTALL_SCRIPT" --version v2.0.0-alpha.2 --bin-dir "${BIN_DIR_8}///" 2>&1
)"
assert_not_contains "$out" "export PATH=" "test 8b normalizes trailing slashes on bin_dir"

out="$(
  PATH="${BIN_DIR_8}/:${PATH}" \
  MERCURY_GITHUB_BASE_URL="$BASE_URL" \
  MERCURY_GITHUB_API_URL="$BASE_URL" \
  bash "$INSTALL_SCRIPT" --version v2.0.0-alpha.2 --bin-dir "$BIN_DIR_8" 2>&1
)"
assert_not_contains "$out" "export PATH=" "test 8c normalizes trailing slashes on PATH entry"

# Test 9: Unpinned install succeeds when /releases/latest returns valid JSON
echo "Running test 9: unpinned install with valid /releases/latest"
printf 'ok' > "$API_MODE_FILE"
BIN_DIR_9="$TMP_ROOT/bin-9"
out="$(
  MERCURY_GITHUB_BASE_URL="$BASE_URL" \
  MERCURY_GITHUB_API_URL="$BASE_URL" \
  bash "$INSTALL_SCRIPT" --bin-dir "$BIN_DIR_9" 2>&1
)"
[[ -x "$BIN_DIR_9/mercury" ]] || { echo "FAIL [test 9]: mercury not installed" >&2; exit 1; }
assert_contains "$out" "Release tag: v2.0.0" "test 9 resolved latest tag"

# Test 10: Network error on /releases/latest fails cleanly without traceback
echo "Running test 10: network error on /releases/latest"
set +e
out="$(
  MERCURY_GITHUB_BASE_URL="$BASE_URL" \
  MERCURY_GITHUB_API_URL="http://127.0.0.1:1" \
  bash "$INSTALL_SCRIPT" --bin-dir "$TMP_ROOT/bin-10" 2>&1
)"
status=$?
set -e
[[ "$status" -ne 0 ]] || { echo "FAIL [test 10]: expected non-zero exit" >&2; exit 1; }
assert_contains "$out" "failed to resolve latest release" "test 10 network error message"
assert_contains "$out" "--version <tag>" "test 10 suggests --version"
assert_not_contains "$out" "Traceback" "test 10 no traceback"

# Test 11: shasum fallback when sha256sum is absent
if command -v shasum >/dev/null 2>&1; then
  echo "Running test 11: shasum fallback without sha256sum"
  SHASUM_ONLY_PATH="$TMP_ROOT/path-shasum-only"
  make_restricted_path "$SHASUM_ONLY_PATH" "${BASE_CMDS[@]}" curl shasum perl
  BIN_DIR_11="$TMP_ROOT/bin-11"
  out="$(
    PATH="$SHASUM_ONLY_PATH" \
    MERCURY_GITHUB_BASE_URL="$BASE_URL" \
    MERCURY_GITHUB_API_URL="$BASE_URL" \
    bash "$INSTALL_SCRIPT" --version v2.0.0-alpha.2 --bin-dir "$BIN_DIR_11" 2>&1
  )"
  [[ -x "$BIN_DIR_11/mercury" ]] || { echo "FAIL [test 11]: mercury not installed via shasum" >&2; exit 1; }
  assert_contains "$out" "verified SHA-256" "test 11 verified checksum with shasum"
fi

echo "All install.sh tests passed!"
