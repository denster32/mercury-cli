# Using mercury from an AI agent

`mercury` is a fast, cheap worker model (a diffusion LLM when one is configured). You stay the planner and reviewer; mercury does the typing. Paste this file into your agent's instructions, or use the MCP server (`mercury mcp`), which describes the same tools natively.

## When to delegate

Delegate when **you already know exactly what the change is** and it is mostly mechanical:

- the same change across many files (renames, API migrations, logging/import swaps, adding a field everywhere)
- rewriting one function or region to a clear spec (`--lines START:END`, `--regex PATTERN`, or `--symbol NAME`)
- filling an obvious hole: a trait impl, a match arm per variant, a serializer, a test body
- boilerplate, fixtures, test data, docstrings, commit messages, first drafts

Do it yourself when the change needs investigation, design decisions, multi-step reasoning across files, or is a 1–3 line tweak you can make with your own edit tool faster than writing the instruction.

## How to call it

```bash
# 1. Preview (default): prints a unified diff (or `mercury: no change to <path>` on stderr), touches nothing
mercury edit path/a.rs path/b.rs -i "<precise instruction>"
mercury edit path/big.rs --symbol parse_config -i "<precise instruction>"
mercury edit path/*.rs --regex "struct Config\s*\{[^}]*\}" -i "<precise instruction>"
cat path/a.rs | mercury edit - --filename path/a.rs -i "<precise instruction>"   # stdin filter mode: writes edited code to stdout

# 2. Apply with a safety net: writes, runs the check, rolls back ALL files if it fails (supports files, directories, and quoted globs)
mercury edit "path/**/*.rs" -i "<precise instruction>" --verify "cargo check -q" --verify-timeout 120 --verify-retries 2

# 3. Infill: put one or more `MERCURY:FILL <what goes here>` comment lines across files, directories, or globs (directories/globs skip unmarked files)
mercury fill path/a.py path/b.py -c path/types.py --verify "pytest -q"
mercury fill --watch --write --interval-ms 400 "src/**/*.rs"  # poll files, directories, or globs for saves containing MERCURY:FILL (defaults to `.`; NDJSON with --json)
cat path/a.py | mercury fill - --filename path/a.py                              # stdin filter mode: writes filled code to stdout

# 4. Many independent jobs at once (supports --verify with rollback, --fail-fast, and --failed-out replay)
mercury batch jobs.jsonl --verify "cargo check -q" --failed-out failed.jsonl
mercury batch jobs.jsonl --write --fail-fast --failed-out failed.jsonl

# Free-form generation (stdin works)
mercury gen --code "..." -c path/for/context.rs -c "src/types/*.rs"
mercury gen --schema schema.json -o fixtures.json "20 realistic user fixtures"  # structured JSON written atomically
mercury gen --stream "explain this stack trace" < trace.txt   # SSE plain text; cannot combine with --code, --schema, --json, --output, or --dry-run
mercury gen --continue "Add pagination"                       # replay the latest `mercury gen` thread (or `--cid <ID>` / `--conversation <ID>`)

# Interactive multi-turn chat REPL (human-facing; rejects --json and --dry-run)
mercury chat -c src/main.rs --system "Be concise"             # streams by default (--no-stream disables); slash commands: /help, /reset, /multi or """, /exit, /quit, Ctrl-D
mercury chat --continue                                       # resume latest saved thread (or `--cid <ID>` / `--conversation <ID>`) when `history = true`

# 5. Benchmark configured providers before a batch (table or --json)
mercury bench --json
mercury bench --provider local --profile fast --runs 3 --max-cost 0.05

# 6. Setup, inspection, request logs, and shell completions
mercury init                         # interactive wizard in a TTY, or static ./.mercury.toml non-interactively (--global, --config PATH, --non-interactive / --yes / -y)
mercury init --mcp codex --dry-run   # or claude / cursor / vscode / windsurf / gemini / zed (add --global where supported)
mercury providers                                 # or `mercury providers --verbose` (-v) for extra/profile params, `--models` for live model summaries
mercury models                                    # query GET {base_url}/models across ready providers (-p/--provider, repeatable -q/--query, --json)
mercury templates                                 # list configured prompt templates offline (or `mercury templates show NAME --json`)
mercury config                                                     # merged settings (including history), [logging], [cache], instructions (-v for full text), sources, and redacted providers (default: show)
mercury config show --json
mercury config path --json
mercury config get cache.enabled --json                            # read an effective setting value and source layer
mercury config set history true --json                             # validate and update a setting atomically (--global, --project, or --config)
mercury config unset --project max_cost_usd --json                 # remove a setting from the target file and clean up empty tables
mercury doctor
mercury keys list --json
mercury logs --stats --since 24h
mercury cache stats --json
mercury undo --list --json           # list retained undo snapshots (ID, timestamp, command, files)
mercury undo --diff                  # preview unified revert diffs without modifying disk (respects --color)
mercury undo --dry-run --json        # preview/restore the most recent write run (--id <ID> targets a specific snapshot; --force overrides drift)
mercury completions zsh
```

Useful flags:

- `--profile NAME` (or `MERCURY_PROFILE`): pick a sampler profile defined in config (`mercury providers` lists them)—e.g. `--profile fast` for a cheap first draft and `--profile careful` for a slower, more accurate pass.
- `--extra KEY=VALUE` (repeatable): merge an extra field into the request body (e.g. `--extra steps=32`; values are parsed as JSON when possible).
- `--max-cost USD`: stop issuing requests once the invocation spends this many USD.
- `--config PATH`: use an explicit config file instead of global + project config (for `mercury init --config PATH`, writes the starter config to `PATH` and cannot be combined with `--global`; with `init --mcp`, loads custom providers from `PATH` and forwards `MERCURY_CONFIG`, with or without `--global`).
- `--color auto|always|never`: control ANSI color on unified diffs (`auto` respects `NO_COLOR` and only colors a terminal; applies to `edit`, `fill`, `undo`, and `init --dry-run`).
- `--dry-run`: preview resolved targets, assembled prompts, and worst-case USD cost without sending HTTP requests, modifying files, or running `--verify` (for `edit`, `fill`, `gen`, `batch`, `mcp`, `undo`, and `init`, including `init --mcp`).
- `--no-log` (or `MERCURY_NO_LOG=1`): disable appending to the JSONL request log for this invocation.
- `--cache` (or `MERCURY_CACHE=1`, or `[cache] enabled = true` in config): reuse cached completions on disk for identical requests with zero billed cost (`$XDG_CACHE_HOME/mercury/responses` or `MERCURY_CACHE_DIR`; default 14-day TTL). Always bypassed by `bench`, `doctor`, and `--dry-run`.
- `--no-cache`: bypass the disk response cache for this invocation, overriding `MERCURY_CACHE` and `[cache] enabled = true`.
- `--no-progress`: disable live single-line ANSI progress updates on stderr during TTY `edit`, `fill`, and `batch` runs (automatically suppressed when stderr is not a TTY or when `--quiet`, `--json`, or `--verbose` is set).
- `-q` / `--quiet`: suppress non-error status lines (`wrote`, `reverted`, `no change`, `verify passed`, stats summaries, `doctor` config headers/hints, and `init` next steps) while keeping error and failure output.
- `-v` / `--verbose` (or `MERCURY_VERBOSE`): emit redacted HTTP diagnostics (URL, model, status, retries, `stream_options`/`response_format` downgrades, cooldown skips, fallbacks, and error bodies up to 4096 bytes) on stderr without affecting stdout or `--json` output (conflicts with `-q`/`--quiet`). Subcommand `--help` and shell completions list only supported global flags; explicitly passing an unsupported flag on the CLI exits `2`, while ambient environment variables (`MERCURY_PROVIDER`, `MERCURY_VERBOSE`, etc.) do not fail unrelated subcommands.
- `-c` / `--context PATH_OR_GLOB` (repeatable on `edit`, `fill`, and `gen`, and `context` in CLI `batch`): include read-only reference files, directories, glob patterns (`*`, `**`, `?`, `[...]`), or `http://`/`https://` URLs (15s timeout, max 5 redirects, 512 KiB cap, `text/html` stripped to plain text, SSRF-guarded against loopback/private/link-local IPs; disabled by default in `mercury mcp`).
- `--include-ignored` (on `edit`, `fill`, and `gen`): include `.gitignore`-ignored and hidden files when expanding target, `--context`, or `--watch` directories or globs (`.git`, `target`, `node_modules`, and the 64-file / 512 KiB caps still apply).
- `fill --watch [--interval-ms MS]`: poll watched files, directories, or globs (defaults to `.` when no paths are given; default `--interval-ms 400`, minimum `100`; honors `--include-ignored`) for saves containing `--marker`, debouncing rapid saves and suppressing self-writes; emits one compact JSON `RunReport` line (NDJSON) per cycle under `--json`, honors `--write`, `--verify`, `--dry-run`, `--require-clean-git` (and config `require_clean_git = true`, skipping dirty/untracked writes and suppressing repeat failures until content changes), and `--max-cost` (conflicts with `--confirm`), exits `0` on Ctrl+C/SIGTERM, and on `--max-cost` stops exits `4` when at least one file succeeded or `1` when none did (emitting a compact `budget_exceeded` JSON error line if stopped pre-cycle under `--json`).
- `--system TEXT` / `--system-file PATH` (on `edit`, `fill`, and `gen`; mutually exclusive): pass a per-call system rule inline or from a UTF-8 file (appended after the built-in edit/fill system prompt, any project instructions from `.mercury.toml`, and any `--template` system prompt).
- `--prompt-file PATH` (on `gen`; conflicts with positional `PROMPT`): read the prompt from a UTF-8 file (still appends piped stdin when present).
- `--instruction-file PATH` (on `edit`, conflicts with `-i`/`--instruction`; on `fill`, conflicts with `--hint`): read a multi-line edit instruction or fill hint from a UTF-8 file without consuming stdin (compatible with `--confirm` and stdin target mode `-`).
- `--template NAME` and `--var KEY=VALUE` (repeatable, on `edit`, `fill`, and `gen`; also `template` and `vars` fields in `mercury batch` JSONL): apply a `[templates.<name>]` bundle from `~/.config/mercury/config.toml` or `.mercury.toml` (project templates override global ones of the same name), rendering `{{var}}` placeholders from `--var` then `defaults`. Explicit CLI flags override template defaults; `--system` / `--system-file` appends after template `system` and positional/stdin/`--prompt-file` prompts append after template `prompt`. Works with `--dry-run`.
- `--no-instructions` (on `edit`, `fill`, `gen`, and `batch`): skip persistent `instructions` / `instructions_file` from `.mercury.toml` and global `config.toml` for this call (still honors an explicit `--system` or `--system-file`).
- `edit --max-tokens N`: cap completion tokens per file (default is sized from the rewritten region).
- `--no-edit-guards` (on `edit` and `batch`): bypass post-merge edit safety guards (placeholder markers, severe truncation, dropped imports) for intentional large deletions.
- `batch --failed-out PATH`: atomically write the original trimmed JSONL lines for failed, skipped, or `--verify`-reverted jobs in input order for direct replay (`mercury batch failed.jsonl`), or write an empty file when all jobs succeed. `PATH` is validated pre-flight (including under `--dry-run`, exiting with code `2` on invalid targets without modifying disk; writes are skipped in `--dry-run`). If writing `PATH` fails after batch execution, all batch results and verification status are still emitted while exiting with code `1` (under `--json`, the single report sets `ok: false` and includes an additive top-level `error` field).
- `batch --fail-fast`: stop dispatching new queued jobs after the first failure or truncation (already in-flight jobs finish cleanly; unstarted jobs emit `{"id": ..., "ok": false, "error": "skipped due to --fail-fast"}`).
- `--verify-timeout SECS`: seconds before `--verify` is killed (default `600`; applies to `edit`, `fill`, `batch`, and `mcp`).
- `--verify-retries N`: opt-in bounded repair retries (`0`-`5`, default `0`; requires `--verify`; CLI `edit`, `fill`, and `batch`). When `--verify` fails, feeds the failed candidate and verification `output_tail` back to the model (preserving `--lines`, `--regex`, and `--symbol` edit scopes and aborting if range resolution fails), writes atomically, and re-runs `--verify`, enforcing `--max-cost` and shutdown signals before every attempt; saves one undo snapshot on pass or rolls back every touched file to its pre-run content on final failure. When enabled, surfaces `retries_used`, `stop_reason` (`passed`, `retries_exhausted`, `budget_exceeded`, `user_declined`, `interrupted`, `repair_error`, `write_error`), and `repair_errors` on stderr and in `--json` `verify` output (omitted when `--verify-retries 0`).
- `--confirm` (on `edit`, `fill`, and `batch`): interactively review each changed file's diff and prompt `[y/N/a/q]` on stderr before writing approved files atomically (requires a TTY on stdin; conflicts with `--write`, `--json`, `fill --watch`, `edit -`, `fill -`, `edit -i -`, and stdin `batch`; combinable with `--verify` and `--verify-retries`—repairs run only on approved files, prompt before writing each repair diff, and roll back with `stop_reason=user_declined` if any repair diff is declined).
- `--require-clean-git` (on `edit`, `fill`, `batch`, and `gen --output`; or `require_clean_git = true` in `.mercury.toml`): before writing, run `git status --porcelain -- <targets>` and abort with `dirty_git` before calling the provider if any target has uncommitted or untracked changes. Rejected with exit code `2` on `gen` without `--output`.
- `--auto-commit` / `--no-auto-commit` / `--commit-message MSG` (on `edit`, `fill`, and `batch`; or `auto_commit = true` in `.mercury.toml`, default `false`): after atomic writes succeed and `--verify` passes (when set), stage and commit only the exact files written by Mercury (`git add` + `git commit --only`), leaving unrelated staged and unstaged changes untouched. When `--commit-message` is omitted, builds a deterministic commit subject capped at 72 characters; passing `--commit-message` implies `--auto-commit` unless `--no-auto-commit` is set. Never runs during `--dry-run`, preview mode, stdin filter mode, or after a failed `--verify`. If `git` fails, verified files and the undo snapshot are preserved on disk and Mercury exits with code `1`.
- `--no-undo` (on `edit`, `fill`, `batch`, and `gen --output`; or `undo = false` in `.mercury.toml`): skip saving a pre-write undo snapshot for this run (enabled by default on `--write` and `gen --output` runs; writes print a concise `run \`mercury undo\` to revert` stderr hint unless `--quiet` or `--json` is set). Rejected with exit code `2` on `gen` without `--output`.
- `undo [--list] [--id SNAPSHOT_ID] [--diff] [--dry-run] [--force] [--json]`: inspect, restore overwritten files, or remove newly created files from unconsumed write runs (`edit`, `fill`, `batch`, or `gen --output`) in the current workspace from `$XDG_STATE_HOME/mercury/undo/` (or `~/.local/state/mercury/undo/`). `--list` shows all retained snapshots (up to 20, newest first); `--id <ID>` targets a specific snapshot; `--diff` and `--dry-run` render colorized unified revert diffs without modifying disk or consuming the snapshot; partial multi-file restore retries are idempotent without `--force`. Refuses to overwrite or delete files modified on disk after mercury wrote them unless `--force` is passed. Under `--json`, `UndoReport` includes an optional `removed` array (omitted when empty) and an optional `diffs` array (on `--diff` / `--dry-run`) alongside `restored`. Outside a git repository, snapshots are scoped to the exact working directory where the write ran.
- `gen --schema SCHEMA_OR_FILE`: enforce structured JSON output matching a JSON Schema (file path or inline JSON object; conflicts with `--code` and `--stream`).
- `gen -o` / `--output PATH`: write complete, non-empty generated output atomically to a file (conflicts with `--stream`; honors `--require-clean-git`, `--no-undo`, and `.mercury.toml` `require_clean_git` / `undo` settings).
- `gen --stream`: stream tokens as plain text (SSE). Cannot be combined with `--code`, `--schema`, `--json`, `--output`, or `--dry-run`.
- `gen --continue` / `gen --cid ID` (alias `--conversation ID`): continue the latest or a specific `mercury gen` conversation thread stored privately as per-conversation append-only `<cid>.jsonl` files (`0o600` on Unix, secret-redacted) inside `$XDG_STATE_HOME/mercury/conversations/` (`0o700`, or sibling directory of `MERCURY_CONVERSATIONS_FILE`, with automatic lazy migration from legacy `conversations.jsonl`). History is opt-in: nothing is saved unless config sets `history = true` (otherwise `--continue` / `--cid` exit `2`), and `--no-log` / `MERCURY_NO_LOG=1` skip saving even when it is on. Surfaces `conversation_id` in stderr stats and `--json` output; `--dry-run` previews replayed turns without writing.
- `--json`: emit a pretty-printed structured report (and pretty-printed `{ "ok": false, "error": ... }` envelopes on errors) on stdout—per-file `ok`, `changed`, `written`, `reverted`, `diff`, `error`, plus `usage` (tokens, `cost_usd`), `verify` (command, `passed`, `output_tail`), and optional `commit` (`hash`, `message`) when `--auto-commit` creates a commit. `init --json` emits `ok`, `path`, `dry_run`, `changed`, and `written`. Supported on all commands except `completions`, `gen --stream`, and `mcp`.
- `providers [-p|--provider NAME] [-v|--verbose] [--models]`: list configured providers (optionally filtered to one with `--provider`) with pricing (`$in/$out` or `unpriced`), `usage-cost` billing mode, `timeout <N>s`, missing key env var names (`no $VAR`), and profile names; pass `--verbose` to also print `extra` fields and per-profile parameter values. Under `--json`, each provider object includes `name`, `base_url`, `model`, `diffusion`, `api_key_env`, `profiles`, `ready`, `price_in_per_mtok`, `price_out_per_mtok`, `request_usage_cost`, `timeout_secs`, `extra`, and `profile_params`. Default `providers` is offline (`"ok": true`, exit `0`); pass `--models` to probe ready providers' `/models` endpoints and append live model summaries (warning `[configured \`<model>\` not listed]` when absent from the full live list; under `--json`, adding `models_status`, `live_models`, `configured_model_available`, optional `models_latency_ms`/`models_detail`/`models_error`, and structured `error_code`/`retryable`/`http_status`/`retry_after_ms` on error rows, with top-level `ok` and exit codes aligned with `models`: `0` ok, `4` partial failure, `1` all failed or zero ready providers).
- `models [-p PROVIDER] [-q TERM]... [--json]`: query `GET {base_url}/models` concurrently across all configured providers (or one named with `-p`/`--provider`), skipping unready providers (`not_configured` / `missing_key`) without network calls. Repeatable `-q`/`--query` applies case-insensitive substring matching (all terms must match). Marks the configured `provider.model` in human output and emits `ok`, `queries`, and per-provider `name`, `base_url`, `configured_model`, `configured_model_available`, `status`, `models`, optional `latency_ms`/`detail`/`error`, and structured `error_code`/`retryable`/`http_status`/`retry_after_ms` on error rows under `--json` (exits `0` on success, `4` on partial failure, `1` when all targeted providers fail or are unready, `2` on unknown `-p`).
- `doctor [-p|--provider NAME] [-j|--concurrency N] [-q|--quiet]`: check configuration and probe selected providers concurrently (bounded by `--concurrency`); `-q` suppresses the config header and setup hints.
- `templates [show NAME]`: list configured prompt templates (`[templates.<name>]`) with their config source layer (`global`, `project`, or `explicit`), variables, and summary, or inspect a single template offline (`--json` supported).
- `config [show|path]`: inspect merged settings, effective `[logging]` settings (including `MERCURY_NO_LOG` / `MERCURY_LOG_FILE` `env` overrides), active `instructions`/`instructions_file` (truncated preview by default, full text with `-v`/`--verbose`), merged `[aliases]` (built-in `mini`, `flash`, `deepseek` plus config overrides; `--model` / `MERCURY_MODEL` resolve aliases in a single step across `gen`, `edit`, `fill`, `batch`, `bench`, `doctor`, and `models`, while an explicit `--provider` / `MERCURY_PROVIDER` keeps precedence over any `provider:` prefix in the alias target), per-setting source attribution (`preset`, `global`, `project`, `explicit`, `env`), redacted provider config (`show`, default), or resolved global/project/explicit config paths (`path`) completely offline (supports `--json` with structured `logging`, `instructions`, and `aliases` objects, and `--config`).
- `bench [--runs N]`: probe every ready configured provider concurrently (bounded by `-j` / `--concurrency` or config `concurrency`, or one named with `--provider`) using a built-in code-edit micro-probe, honoring `--profile`, `--extra`, `--model`, `--temperature`, `--max-cost`, and `--quiet`. Under `--json`, emits `ok`, `runs`, `spent_usd`, and per-provider `name`, `model`, `diffusion`, `profile`, `status`, `completed_runs`, `latency_ms`, `tokens_per_sec`, `prompt_tokens`, `completion_tokens`, `cost_usd`, `quality_ok`, and `truncated` (plus `detail` on errors or unready providers).
- `logs [-n N] [--provider P] [--model M] [--since DURATION_OR_ISO] [--status ok|error] [--source cli|mcp] [--query TEXT] [-r|--response] [-x|--extract] [--stats] [--json] [path|clear]`: inspect, filter, search, extract responses from, or summarize persisted JSONL request logs (path precedence: `$MERCURY_LOG_FILE`, `[logging].path`, `$XDG_STATE_HOME/mercury/logs.jsonl`, or `~/.local/state/mercury/logs.jsonl`; leading `~`/`~/` expands via `HOME`/`USERPROFILE` for `MERCURY_LOG_FILE`, `[logging].path`, and `instructions_file`, and relative `[logging].path` resolves against its declaring config file). `--query TEXT` performs case-insensitive substring search across `prompt`, `response`, `error`, and `error_code` (compatible with `--stats`). `-r`/`--response` prints the raw response text of the most recent matching entry, and `-x`/`--extract` prints its first fenced code block (or trimmed response when unfenced); both exit with code `2` if no matching entry has a non-empty response (hinting to enable `[logging] content = "full"` or `"preview"` when `content = "none"`), and cannot be combined with each other, `--stats`, or `--json`. Human output distinguishes disabled logging, missing files, empty files, filter misses, and malformed JSONL lines (warning on stderr when malformed lines are skipped alongside valid entries unless `--quiet` or `--json` is set). Under `--json`, both list and `--stats` reports include `logging_enabled`, `exists`, `total_entries`, `skipped_lines`, and optional `empty_reason` (`"logging_disabled"`, `"file_missing"`, `"empty_file"`, `"no_matches"`, or `"all_corrupt"` when empty).
- `keys <set NAME|list|remove NAME|path> [--json]`: save, list (with masked previews and active source status), remove, or locate user-scoped API keys in a `0o600` `keys.json` file (`$MERCURY_KEYS_FILE`, `$XDG_CONFIG_HOME/mercury/keys.json`, or `~/.config/mercury/keys.json`). `set` reads secrets from a hidden TTY prompt or piped stdin (never positional arguments), and process environment variables always take precedence over stored keys.
- `cache <stats|prune|clear|path> [--json]`: inspect entry counts and disk usage, prune expired and invalid entries while keeping valid files, clear all cached response files, or print the resolved disk response cache directory (`$MERCURY_CACHE_DIR`, `[cache].dir`, `$XDG_CACHE_HOME/mercury/responses`, or `~/.cache/mercury/responses`). Non-JSON output formats sizes in `B`/`KiB`/`MiB`/`GiB`; `--json` keeps exact integer `bytes`/`freed_bytes`.
- `completions <SHELL>`: print a shell completion script (`bash`, `zsh`, `fish`, `powershell`, or `elvish`).

## MCP setup and tools

`mercury mcp` serves newline-delimited JSON-RPC 2.0 over stdio. It accepts global flags such as `--profile`, `--provider`, `--config`, `--temperature`, `--max-cost`, and `--dry-run` (forcing dry-run previews for every tool call), plus `--verify-timeout` (for example `mercury mcp --profile fast --max-cost 0.50 --verify-timeout 120` or `mercury mcp --dry-run`). When a `tools/call` request for `mercury_generate` includes `_meta.progressToken` (and dry-run is not active), the server streams text deltas as MCP `notifications/progress` messages (`progressToken`, `progress`, `message`).

### Client setup

Automated setup (resolves the absolute `mercury` binary path via `current_exe()`, forwards any set `ZENMUX_API_KEY`, `OPENROUTER_API_KEY`, `MERCURY_LOCAL_URL`, or `MERCURY_LOCAL_MODEL` env vars, writes atomically, and preserves existing servers):

In project-scoped files (`.mcp.json`, `.cursor/mcp.json`, `.vscode/mcp.json`, `.gemini/settings.json`, `.zed/settings.json`), API keys are never written as literal values (`${OPENROUTER_API_KEY}` for Claude Code and Gemini CLI, `${env:OPENROUTER_API_KEY}` for Cursor and VS Code, and omitted for Zed so it inherits them from the shell); `--global`, Codex, and Windsurf configs store the values.

```bash
mercury init --mcp claude              # .mcp.json (or ~/.claude.json with --global)
mercury init --mcp codex               # ~/.codex/config.toml
mercury init --mcp cursor              # .cursor/mcp.json (or ~/.cursor/mcp.json with --global)
mercury init --mcp vscode              # .vscode/mcp.json (project-scoped only)
mercury init --mcp windsurf            # ~/.codeium/windsurf/mcp_config.json
mercury init --mcp gemini              # .gemini/settings.json (or ~/.gemini/settings.json with --global)
mercury init --mcp zed                 # .zed/settings.json (or ~/.config/zed/settings.json with --global)
mercury init --mcp cursor --dry-run    # preview changes with redacted secrets
mercury init --mcp codex --json        # structured JSON report (never echoes secret values)
mercury init --mcp claude --config custom.toml  # load custom providers and forward MERCURY_CONFIG (works with --global)
```

Re-running is idempotent; pass `--force` to update a differing existing `mercury` entry.

Manual snippets if you prefer editing configs by hand:

**Claude Code**:

```bash
claude mcp add mercury -- mercury mcp
```

**Codex** (`~/.codex/config.toml`):

```toml
[mcp_servers.mercury]
command = "mercury"
args = ["mcp"]

[mcp_servers.mercury.env]
ZENMUX_API_KEY = "your-zenmux-key"
# OPENROUTER_API_KEY = "your-openrouter-key"
# MERCURY_LOCAL_URL = "http://127.0.0.1:30000/v1"
```

**Cursor** (`.cursor/mcp.json`):

```json
{
  "mcpServers": {
    "mercury": {
      "command": "mercury",
      "args": ["mcp"],
      "env": {
        "ZENMUX_API_KEY": "your-zenmux-key"
      }
    }
  }
}
```

> **Environment and paths:** MCP clients often launch servers with a stripped `PATH` and without shell profile exports. Put `ZENMUX_API_KEY`, `OPENROUTER_API_KEY`, or `MERCURY_LOCAL_URL` in the client's `env` block, and use an absolute path to the `mercury` binary (for example `/Users/you/.cargo/bin/mercury` or `/usr/local/bin/mercury`) if the client cannot find `mercury`. `mercury_edit` and `mercury_fill` resolve file paths relative to the MCP server's working directory.

### Tool schemas

Note the parameter names that differ from CLI flags: MCP accepts both `context_files` and its alias `context` (CLI: `-c` / `--context`), and `mercury_generate` accepts both `code_only` and its alias `code` (CLI: `--code`). Passing both a primary key and its alias in the same call is rejected with JSON-RPC `-32602`. Deterministic caller mistakes (unknown `profile`, invalid context globs, invalid/missing JSON `schema`, empty `jobs: []`, or invalid argument combinations) return JSON-RPC `-32602` (`Invalid params`), while runtime I/O or provider errors (such as a missing context file) return `result.isError: true`.

#### `mercury_edit`

Apply one instruction to one or more files in parallel.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `files` | `string[]` | yes | — | File paths, directories, or glob patterns to edit (relative to the server's working directory; `.gitignore`-aware, capped at 64 expanded files). |
| `instruction` | `string` | yes | — | Precise description of the change. |
| `lines` | `string` | no | — | 1-based inclusive `START:END` range for a single file; only that region is rewritten (conflicts with `regex`/`symbol`, rejected when `files` expands to more than one path). |
| `regex` | `string` | no | — | Regular expression (`regex-lite`) selecting a unique region's enclosing lines (conflicts with `lines`/`symbol`). |
| `symbol` | `string` | no | — | Symbol declaration name selecting a unique brace- or indent-delimited block (conflicts with `lines`/`regex`). |
| `context_files` | `string[]` | no | `[]` | Read-only reference files, directories, or glob patterns to include (CLI: `-c` / `--context`; alias: `context`). |
| `context` | `string[]` | no | `[]` | Alias for `context_files` (cannot be combined with `context_files`). |
| `include_ignored` | `boolean` | no | `false` | Include `.gitignore`-ignored and hidden files when expanding target or `context_files` directories or globs (CLI: `--include-ignored`). |
| `max_tokens` | `integer` | no | — | Maximum completion tokens per file for the edit (CLI: `--max-tokens`). |
| `temperature` | `number` | no | — | Optional sampling temperature override (defaults to server `-t` / `--temperature`). |
| `write` | `boolean` | no | `false` | Write changes to disk; otherwise returns preview diffs only. |
| `verify` | `string` | no | — | Shell command run after writing; non-zero exit reverts every file. Implies `write=true`. |
| `verify_timeout` | `integer` | no | `600` | Seconds before `verify` is killed (defaults to server `--verify-timeout`, `600`s). |
| `profile` | `string` | no | — | Optional sampler profile name defined under `[providers.NAME.profiles.PROFILE]`. |
| `provider` | `string` | no | — | Optional provider name (or `auto`) to route this call to (CLI: `-p` / `--provider`). |
| `model` | `string` | no | — | Optional model ID override for this call (CLI: `-m` / `--model`). |
| `max_cost` | `number` | no | — | Optional USD spend cap for this call (must be positive and cannot exceed the server's `--max-cost` / `max_cost_usd` ceiling). |
| `system` | `string` | no | — | Optional extra instructions appended to the edit system prompt (CLI: `--system`). |
| `no_instructions` | `boolean` | no | `false` | Skip project and global config instructions for this call (CLI: `--no-instructions`). |
| `skip_safety_guards` | `boolean` | no | `false` | Bypass post-merge edit safety guards (placeholder markers, severe truncation, dropped imports) for intentional large deletions (CLI: `--no-edit-guards`). |
| `require_clean_git` | `boolean` | no | `false` | Refuse to write if any target file has uncommitted or untracked git changes; also active when `require_clean_git = true` in `.mercury.toml` (CLI: `--require-clean-git`). |
| `auto_commit` | `boolean` | no | config (`false`) | Stage and commit only the written files after verified writes; overrides `.mercury.toml` `auto_commit` (CLI: `--auto-commit` / `--no-auto-commit`). |
| `commit_message` | `string` | no | — | Custom git commit message when auto-committing; implies `auto_commit=true` unless `auto_commit=false` (CLI: `--commit-message`). |
| `no_undo` | `boolean` | no | `false` | Skip saving a pre-write undo snapshot for this call; snapshots are enabled by default when `undo = true` in `.mercury.toml` (CLI: `--no-undo`). |
| `dry_run` | `boolean` | no | `false` | Preview resolved targets, assembled prompts, and estimated worst-case USD cost without calling a model, writing files, or running `verify` (CLI: `--dry-run`). |

#### `mercury_fill`

Infill one or more lines containing the marker (default `MERCURY:FILL`) across one or more files in parallel. Pass either `file` or `files`, not both.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `file` | `string` | one of `file`/`files` | — | Single file path, directory, or glob pattern to fill (relative to the server's working directory; mutually exclusive with `files`; directories/globs skip unmarked files). |
| `files` | `string[]` | one of `file`/`files` | — | File paths, directories, or glob patterns to fill in parallel (relative to the server's working directory; mutually exclusive with `file`; directories/globs skip unmarked files). |
| `hint` | `string` | no | — | What belongs in each hole (otherwise uses text after the marker on its line). |
| `marker` | `string` | no | `"MERCURY:FILL"` | Marker text to locate and replace. |
| `context_files` | `string[]` | no | `[]` | Read-only reference files, directories, or glob patterns to include (CLI: `-c` / `--context`; alias: `context`). |
| `context` | `string[]` | no | `[]` | Alias for `context_files` (cannot be combined with `context_files`). |
| `include_ignored` | `boolean` | no | `false` | Include `.gitignore`-ignored and hidden files when expanding target or `context_files` directories or globs (CLI: `--include-ignored`). |
| `max_tokens` | `integer` | no | — | Maximum completion tokens per hole for the fill. |
| `temperature` | `number` | no | — | Optional sampling temperature override (defaults to server `-t` / `--temperature`). |
| `write` | `boolean` | no | `false` | Write changes to disk; otherwise returns preview diffs only. |
| `verify` | `string` | no | — | Shell command run after writing; non-zero exit reverts every file. Implies `write=true`. |
| `verify_timeout` | `integer` | no | `600` | Seconds before `verify` is killed (defaults to server `--verify-timeout`, `600`s). |
| `profile` | `string` | no | — | Optional sampler profile name defined under `[providers.NAME.profiles.PROFILE]`. |
| `provider` | `string` | no | — | Optional provider name (or `auto`) to route this call to (CLI: `-p` / `--provider`). |
| `model` | `string` | no | — | Optional model ID override for this call (CLI: `-m` / `--model`). |
| `max_cost` | `number` | no | — | Optional USD spend cap for this call (must be positive and cannot exceed the server's `--max-cost` / `max_cost_usd` ceiling). |
| `dry_run` | `boolean` | no | `false` | Preview resolved marker lines, assembled prompts, and estimated worst-case USD cost without calling a model, writing files, or running `verify` (CLI: `--dry-run`). |
| `system` | `string` | no | — | Optional extra instructions appended to the fill system prompt (CLI: `--system`). |
| `no_instructions` | `boolean` | no | `false` | Skip project and global config instructions for this call (CLI: `--no-instructions`). |
| `require_clean_git` | `boolean` | no | `false` | Refuse to write if any target file has uncommitted or untracked git changes; also active when `require_clean_git = true` in `.mercury.toml` (CLI: `--require-clean-git`). |
| `auto_commit` | `boolean` | no | config (`false`) | Stage and commit only the written files after verified writes; overrides `.mercury.toml` `auto_commit` (CLI: `--auto-commit` / `--no-auto-commit`). |
| `commit_message` | `string` | no | — | Custom git commit message when auto-committing; implies `auto_commit=true` unless `auto_commit=false` (CLI: `--commit-message`). |
| `no_undo` | `boolean` | no | `false` | Skip saving a pre-write undo snapshot for this call; snapshots are enabled by default when `undo = true` in `.mercury.toml` (CLI: `--no-undo`). |

#### `mercury_generate`

Generate free-form text or code. When the `tools/call` request includes `_meta.progressToken`, deltas are streamed via `notifications/progress`.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `prompt` | `string` | yes | — | Generation prompt. |
| `system` | `string` | no | — | System prompt. |
| `no_instructions` | `boolean` | no | `false` | Skip project and global config instructions for this call (CLI: `--no-instructions`). |
| `context_files` | `string[]` | no | `[]` | Read-only reference files, directories, or glob patterns to include (CLI: `-c` / `--context`; alias: `context`). |
| `context` | `string[]` | no | `[]` | Alias for `context_files` (cannot be combined with `context_files`). |
| `include_ignored` | `boolean` | no | `false` | Include `.gitignore`-ignored and hidden files when expanding `context_files` directories or globs (CLI: `--include-ignored`). |
| `code_only` | `boolean` | no | `false` | Return only the code from the first fenced block (CLI: `--code`; alias: `code`). |
| `code` | `boolean` | no | `false` | Alias for `code_only` (conflicts with `schema`; cannot be combined with `code_only`). |
| `schema` | `object \| string` | no | — | Optional JSON Schema object or path to a JSON Schema file for structured JSON output (conflicts with `code_only` / `code`; CLI: `--schema`). |
| `max_tokens` | `integer` | no | — | Maximum completion tokens. |
| `temperature` | `number` | no | — | Optional sampling temperature override (defaults to server `-t` / `--temperature`). |
| `profile` | `string` | no | — | Optional sampler profile name defined under `[providers.NAME.profiles.PROFILE]`. |
| `provider` | `string` | no | — | Optional provider name (or `auto`) to route this call to (CLI: `-p` / `--provider`). |
| `model` | `string` | no | — | Optional model ID override for this call (CLI: `-m` / `--model`). |
| `max_cost` | `number` | no | — | Optional USD spend cap for this call (must be positive and cannot exceed the server's `--max-cost` / `max_cost_usd` ceiling). |
| `dry_run` | `boolean` | no | `false` | Preview assembled prompt and estimated worst-case USD cost without calling a model (CLI: `--dry-run`). |

#### `mercury_batch`

Run many independent `edit`, `fill`, or `gen` jobs concurrently. `tools/list` exposes a discriminated `oneOf` schema for `jobs` (`minItems: 1`, `op: "edit" | "fill" | "gen"`, with `additionalProperties: false` and aliases `context_files` / `code_only`), and empty `jobs` or invalid job entries return JSON-RPC `-32602` errors referencing `jobs[index]`.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `jobs` | `object[]` | yes | — | Discriminated `oneOf` job objects: `{"op":"edit","file":"a.rs","instruction":"..."}`, `{"op":"fill","file":"b.rs"}`, or `{"op":"gen","prompt":"..."}`. Supports per-job `id`, `lines`/`regex`/`symbol` (`edit`), `marker`/`hint` (`fill`), `code`/`code_only`/`schema` (`gen`), `context`/`context_files`, `include_ignored`, `system`, `no_instructions`, `max_tokens`, `temperature`, `profile`, `provider`, `model`, `max_cost`, and `skip_safety_guards` (`edit`). |
| `max_tokens` | `integer` | no | — | Optional default maximum completion tokens for jobs in this batch (overridden by per-job `max_tokens`). |
| `temperature` | `number` | no | — | Optional default sampling temperature for jobs in this batch (overridden by per-job `temperature`). |
| `write` | `boolean` | no | `false` | Write changes to disk; otherwise returns preview diffs only. |
| `verify` | `string` | no | — | Shell command run after writing; non-zero exit reverts every written file. Implies `write=true`. |
| `verify_timeout` | `integer` | no | `600` | Seconds before `verify` is killed (defaults to server `--verify-timeout`, `600`s). |
| `profile` | `string` | no | — | Optional default sampler profile name for jobs in this batch (overridden by a per-job `profile`). |
| `provider` | `string` | no | — | Optional default provider name (or `auto`) for jobs in this batch (overridden by a per-job `provider`). |
| `model` | `string` | no | — | Optional default model ID override for jobs in this batch (overridden by a per-job `model`). |
| `max_cost` | `number` | no | — | Optional USD spend cap for this batch (must be positive and cannot exceed the server's `--max-cost` / `max_cost_usd` ceiling). |
| `no_instructions` | `boolean` | no | `false` | Skip project and global config instructions for all jobs in this batch (CLI: `--no-instructions`). |
| `skip_safety_guards` | `boolean` | no | `false` | Bypass post-merge edit safety guards for all edit jobs in this batch (CLI: `--no-edit-guards`). |
| `fail_fast` | `boolean` | no | `false` | Stop launching new queued jobs after the first failure or truncation; in-flight jobs finish and unstarted jobs report `skipped due to fail_fast` (CLI: `--fail-fast`). |
| `require_clean_git` | `boolean` | no | `false` | Refuse to write if any target file in this batch has uncommitted or untracked git changes; also active when `require_clean_git = true` in `.mercury.toml` (CLI: `--require-clean-git`). |
| `auto_commit` | `boolean` | no | config (`false`) | Stage and commit only the written files in this batch after verified writes; overrides `.mercury.toml` `auto_commit` (CLI: `--auto-commit` / `--no-auto-commit`). |
| `commit_message` | `string` | no | — | Custom git commit message when auto-committing this batch; implies `auto_commit=true` unless `auto_commit=false` (CLI: `--commit-message`). |
| `no_undo` | `boolean` | no | `false` | Skip saving a pre-write undo snapshot for this batch; snapshots are enabled by default when `undo = true` in `.mercury.toml` (CLI: `--no-undo`). |
| `dry_run` | `boolean` | no | `false` | Preview resolved targets, assembled prompts, and estimated worst-case USD cost for all jobs without calling a model, writing files, or running `verify` (CLI: `--dry-run`). |

#### `mercury_status`

Read-only offline inspection tool that takes no parameters (`{}`) and returns a secret-redacted JSON report of configured providers, readiness, sampler profile names, token pricing, default/fallback chains, active server routing defaults (`active_chain`, `active_profile`), active spend ceiling (`max_cost_usd`), concurrency, `dry_run` mode, and whether project/global instructions are active (`instructions_active`).

#### `mercury_undo`

Restore files modified or remove newly created files from the most recent unconsumed `mercury` write run (`edit`, `fill`, `batch`, or `gen --output`) in this workspace from the local undo snapshot. Acquires the exclusive workspace lock when `dry_run` is `false` so rollback cannot race with concurrent MCP writes. Refuses to overwrite or delete files modified on disk after `mercury` wrote them unless `force` is `true`. Returns `UndoReport` with an optional `removed` array (omitted when empty) alongside `restored`.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `force` | `boolean` | no | `false` | Overwrite or remove files even if they changed on disk after `mercury` wrote them (CLI: `--force`). |
| `dry_run` | `boolean` | no | `false` | Validate drift and preview restored/removed paths without modifying files or consuming the snapshot (CLI: `--dry-run`). |

## Writing good instructions

- Be explicit about names, signatures and the exact transformation. "Rename `fetch_user` to `get_user`, including call sites and doc comments" beats "clean up naming".
- Say what must not change. "Do not change public signatures."
- Pass type definitions or interfaces as read-only context with `-c` (files, directories, or glob patterns).
- For large files, target a region with `--lines`, `--regex`, or `--symbol` instead of rewriting the whole file. It's faster, cheaper, and nothing outside the region can be clobbered. `--regex` and `--symbol` also work across multiple files and fail before calling the model if a target is missing or ambiguous.
- One instruction per call. Split unrelated changes into a batch.

## Exit codes

`0` ok · `1` error (every batch job / probed benchmark provider failed, or `--verify` rollback failed leaving a dirty tree) · `2` usage · `3` `--verify` failed and every change was cleanly rolled back · `4` some jobs failed, a benchmark probe failed quality, or output was truncated (nothing truncated is ever written) · `130` interrupted by `SIGINT` (active verify stopped and changes rolled back) · `143` terminated by `SIGTERM` (active verify stopped and changes rolled back).

## Structured error metadata

Failed CLI `--json` envelopes, `FileReport` objects, `batch` job records, MCP `ToolExecution` `structuredContent`, and failed `mercury logs --json` records include machine-readable error fields alongside `ok: false` and `error`:

- `error_code`: stable `snake_case` code (`rate_limited`, `auth_failed`, `payment_required`, `not_found`, `timeout`, `server_error`, `invalid_request`, `connection_refused`, `dns_error`, `tls_error`, `connection_error`, `malformed_response`, `budget_exceeded`, `budget_unpriced`, `provider_not_configured`, `output_truncated`, `no_undo_snapshot`, `undo_drift`, `dirty_git`, `usage_error`, `io_error`, `cancelled`, `internal_error`).
- `retryable`: boolean indicating whether retrying the request may succeed.
- `retry_after_ms` (optional): parsed `Retry-After` delay in milliseconds on HTTP 429/5xx responses.
- `http_status` (optional): upstream HTTP status code when applicable.
- `provider` (optional): provider name associated with the failure (omitted on `LogEntry` where `provider` is already a top-level field).

## Always

- Review the diff (or `--json` report) before you rely on it.
- Prefer `--verify` with the project's fastest correctness check over a bare `--write`.
- If mercury fails twice on the same task, do it yourself. Its strength is cheap first attempts.
