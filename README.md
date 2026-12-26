# mercury

# Chat: interactive multi-turn REPL (streams by default; `/help`, `/reset`, `/multi` or `"""`, `/exit`, `/quit`, Ctrl-D).
mercury chat -c src/main.rs --system "Be concise"                  # attaches `--context` once on the first turn (`--include-ignored`, `--no-instructions`, `--max-tokens`, `--no-stream`)
mercury chat --continue                                            # resume the latest saved conversation (or `--cid <ID>` / `--conversation <ID>`); persists turns when `history = true` and `--no-log` is unset

# Undo: inspect, restore overwritten files, or remove newly created files from write runs in this workspace (edit/fill/batch/gen --output).
mercury undo                                                       # restores/removes files atomically; refuses if files changed on disk since mercury wrote them
mercury undo --list                                                # list retained snapshots (up to 20 per workspace, newest first) with ID, timestamp, command, and files
mercury undo --diff                                                # preview unified revert diffs without modifying disk or consuming the snapshot (respects --color)
mercury undo --dry-run --json                                      # preview paths (restored/removed) and revert diffs without touching disk
mercury undo --id <SNAPSHOT_ID>                                    # restore a specific retained snapshot by ID
mercury undo --force                                               # override post-write drift checks and restore/remove anyway

**A fast, cheap code worker that other AI agents call.**

Frontier agents (Claude Code, Codex, Cursor, your own scripts) are great at deciding *what* to change and slow, expensive ways to type it out. `mercury` is the hand they delegate the typing to: mechanical edits across many files, infilling a hole, boilerplate, fixtures, bulk fan-out. It runs on **diffusion LLMs**, which generate a whole span in parallel instead of one token at a time, so a full-file rewrite comes back in about a second for a fraction of the price.

```bash
# An agent (or you) hands off a well-specified change: 40 files, in parallel, checked by the compiler
mercury edit src/**/*.rs -i "replace log::info! with tracing::info!" --verify "cargo check"
```

- **Diffusion first, never locked in.** Any OpenAI-compatible `/chat/completions` endpoint works. Built-in presets: a local diffusion LLM (LLaDA 2.1 via SGLang), hosted LLaDA 2.1 on ZenMux, and a cheap autoregressive fallback on OpenRouter. `auto` tries them in order.
- **Built for agents.** Non-interactive, `--json` everywhere, stdin input, documented exit codes, and an **MCP server** (`mercury mcp`) so agents get native `mercury_status` / `mercury_edit` / `mercury_fill` / `mercury_generate` / `mercury_batch` / `mercury_undo` tools with per-call `provider`, `model`, and `max_cost` overrides.
- **Safe by default.** Shows diffs unless you pass `--write` (or `--confirm` to review and approve each file interactively). `--verify CMD` rolls back *every* file if the check fails. `--write` and `gen --output` runs save pre-write undo snapshots (`mercury undo` restores overwritten files and removes newly created ones; opt out with `--no-undo`), `--require-clean-git` protects uncommitted git work, and opt-in `--auto-commit` stages and commits only the files written by Mercury after verified writes. Truncated or empty model output is never applied. Writes are atomic.
- **Cost-aware.** Each call reports tokens, latency, tokens/sec and USD cost; `--max-cost` caps spend for an invocation.

## Install

```bash
curl -fsSL https://raw.githubusercontent.com/denster32/mercury-cli/main/scripts/install.sh | bash -s -- --version v2.0.0-alpha.2
```

Or from source (any platform with Rust 1.85+):

```bash
cargo install --git https://github.com/denster32/mercury-cli
```

## Pick a backend

| Preset | What it is | Setup |
|---|---|---|
| `local` | Your own diffusion LLM server (default model `inclusionAI/LLaDA2.1-mini`, Apache-2.0) | `export MERCURY_LOCAL_URL=http://127.0.0.1:30000/v1` |
| `zenmux` | Hosted LLaDA 2.1 flash diffusion LLM ($0.28 / $2.85 per M tokens in/out) | `mercury keys set zenmux` (or `export ZENMUX_API_KEY=...`) |
| `openrouter` | Fast, cheap autoregressive fallback (`deepseek/deepseek-v4-flash` by default; OpenRouter lists no diffusion models right now) | `mercury keys set openrouter` (or `export OPENROUTER_API_KEY=...`) |

Run a local diffusion model with SGLang (needs a GPU):

```bash
python -m sglang.launch_server --model-path inclusionAI/LLaDA2.1-mini \
  --dllm-algorithm LowConfidence --host 127.0.0.1 --port 30000
```

The `local` preset also works with vLLM, llama.cpp's `llama-server`, LM Studio or Ollama (`MERCURY_LOCAL_URL=http://127.0.0.1:11434/v1 MERCURY_LOCAL_MODEL=qwen3-coder`) if you'd rather run a small autoregressive model.

Then check everything works:

```bash
mercury doctor
```

## Commands

```bash
# Edit: one instruction, any number of files, directories, or globs, run in parallel. Prints a diff by default.
mercury edit src/api.rs -i "add a `timeout_secs: u64` field to Config with default 30"
mercury edit a.ts b.ts c.ts -i "convert callbacks to async/await" --write
mercury edit src/*.rs -i "switch to tracing" --confirm --verify "cargo check"  # review each diff and prompt [y/N/a/q] before writing (TTY only; conflicts with --write, --json, and --watch)
mercury edit "src/**/*.rs" -i "replace log::info! with tracing::info!" --write   # native .gitignore-aware glob & directory expansion (add --include-ignored for ignored/hidden files)
mercury edit big.py --lines 120:180 -i "add type hints"            # rewrite only a line range
mercury edit src/*.rs --symbol parse_config -i "return Result"     # target a symbol block across files
mercury edit src/*.rs --regex "struct Config\s*\{[^}]*\}" -i "..." # target a unique regex match
mercury edit src/*.rs -i "..." --max-tokens 1024 --verify "cargo test -q"  # auto-rollback on failure (--verify-timeout SECS, default 600; --verify-retries N, 0-5 bounded repair loop; --no-edit-guards for intentional large deletions; --require-clean-git refuses dirty git targets; --auto-commit / --no-auto-commit / --commit-message MSG commit only written files after verified writes; --no-undo skips undo snapshots)
mercury edit handler.go -i "..." -c types.go -c "pkg/models/**/*.go"       # read-only context files, directories, globs, or HTTP(S) URLs (--context; HTML stripped, 512 KiB cap, SSRF-guarded; add --include-ignored for .gitignore'd/hidden files)
mercury edit src/*.rs -i "..." --system "Use anyhow::Context for IO errors" # extra per-call system rule (--system-file PATH loads from a file; --no-instructions skips config rules)
mercury edit src/*.rs --instruction-file refactor.txt --confirm             # load multi-line instructions from a UTF-8 file (works with --confirm and stdin target `-`)
cat src/lib.rs | mercury edit - --filename src/lib.rs -i "add error check"  # stdin filter mode: writes edited code to stdout (stats on stderr)

# Fill: put one or more `MERCURY:FILL <hint>` lines across files, directories, or globs and fill them in parallel (directories/globs skip unmarked files).
mercury fill src/parse.rs src/format.rs --write
mercury fill src/ --write
mercury fill app.py --hint "validate the payload and raise ValueError" -c types.py --verify "pytest -q"  # or --instruction-file PATH and --system-file PATH
mercury fill --watch --write --interval-ms 400 "src/**/*.rs"        # poll files, directories, or globs for saves with MERCURY:FILL (defaults to `.`; honors --include-ignored and --require-clean-git; conflicts with --confirm; NDJSON with --json; Ctrl+C to stop)
cat src/lib.rs | mercury fill - --filename src/lib.rs                      # stdin filter mode: writes filled code to stdout

# Gen: free-form generation (prompt from the argument, --prompt-file, or stdin).
mercury gen --schema user_fixtures.schema.json -o fixtures.json "20 realistic JSON user fixtures with name, email, signup_date"  # structured JSON written atomically (-o/--output; honors --require-clean-git and --no-undo; records an undo snapshot by default)
mercury gen --prompt-file prompt.txt --system-file system.txt              # load prompt and system prompt from UTF-8 files (still appends piped stdin)
git diff | mercury gen "write a conventional commit message for this diff"
mercury gen --code "a Rust fn that parses ISO-8601 durations" -c src/time.rs --no-instructions
mercury gen --stream "explain this stack trace" < trace.txt        # print tokens as they arrive (incompatible with --code, --schema, --json, --output, --dry-run)
mercury gen --continue "Add pagination"                            # continue the most recent `mercury gen` conversation (or `--cid <ID>` / `--conversation <ID>`); opt-in with `history = true` in config

# Batch: many independent jobs from JSONL, run concurrently, one JSON result per line
# (with --json: one object with ok, results and verify).
mercury batch jobs.jsonl --write
mercury batch jobs.jsonl --verify "cargo check"
mercury batch jobs.jsonl --write --fail-fast --failed-out failed.jsonl  # stop dispatching on first error and save failed/skipped/reverted lines for replay

# Inspect, benchmark, request logs, and shell completions.
mercury providers                                                  # pricing, timeouts, key env vars, and profiles (-p/--provider filters to one; -v/--verbose shows extra & profile params; --models queries live /models; --json includes full metadata)
mercury providers --verbose
mercury providers --models                                         # append live model summaries for ready providers (warns if configured model is absent; exits 0 ok / 4 partial / 1 all failed or unready; default `providers` stays offline)
mercury models                                                     # list live models from GET {base_url}/models across ready providers (-p/--provider, repeatable -q/--query substring filter, --json with structured ErrorInfo fields on error rows)
mercury models -p local -q llama                                   # filter models on one provider by case-insensitive substring
mercury templates                                                  # list configured prompt templates offline (with source layer and variables)
mercury templates show extract --json                              # inspect one template offline
mercury config                                                     # show merged settings (including history), [logging], [cache], instructions (-v for full text), sources, and redacted provider config (alias: mercury config show)
mercury config path                                                # show resolved global/project/explicit config file paths offline
mercury config get cache.enabled                                   # read an effective setting value and source layer (supports --json)
mercury config set cache.enabled true                              # validate and update a setting atomically while preserving comments (--global, --project, or --config; supports --json)
mercury config unset --project max_cost_usd                        # remove a setting from the target config file and clean up empty tables (--global, --project, or --config; supports --json)
mercury bench --runs 3                                             # probe latency, throughput, cost, and quality
mercury logs -n 10                                                 # inspect recent JSONL request logs (--since 24h, --status ok|error, --source cli|mcp, --query TEXT, -r/--response, -x/--extract, --stats, --json, path, clear)
mercury keys set zenmux                                            # save an API key in 0o600 ~/.config/mercury/keys.json (hidden prompt or piped stdin; also list, remove, path)
mercury cache stats                                                # inspect, prune expired/invalid entries, or clear the opt-in disk response cache (stats, prune, clear, path; supports --json)
mercury completions zsh                                            # generate shell completions (bash, zsh, fish, powershell, elvish)

# Agents: run as an MCP tool server (add --dry-run for read-only preview mode).
mercury mcp
mercury mcp --dry-run                                              # force dry-run previews for every MCP tool call
```

Global flags can be passed before or after a subcommand, and each subcommand's `--help` and shell completions advertise only the flags it honors (explicitly passing an unsupported flag exits with code `2`, while ambient environment variables such as `MERCURY_PROVIDER` or `MERCURY_VERBOSE` do not fail unrelated subcommands): `--provider`, `--model`, `--profile` (`MERCURY_PROFILE`), `--config`, `--json` (pretty-printed success and error envelopes on all commands except `chat`, `completions`, `gen --stream`, and `mcp`), `-q/--quiet` (suppresses non-error status lines, `verify passed`, `doctor` config headers/hints, and `init` next steps while keeping errors), `-v/--verbose` (`MERCURY_VERBOSE`, redacted HTTP diagnostics on stderr; conflicts with `--quiet`), `-j/--concurrency` (also bounds `doctor`, `bench`, and `undo`), `-t/--temperature`, `--max-cost`, `--color` (`auto|always|never`, respects `NO_COLOR`; applies to `edit`, `fill`, and `init --dry-run` diffs), `--dry-run` (pre-flight preview on `gen`, `edit`, `fill`, `batch`, `mcp`, `undo`, and `init` without calling a model or modifying files), `--no-log` (`MERCURY_NO_LOG=1`, skip writing to the JSONL request log for this invocation), `--no-progress` (disable live ANSI stderr progress updates on TTY `edit`/`fill`/`batch` runs; also suppressed automatically under non-TTY, `--quiet`, `--json`, and `--verbose`), `--cache` (`MERCURY_CACHE=1`, reuse cached completions on disk for identical requests with zero billed cost), `--no-cache` (bypass the disk response cache for this invocation, overriding `MERCURY_CACHE` and config), and `--extra KEY=VALUE` (adds a field to the request body, e.g. diffusion sampler knobs like `--extra steps=32`). `--verify` (on `edit`, `fill`, and `batch`) also accepts `--verify-timeout` (default `600` seconds) and opt-in `--verify-retries N` (default `0`, max `5`, requires `--verify`) to feed failing verification output back to the model in a bounded, scope-preserving repair loop before rolling back—compatible with `--confirm` (prompts before applying each repair diff on approved files, rolling back with `stop_reason=user_declined` if declined) and reporting `retries_used`, `stop_reason`, and `repair_errors` on stderr and in `--json` `verify` output when enabled.

### Batch file format

```jsonl
{"id": "a", "op": "edit", "file": "src/a.rs", "instruction": "rename Foo to Bar", "context": ["src/types/"], "include_ignored": false, "profile": "fast"}
{"id": "b", "op": "edit", "file": "src/b.rs", "instruction": "add doc comments", "symbol": "parse_config", "max_tokens": 1024, "system": "Keep doc comments concise"}
{"id": "c", "op": "edit", "file": "src/c.rs", "instruction": "update config defaults", "regex": "struct Config\\s*\\{[^}]*\\}", "skip_safety_guards": false}
{"id": "d", "op": "fill", "file": "src/d.rs", "hint": "implement Display", "max_tokens": 512, "no_instructions": true}
{"id": "e", "op": "gen",  "prompt": "a regex for semver", "code": true, "temperature": 0.2, "provider": "openrouter", "model": "qwen/qwen3-coder", "max_cost": 0.05}
{"id": "f", "op": "gen",  "prompt": "3 test users", "schema": "user_fixtures.schema.json", "profile": "careful"}
{"id": "g", "op": "gen",  "template": "extract", "vars": {"lang": "Rust"}}
```

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | Error (config, provider, I/O), every batch job failed, or `--verify` rollback failed (dirty tree) |
| 2 | Usage error |
| 3 | `--verify` failed; every change was cleanly rolled back |
| 4 | Partial: some jobs failed, or output was truncated |
| 130 | Interrupted by `SIGINT` (active verify stopped and changes rolled back) |
| 143 | Terminated by `SIGTERM` (active verify stopped and changes rolled back) |

Failed `--json` envelopes, `FileReport` entries, `batch` job results, MCP `ToolExecution` `structuredContent`, and failed `mercury logs --json` entries also include machine-readable error metadata: `error_code` (e.g. `rate_limited`, `auth_failed`, `budget_exceeded`, `connection_refused`, `server_error`, `output_truncated`, `no_undo_snapshot`, `undo_drift`, `dirty_git`, `usage_error`, `cancelled`), `retryable` (`true`/`false`), and optional `retry_after_ms`, `http_status`, and `provider`.

## Use it from an agent

Register `mercury mcp` automatically with a single command (resolves the absolute `mercury` binary path, forwards any set `ZENMUX_API_KEY`, `OPENROUTER_API_KEY`, `MERCURY_LOCAL_URL`, or `MERCURY_LOCAL_MODEL` environment variables, and merges idempotently):

In project-scoped files (`.mcp.json`, `.cursor/mcp.json`, `.vscode/mcp.json`, `.gemini/settings.json`, `.zed/settings.json`), API keys are never written as literal values (`${OPENROUTER_API_KEY}` for Claude Code and Gemini CLI, `${env:OPENROUTER_API_KEY}` for Cursor and VS Code, and omitted for Zed so it inherits them from the shell); `--global`, Codex, and Windsurf configs store the values.

```bash
mercury init --mcp claude              # writes .mcp.json (or ~/.claude.json with --global)
mercury init --mcp codex               # writes ~/.codex/config.toml
mercury init --mcp cursor              # writes .cursor/mcp.json (or ~/.cursor/mcp.json with --global)
mercury init --mcp vscode              # writes .vscode/mcp.json (project-scoped only)
mercury init --mcp windsurf            # writes ~/.codeium/windsurf/mcp_config.json
mercury init --mcp gemini              # writes .gemini/settings.json (or ~/.gemini/settings.json with --global)
mercury init --mcp zed                 # writes .zed/settings.json (or ~/.config/zed/settings.json with --global)
mercury init --mcp cursor --dry-run    # preview target path and redacted diff without writing
mercury init --mcp claude --config custom.toml  # load custom providers and forward MERCURY_CONFIG (works with --global)
```

Pass `--force` to overwrite a differing existing `mercury` entry, or `--json` for a structured report (`ok`, `host`, `path`, `command`, `env_keys`, `dry_run`, without echoing secret values).

**Claude Code** (or via Claude CLI):

```bash
claude mcp add mercury -- mercury mcp
```

**Any agent with a shell**: add [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md) to its instructions (or drop [skills/mercury/SKILL.md](skills/mercury/SKILL.md) into `~/.claude/skills/`). The short version: plan the change yourself, hand mercury a precise instruction, use `--verify`, and review the diff.

**Codex** (`~/.codex/config.toml`):

```toml
[mcp_servers.mercury]
command = "mercury"
args = ["mcp"]

[mcp_servers.mercury.env]
ZENMUX_API_KEY = "your-zenmux-key"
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

Use an absolute `mercury` binary path in `command` if your MCP client runs with a stripped `PATH`, and set `ZENMUX_API_KEY`, `OPENROUTER_API_KEY`, or `MERCURY_LOCAL_URL` in `env`. See [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md) for MCP tool schemas (including `context`/`code` aliases, `require_clean_git`/`no_undo` write-safety parameters, `mercury_undo`, `mercury_batch`'s discriminated `oneOf` job schemas and batch-level `fail_fast` / `no_instructions`, and `-32602` pre-flight validation), global flags (`--profile`, `--provider`, `--config`, `--max-cost`), and other clients.

## Configuration

`mercury init` writes `./.mercury.toml` (in an interactive TTY, runs a guided setup wizard for `local`, `zenmux`, `openrouter`, or `custom` providers without storing raw API keys; pass `--non-interactive` / `--yes` / `-y`, `--dry-run`, `--json`, `--quiet`, or run non-interactively to use the static starter template; add `--dry-run` to preview the target path and diff without writing, and `--json` for `ok`, `path`, `dry_run`, `changed`, `written`); `mercury init --global` writes `~/.config/mercury/config.toml`; `mercury init --config <PATH>` writes to an explicit path (cannot be combined with `--global`); `mercury init --mcp <claude|codex|cursor|vscode|windsurf|gemini|zed>` registers `mercury mcp` in the host's MCP config (and accepts `--config <PATH>`, with or without `--global`, to load custom providers and forward `MERCURY_CONFIG`). Project config overrides global config, which overrides the built-in presets. `MERCURY_CONFIG` points at an explicit file.

```toml
default = "auto"                          # or a provider name
fallback = ["local", "zenmux", "openrouter"]
concurrency = 8
max_cost_usd = 0.50
require_clean_git = false                 # refuse --write and gen --output if target files have uncommitted/untracked git changes
auto_commit = false                       # stage and commit only written files after verified writes (--auto-commit / --no-auto-commit)
undo = true                               # save pre-write undo snapshots under $XDG_STATE_HOME/mercury/undo/ (supports restoring overwrites and removing newly created gen --output files)
instructions = "Use anyhow::Context for IO errors."  # optional inline project rules
instructions_file = "CONVENTIONS.md"                 # optional file (`~/` or resolved relative to this config)

[logging]
enabled = true                            # append-only JSONL log inspected via `mercury logs`
# path = "~/.local/state/mercury/logs.jsonl" # `~/` expands via HOME/USERPROFILE; relative paths resolve against this config
content = "none"                          # default: metadata only; "preview" | "full" also store text
max_chars = 512                           # preview cap when content = "preview"

[cache]
enabled = false                           # opt-in content-addressed disk response cache (`--cache` / `MERCURY_CACHE=1`)
# dir = "~/.cache/mercury/responses"      # overrides $XDG_CACHE_HOME/mercury/responses (or set MERCURY_CACHE_DIR)
ttl_secs = 1209600                        # 14 days (0 disables expiration)

[aliases]
# Built-in presets: mini -> local:inclusionAI/LLaDA2.1-mini, flash -> zenmux:inclusionai/llada2.1-flash,
# deepseek -> openrouter:deepseek/deepseek-v4-flash. Use "" in a higher layer to unset an alias.
fast = "openrouter:qwen/qwen3.7-flash"    # `mercury gen --model fast` selects openrouter + model

[providers.local]
base_url = "http://127.0.0.1:30000/v1"
model = "inclusionAI/LLaDA2.1-mini"
diffusion = true
extra = { steps = 32 }                    # merged into every request body

[providers.local.profiles.fast]           # pick with --profile fast (or MERCURY_PROFILE)
steps = 16
[providers.local.profiles.careful]
steps = 64

[providers.fast]                          # add any OpenAI-compatible endpoint
base_url = "https://openrouter.ai/api/v1"
model = "qwen/qwen3.7-flash"
api_key_env = "OPENROUTER_API_KEY"
request_usage_cost = true                 # report real cost and enforce spend caps post-response
headers = { "HTTP-Referer" = "https://your-app.example", "X-Title" = "your-app" }

[providers.azure]                         # non-Bearer auth header (e.g. Azure OpenAI)
base_url = "https://YOUR-RESOURCE.openai.azure.com/openai/deployments/YOUR-DEPLOYMENT"
model = "gpt-4o"
api_key_env = "AZURE_OPENAI_API_KEY"
auth_header = "api-key"                   # default: "Authorization"
# auth_prefix = ""                        # default: "Bearer " for Authorization, "" for custom auth_header

[templates.extract]                       # invoke via --template extract --var lang=Rust on gen/edit/fill (or in batch JSONL)
description = "Extract structured data"
system = "Return accurate JSON for {{lang}} input."
prompt = "Extract fields from the following {{lang}} snippet:"
schema = "schemas/extract.json"           # relative paths resolve against the declaring config file
profile = "careful"
temperature = 0.0
[templates.extract.defaults]
lang = "Rust"
```

Environment overrides: `MERCURY_PROVIDER`, `MERCURY_MODEL`, `MERCURY_PROFILE`, `MERCURY_VERBOSE`, `MERCURY_LOCAL_URL`, `MERCURY_LOCAL_MODEL`, `MERCURY_LOG_FILE`, `MERCURY_NO_LOG`, `MERCURY_KEYS_FILE`, `MERCURY_CONVERSATIONS_FILE`, `MERCURY_CACHE`, `MERCURY_CACHE_DIR`. Process environment variables always take precedence over keys stored via `mercury keys set`.

Profiles let you trade speed for quality on diffusion models without retyping sampler knobs. A profile's fields override that provider's `extra`, and `--extra` overrides both. Providers in the fallback chain that don't define the profile run with their defaults. Field names depend on your server.

Under `max_cost_usd` / `--max-cost`, providers with static `price_in_per_mtok` / `price_out_per_mtok` reserve an estimated worst-case cost pre-flight, while providers with `request_usage_cost = true` enforce the spend cap after each response using the server-reported cost. `auto` skips providers whose API key isn't set, and only includes `local` once you've configured it or set `MERCURY_LOCAL_URL`. If a provider is unreachable, returns 5xx/429, rejects the key, or exceeds the remaining budget pre-flight, the request moves on to the next one, and the JSON output records it in `fell_back_from`.

## What mercury is not

It isn't a planner or an autonomous agent. It does one well-specified piece of work per call and expects a smarter caller to decide what to do and to check the result. Diffusion LLMs are fast and good at local, pattern-following changes; they're weaker at long multi-step reasoning. Keep that part in the calling agent.

## History

Versions up to `1.0.0-beta.1` were a Rust CI auto-repair tool tied to Inception Labs' Mercury API, which is no longer available. 2.0 returns the project to its original goal: a provider-agnostic diffusion worker for agents. The old code is still in git history (commit `8d59bd5`).

## License

Non-commercial use under [LICENSE](LICENSE); see [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md) for commercial terms.
