# Reference

Everything `mercury` does, for people and agents who need the details. Start with the [README](../README.md); if you are an agent, start with [AGENT_GUIDE.md](AGENT_GUIDE.md).

Every command and flag is listed in [CLI.md](CLI.md), which is generated from `--help`.

- [How a write works](#how-a-write-works)
- [Targets and context](#targets-and-context)
- [Verify](#verify)
- [Batch files](#batch-files)
- [Configuration](#configuration)
- [Cost limits and fallback](#cost-limits-and-fallback)
- [Files mercury keeps](#files-mercury-keeps)
- [JSON output](#json-output)
- [Exit codes](#exit-codes)
- [Error codes](#error-codes)
- [MCP server](#mcp-server)

## How a write works

1. `edit` and `fill` print a unified diff. `--write`, `--verify` or a yes to `--confirm` puts the change on disk.
2. An answer that is empty, cut off, or still wrapped in half a code block is never applied. Whole-file and region edits are also refused when they bring in placeholders such as `// ... existing code ...`, lose most of the file, or drop imports. `--no-edit-guards` turns off that second set of checks, for deletions you want.
3. If a file changed on disk while the model was working, it is left alone and reported as `file_changed`. Run the command again.
4. Writes are atomic, and a snapshot is kept so `mercury undo` can take them back. `--no-undo` skips the snapshot.

`--require-clean-git` refuses to start when a target has uncommitted changes. `--auto-commit` commits exactly the files mercury wrote, after the check has passed, and leaves everything else in your index alone.

`mercury undo` restores the last write in the current workspace: overwritten files come back, created files are removed. `--list` shows up to 20 snapshots, `--id` picks one, and `--diff` shows what would change. It refuses to touch a file you edited afterwards unless you pass `--force`.

### Whole file, region or patch

| You pass | The model returns | Good for |
|---|---|---|
| nothing | the whole file | short files, or changes all over |
| `--symbol NAME` | that function, class or type | one declaration |
| `--lines A:B` | those lines | a region you know |
| `--regex PATTERN` | the lines around the one match | the same region in many files |
| `--patch` | only the changed lines | small changes scattered through long files |

`--symbol` and `--regex` stop before calling a model when a file has no match or more than one. With `--patch`, each changed block has to match exactly one place in the file. A block that does not is sent back to the model once, and then the edit fails with the file untouched. Files above roughly 110 KB, too long for a model to return whole, are patched automatically.

## Targets and context

Targets and `--context` take files, directories and globs (`*`, `**`, `?`, `[...]`). Quote globs so your shell leaves them alone. Expansion follows `.gitignore`, skips hidden files, `.git`, `target` and `node_modules`, and stops with an error above 64 files. `--include-ignored` brings back ignored and hidden files.

A target that starts with `!` leaves files out, with the rules of a `.gitignore` line: `mercury edit src "!src/generated" "!*.lock" -i "..."`. This works for `edit`, `fill`, `fill --watch` and the `files` of the MCP tools. In an interactive bash, quote it with single quotes.

`--context` files are read-only reference for the model, up to 512 KiB in total. On the command line it also takes `http://` and `https://` URLs, except private and loopback addresses. The MCP server does not fetch URLs.

`-` as the target reads one file from stdin and prints the result, for use as an editor filter. Add `--filename` so mercury knows the language.

`fill` looks for `MERCURY:FILL` (or `--marker`) in a comment line. The rest of that line, or `--hint`, says what belongs there. In directories and globs, files without a marker are skipped. `fill --watch` runs again each time a watched file is saved with a marker in it.

`instructions` and `instructions_file` in the config go along with every edit and fill. `--system` adds rules for one call and `--no-instructions` leaves the configured ones out.

## Verify

`--verify CMD` writes the changes, runs `CMD` in the shell, and restores every file if it exits with anything but 0. It is killed after `--verify-timeout` seconds (600). Ctrl-C also restores the files.

`--keep-passing` restores only the files at fault. Mercury first goes by the file names in the check's output, and when there are none it narrows them down by re-running the check, at most 12 more times. The exit code is 4, reverted files report `verify_failed`, and `verify.kept_passing` in the JSON lists both groups. If nothing can be kept, everything is restored and the exit code is 3.

`--verify-retries N` (up to 5) sends the failing output back to the model before giving up. Only the files the output names are asked again, or all of them when it names none. Every retry respects `--max-cost`.

## Batch files

One JSON object per line. `op` is `edit`, `fill` or `gen`. `id` is optional and comes back in the result.

```jsonl
{"id": "a", "op": "edit", "file": "src/a.rs", "instruction": "rename Foo to Bar", "context": ["src/types/"]}
{"id": "b", "op": "edit", "file": "src/b.rs", "instruction": "add doc comments", "symbol": "parse_config"}
{"id": "c", "op": "edit", "file": "src/long.rs", "instruction": "rename retries to max_retries", "patch": true}
{"id": "d", "op": "fill", "file": "src/d.rs", "hint": "implement Display"}
{"id": "e", "op": "gen", "prompt": "a regex for semver", "code": true, "model": "deepseek"}
{"id": "f", "op": "gen", "file": "tests/users.json", "prompt": "3 test users", "schema": "users.schema.json"}
```

| Field | Jobs | Meaning |
|---|---|---|
| `file`, `instruction` | edit | Required. |
| `lines`, `symbol`, `regex`, `patch` | edit | As the flags above. |
| `skip_safety_guards` | edit | As `--no-edit-guards`. |
| `file` | fill | Required. |
| `hint`, `marker` | fill | As the flags. |
| `prompt` | gen | Required. |
| `file` | gen | Write the answer to this file instead of returning it. |
| `code`, `schema` | gen | As the flags. `schema` takes a path or an object. |
| `context`, `include_ignored`, `system`, `no_instructions` | all | As the flags. |
| `provider`, `model`, `profile`, `temperature`, `max_tokens`, `max_cost` | all | Override the batch for this job. |

A `gen` job with a `file` creates that file, or replaces it, under the same rules as an edit: a diff until `--write` or `--verify`, removed again when the check fails, and undone by `mercury undo`. New files report `created: true`. A source file gets only the code of the answer, as with `--code`; Markdown and plain text files get all of it. `gen --output` does the same.

`--context` on the batch gives every job the same reference files, on top of its own.

Two jobs that change the same file are refused, since one would undo the other. `--fail-fast` starts no new jobs after the first failure. `--failed-out PATH` saves the lines that failed, were skipped or were reverted, ready for `mercury batch PATH`; the file is empty when everything worked. Results are one JSON object per line, or a single object with `--json`.

## Configuration

`mercury init` writes `./.mercury.toml`, with a short setup guide when run in a terminal (`-y` skips it). `mercury init --global` writes `~/.config/mercury/config.toml`. Project settings override global ones, which override the presets. `--config PATH` or `MERCURY_CONFIG` uses one file instead of both.

`mercury config` shows the merged result and where each value came from. `mercury config set KEY VALUE` changes one and keeps your comments.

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
```

A profile sets sampler fields for one provider, so you can trade speed for quality with `--profile`. It overrides the provider's `extra`, and `--extra KEY=VALUE` overrides both. Field names depend on your server.

### Environment variables

| Variable | Sets |
|---|---|
| `ZENMUX_API_KEY`, `OPENROUTER_API_KEY` | API keys. They win over keys saved with `mercury keys set`. |
| `MERCURY_LOCAL_URL`, `MERCURY_LOCAL_MODEL` | The `local` preset |
| `MERCURY_PROVIDER`, `MERCURY_MODEL`, `MERCURY_PROFILE` | Defaults for the matching flags |
| `MERCURY_CONFIG` | An explicit config file |
| `MERCURY_VERBOSE` | `--verbose` |
| `MERCURY_NO_LOG`, `MERCURY_LOG_FILE` | Turn the request log off, or move it |
| `MERCURY_CACHE`, `MERCURY_CACHE_DIR` | Turn the response cache on, or move it |
| `MERCURY_KEYS_FILE`, `MERCURY_CONVERSATIONS_FILE` | Move the saved keys and the chat history |

### Diffusion models on SGLang

The `local` preset is not tied to LLaDA. For another block-diffusion model that SGLang serves, set `MERCURY_LOCAL_MODEL`, or give it a provider of its own. For example (mercury has not been tried with this model yet):

```toml
[providers.clover]                        # Apache-2.0, 35B mixture of experts, about 69 GB of weights
base_url = "http://127.0.0.1:30001/v1"
model = "DiffuSpace/Clover-35B-A3B-Preview"
diffusion = true
```

`mercury bench` compares the providers you have on speed, cost and a small editing task.

## Cost limits and fallback

`auto` tries `fallback` in order. It skips providers with no API key, and `local` until you have set it up. When a provider is unreachable, answers 429 or 5xx, rejects the key or would go over the budget, the request moves to the next one, and the result says so in `fell_back_from`.

`--max-cost` and `max_cost_usd` cap one run. With a known price per token, mercury reserves the worst case before each request, so it stops before the limit. Providers with `request_usage_cost = true` report the real cost afterwards, and mercury stops at the first request that crosses it. `--dry-run` shows the worst case without calling anything.

`--cache` (or `[cache] enabled = true`) reuses answers to identical requests for 14 days. It is off by default.

## Files mercury keeps

| What | Where | Default |
|---|---|---|
| Request log: model, tokens, cost, timing | `~/.local/state/mercury/logs.jsonl` | On, with no prompts or answers unless `[logging] content` says so |
| Undo snapshots | `~/.local/state/mercury/undo/` | On, the last 20 |
| Conversations for `gen --continue` and `chat --continue` | `~/.local/state/mercury/conversations/` | Off until `history = true` |
| Response cache | `~/.cache/mercury/responses/` | Off until `--cache` or `[cache] enabled = true` |
| API keys saved with `mercury keys set` | `~/.config/mercury/keys.json` | Only you can read it |

`XDG_STATE_HOME`, `XDG_CACHE_HOME` and `XDG_CONFIG_HOME` move these. `mercury logs clear`, `mercury cache clear` and `mercury keys remove NAME` delete them.

## JSON output

`--json` works on every command except `chat`, `completions`, `gen --stream` and `mcp`. Reports go to stdout, everything else to stderr.

`edit` and `fill` print one object with `ok`, `files`, `usage` and, when they apply, `verify` and `commit`. Each file has `path`, `ok`, `changed`, `written`, `reverted`, `diff` and, on failure, `error` with the fields below. `usage` holds the tokens and `cost_usd`. `verify` holds `command`, `passed`, `output_tail`, and the retry and keep-passing details. `batch` prints `ok`, `results` and `usage`. `gen` prints `ok`, `output`, `truncated` and `meta`.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | Error, every job failed, or files could not be restored after a failed check |
| 2 | Wrong usage; nothing ran |
| 3 | `--verify` failed and every change was rolled back |
| 4 | Partly done: some jobs failed, output was cut off, or `--keep-passing` reverted some files |
| 130, 143 | Stopped by SIGINT or SIGTERM; a running check was stopped and its changes rolled back |

## Error codes

Failures carry `error_code`, `retryable`, and where known `retry_after_ms`, `http_status` and `provider`. This holds for `--json` errors, files, batch results, MCP results and the request log.

| `error_code` | What happened |
|---|---|
| `rate_limited`, `server_error`, `timeout` | The provider is busy or down. Try again, after `retry_after_ms` if given. |
| `connection_refused`, `connection_error`, `dns_error`, `tls_error` | The provider could not be reached. |
| `auth_failed`, `payment_required`, `not_found`, `invalid_request` | The provider refused the key, account, model or request. |
| `malformed_response`, `http_error` | The provider's answer was not usable. |
| `provider_not_configured` | No provider is ready. Run `mercury doctor`. |
| `budget_exceeded`, `budget_unpriced` | The cost limit was reached, or cannot be enforced because the price is unknown. |
| `output_truncated` | The model ran out of tokens. Nothing was written. |
| `file_changed` | The file changed while the model worked. Nothing was written; run it again. |
| `verify_failed` | `--keep-passing` reverted this file. |
| `dirty_git` | `--require-clean-git` found uncommitted changes. |
| `no_undo_snapshot`, `undo_drift` | Nothing to undo, or the files changed since. |
| `usage_error`, `io_error`, `cancelled`, `internal_error` | Wrong arguments, a file problem, a stopped call, or a bug. |

## MCP server

`mercury mcp` serves the tools below over stdio. It takes the usual global flags, for example `mercury mcp --profile fast --max-cost 0.50`, and `mercury mcp --dry-run` makes every call a preview.

### Set it up

```bash
mercury init --mcp claude      # .mcp.json, or ~/.claude.json with --global
mercury init --mcp cursor      # .cursor/mcp.json, or ~/.cursor/mcp.json with --global
mercury init --mcp gemini      # .gemini/settings.json, or ~/.gemini/settings.json with --global
mercury init --mcp zed         # .zed/settings.json, or ~/.config/zed/settings.json with --global
mercury init --mcp vscode      # .vscode/mcp.json
mercury init --mcp codex       # ~/.codex/config.toml
mercury init --mcp windsurf    # ~/.codeium/windsurf/mcp_config.json
```

It keeps the servers you already have, writes the full path of the `mercury` binary, and passes on the API keys and `MERCURY_LOCAL_*` variables you have set. Files that live in a project get a reference to the variable, never the key itself. Global files, Codex and Windsurf get the value. Add `--dry-run` to see the change first and `--force` to replace an existing entry that differs.

For any other client, run the command `mercury` with the argument `mcp`, and put the API key in the client's `env` block:

```json
{ "mcpServers": { "mercury": { "command": "/full/path/to/mercury", "args": ["mcp"], "env": { "ZENMUX_API_KEY": "..." } } } }
```

### Tools

A mistake in the arguments (an unknown field, two selectors at once, an empty `jobs`) comes back as JSON-RPC error `-32602`. A failure while running (a missing file, a provider error, a failed `verify`) comes back as a normal result with `isError: true`. Paths are relative to the server's working directory.

With `_meta.progressToken` on the request, `mercury_edit`, `mercury_fill` and `mercury_batch` send a `notifications/progress` for each finished file or job. A `notifications/cancelled` stops the call: no further model requests, nothing written, and a running `verify` is killed and rolled back.

Results carry the same report twice, as `structuredContent` and as compact JSON text for clients that only read text. A new file is reported by its line count. On big runs, pass `diff: "stat"` to get line counts instead of whole diffs and let `verify` do the checking.

#### Shared parameters

`mercury_edit`, `mercury_fill` and `mercury_batch` take all of these. `mercury_generate` takes the ones marked "all". Inside a `mercury_batch` job, the "all" group overrides the batch, except `dry_run`.

| Parameter | Type | Default | Tools | Description |
|---|---|---|---|---|
| `context` | `string[]` | `[]` | all | Read-only reference files, directories or globs. `context_files` still works. A batch can set it for all jobs, and each job can add its own. |
| `include_ignored` | `boolean` | `false` | all | Let directories and globs match gitignored and hidden files. In a batch, set it per job. |
| `system` | `string` | — | all | Extra system instructions. In a batch, set it per job. |
| `no_instructions` | `boolean` | `false` | all | Skip the project's configured instructions. |
| `provider` | `string` | server's | all | Provider name, or `auto`. |
| `model` | `string` | provider's | all | Model id or alias. |
| `profile` | `string` | — | all | Sampler profile from the config. |
| `max_cost` | `number` | server's | all | USD cap for this call. It cannot exceed the server's cap. |
| `max_tokens` | `integer` | sized from the input | all | Completion cap per file, hole or answer. |
| `temperature` | `number` | server's | all | Sampling temperature. |
| `dry_run` | `boolean` | `false` | all | Preview targets, prompts and worst-case cost without calling a model. |
| `write` | `boolean` | `false` | writing | Apply the changes. Without it you only get diffs. |
| `verify` | `string` | — | writing | Shell command to run after writing (implies `write`). If it fails, every file is restored. |
| `verify_timeout` | `integer` | `600` | writing | Seconds before `verify` is killed. |
| `verify_retries` | `integer` | `0` | writing | Send the failing output back to the model up to N times (0 to 5). |
| `keep_passing` | `boolean` | `false` | writing | If `verify` fails, restore only the files that make it fail and keep the rest. |
| `diff` | `string` | `"full"` | writing | `"stat"` replaces each diff with `added` and `removed` line counts. |
| `require_clean_git` | `boolean` | config | writing | Refuse to touch files with uncommitted changes. |
| `auto_commit` | `boolean` | config | writing | Commit the written files once verified. |
| `commit_message` | `string` | generated | writing | Commit message. Implies `auto_commit`. |
| `no_undo` | `boolean` | `false` | writing | Do not keep a snapshot for `mercury_undo`. |

#### `mercury_edit`

Apply one instruction to one or more files in parallel.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `files` | `string[]` | required | Files, directories or globs (`.gitignore`-aware, at most 64 from expansion). `!pattern` leaves files out. |
| `instruction` | `string` | required | The exact change to make. |
| `lines` | `string` | — | Rewrite only `START:END` (1-based, inclusive) of a single file. |
| `symbol` | `string` | — | Rewrite only this function, class or type. |
| `regex` | `string` | — | Rewrite only the lines around this unique match. |
| `patch` | `boolean` | `false` | Have the model return only the changed lines instead of the whole file. Cheaper and faster on long files; automatic above roughly 110 KB. |
| `skip_safety_guards` | `boolean` | `false` | Allow large deletions, removed imports and placeholder comments. |

#### `mercury_fill`

Write the code for every `MERCURY:FILL` line in the given files.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `files` | `string[]` | required | Files, directories or globs, and `!pattern` to leave files out. The older `file` (one path) still works. |
| `hint` | `string` | — | What belongs in the hole, if the marker line does not say. |
| `marker` | `string` | `"MERCURY:FILL"` | Marker text to look for. |

#### `mercury_generate`

Generate text, code or JSON. With `_meta.progressToken` on the request, text arrives as `notifications/progress` while it is written.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `prompt` | `string` | required | The prompt. |
| `code` | `boolean` | `false` | Return only the first fenced code block. `code_only` still works. |
| `schema` | `object \| string` | — | JSON Schema, or a path to one, that the answer must match. Not with `code`. |

#### `mercury_batch`

Run many independent jobs at once, with one `verify` for all of them.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `jobs` | `object[]` | required | `{"op":"edit","file":"a.rs","instruction":"..."}`, `{"op":"fill","file":"b.rs"}` or `{"op":"gen","prompt":"..."}`, plus an optional `id` and the fields of the matching tool. A bad job is reported as `jobs[index]`. |
| `fail_fast` | `boolean` | `false` | Start no new jobs after the first failure. |
| `skip_safety_guards` | `boolean` | `false` | As on `mercury_edit`, for every edit job. |

#### `mercury_status`

Takes no parameters. Returns the configured providers and which are ready, their prices and profiles, the fallback chain, and the active limits. Offline, with secrets redacted.

#### `mercury_undo`

Undo the last mercury write in this workspace: restore overwritten files and remove created ones.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `force` | `boolean` | `false` | Restore even files changed since mercury wrote them. |
| `dry_run` | `boolean` | `false` | Only show what would be restored. |
