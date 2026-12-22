# Changelog

- Opt-in `--verify-retries <N>` flag (`0`-`5`, default `0`; requires `--verify`) for CLI `mercury edit`, `mercury fill`, and `mercury batch`: when a post-write `--verify` command fails, Mercury retains original pre-run file contents in memory, re-prompts the model with the failed candidate and verification `output_tail`, writes updated files atomically, and re-runs verification while enforcing `--max-cost` / `max_cost_usd` and `SIGINT`/`SIGTERM` shutdown before every attempt, rejecting truncated or empty repair output, accumulating token/cost usage across attempts, saving one undo snapshot on pass, and restoring every touched file to its original pre-run state with exit code `3` on final failure.
- Shared `.gitignore`-aware target expander across CLI (`mercury edit`, `mercury fill`) and MCP (`mercury_edit`, `mercury_fill`): target paths now natively expand directories and glob patterns (`*`, `**`, `?`, `[...]`) while skipping `.git`/`.hg`/`.svn`/`target`/`node_modules`, hidden dotfiles, and binary/non-UTF-8 files, treating existing literal files (e.g. `app/[id]/page.tsx`) literally, honoring `--include-ignored` / `include_ignored`, capping expanded targets at 64 files, acquiring MCP `WorkspaceLocks` on expanded paths, validating `--lines` / `lines` after expansion, and skipping markerless files during directory/glob `fill` sweeps (while keeping explicit literal `fill` targets strict).
- Tilde (`~`, `~/`) and config-relative path expansion for `[logging].path`, `MERCURY_LOG_FILE`, and `instructions_file`, plus full `mercury logs` diagnostics: `[logging].path` now expands leading `~/` against `HOME`/`USERPROFILE` (returning a clear error instead of creating `./~/` when neither is set) and resolves relative paths against the declaring config file's directory; `mercury logs` and `mercury logs --stats` distinguish disabled logging, missing files, empty files, filter misses (with matched/total counts), and all-corrupt files in human output, emit a concise stderr warning when malformed JSONL lines are skipped alongside valid entries (unless `--quiet` or `--json` is set), and add backward-compatible `logging_enabled`, `exists`, `total_entries`, `skipped_lines`, and optional `empty_reason` fields to `mercury logs --json` and `mercury logs --stats --json`.
- Cooperative OS signal shutdown (`SIGINT` / `SIGTERM` on Unix, `Ctrl-C` on non-Unix) across CLI `edit`, `fill`, `batch`, and `mercury mcp`: active `--verify` process groups are terminated, unverified file edits are atomically rolled back, `.mercury-tmp` staging files are cleaned up, in-flight MCP tasks drain before exit, and `mercury` exits with code `130` (`SIGINT`) or `143` (`SIGTERM`) after cleanup completes (a second signal during cleanup exits promptly).
All notable changes to this project will be documented in this file.

The format is based on Keep a Changelog, and this project follows Semantic Versioning for tagged releases.

## [Unreleased]

### Added

- Per-provider custom HTTP headers (`headers`) and optional non-Bearer authentication headers (`auth_header`, `auth_prefix`, defaulting to `Authorization` + `"Bearer "` and `""` for custom `auth_header`) in TOML provider definitions, validated at config load time (rejecting empty/invalid names, control characters, duplicate case-insensitive names, and reserved `Host`/`Content-Length` headers) and merged case-insensitively across config layers. Applied to every chat request and `mercury doctor` probe, with automatic secret-header redaction across `mercury config show`, `mercury providers --verbose`, `--verbose` traces/errors, and JSONL request logs. Under `--json`, `mercury config show --json` (`ProviderReport`) and `mercury providers --json` add redacted `headers` plus optional `auth_header` and `auth_prefix` fields while preserving all existing keys.
- Unified machine-readable `ErrorInfo` metadata (`error_code`, `retryable`, and optional `retry_after_ms`, `http_status`, and `provider`) across CLI `--json` error envelopes, `FileReport`, `batch` JSONL results (including `cancelled` for `--fail-fast` skips and `output_truncated` for length truncation), MCP `ToolExecution` `structuredContent` and output schemas (`mercury_edit`, `mercury_fill`, `mercury_batch`), and JSONL request logs (`mercury logs --json`), preserving numeric `Retry-After` delays on `ProviderError::Http` and all existing `ok`/`error`/exit-code contracts.
- `mercury config` / `mercury config show` now surfaces effective `[logging]` settings (`enabled`, resolved `path`, `content`, `max_chars` with per-field origin layers and `MERCURY_NO_LOG` / `MERCURY_LOG_FILE` `env` overrides) and active `instructions` / `instructions_file` (resolved file path, origin layer, character count, and a truncated single-line preview by default or full merged text with `-v`/`--verbose`). Under `--json`, `ConfigReport` preserves all existing keys and adds structured `logging` (`enabled`, `path`, `content`, `max_chars`, `field_sources`) and `instructions` (`configured`, `file`, `char_count`, `preview`, `text`, `source`) objects.
- MCP `mercury_batch` CLI parity and typed job schemas: `mercury_batch` now exposes batch-level `fail_fast` and `no_instructions` parameters (both defaulting to `false`, matching CLI `mercury batch --fail-fast` and `--no-instructions`) and replaces the untyped `jobs.items` object schema in `tools/list` with a discriminated `oneOf` schema covering `edit`, `fill`, and `gen` variants (`additionalProperties: false`, pinned `op`, op-specific `required` fields, and `context_files`/`code_only` aliases). `mercury_batch` now parses `jobs` directly from JSON values, reporting `jobs[index]` error paths instead of synthetic JSONL `batch line N` errors and marking fail-fast-skipped jobs with `skipped due to fail_fast` (while CLI `mercury batch` preserves `batch line N` and `skipped due to --fail-fast`).
- Append-only JSONL request log and `mercury logs` command (`-n`, `--provider`, `--model`, `--since`, `--stats`, `--json`, `path`, `clear`). Logging is on by default and stores metadata only (model, provider, tokens, cost, timing); set `[logging].content = "preview"` or `"full"` to also keep prompt and response text. Disable per call with `--no-log` / `MERCURY_NO_LOG=1`.
- MCP `dry_run` support and CLI parity guards: all four MCP tools (`mercury_edit`, `mercury_fill`, `mercury_generate`, `mercury_batch`) now accept `dry_run: true` and declare `dry_run` / `DryRunPreview` fields in their `outputSchema`; `mercury mcp --dry-run` starts the server in default dry-run mode (skipping provider calls, file writes, `verify`, progress streaming, and workspace locks); `mercury_batch` accepts batch-level `skip_safety_guards: true` matching CLI `batch --no-edit-guards`; and `mercury_edit` rejects `lines` when `files` has more than one path, matching CLI `edit --lines`.
- `mercury providers` now displays token pricing (`$in/$out` or `unpriced`), `usage-cost` billing mode, configured `timeout <N>s`, and missing API key environment variable names (`no $VAR`) in text output, and adds `-v`/`--verbose` to inspect `extra` request fields and per-profile parameter values. Under `--json`, each provider object keeps all existing keys (`profiles` remains an array of profile names) and adds `price_in_per_mtok`, `price_out_per_mtok`, `request_usage_cost`, `timeout_secs`, `extra`, and `profile_params`.
- `mercury batch --failed-out <PATH>` and `--fail-fast` for partial-failure recovery and early abort: `--failed-out` retains each job's exact original trimmed JSONL line and atomically writes failed, skipped, or `--verify`-reverted job lines in input order for direct replay (or an empty file when every job succeeds; skipped during `--dry-run`), and `--fail-fast` stops dispatching new queued jobs after the first failure or truncation while letting already in-flight jobs finish and emitting `{"id": ..., "ok": false, "error": "skipped due to --fail-fast"}` for each unstarted job.
- Parallel multi-marker and multi-file `fill`: `mercury fill FILES...` now accepts one or more files (matching `mercury edit`) and resolves multiple `MERCURY:FILL` markers per file concurrently within `--concurrency`, validating every marker line before calling a provider, splicing replacements bottom-up, and writing each file atomically once (rejecting the entire file on any truncated, empty, or failed hole). MCP `mercury_fill` accepts either `file` (single string) or `files` (string array, mutually exclusive), single `mercury batch` `fill` jobs fill all markers in a file, and `--dry-run` reports all matched lines and aggregated token/cost estimates.
- Context filter diagnostics and opt-in `--include-ignored` / `include_ignored` override: when a `--context` directory or glob yields no readable text files, mercury now distinguishes truly empty targets, binary/non-UTF-8-only targets, `.gitignore`-excluded targets, and hidden-dotfile-excluded targets, and suggests `--include-ignored` when filters excluded readable text files. CLI `gen`, `edit`, and `fill` now accept `--include-ignored`, and MCP (`mercury_edit`, `mercury_fill`, `mercury_generate`) and `batch` JSONL jobs (`edit`, `fill`, `gen`) accept optional `"include_ignored": true` (default `false`) to include `.gitignore`-ignored and hidden files while keeping VCS/build directory skips and the 64-file / 512 KiB caps active.
- `mercury init --mcp <claude|codex|cursor>` registers `mercury mcp` in Claude Code (`.mcp.json` / `~/.claude.json` with `--global`), Codex (`~/.codex/config.toml`), or Cursor (`.cursor/mcp.json` / `~/.cursor/mcp.json` with `--global`) using the resolved absolute `mercury` binary path, forwarding any set `ZENMUX_API_KEY`, `OPENROUTER_API_KEY`, `MERCURY_LOCAL_URL`, and `MERCURY_LOCAL_MODEL` environment variables. Merges idempotently and atomically while preserving existing servers and settings, refuses to overwrite a differing `mercury` entry unless `--force` is passed, and supports `--dry-run` (with secret redaction) and `--json` (reporting `ok`, `host`, `path`, `command`, `env_keys`, `dry_run` without leaking secret values). In project-scoped files (`.mcp.json`, `.cursor/mcp.json`), API keys are written as references the host expands at launch (`${OPENROUTER_API_KEY}` for Claude Code, `${env:OPENROUTER_API_KEY}` for Cursor), never as literal values; `--global` and Codex configs store the values.
- Unified CLI, batch, and MCP execution parameter contracts: `mercury mcp --verify-timeout SECS` (default `600`) and per-call `verify_timeout` on `mercury_edit`, `mercury_fill`, and `mercury_batch`; per-call `temperature` on all four MCP tools (`mercury_edit`, `mercury_fill`, `mercury_generate`, and `mercury_batch`) plus `max_tokens` on `mercury_batch`; and JSON Schema file path support (`type: ["object", "string"]`) on `mercury_generate.schema` matching CLI `gen --schema` and batch `gen.schema`.
- `mercury completions <SHELL>` (alias `completion`) prints a shell completion script for bash, zsh, fish, PowerShell or elvish; it rejects `--json`.
- Global `--color auto|always|never` flag for diff output (`auto` respects `NO_COLOR` and only colors a terminal). Edit stats on stderr now include `+added/-removed` line counts, and `--write` prints them per file.
- `--context` (and `context_files` in batch and MCP) now also takes directories and glob patterns (`*`, `**`, `?`, `[...]`). Expansion skips `.git`, `target`, `node_modules`, hidden entries, binary and non-UTF-8 files, keeps argument order, and caps what directories and globs pull in at 64 files / 512 KiB in total; explicitly listed files are read as before.
- MCP `mercury_generate` streams `notifications/progress` with text deltas when the request carries `_meta.progressToken`; without it, behavior is unchanged.
- `mercury bench` subcommand (`--runs N`, default `1`): runs a built-in code-editing micro-probe concurrently across all ready configured providers (or a single `--provider`), honoring `--profile`, `--extra`, `--model`, `--temperature`, `--max-cost`, `--config`, `--json`, and `--quiet`. Reports per-provider latency, throughput (`tokens_per_sec`), token counts, USD cost, truncation, and deterministic `quality_ok` status as an aligned table or JSON payload, skipping unready providers (`not_configured` / `missing_key`).
- Built-in post-merge edit safety guards across CLI `edit`, `batch`, and MCP `mercury_edit`/`mercury_batch`: edits are rejected before touching disk when they introduce new placeholder elision comments (e.g. `// ... existing code ...`), drop >60% of characters and >50% of lines on non-trivial whole-file edits (≥20 lines and ≥400 characters), or drop all top-level imports on recognized source files (`.rs`, `.ts`, `.tsx`, `.js`, `.jsx`, `.py`, `.go`, `.java`) without an import-removal instruction. Pass `--no-edit-guards` on CLI `edit`/`batch` or `skip_safety_guards: true` in batch JSONL edit jobs and MCP `mercury_edit` to override for intentional deletions (while keeping `finish_reason=length` and empty-file checks active).
- `mercury gen -o`/`--output <PATH>` writes complete, non-empty generated output atomically to a file (refusing truncated output with exit code `4`, empty output with exit code `1`, and `--stream` at parse time with exit code `2`). Under `--json`, `mercury --json gen -o <PATH>` adds optional `output_path` and `written` fields alongside `output`, `truncated`, and `meta`.
- `mercury gen --schema <SCHEMA_OR_FILE>`, `schema` on `mercury batch` `gen` jobs (inline JSON object or file path), and `schema` on the MCP `mercury_generate` tool (JSON object). Requests send OpenAI-compatible `response_format` (`type: "json_schema"`, `strict: true`), strip `<think>`/fenced wrappers, and validate JSON syntax locally with `serde_json`. `--schema` conflicts with `--code` and `--stream`, rejects invalid schemas with exit code `2`, and fails on invalid, empty, or truncated JSON responses.
- Global `--dry-run` flag for `gen`, `edit`, `fill`, and `batch`: resolves file targets (`--lines`, `--regex`, `--symbol`, and fill markers), assembles prompts/messages, and reports the selected provider, model, estimated prompt tokens, max completion tokens, and worst-case USD cost (`cost_usd: null` / `cost n/a` when unpriced) while enforcing `--max-cost` / `max_cost_usd` without sending HTTP requests, modifying files, or running `--verify`. Under `--json` (and `batch` JSONL), previews include `"dry_run": true` and structured `{ provider, model, diffusion, prompt_tokens, max_completion_tokens, cost_usd, lines?, line?, messages }` payloads. Rejected with exit code `2` on `init`, `providers`, `doctor`, `completions`, `bench`, and `gen --stream`.
- `mercury edit --max-tokens N` and `max_tokens` on the MCP `mercury_edit` tool cap the completion per file. Batch edit jobs now honor their `max_tokens`, which was previously ignored for edits.
- Per-request sampler `profile` selection in `mercury batch` JSONL jobs and all four MCP tools (`mercury_edit`, `mercury_fill`, `mercury_generate`, and `mercury_batch`). Each job or MCP call can pick a named profile without mutating or leaking across sibling jobs or calls, while preserving `provider.extra < profile < --extra` precedence.
- `mercury edit --regex PATTERN` and `--symbol NAME` region targeting using `regex-lite` and plain-text block heuristics (brace depth and Python indentation blocks, no tree-sitter). Both selectors work across multiple files, conflict with `--lines` and each other, and fail before any model call with match counts and candidate line numbers when zero or multiple targets match.
- `mercury batch` edit jobs and the MCP `mercury_edit` tool now accept optional `regex` and `symbol` fields (mutually exclusive with `lines`) with the same targeting behavior as the CLI.
- MCP tools now declare an `outputSchema` describing their `structuredContent`, and `annotations` hints: `mercury_edit`, `mercury_fill` and `mercury_batch` are marked as writing (`destructiveHint`), and `mercury_generate` as read-only. All four are marked `openWorldHint`, since they call a model provider.

### Changed

- Unified MCP error classification and aligned flat tool schemas: `mercury_edit`, `mercury_fill`, `mercury_generate`, and `mercury_batch` now classify deterministic caller mistakes—unknown `profile`, invalid context globs, invalid or missing `mercury_generate.schema`, empty `mercury_batch.jobs: []`, and simultaneous alias collisions (`context` + `context_files`, `code` + `code_only`)—as JSON-RPC `-32602` (`Invalid params`) before acquiring workspace locks or invoking a model, while preserving `result.isError: true` for runtime I/O errors such as missing context files. `tools/list` now declares `context` on `mercury_edit`, `mercury_fill`, and `mercury_generate` and `code` on `mercury_generate`, adds `"minItems": 1` on `files`/`jobs` and `"minLength": 1` on `file`/`instruction`/`prompt` (keeping top-level `oneOf`/`anyOf`/`not` absent for strict MCP host compatibility), and removes unused `lines` and `line` properties from `mercury_generate`'s `outputSchema`.
- Hardened MCP `mercury_fill` schema, marker validation, and dry-run preview documentation: removed top-level `oneOf` from `mercury_fill.inputSchema` for strict MCP host compatibility (relying on the existing runtime `-32602` mutual-exclusivity check for `file`/`files`), added up-front `-32602` (`Invalid params`) rejection of empty or whitespace-only `marker` values before acquiring workspace locks or reading `context_files`, and documented `line` (single-marker 1-based line) and `lines` (`START:END` edit range or comma-separated multi-marker 1-based lines) in `dry_run_preview_schema` along with updated `mercury_fill.dry_run` descriptions.
- `mercury mcp` now returns JSON-RPC error `-32602` (`Invalid params`) for unknown tools, missing `params.name`, non-object `arguments`, schema/type mismatches, and invalid parameter combinations on `tools/call` (preserving `result.isError: true` for runtime tool execution errors), and negotiates `initialize` `protocolVersion` against supported versions (returning `2025-06-18` for unsupported or missing versions).
- `mercury --json` output for `gen`, `providers`, and `doctor` now includes an additive top-level `ok` boolean (`!truncated` for `gen`, `true` for `providers`, and whether any provider answered for `doctor`), matching `edit`, `fill`, `batch`, `bench`, and `init`. MCP `mercury_generate` and `mercury_batch` also emit top-level `ok` in `structuredContent` (matching `!isError`) and declare `ok` as required in their `outputSchema`.
- Malformed `--extra` flags, invalid `batch` JSONL lines (syntax errors, conflicting selectors, `code` + `schema`, invalid `schema` values, empty `edit` instructions, and empty `gen` prompts), and empty `edit -i` instructions (inline or piped via `-`) now exit with code `2` (usage error) and emit `{ "ok": false, "error": ... }` under `--json`. MCP `mercury_edit` and `mercury_generate` also reject empty instructions and prompts before calling a provider.
- `mercury --json batch` now prints one JSON object, `{"ok", "results", "verify"}` (`verify` only when `--verify` ran), like `edit --json`. Bare `mercury batch` still prints one JSON line per job with verify status on stderr.
- Empty `gen` prompts and multi-file `edit --lines` now return exit code `2` (usage error) instead of `1`, and emit the JSON error envelope on stdout under `--json`.
- `mercury batch` and `mercury mcp` now validate job and tool arguments with strict typed `serde` deserialization (`deny_unknown_fields`), rejecting unknown keys, op-mismatched batch keys, mistyped values, and non-object MCP `arguments` before dispatching any provider request.
- All MCP tool `inputSchema` definitions now declare `"additionalProperties": false`.
- Cross-surface field aliases are accepted without silent drops: `context`/`context_files` across batch and MCP tools, and `code`/`code_only` across `batch` `gen` jobs and `mercury_generate`.

### Fixed

- Truncated generation outputs across `mercury gen --json`, `mercury batch` (`gen` jobs), and MCP `mercury_generate` now attach `error`, `error_code: "output_truncated"`, and `retryable: false` (and `mercury_generate`'s `outputSchema` declares optional `error`, `error_code`, `retryable`, `retry_after_ms`, and `http_status` properties while keeping `required: ["ok"]` unchanged); safety refusals from `mercury undo` and `--require-clean-git` now emit typed `no_undo_snapshot`, `undo_drift`, and `dirty_git` error codes (`retryable: false`) instead of `internal_error`.
- `mercury batch --failed-out <PATH>` now validates the target path pre-flight (including under `--dry-run`, exiting with code `2` on invalid paths without calling providers or modifying disk) and preserves batch results and verification status if writing `--failed-out` fails after execution—printing the write error to stderr in default JSONL mode, or emitting a single JSON object with `ok: false`, `results`, optional `verify`, and an additive top-level `error` field under `--json`, and exiting with code `1`.
- `mercury bench` now displays a `MODEL` column right after `PROVIDER` in plain-text output, tracks additive `completed_runs` per provider in `--json`, computes `quality_ok` strictly from completed runs (rendering `error (k/N)` in plain-text `STATUS` when a multi-run probe stops early), prints the shared quick-fix setup hints below the plain-text table when zero providers are ready, and honors `-j` / `--concurrency` (and config `concurrency`) while preserving provider order.
- Post-write `--verify` rollback write failures are now surfaced instead of dropped: `verify.revert_errors` (an optional array of `{path, error}` objects, omitted when empty and declared in the MCP `verify` output schema) records every failed restore, un-reverted files in CLI, `batch`, and MCP reports are marked `ok: false` with `"error": "rollback failed: ..."` while keeping `written: true`, and CLI stderr warns with each failed path and error instead of claiming all changes rolled back.
- Deterministic CLI input errors—unknown `--provider` (across `gen`/`edit`/`fill`/`batch`/`doctor`/`bench`), unknown `--profile`, invalid `gen -o` output paths, malformed `-c` context globs (e.g. `[z-a]`), and syntactically invalid `edit` selectors (`--lines`, `--regex`, `--symbol`, including under `--dry-run` and in `batch` JSONL)—now fail pre-flight with exit code `2` (usage error) and emit `{ "ok": false, "error": ... }` on stdout under `--json`.
- Streaming requests drop `stream_options` when it is set to `null` or `false` instead of sending the literal, and a provider priced at zero no longer fails a `--max-cost` run when it omits `usage`.
- `mercury doctor` now honors `--profile` and `--extra` in its probe requests, and rejects an unknown profile or a malformed `--extra` before sending any probe. Before, it ignored both.
- TTY stdin usage errors for `edit -i -`, `batch`, and `gen -` now emit the JSON error envelope on stdout under `--json` instead of plain text on stderr.

## [2.0.0-alpha.2] - 2026-12-16

Streaming `gen`, sampler profiles, and a hardening pass that pulls in the best of the first round of automated (Stitch) pull requests. Overlapping proposals were merged once and the rest were closed.

### Added

- `mercury gen --stream` prints text as it arrives (SSE). Fallback to the next provider only happens before the first token, so output is never duplicated. `<think>` blocks are filtered even when a tag is split across chunks. Servers that ignore `stream` still work. Usage and cost are still reported.
- Sampler profiles: `[providers.NAME.profiles.PROFILE]` bundles of request fields (e.g. diffusion `steps`), selected with `--profile` or `MERCURY_PROFILE`. `mercury providers` lists them.
- `mercury batch --write/--verify/--verify-timeout`: batch file jobs can be applied with the same all-or-nothing rollback as `edit`. Batch jobs accept per-job `context`, `max_tokens` and `temperature` for every op.
- `mercury fill -c/--context` for read-only context files.
- The MCP server dispatches tool calls concurrently. Each call gets its own spend ledger, and `verify` implies `write`, matching the CLI.
- Provider errors now say what went wrong and what to do: connection failures are classified (refused, timeout, DNS, TLS), and HTTP 401/402/403/404/429/5xx carry hints. Upstream bodies are summarized (JSON or HTML) and API keys are redacted. When several providers fail, the error lists each one.
- A provider that just failed with a transport error is put in a short cooldown, so concurrent jobs stop hammering it.
- `doctor` probes every provider concurrently, honors `--provider/--model`, and reports the config files it loaded.
- `--max-cost` reserves an estimated cost before each request, so concurrent jobs cannot overshoot the cap. It fails fast with a clear error if the provider has no pricing.
- An MSRV (1.85) CI job.

### Changed

- Exit code `1` (instead of `4`) when every batch job failed. `4` still means a partial failure.
- Usage errors and `init` output use the JSON envelope under `--json`. `-q` also silences the truncation warning.
- `--verify` commands run in their own process group, and the whole group is killed on timeout. Their output is streamed into a bounded 40-line tail, so a noisy build cannot exhaust memory.
- The completion budget for `edit --lines` is sized from the selected region, not the whole file.
- Results are returned in input order at any concurrency.
- The starter config from `mercury init` no longer assumes a local server is running.

### Fixed

- Edits refuse two jobs that target the same file (after path normalization), instead of letting the last writer win.
- Atomic writes use unique temp files, fsync, keep file permissions, and write through symlinks instead of replacing them.
- Code extraction copes with nested fences and with multiple or unclosed `<think>` blocks, and keeps CRLF line endings.

## [2.0.0-alpha.1] - 2026-12-15

The project returns to its original goal: a fast, cheap, diffusion-LLM-backed worker CLI that other AI agents call. The Inception Labs Mercury API is no longer available, so every Inception dependency is gone.

### Added

- Provider-agnostic OpenAI-compatible client with built-in presets: `local` (LLaDA 2.1 via SGLang, or any local server), `zenmux` (hosted LLaDA 2.1 flash diffusion LLM) and `openrouter` (fast autoregressive fallback). Custom providers and per-request `extra` body fields are set in TOML.
- `auto` provider fallback on connection errors, 5xx/429 and auth failures; timeouts, jittered retries and `Retry-After` support.
- `mercury edit` (multi-file, concurrent, `--lines` region mode, `--context` files), `mercury fill` (marker-based infill), `mercury gen` and `mercury batch` (JSONL fan-out).
- `--verify CMD` writes changes, runs the check, and rolls back every file on failure. Writes are atomic, and truncated or empty output is never applied.
- `mercury mcp`: an MCP stdio server exposing `mercury_edit`, `mercury_fill`, `mercury_generate` and `mercury_batch`.
- Per-call usage, latency, tokens/sec and USD cost reporting, plus a shared `--max-cost` spend ceiling.
- `mercury doctor`, `mercury providers` and `mercury init`.
- Agent docs: `docs/AGENT_GUIDE.md` and a Claude Code skill at `skills/mercury/SKILL.md`.
- The installer verifies SHA-256 checksums and supports Linux arm64.

### Changed

- The binary is now `mercury` (the installer still creates a `mercury-cli` alias).

### Removed

- The 1.x Rust CI auto-repair product: `plan`, `ask`, `fix`, `watch`, `status`, the swarm/thermal engine, SQLite state, tree-sitter indexing, the repair GitHub workflow, benchmark/eval harnesses and starter repos. All of it is still in git history at `8d59bd5`.
- Every Inception Labs / Mercury API integration (`INCEPTION_API_KEY`, `MERCURY_API_KEY`, Mercury Edit endpoints).

### Fixed

- `scripts/install.sh` no longer exits with an error after a successful install (its EXIT trap referenced a variable that had gone out of scope).

## [1.0.0-beta.1] - 2026-03-13

### Added

- `scripts/install.sh` for tagged release installs with explicit prerelease version selection and platform detection for the current macOS arm64 and Linux x86_64 release matrix
- downloadable `mercury-benchmarks-<version>.tar.gz` release assets containing the checked-in public Rust benchmark publication set plus the Tier 0, Tier 1, and Tier 2 Rust manifests that accompany that report surface

### Changed

- tagged release archives now ship both `mercury-cli` and a `mercury` compatibility alias to reduce command-name friction between source builds and release installs
- README install guidance now separates prerelease and future stable install paths, points operators first to the quickstart plus starter repos, and makes the current Windows source-build-only status explicit
- CI repair artifact bundles now publish a stable top-level `artifact-index.json`, and the public docs link the bounded verifier-class, limitations, and diligence pages instead of relying on broad narrative copy
- the checked-in Tier 1 Rust benchmark truth for this prerelease remains `0.0` verified repair rate, `0.0` accepted patch rate, and `0.0` false-green rate in run ids `20260313-quality` and `20260313-agent-sweep`; release gating now treats those checked-in benchmark deltas as the prerelease truth and blocks future regressions once an earlier tagged Tier 1 baseline exists

### Upgrade Notes

- treat `v1.0.0-beta.1` as the exact Rust beta runtime surface, not a general stable release promise
- use `scripts/install.sh --version v1.0.0-beta.1` when you want the current beta instead of whichever stable release tag is latest
- official tagged binaries remain limited to macOS arm64 and Linux x86_64; Windows users should continue with source builds until an official Windows release archive exists
- release assets now include a separate benchmark publication bundle so reviewers can download the public Tier 1 Rust report set without cloning the repo

## [Initial public crate scaffolding]

### Added

- initial Mercury CLI command surface for `init`, `plan`, `status`, `ask`, `edit`, `fix`, `watch`, and config inspection
- Rust crate packaging and CI workflow with format, lint, check, and test jobs
