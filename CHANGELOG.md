# Changelog

Notable changes to mercury. The format follows [Keep a Changelog](https://keepachangelog.com), and tagged releases follow Semantic Versioning.

## [Unreleased]

## [2.0.0-alpha.3] - 2026-12-31

### Highlights

- **Keep what passes.** `--keep-passing` reverts only the files that make `--verify` fail, and `--verify-retries N` gives the model a chance to repair them first.
- **Small changes stay cheap.** `edit --patch` has the model return only the changed lines. Files too long to rewrite in one answer now work, and are patched automatically.
- **Take it back.** `mercury undo` restores the last write, for `edit`, `fill`, `batch` and `gen --output`.
- **Set up in one step.** `mercury init --mcp <claude|codex|cursor|vscode|windsurf|gemini|zed>` registers the MCP server, and `mercury init` in a terminal walks you through picking a provider.
- **Cheaper to have installed.** The MCP tool list an agent carries in its context is about half its former size.

### Added

**Editing**

- `edit --symbol NAME` and `--regex PATTERN` rewrite one region, in one file or many. `edit --patch` returns only changed lines.
- `edit`, `fill` and `--context` take directories and globs that follow `.gitignore`. `--include-ignored` brings back ignored and hidden files.
- A target that starts with `!` leaves files out: `mercury edit src "!src/generated" -i "..."`.
- `edit -` and `fill -` read a file from stdin and print the result, with `--filename` to say what it is.
- `fill` takes several files and several markers per file. `fill --watch` fills markers each time you save.
- `--confirm` asks about each changed file before writing it.
- Edits that would lose most of a file, drop its imports or leave a placeholder comment are refused. `--no-edit-guards` allows them.
- `--require-clean-git`, `--auto-commit` and `--commit-message`.
- `--instruction-file`, `--prompt-file`, `--system`, `--system-file` and `--max-tokens`. `--context` also takes a URL.

**Generating**

- `gen --schema` returns JSON that matches a schema, and `gen -o FILE` writes the answer to a file.
- `mercury chat`, and `gen --continue` or `--cid` to pick up a conversation. Nothing is stored until `history = true`.

**Batch**

- `--fail-fast`, and `--failed-out FILE` to save the jobs that need another run.
- A `gen` job with a `file` writes the answer there, under the same check, rollback and undo as an edit. An agent can have new files written without reading them back.
- `--context` for the whole batch, and the total `usage` in its `--json` report.
- Jobs can set their own provider, model, profile, cost limit, system text and region.

**MCP server**

- `mercury_undo` and `mercury_status`. The writing tools take `verify_retries`, `keep_passing`, `patch`, `dry_run`, `diff: "stat"` and the other options of the command line.
- A cancelled call stops asking the model, writes nothing, and rolls back if its check was running. Before, it went on spending and then wrote its files.
- Progress for each finished file or job, and streamed text from `mercury_generate`.
- Tools declare an output schema and say if they write.

**Setup and insight**

- `mercury models`, `bench`, `logs`, `keys`, `cache`, `config` (with `get`, `set` and `unset`) and `completions`.
- A request log with model, tokens, cost and timing. Prompts and answers are left out unless you turn them on.
- An optional response cache: `--cache`.
- Model aliases, with `mini`, `flash` and `deepseek` built in. Custom headers and auth headers per provider. Project-wide `instructions` that go along with every edit.
- `--dry-run` shows targets, prompts and worst-case cost without calling a model.
- `--verbose` for HTTP diagnostics, `--color`, and live progress in a terminal.

### Changed

- Failures carry `error_code` and `retryable`, and where known `http_status`, `retry_after_ms` and `provider`, in `--json`, batch results, MCP results and the log.
- `--json` reports of `gen`, `providers` and `doctor` have a top-level `ok`. `mercury --json batch` prints one object instead of one line per job.
- Mistakes in the arguments, such as an unknown field, profile or provider, exit with code 2 before any request. Over MCP they are JSON-RPC error `-32602`.
- A command lists and accepts only the global flags it uses.
- Concurrent MCP calls with `verify` wait for the model side by side and only take turns writing and checking.
- `--verify-retries` asks again only about the files the failing check names, or about all of them when it names none.
- `mercury_batch` has one flat job schema. The older argument names `context_files`, `code_only` and `file` still work.
- Tool results over MCP repeat their report as compact JSON text.
- The documentation is split up: a short README, a short guide for agents, `docs/CLI.md` with every flag, and `docs/REFERENCE.md` with the details.

### Fixed

- `edit` and `fill` no longer cut off Markdown files, or any file that contains ``` lines, at the first plain code block.
- A file that changed on disk while the model was working is no longer overwritten. It is reported as `file_changed`.
- `gen PROMPT` no longer hangs when stdin is an open socket nobody writes to, as under Claude Code and other Node-based hosts.
- Ctrl-C and SIGTERM stop a running check, roll back its changes and clean up temporary files.
- `gen -o tests/a.rs` writes only the code of the answer, not the code fence and the sentence around it.
- A batch stopped with Ctrl-C reports the jobs it did not get to and saves them with `--failed-out`. They used to be missing from both, so a second run skipped them.
- Files that cannot be restored after a failed check are reported, and the exit code is 1.
- Two processes saving chat history at once no longer fail on Windows.
- A provider priced at zero no longer fails a `--max-cost` run, and `stream_options = false` in `extra` is respected.
- `init --mcp` no longer asks you to export an API key that is already saved with `mercury keys set`.
- `doctor` honors `--profile` and `--extra`.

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
