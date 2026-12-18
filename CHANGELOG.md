# Changelog

All notable changes to this project will be documented in this file.

The format is based on Keep a Changelog, and this project follows Semantic Versioning for tagged releases.

## [Unreleased]

### Added

- Per-job `profile` selection in `mercury batch` JSONL and per-call `profile` on all four MCP tools (`mercury_edit`, `mercury_fill`, `mercury_generate`, `mercury_batch`). Each override resolves cleanly from base provider settings without leaking fields from a startup `--profile`, while keeping CLI `--extra` highest precedence.
- `mercury batch --json` emits a single JSON envelope `{ "ok", "results", "verify" }` on stdout (omitting `verify` when unused), matching `mercury_batch` and `edit`/`fill --json`. Bare `mercury batch` keeps per-job JSONL stdout unchanged.
- `mercury edit --max-tokens` and `max_tokens` on `mercury_edit`.

### Fixed

- Edit jobs in `mercury batch` now forward per-job `max_tokens` instead of dropping it in favor of the automatic completion budget.
- `mercury doctor` now honors `--profile` and `--extra`, failing fast on unknown profiles or malformed `--extra` values and sending valid overrides in every probe request.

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
