# Contributing

mercury is a small, sharp tool: a fast worker that other agents call. New features should make delegation faster, cheaper, safer or easier for agents to use. Planner-style autonomy belongs in the calling agent, not here.

## Setup

```bash
git clone https://github.com/denster32/mercury-cli
cd mercury-cli
cargo build
```

No API key is needed for the test suite: `tests/cli.rs` runs the real binary against a stub OpenAI-compatible server. To try a real backend, set `ZENMUX_API_KEY`, `OPENROUTER_API_KEY` or `MERCURY_LOCAL_URL` and run `cargo run -- doctor`.

## Before opening a pull request

```bash
cargo fmt --all
cargo clippy --all-targets -- -D warnings
cargo test
cargo +1.85 check --locked --all-targets --all-features
cargo audit
```

## Layout

| File | Responsibility |
|---|---|
| `src/main.rs` | CLI surface and exit codes |
| `src/config.rs` | presets, config files, provider selection |
| `src/provider.rs` | OpenAI-compatible client, retries, fallback, spend ledger |
| `src/tasks.rs` | prompts and output handling for gen / edit / fill |
| `src/patch.rs` | search and replace blocks for `edit --patch` |
| `src/ops.rs` | concurrent file jobs, atomic writes, verify and rollback |
| `src/salvage.rs` | finding the files that pass for `--keep-passing` |
| `src/undo.rs` | snapshots for `mercury undo` |
| `src/batch.rs` | JSONL batch jobs |
| `src/mcp.rs`, `src/mcp_schema.rs` | MCP stdio server and its tool descriptions |
| `tests/cli.rs` | runs the real binary against a stub server |

## Invariants worth protecting

- Nothing is written without `--write` or `--verify`.
- Truncated (`finish_reason=length`) or empty output is never applied.
- A failed `--verify` restores every file it touched.
- `--json` output and exit codes are a contract with agents. Change them deliberately and record it in `CHANGELOG.md`.

## Automated contributors

Bots and coding agents should read [AGENTS.md](AGENTS.md) first. It lists what is in and out of scope.

## Releases

1. Bump `Cargo.toml` and update `CHANGELOG.md`.
2. Confirm CI is green on `main`.
3. Push a tag `vX.Y.Z` (hyphenated versions publish as prereleases). You can also run the Release workflow by hand (Actions → Release → Run workflow) with the version: it creates the tag on `main`.
4. Smoke-test one archive with `scripts/install.sh --version vX.Y.Z`.
