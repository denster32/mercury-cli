# Notes for automated contributors

This file is for coding agents and bots (Stitch, Codex, Claude and others) that open pull requests here. Humans should read [CONTRIBUTING.md](CONTRIBUTING.md).

## What mercury is

A small, fast worker CLI that *other* agents call to do well-specified code edits, infills and generation cheaply. It talks to diffusion LLMs (LLaDA via SGLang or ZenMux) and falls back to cheap autoregressive models (OpenRouter). The calling agent does the planning; mercury does the typing.

## Ground rules

- **One concern per PR.** Before opening one, check the open PRs: if another already covers the theme, improve that one or pick something else. Duplicate PRs get closed.
- **Keep it small.** No new subsystems, background daemons, databases, plugin systems or config DSLs. If a change needs more than about 300 lines of non-test code, open an issue proposing it first.
- **No new dependencies** unless they replace hand-written code that is clearly worse. MSRV is 1.85.
- **Contracts are sacred.** `--json` output shapes, exit codes (0/1/2/3/4) and the MCP tool schemas are relied on by agents. Change them only on purpose, and record the change in `CHANGELOG.md`.
- **Safety invariants:**
  - Nothing is written without `--write`/`--verify`.
  - Truncated or empty model output is never applied.
  - A failed verify restores every file it touched.
  - Writes are atomic.
- **Tests:** every behavior change comes with a test in `tests/cli.rs` (it runs the real binary against a stub server, so no API keys are needed) or a unit test.
- Run `cargo fmt --all`, `cargo clippy --all-targets -- -D warnings` and `cargo test` before pushing.

## Roadmap (good next PRs)

In rough priority order. Take one item per PR.

1. **Streaming for `gen`**: `--stream` prints tokens as they arrive (SSE `stream: true`). No change to the default, non-streaming path.
2. **Diffusion sampler presets**: named `extra` bundles in config (e.g. `[provider.local.profiles.fast] steps = 16`), selected with `--profile`.
3. **`edit --regex`/`--symbol` targeting**: select the region by a regex or a function name instead of line numbers. Plain text search only, no tree-sitter.
4. **Prompt caching hints**: send identical context files first, so provider-side prefix caches hit across a batch.
5. **`mercury bench`**: a tiny built-in latency/cost/quality probe against the configured providers, printed as a table or JSON.
6. **Windows CI job**: build and test on `windows-latest`. Verify already has a `taskkill /T` path that needs coverage.
7. **Docs**: worked examples in `docs/AGENT_GUIDE.md` for Codex and Cursor MCP setup.

## Out of scope

- Autonomous repair loops, planners, "swarms", watch modes. That was mercury 1.x and was removed on purpose (see the `8d59bd5` history).
- Any Inception Labs / Mercury API integration. That service is gone.
- Benchmark harnesses that need checked-in corpora or network access in CI.
