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
- **Keep docs in sync.** `docs/CLI.md` is generated: after changing a command or flag, run `MERCURY_UPDATE_DOCS=1 cargo test --test cli docs_cli_reference` and commit it. Batch fields, MCP parameters, config keys and error codes go in `docs/REFERENCE.md`. Touch `README.md`, `docs/AGENT_GUIDE.md` and `skills/mercury/SKILL.md` only for something most callers need to know: agents load the last two into their context, and tests cap their size.
- **Changelog:** one or two plain sentences per change, under `[Unreleased]`, about what a user notices. No field lists or implementation notes.
- **Tests:** every behavior change comes with a test in `tests/cli.rs` (it runs the real binary against a stub server, so no API keys are needed) or a unit test.
- Run `cargo fmt --all`, `cargo clippy --all-targets -- -D warnings`, `cargo test` and `cargo audit` before pushing.

## Finding unclaimed work

Before starting a PR, check open GitHub issues and open pull requests to pick an unclaimed item and avoid duplicating work already in flight. Look for focused, single-concern improvements (bug fixes, test coverage, provider/UX ergonomics, or clearly scoped CLI/MCP enhancements) that fit the ground rules above.

## Out of scope

- Autonomous repair loops, planners, "swarms". That was mercury 1.x and was removed on purpose (see the `8d59bd5` history).
- Any Inception Labs / Mercury API integration. That service is gone.
- Benchmark harnesses that need checked-in corpora or network access in CI.
