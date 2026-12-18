# Using mercury from an AI agent

`mercury` is a fast, cheap worker model (a diffusion LLM when one is configured). You stay the planner and reviewer; mercury does the typing. Paste this file into your agent's instructions, or use the MCP server (`mercury mcp`), which describes the same tools natively.

## When to delegate

Delegate when **you already know exactly what the change is** and it is mostly mechanical:

- the same change across many files (renames, API migrations, logging/import swaps, adding a field everywhere)
- rewriting one function or region to a clear spec (`--lines START:END`)
- filling an obvious hole: a trait impl, a match arm per variant, a serializer, a test body
- boilerplate, fixtures, test data, docstrings, commit messages, first drafts

Do it yourself when the change needs investigation, design decisions, multi-step reasoning across files, or is a 1–3 line tweak you can make with your own edit tool faster than writing the instruction.

## How to call it

```bash
# 1. Preview (default): prints a unified diff (or `mercury: no change to <path>` on stderr), touches nothing
mercury edit path/a.rs path/b.rs -i "<precise instruction>"

# 2. Apply with a safety net: writes, runs the check, rolls back ALL files if it fails
mercury edit path/*.rs -i "<precise instruction>" --verify "cargo check -q"

# 3. Infill: put `MERCURY:FILL <what goes here>` on its own line in the file
mercury fill path/file.py -c path/types.py --verify "pytest -q"

# 4. Many independent jobs at once (supports --verify with rollback)
mercury batch jobs.jsonl --verify "cargo check -q"

# Free-form generation (stdin works)
mercury gen --code "..." -c path/for/context.rs
```

If the config defines sampler profiles (`mercury providers` lists them), `--profile fast` is a cheap first draft and `--profile careful` a slower, more accurate one.

Add `--json` to get a structured report: per-file `ok`, `changed`, `written`, `reverted`, `diff`, `error`, plus `usage` (tokens, `cost_usd`) and `verify` (command, `passed`, `output_tail`).

## Writing good instructions

- Be explicit about names, signatures and the exact transformation. "Rename `fetch_user` to `get_user`, including call sites and doc comments" beats "clean up naming".
- Say what must not change. "Do not change public signatures."
- Pass type definitions or interfaces as read-only context with `-c file`.
- For large files, target a region with `--lines` instead of rewriting the whole file. It's faster, cheaper, and nothing outside the region can be clobbered.
- One instruction per call. Split unrelated changes into a batch.

## Exit codes

`0` ok · `1` error (or every batch job failed) · `2` usage · `3` `--verify` failed and everything was rolled back · `4` some jobs failed or output was truncated (nothing truncated is ever written).

## Always

- Review the diff (or `--json` report) before you rely on it.
- Prefer `--verify` with the project's fastest correctness check over a bare `--write`.
- If mercury fails twice on the same task, do it yourself. Its strength is cheap first attempts.

## MCP setup

`mercury mcp` speaks MCP over stdio and exposes `mercury_edit`, `mercury_fill`, `mercury_generate`, and `mercury_batch`. Ensure `mercury` is on `PATH` and your provider keys (or config file) are available to the server process.

### Claude Code

```bash
claude mcp add mercury -- mercury mcp
```

### Codex

Register via the CLI:

```bash
codex mcp add mercury -- mercury mcp
```

Or add it directly to `~/.codex/config.toml`:

```toml
[mcp_servers.mercury]
command = "mercury"
args = ["mcp"]
```

### Cursor

Add `mercury` to `.cursor/mcp.json` (project) or `~/.cursor/mcp.json` (global):

```json
{
  "mcpServers": {
    "mercury": {
      "command": "mercury",
      "args": ["mcp"]
    }
  }
}
```
