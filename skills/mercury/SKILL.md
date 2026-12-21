---
name: mercury
description: Delegate well-specified, mechanical code edits, infills, boilerplate and bulk multi-file changes to the `mercury` CLI, a fast and cheap diffusion-LLM worker. Use when the exact change is already known and typing it out would be slow or repetitive (same edit across many files, rewriting one region to spec, filling an obvious function body, generating fixtures). Not for investigation or design work.
---

# mercury: delegate mechanical code work

`mercury` is installed on PATH. It runs a fast diffusion LLM and returns diffs. You plan and review; it types.

## Commands

- Preview an edit (no writes): `mercury edit FILES... -i "precise instruction"` (`--max-tokens N` caps completion per file; `--system "..."` appends a per-call rule; `--no-instructions` skips `.mercury.toml` `instructions`/`instructions_file`; `--no-edit-guards` bypasses placeholder/truncation/dropped-import guards for intentional large deletions)
- Filter stdin or a single file to raw stdout: `cat app.rs | mercury edit - --path-hint app.rs -i "..." --stdout` or `cat tpl.py | mercury fill - --lang py --stdout` (`--stdout` prints resulting code verbatim for a single target with stats on stderr; incompatible with `--write`, `--verify`, and `--json`; `-` cannot be combined with `--write`, `--verify`, other files, or `edit -i -`)
- Apply with rollback safety: `mercury edit FILES... -i "..." --verify "<fast check, e.g. cargo check -q / tsc --noEmit / pytest -q -x>"` (set `--verify-timeout SECS` to override the `600`s default)
- Rewrite just a region: `mercury edit FILE --lines START:END -i "..." --write`, or across files with `--regex PATTERN` or `--symbol NAME` (mutually exclusive)
- Read-only context: add `-c path/or/dir/or/glob` (`--context`, repeatable; expands files, directories, and globs on `edit`, `fill`, and `gen`; add `--include-ignored` to include `.gitignore`-ignored and hidden files)
- Infill: put one or more `MERCURY:FILL <what goes here>` comment lines across one or more files, then `mercury fill FILES... --write` (or `--verify "..."`, `--system "..."`, `--no-instructions`)
- Many independent jobs: write JSONL (`{"op":"edit","file":"a.rs","instruction":"..."}` per line; supports `context`, `include_ignored`, `system`, `no_instructions`, `max_tokens`, `temperature`, `profile`, `schema`, `regex`, `symbol`, `skip_safety_guards`) and run `mercury batch jobs.jsonl --write` (or `--verify "..."`, `--no-instructions`, `--no-edit-guards`, `--fail-fast` to stop queuing on first failure, `--failed-out failed.jsonl` to save failed/skipped/reverted lines for replay)
- Generate text/code: `mercury gen --code "..."`, `mercury gen --schema schema.json -o out.json "..."` (`-o/--output` writes atomically; supports `--system "..."` and `--no-instructions`), or `mercury gen --stream "..."` (SSE plain text; incompatible with `--code`, `--schema`, `--json`, `--output`, and `--dry-run`)
- Inspect and setup: `mercury providers` (list providers with pricing, timeouts, missing key env vars, and profiles; pass `-v`/`--verbose` for `extra` and profile parameter values; `--json` adds `price_in_per_mtok`, `price_out_per_mtok`, `request_usage_cost`, `timeout_secs`, `extra`, `profile_params`), `mercury config` / `mercury config show` (inspect merged settings, effective `[logging]` with `MERCURY_NO_LOG`/`MERCURY_LOG_FILE` overrides, active `instructions`/`instructions_file` with `-v`/`--verbose` for full text, sources, and redacted providers offline; `--json` includes structured `logging` and `instructions` objects), `mercury config path` (show resolved config paths offline), `mercury doctor` (check config/ping), `mercury bench` (probe latency/cost/quality), `mercury init` (write starter config to `./.mercury.toml`, `--global`, or `--config PATH`; `--mcp <claude|codex|cursor|vscode|windsurf|gemini|zed>` registers `mercury mcp` with `--global`, `--config PATH`, `--force`, `--dry-run`, `--json`), `mercury logs` (`-n`, `--since`, `--stats`, `--json`, `path`, `clear`), `mercury completions <SHELL>`
- MCP stdio server: `mercury mcp` (accepts global flags including `--dry-run`; exposes `mercury_edit`, `mercury_fill`, `mercury_generate`, `mercury_batch`, all supporting per-call `dry_run`, `no_instructions`, and `context`/`context_files` aliases; `mercury_generate` also exposes `code`/`code_only` and streams `notifications/progress` when `_meta.progressToken` is set and dry-run is off; `mercury_batch` requires non-empty `jobs`, exposes discriminated `oneOf` job schemas, and supports batch-level `fail_fast` and `skip_safety_guards`; deterministic parameter errors like unknown `profile`, invalid context globs, invalid `schema`, alias collisions, or empty `jobs` return JSON-RPC `-32602`)

Global flags: `--profile NAME` (`MERCURY_PROFILE`), `--config PATH`, `--max-cost USD`, `--extra KEY=VALUE` (repeatable), `--color auto|always|never`, `--dry-run` (pre-flight preview on `gen`, `edit`, `fill`, `batch`, `mcp`, and `init --mcp` without calling a model or modifying files), `--no-log` (`MERCURY_NO_LOG=1`), `-q/--quiet`, `-v/--verbose` (`MERCURY_VERBOSE`, redacted HTTP diagnostics on stderr; conflicts with `--quiet`), `--json` (all commands except `completions`, `gen --stream`, and `mcp`). Preview mode prints `mercury: no change to <path>` on stderr when a file is unchanged. Exit codes: 0 ok, 1 error (or every batch job failed), 2 usage, 3 verify failed (all changes rolled back), 4 partial failure or truncated output (truncated output is never written).

## Rules

1. Only delegate when you can state the change precisely. Name the identifiers, signatures and constraints.
2. Prefer `--verify` with the project's fastest check over a bare `--write`.
3. Read the resulting diff before moving on.
4. If mercury fails twice on a task, do it yourself.
