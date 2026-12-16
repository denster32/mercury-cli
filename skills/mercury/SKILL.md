---
name: mercury
description: Delegate well-specified, mechanical code edits, infills, boilerplate and bulk multi-file changes to the `mercury` CLI, a fast and cheap diffusion-LLM worker. Use when the exact change is already known and typing it out would be slow or repetitive (same edit across many files, rewriting one region to spec, filling an obvious function body, generating fixtures). Not for investigation or design work.
---

# mercury: delegate mechanical code work

`mercury` is installed on PATH. It runs a fast diffusion LLM and returns diffs. You plan and review; it types.

## Commands

- Preview an edit (no writes): `mercury edit FILES... -i "precise instruction"`
- Apply with rollback safety: `mercury edit FILES... -i "..." --verify "<fast check, e.g. cargo check -q / tsc --noEmit / pytest -q -x>"`
- Rewrite just a region: `mercury edit FILE --lines START:END -i "..." --write`
- Read-only context: add `-c path/to/types.rs` (repeatable on `edit`, `fill`, and `gen`)
- Infill: put a line `MERCURY:FILL <what goes here>` in the file, then `mercury fill FILE -c types.rs --max-tokens 1024 --verify "<fast check>"`
- Many independent jobs: write JSONL (`{"op":"edit","file":"a.rs","instruction":"...","context":["types.rs"],"max_tokens":1024,"temperature":0.0}` per line; `context_files` also accepted) and run `mercury batch jobs.jsonl --verify "<fast check>"`
- Generate text/code: `mercury gen --code "..." -c types.rs`

Add `--json` for a structured report (preview mode prints `mercury: no change to <path>` on stderr when a file is unchanged). Exit codes: `0` ok, `1` error (or every job failed without truncation), `2` usage (including interactive TTY stdin), `3` `--verify` failed (all changes rolled back), `4` partial failure or truncated output (truncated output is never written).

## Rules

1. Only delegate when you can state the change precisely. Name the identifiers, signatures and constraints.
2. Prefer `--verify` with the project's fastest check over a bare `--write`.
3. Read the resulting diff before moving on.
4. If mercury fails twice on a task, do it yourself.
