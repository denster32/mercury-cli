---
name: mercury
description: Delegate well-specified, mechanical code edits, infills, boilerplate and bulk multi-file changes to the `mercury` CLI, a fast and cheap diffusion-LLM worker. Use when the exact change is already known and typing it out would be slow or repetitive (same edit across many files, rewriting one region to spec, filling an obvious function body, generating fixtures). Not for investigation or design work.
---

# mercury: delegate mechanical code work

`mercury` is on PATH. It hands a precise instruction to a fast, cheap model and returns diffs. You plan and review; it types.

## Commands

```bash
# Same change in many files, all restored if the check fails
mercury edit "src/**/*.ts" -i "precise instruction" --verify "tsc --noEmit"
# Keep the files that pass, and give the model one try at repairing the rest
mercury edit "src/**/*.ts" -i "..." --verify "tsc --noEmit" --verify-retries 1 --keep-passing

# Part of a long file (cheaper, and the rest cannot be touched)
mercury edit src/big.py --symbol parse_config -i "..." --write
mercury edit src/big.py --lines 120:180 -i "..." --write
mercury edit src/big.py --patch -i "..." --write     # small scattered changes

# Fill comment lines such as `# MERCURY:FILL validate the input`
mercury fill src/a.py -c src/types.py --verify "pytest -q"

# Different jobs at once; run failed.jsonl again to retry
mercury batch jobs.jsonl --verify "cargo check -q" --failed-out failed.jsonl

# Text, code (--code) or JSON (--schema FILE); piped input joins the prompt
git diff | mercury gen "write a commit message for this diff"

mercury undo     # take back the last write
```

Batch lines: `{"op":"edit","file":"a.rs","instruction":"..."}`, `{"op":"fill","file":"b.rs","hint":"..."}`, `{"op":"gen","file":"new_test.rs","prompt":"...","context":["c.rs"]}` (writes a new file; without `file` the text comes back).

- Without `--write` or `--verify` you only get a diff.
- `-c PATH` adds read-only context (file, directory or glob). `--json` gives a parseable report. `--max-cost USD` caps a run.
- Quote globs. `'!src/generated'` leaves files out. A glob or directory may match up to 64 files.

## Rules

1. Name exact identifiers and signatures, and say what must not change. The model sees only the file, the instruction and `-c` context.
2. Prefer `--verify` with the fastest check over a bare `--write`, then read the diff.
3. Exit codes: 0 done, 1 failed, 2 wrong usage, 3 check failed and everything restored, 4 partly done (look for `ok: false`).
4. No provider answering? Run `mercury doctor`.
5. After two failures on the same task, do it yourself.

More: `mercury <command> --help`.
