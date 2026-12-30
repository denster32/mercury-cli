# Using mercury from an AI agent

`mercury` is a fast, cheap worker model behind one command. You plan and review; it types. Paste this file into your agent's instructions, or register the MCP server with `mercury init --mcp <host>`, which offers the same work as tools.

## When to delegate

Delegate when **you already know exactly what the change is** and typing it out is the slow part:

- the same change across many files: renames, API migrations, a field added everywhere
- one function, region or file rewritten to a clear spec
- an obvious hole: a trait impl, a match arm per variant, a serializer, a test body
- boilerplate, fixtures, docstrings, commit messages, first drafts

Do it yourself when the change needs investigation or design, or when it is a few lines you could edit faster than describe.

## Calls to know

```bash
# Many files, one instruction. Everything is restored if the check fails.
mercury edit "src/**/*.rs" -i "<precise instruction>" --verify "cargo check -q"

# The same, but keep the files that pass and let the model repair the others first.
mercury edit "src/**/*.rs" -i "..." --verify "cargo check -q" --verify-retries 1 --keep-passing

# Part of a long file: cheaper, faster, and the rest cannot be touched.
mercury edit src/big.rs --symbol parse_config -i "..." --write
mercury edit src/big.rs --lines 120:180 -i "..." --write
mercury edit src/big.rs --patch -i "..." --write      # small changes scattered through the file

# Holes marked with a comment such as `// MERCURY:FILL parse the header`.
mercury fill src/a.rs src/b.rs -c src/types.rs --verify "cargo test -q"

# Different jobs at once, one JSON object per line. failed.jsonl can be run again.
mercury batch jobs.jsonl --verify "cargo check -q" --failed-out failed.jsonl

# Text, code or JSON. Piped input is added to the prompt.
git diff | mercury gen "write a commit message for this diff"
mercury gen --schema user.schema.json -o users.json "20 realistic users"

mercury undo      # take back the last write
mercury doctor    # is a model reachable?
```

Batch lines look like this:

```jsonl
{"op": "edit", "file": "src/a.rs", "instruction": "rename Foo to Bar", "symbol": "Foo"}
{"op": "fill", "file": "src/b.rs", "hint": "implement Display"}
{"op": "gen", "file": "tests/c.rs", "prompt": "unit tests for parse_header", "context": ["src/c.rs"]}
```

A `gen` job writes a new file without the text passing through you. Leave `file` out to get the text back.

Also useful:

- Without `--write` or `--verify` you get a diff and nothing is written.
- `-c PATH` adds read-only context: a file, directory or glob. Repeat it as needed.
- `--json` gives a report you can parse. `--instruction-file PATH` avoids quoting trouble with long instructions.
- `--max-cost USD` caps a run. `--dry-run` shows targets and worst-case cost without calling a model.
- Quote globs, and leave files out with `!`: `mercury edit src '!src/generated' -i "..."`. One call takes up to 64 files from globs and directories.

## Write the instruction like a spec

- Name things: "Rename `fetch_user` to `get_user`, including call sites and doc comments", not "clean up naming".
- Say what must stay: "Do not change public signatures."
- Pass the types it needs with `-c`. The model sees only the file, your instruction and that context.
- One change per call. Use a batch for unrelated ones.

## Read the result

| Exit code | Meaning | Do |
|---|---|---|
| 0 | Done | Read the diff |
| 1 | Failed | Read the error; `mercury doctor` if no provider answered |
| 2 | Wrong usage | Fix the command |
| 3 | The check failed, everything restored | Sharpen the instruction, or do it yourself |
| 4 | Partly done | See which files have `ok: false` and handle those |

With `--json`, a failure has an `error_code` and says if it is `retryable`. `file_changed` means the file was edited while the model worked: nothing was overwritten, run it again.

## Always

- Use `--verify` with the project's fastest check rather than a bare `--write`.
- Review the diff before you rely on it.
- If mercury fails twice on the same task, do it yourself. Its strength is cheap first attempts.

All commands and flags are in [CLI.md](CLI.md). Batch fields, configuration, error codes and the MCP tools are in [REFERENCE.md](REFERENCE.md).
