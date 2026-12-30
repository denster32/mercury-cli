# mercury

**A fast, cheap code worker that other AI agents call.**

Frontier agents (Claude Code, Codex, Cursor, your own scripts) are good at deciding *what* to change and slow, expensive at typing it out. `mercury` does the typing: the same edit across many files, a hole to fill in, boilerplate, fixtures. It is built for **diffusion LLMs**, which write a whole span in parallel instead of one token at a time, and works with any OpenAI-compatible model.

```bash
mercury edit "src/**/*.rs" -i "replace log::info! with tracing::info!" --verify "cargo check"
```

That edits every matching file in parallel, runs the check, and puts everything back if the check fails.

- **Safe by default.** You get a diff unless you ask for writes. Writes are atomic and can be undone. Cut-off or empty model output is never applied, and a file you changed in the meantime is never overwritten.
- **Checked by your own tools.** `--verify CMD` rolls back a change that fails. `--keep-passing` reverts only the files at fault, and `--verify-retries N` lets the model fix them first.
- **Made for agents.** An MCP server, `--json` on every command, stdin input, and exit codes that mean something.
- **You see the cost.** Every call reports tokens, time and dollars, and `--max-cost` stops a run at a limit.

## Install

```bash
curl -fsSL https://raw.githubusercontent.com/denster32/mercury-cli/main/scripts/install.sh | bash -s -- --version v2.0.0-alpha.2
```

This README describes `main`, which is ahead of that release. To get everything below, build from source with Rust 1.85 or newer:

```bash
cargo install --locked --git https://github.com/denster32/mercury-cli
```

## Pick a model

You need one of these. With more than one, mercury tries them in this order and moves on when one is down.

| Preset | What it is | Setup |
|---|---|---|
| `local` | Your own server, by default the diffusion LLM `inclusionAI/LLaDA2.1-mini` | `export MERCURY_LOCAL_URL=http://127.0.0.1:30000/v1` |
| `zenmux` | Hosted LLaDA 2.1 flash, a diffusion LLM ($0.28 in, $2.85 out per million tokens) | `mercury keys set zenmux` |
| `openrouter` | A cheap conventional model, `deepseek/deepseek-v4-flash` | `mercury keys set openrouter` |

`ZENMUX_API_KEY` and `OPENROUTER_API_KEY` in the environment work too. Then check the setup:

```bash
mercury doctor
```

To run LLaDA yourself with SGLang, on a GPU:

```bash
python -m sglang.launch_server --model-path inclusionAI/LLaDA2.1-mini \
  --dllm-algorithm LowConfidence --host 127.0.0.1 --port 30000
```

The `local` preset also talks to vLLM, `llama-server`, LM Studio and Ollama. For Ollama, set `MERCURY_LOCAL_URL=http://127.0.0.1:11434/v1` and `MERCURY_LOCAL_MODEL=qwen3-coder`. [Other endpoints](docs/REFERENCE.md#configuration) take a few lines of config.

## Use it from an agent

One command registers the MCP server with your agent:

```bash
mercury init --mcp claude     # or codex, cursor, vscode, windsurf, gemini, zed
```

The agent then has `mercury_edit`, `mercury_fill`, `mercury_generate`, `mercury_batch`, `mercury_status` and `mercury_undo`.

For an agent that works through a shell, add [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md) to its instructions, or put [skills/mercury/SKILL.md](skills/mercury/SKILL.md) in `~/.claude/skills/mercury/`.

## Use it yourself

**Edit** files with one instruction:

```bash
mercury edit src/api.rs -i "add timeout_secs: u64 to Config, default 30"   # shows a diff
mercury edit a.ts b.ts c.ts -i "convert callbacks to async/await" --write            # applies it
mercury edit src/*.rs -i "switch to tracing" --confirm                               # asks about each file
```

**Aim** at part of a long file, which is faster and cheaper than rewriting all of it:

```bash
mercury edit big.py --symbol parse_config -i "add type hints"    # one function, class or type
mercury edit big.py --lines 120:180 -i "add type hints"          # a line range
mercury edit big.py --patch -i "rename retries to max_retries"   # only the changed lines, anywhere
```

**Check** the result and decide what happens when it fails:

```bash
mercury edit "src/**/*.ts" -i "..." --verify "tsc --noEmit"                      # all or nothing
mercury edit "src/**/*.ts" -i "..." --verify "tsc --noEmit" --keep-passing       # keep the good files
mercury edit "src/**/*.ts" -i "..." --verify "tsc --noEmit" --verify-retries 2   # let the model fix it
mercury undo                                                                     # take the last write back
```

**Fill** holes you mark with a comment such as `// MERCURY:FILL validate the input`:

```bash
mercury fill src/ --write
mercury fill --watch --write "src/**/*.rs"    # fill them each time you save
```

**Generate** text, code or JSON that must match a schema:

```bash
git diff | mercury gen "write a conventional commit message for this diff"
mercury gen --code "a Rust fn that parses ISO-8601 durations" -c src/time.rs
mercury gen --schema user.schema.json -o users.json "20 realistic users"
```

**Batch** many different jobs, one JSON object per line:

```bash
mercury batch jobs.jsonl --verify "cargo check"
```

```jsonl
{"op": "edit", "file": "src/a.rs", "instruction": "rename Foo to Bar"}
{"op": "fill", "file": "src/d.rs", "hint": "implement Display"}
{"op": "gen", "file": "tests/d.rs", "prompt": "unit tests for Display", "context": ["src/d.rs"]}
```

There is more: `mercury chat`, `bench`, `logs`, `models`, `config`, a response cache and shell completions. Every command and flag is in [docs/CLI.md](docs/CLI.md), the details are in [docs/REFERENCE.md](docs/REFERENCE.md), and `mercury <command> --help` shows the ones that apply.

## Configure it

`mercury init` writes a commented `.mercury.toml` for the project, or a global one with `--global`. The settings people change most:

```toml
default = "auto"            # or a provider name
max_cost_usd = 0.50         # stop a run at this much
instructions = "Use anyhow::Context for IO errors."   # house rules sent with every edit

[providers.local]
base_url = "http://127.0.0.1:30000/v1"
model = "inclusionAI/LLaDA2.1-mini"
```

## Privacy

Prompts and files go to the model you pick and nowhere else. Mercury keeps a local log of model, tokens, cost and timing (`mercury logs`). It does not store prompts, answers or chat history unless you turn that on. Undo snapshots of files it overwrote stay on your machine.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | Error, or every job failed |
| 2 | Wrong usage |
| 3 | `--verify` failed and everything was rolled back |
| 4 | Partly done: some files or jobs failed or were reverted, or output was cut off |
| 130, 143 | Stopped by Ctrl-C or a termination signal, changes rolled back |

## What mercury is not

It is not a planner or an autonomous agent. It does one well-specified piece of work per call and expects its caller to decide what to do and check the result. Diffusion LLMs are good at local, pattern-following changes and weaker at long chains of reasoning, so keep that part in the calling agent.

Versions up to `1.0.0-beta.1` were a different tool, a Rust CI repair bot tied to Inception Labs' Mercury API, which no longer exists. That code is in the git history at `8d59bd5`.

## License

Non-commercial use under [LICENSE](LICENSE). See [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md) for commercial terms.
