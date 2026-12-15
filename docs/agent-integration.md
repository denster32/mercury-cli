# Agent Integration Guide

Mercury CLI is designed to be invoked both by human operators and by automated coding agents, CI orchestrators, and tool-calling runtimes.

This guide covers runtime schema introspection, non-interactive invocation patterns, exit codes and retry semantics, and ready-to-adapt tool-calling wrappers.

## 1. Runtime Introspection (`mercury schema`)

Agents can introspect every Mercury CLI subcommand, its flags/inputs, its structured output schema, and its exit-code contract at runtime without initializing a `.mercury/` workspace or setting an API key:

```bash
# Full Draft-07 JSON Schema bundle (all commands + JsonEnvelope + exit codes)
mercury-cli schema --format json-schema

# Agent tool-calling manifest for all leaf subcommands
mercury-cli schema --format tool-manifest

# Single-command JSON Schema (dot, space, or hyphen separators accepted)
mercury-cli schema fix
mercury-cli schema edit.apply
mercury-cli schema "config get"

# Standard JSON response envelope schema
mercury-cli schema envelope
```

Static snapshots of these outputs are checked into the repository and verified against the binary on every `cargo test` run:

- [`docs/schemas/cli-schema.json`](schemas/cli-schema.json) — complete JSON Schema bundle
- [`docs/schemas/tool-manifest.json`](schemas/tool-manifest.json) — tool-calling manifest for all leaf subcommands
- [`docs/schemas/json-envelope.json`](schemas/json-envelope.json) — `JsonEnvelope<T>` response contract
- [`docs/schemas/commands/`](schemas/commands/) — per-command JSON Schema files (`fix.json`, `edit.apply.json`, `watch.json`, etc.)

Each tool entry in `tool-manifest.json` includes safety metadata (`mutates_workspace`, `requires_project`, `requires_api_key`, `supports_noninteractive`, `supports_dry_run`) alongside `input_schema` and `output_schema` so an agent runtime can enforce approval gates before calling mutating commands.

## 2. Non-Interactive Invocation Patterns

When invoking Mercury CLI from an agent or CI runner, prefer deterministic, non-interactive flags and structured artifact/output paths.

### `--noninteractive` and CI auto-detection

`fix` and `watch` accept `--noninteractive` (and automatically enable non-interactive mode when `CI=true` is set in the environment):

```bash
# Single bounded repair attempt with compact CI-safe output
mercury-cli fix "Fix failing unit test in src/parser.rs" \
  --max-agents 4 \
  --max-cost 0.50 \
  --noninteractive

# Single-cycle watch + auto-repair (exits after one cycle instead of looping)
mercury-cli watch "cargo test -p my-crate" --repair --noninteractive
```

### `--dry-run` before mutating files

`edit apply` supports `--dry-run` to preview a unified diff without modifying the worktree:

```bash
mercury-cli edit apply src/lib.rs \
  --update-snippet "pub fn answer() -> u32 { 42 }" \
  --dry-run
```

For CI workflow-based repair (`.github/workflows/repair.yml`), pass `-f dry_run=true` to generate the full evidence bundle without pushing a branch or opening a draft PR.

### Structured JSON output & `--json` / `JsonEnvelope` contract

Mercury CLI defines a canonical [`JsonEnvelope<T>`](schemas/json-envelope.json) contract for machine-readable command responses:

```json
{
  "schema_version": "1",
  "ok": true,
  "command": "fix",
  "exit_code": 0,
  "data": { "...": "..." }
}
```

On failure, `ok` is `false` and `error` carries `{ "code", "message", "retryable" }`.

Current runtime structured-output surfaces in `1.0.0-beta.1`:

- `mercury-cli schema [--format json-schema|tool-manifest]` always emits strict JSON on stdout.
- `mercury-cli plan "<goal>" --output /tmp/plan.json` writes the typed `ExecutionPlan` JSON directly to disk.
- `mercury-cli status --live` automatically switches from the interactive TTY dashboard to a newline-delimited JSONL event stream whenever stdout is piped (non-TTY).
- `mercury-cli fix` and `mercury-cli watch` always persist structured JSON artifacts under `.mercury/runs/<run-id>/` (`summary-index.json`, `watch.json`, `execution-summary.json`, `metadata.json`, `audit.log`). Agents should parse `summary-index.json` as the primary structured result after `fix` or `watch` completes.
- Passing a global `--json` flag is part of the `JsonEnvelope` contract target; until every subcommand natively emits `JsonEnvelope` on stdout, wrappers should read stdout for `schema`/`status --live`, `--output` for `plan`, and `summary-index.json` for `fix`/`watch`.

### Stdin piping and non-TTY hygiene

- Close or redirect stdin (`< /dev/null`) when spawning Mercury CLI from an agent subprocess so child verifier commands (`cargo test`, `cargo clippy`) never block waiting for terminal input.
- Pipe `mercury-cli status --live` through a line reader (e.g. `mercury-cli status --live --interval-ms 500 | jq -c .`) to consume JSONL candidate/phase/runtime events without a TTY.
- Pass credentials via environment variables (`INCEPTION_API_KEY`, or backward-compatible `MERCURY_API_KEY`) rather than CLI arguments. Mercury redacts configured API-key markers before writing run artifacts.

### Agent safety boundaries

- **Verifier allowlist**: `fix` and `watch` only execute allowlisted direct Rust verifier commands (`cargo test`, `cargo check`, `cargo clippy`, including safe env-prefix forms) and selected experimental TypeScript commands. Shell chaining (`&&`, `|`, `;`) is rejected by default.
- **Candidate isolation**: `fix` evaluates candidate patches inside disposable repo copies/worktrees under `.mercury/worktrees/` and copies changes back only after local verification passes.
- **Budget caps**: Always set `--max-cost` and `--max-agents` on `fix` invocations in autonomous loops to bound spend and wall-clock time.

## 3. Exit-Code Table & Retry Semantics

| Exit Code | Name | Meaning | Retryable? | Recommended Agent Action |
| --- | --- | --- | --- | --- |
| `0` | `success` | Command completed without an unhandled error. | No | Inspect stdout or `.mercury/runs/<id>/summary-index.json` to check repair/verification outcome. |
| `1` | `runtime_error` | Unhandled runtime, I/O, database, config, API, allowlist, or verification error. | Conditional | Inspect stderr to classify: retry with exponential backoff on transient HTTP/429/5xx API errors; do **not** retry on missing `INCEPTION_API_KEY`, uninitialized `.mercury/`, disallowed verifier command, or budget exceeded. |
| `2` | `usage_error` | Invalid CLI arguments, unknown subcommand, or flag validation failure (`clap`). | No | Re-read `mercury-cli schema <command>` and fix the argument structure before re-invoking. |
| `130` | `interrupted` | Process terminated by `SIGINT` (Ctrl-C), e.g. stopping `watch` or `status --live`. | Yes | Safe to restart if the interruption was caused by a timeout or external cancellation. |

### Retry guidance for `exit 1`

1. **Non-retryable `exit 1` conditions** (fail fast and surface to operator/planner):
   - `not a Mercury project (no .mercury/ directory found)` -> run `mercury-cli init` first.
   - `missing API key` -> configure `INCEPTION_API_KEY`.
   - Verifier allowlist rejection -> rewrite the verifier command to a direct `cargo test|check|clippy` invocation.
   - `budget exceeded` -> increase `--max-cost` or narrow the repair goal.
2. **Retryable `exit 1` conditions** (bounded exponential backoff, e.g. 2–3 attempts with jitter):
   - Upstream Mercury API timeouts, HTTP `429` rate limits, or `5xx` responses (note: Mercury CLI already performs internal API retries per `scheduler.retry_limit` in `.mercury/config.toml`).
   - Transient SQLite lock contention when multiple processes access `.mercury/thermal.db` concurrently.

## 4. Example Tool-Calling Wrappers

### OpenAI / Anthropic tool definitions (Python)

Load `mercury-cli schema --format tool-manifest` at agent startup to register Mercury commands directly as typed tools:

```python
import json
import subprocess
from typing import Any


def load_mercury_tools(binary: str = "mercury-cli") -> list[dict[str, Any]]:
    raw = subprocess.check_output(
        [binary, "schema", "--format", "tool-manifest"],
        stdin=subprocess.DEVNULL,
        text=True,
    )
    manifest = json.loads(raw)
    # OpenAI Responses / Chat Completions function tool format
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"],
            },
        }
        for tool in manifest["tools"]
    ]


def invoke_mercury_fix(
    description: str,
    max_agents: int = 4,
    max_cost: float = 0.50,
    binary: str = "mercury-cli",
) -> dict[str, Any]:
    proc = subprocess.run(
        [
            binary,
            "fix",
            description,
            "--max-agents",
            str(max_agents),
            "--max-cost",
            str(max_cost),
            "--noninteractive",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "ok": proc.returncode == 0,
        "exit_code": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }
```

For Anthropic's Messages API, map each manifest entry to `{ "name": tool["name"], "description": tool["description"], "input_schema": tool["input_schema"] }`.

### MCP (Model Context Protocol) tool registration (TypeScript)

Because each tool in `tool-manifest.json` already provides `name`, `description`, and a Draft-07 `input_schema`, you can expose Mercury CLI through an MCP server with minimal glue:

```ts
import { execFileSync, execFile } from "node:child_process";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);

interface MercuryTool {
  name: string;
  command: string;
  argv: string[];
  description: string;
  mutates_workspace: boolean;
  input_schema: Record<string, unknown>;
}

export function listMcpTools(binary = "mercury-cli") {
  const stdout = execFileSync(binary, ["schema", "--format", "tool-manifest"], {
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
  });
  const manifest = JSON.parse(stdout) as { tools: MercuryTool[] };
  return manifest.tools.map((tool) => ({
    name: tool.name,
    description: tool.description,
    inputSchema: tool.input_schema,
  }));
}

export async function runWatchRepair(command: string, binary = "mercury-cli") {
  const { stdout, stderr } = await execFileAsync(
    binary,
    ["watch", command, "--repair", "--noninteractive"],
    { env: { ...process.env, CI: "true" } },
  );
  return { stdout, stderr };
}
```

### Shell / CI orchestrator wrapper

```bash
#!/usr/bin/env bash
set -euo pipefail

# 1. Verify config and schema contract before running repair
mercury-cli config validate < /dev/null

# 2. Run a single non-interactive watch-repair cycle
set +e
mercury-cli watch "cargo test --all-features" --repair --noninteractive < /dev/null
status=$?
set -e

# 3. Locate the latest artifact bundle summary
latest_summary="$(ls -t .mercury/runs/*/summary-index.json 2>/dev/null | head -n 1 || true)"
if [[ -n "${latest_summary}" ]]; then
  cat "${latest_summary}"
fi

exit "${status}"
```
