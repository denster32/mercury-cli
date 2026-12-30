# Command reference

<!-- Generated from `mercury --help`. After changing the CLI, run:
     MERCURY_UPDATE_DOCS=1 cargo test --test cli docs_cli_reference -->

Every command and flag, as `--help` prints them. [REFERENCE.md](REFERENCE.md) explains how they work together.

Global options can go before or after the command. Each command lists the ones it takes, and any other is a usage error.

```text
Fast, cheap code-generation worker for AI agents (diffusion LLMs first, any OpenAI-compatible API as fallback)

Usage: mercury [OPTIONS] <COMMAND>

Commands:
  gen            Generate text or code from a prompt (reads stdin when PROMPT is omitted or `-`; appends piped or redirected stdin when PROMPT or `--prompt-file` is provided)
  chat           Start an interactive multi-turn chat REPL (slash commands: /help, /reset, /multi, /exit, /quit)
  edit           Apply one instruction to one or more files, directories, or globs (in parallel), or `-` to filter stdin to stdout. Prints diffs unless --write
  fill           Fill lines containing the marker (default MERCURY:FILL) in one or more files, directories, or globs (in parallel), or `-` to filter stdin to stdout
  batch          Run many edit/fill/gen jobs from a JSONL file (`-` or omitted: stdin). Emits JSONL (one JSON object with --json)
  mcp            Serve as an MCP tool server on stdio (for Claude Code, Codex, Cursor, ...)
  doctor         Check configuration and ping each provider
  bench          Benchmark configured providers for latency, throughput, cost, and quality
  providers      List configured providers (with -v, also extra request fields and profile values; with --models, also query live models)
  models         List live models advertised by configured providers (`GET {base_url}/models`)
  config         Inspect and update resolved config paths, merged settings, and effective sources offline
  init           Write a starter config (./.mercury.toml, --config PATH, or the global config with --global), or register mercury in an MCP host config with --mcp
  logs           Inspect, filter, summarize, or clear the JSONL request log
  conversations  List, inspect, delete, or clear saved `mercury gen` conversations
  keys           Manage stored provider API keys in a 0o600 user file
  cache          Inspect or clear the disk response cache
  undo           Restore or inspect files modified by write runs in this workspace
  completions    Generate shell completion scripts
  help           Print this message or the help of the given subcommand(s)

Options:
  -h, --help     Print help
  -V, --version  Print version

Global Options:
  -p, --provider <PROVIDER>        Provider name (local, zenmux, openrouter, or one from config). Default: config, else auto [env: MERCURY_PROVIDER=]
  -m, --model <MODEL>              Override the provider's model id (or a configured/built-in alias from `[aliases]`) [env: MERCURY_MODEL=]
      --config <CONFIG>            Use this config file instead of the global + project config (for `init`, write to this path)
      --json                       Emit machine-readable JSON on stdout
  -q, --quiet                      Suppress the stats line on stderr
  -v, --verbose                    Emit redacted HTTP diagnostics (URL, status, retries, fallbacks, error bodies) on stderr [env: MERCURY_VERBOSE=]
      --max-cost <MAX_COST>        Stop issuing requests once this invocation has spent this many USD
  -j, --concurrency <CONCURRENCY>  Max concurrent requests
  -t, --temperature <TEMPERATURE>  Sampling temperature
      --extra <KEY=VALUE>          Extra request-body field, KEY=VALUE (VALUE parsed as JSON when possible). Repeatable. Useful for diffusion sampler knobs, e.g. --extra steps=32
      --profile <PROFILE>          Apply a named sampler profile (`[providers.NAME.profiles.PROFILE]`) to every provider that defines it; others run with their defaults [env: MERCURY_PROFILE=]
      --color <COLOR>              When to colorize diff output (auto, always, never). Respects NO_COLOR in auto mode [default: auto] [possible values: auto, always, never]
      --dry-run                    Preview resolved targets, prompts, and estimated cost without calling a model or modifying files
      --no-log                     Disable persisting request records to the JSONL log file for this invocation. Respects MERCURY_NO_LOG
      --no-progress                Disable live progress updates on stderr
      --cache                      Reuse cached completions on disk for identical requests. Respects MERCURY_CACHE
      --no-cache                   Bypass the disk response cache for this invocation (overrides MERCURY_CACHE and config)

Exit codes: 0 ok · 1 error · 2 usage · 3 verify failed (changes rolled back) · 4 some jobs failed or output truncated · 130 SIGINT · 143 SIGTERM
Docs: https://github.com/denster32/mercury-cli#readme
```

## mercury gen

```text
Generate text or code from a prompt (reads stdin when PROMPT is omitted or `-`; appends piped or redirected stdin when PROMPT or `--prompt-file` is provided)

Usage: mercury gen [OPTIONS] [PROMPT]

Arguments:
  [PROMPT]

Options:
      --prompt-file <PATH>       Read the prompt from a UTF-8 file
  -c, --context <CONTEXT>        Context file, directory, glob pattern, or HTTP(S) URL to include (repeatable)
      --include-ignored          Include .gitignore-ignored and hidden files when expanding --context directories or globs
      --system <SYSTEM>          System prompt
      --system-file <PATH>       Read the system prompt from a UTF-8 file
      --no-instructions          Skip project and global config instructions for this call
      --code                     Return only the code from the first fenced block
      --schema <SCHEMA_OR_FILE>  Enforce structured JSON output matching a JSON Schema (file path or inline JSON object)
      --max-tokens <MAX_TOKENS>  Maximum completion tokens
      --stream                   Print text as it arrives (SSE). Not combinable with --code, --schema, --json, --output, or --dry-run
  -o, --output <PATH>            Write generated output atomically to this file (refuses truncated or empty output)
      --require-clean-git        Refuse to write if the target output file has uncommitted or untracked git changes (requires --output)
      --no-undo                  Skip saving a pre-write undo snapshot for this run (requires --output)
      --continue                 Continue the most recent `mercury gen` conversation (needs `history = true` in config)
      --cid <ID>                 Resume a saved `mercury gen` conversation by ID (needs `history = true` in config) [aliases: --conversation]
  -h, --help                     Print help
```

Global options: `--provider`, `--model`, `--config`, `--json`, `--quiet`, `--verbose`, `--max-cost`, `--temperature`, `--extra`, `--profile`, `--dry-run`, `--no-log`, `--cache`, `--no-cache`

## mercury chat

```text
Start an interactive multi-turn chat REPL (slash commands: /help, /reset, /multi, /exit, /quit)

Usage: mercury chat [OPTIONS]

Options:
  -c, --context <CONTEXT>        Context file, directory, or glob pattern to include on the first turn (repeatable)
      --include-ignored          Include .gitignore-ignored and hidden files when expanding --context directories or globs
      --system <SYSTEM>          System prompt
      --no-instructions          Skip project and global config instructions for this session
      --max-tokens <MAX_TOKENS>  Maximum completion tokens per turn
      --continue                 Continue the most recent saved conversation (needs `history = true` in config)
      --cid <ID>                 Resume a saved conversation by ID (needs `history = true` in config) [aliases: --conversation]
      --no-stream                Disable token streaming and print each reply only after completion
  -h, --help                     Print help
```

Global options: `--provider`, `--model`, `--config`, `--quiet`, `--verbose`, `--max-cost`, `--temperature`, `--extra`, `--profile`, `--no-log`, `--cache`, `--no-cache`

## mercury edit

```text
Apply one instruction to one or more files, directories, or globs (in parallel), or `-` to filter stdin to stdout. Prints diffs unless --write

Usage: mercury edit [OPTIONS] <FILES>...

Arguments:
  <FILES>...  Target file, directory, or glob patterns to edit (`-` reads a single file from stdin and writes the edited code to stdout)

Options:
      --filename <PATH>
          Virtual file path when reading target source from stdin (`-`), used for language detection and diff headers
  -i, --instruction <INSTRUCTION>
          The change to make (`-` reads it from stdin)
      --instruction-file <PATH>
          Read the change instruction from a UTF-8 file
  -l, --lines <LINES>
          Only rewrite this 1-based inclusive line range, START:END
      --regex <REGEX>
          Only rewrite the lines enclosing the unique regex match
      --symbol <SYMBOL>
          Only rewrite the declaration block for this symbol name
  -c, --context <CONTEXT>
          Read-only reference file, directory, glob pattern, or HTTP(S) URL to include (repeatable)
      --include-ignored
          Include .gitignore-ignored and hidden files when expanding target or --context directories or globs
      --system <SYSTEM>
          Additional instructions appended to the edit system prompt
      --system-file <PATH>
          Read additional instructions appended to the edit system prompt from a UTF-8 file
      --no-instructions
          Skip project and global config instructions for this call
      --max-tokens <MAX_TOKENS>
          Maximum completion tokens per file (default: sized from the region rewritten)
      --no-edit-guards
          Bypass post-merge edit safety guards (placeholder markers, truncation, dropped imports)
      --patch
          Have the model return only the changed lines instead of the whole file. Cheaper and faster on long files; automatic above roughly 110 KB
  -w, --write
          Write changes to disk (default: print a unified diff)
      --confirm
          Interactively confirm each changed file's diff before writing (requires a TTY; conflicts with --write, --json, and --watch)
      --verify <VERIFY>
          After writing, run this shell command; if it fails, every change is rolled back. Implies --write unless --confirm is set
      --verify-retries <N>
          Re-prompt the model with failing --verify output up to N times before rolling back (0-5; requires --verify) [default: 0]
      --keep-passing
          When --verify fails, revert only the files that make it fail and keep the rest (exit 4). Re-runs the command up to 12 times to find them
      --require-clean-git
          Refuse to write if any target file has uncommitted or untracked git changes
      --auto-commit
          Automatically stage and commit written files after verified writes
      --no-auto-commit
          Disable git auto-commit for this run (overrides `auto_commit = true` in config)
      --commit-message <MSG>
          Custom git commit message when auto-committing (implies --auto-commit unless --no-auto-commit is set)
      --no-undo
          Skip saving a pre-write undo snapshot for this run
      --verify-timeout <VERIFY_TIMEOUT>
          Seconds before the verify command is killed [default: 600]
  -h, --help
          Print help
```

Global options: `--provider`, `--model`, `--config`, `--json`, `--quiet`, `--verbose`, `--max-cost`, `--concurrency`, `--temperature`, `--extra`, `--profile`, `--color`, `--dry-run`, `--no-log`, `--no-progress`, `--cache`, `--no-cache`

## mercury fill

```text
Fill lines containing the marker (default MERCURY:FILL) in one or more files, directories, or globs (in parallel), or `-` to filter stdin to stdout

Usage: mercury fill [OPTIONS] [FILES]...

Arguments:
  [FILES]...  Target file, directory, or glob patterns to fill (`-` reads a single file from stdin and writes the filled code to stdout; or files, directories, or globs to watch when --watch is set, defaulting to `.`)

Options:
      --filename <PATH>
          Virtual file path when reading target source from stdin (`-`), used for language detection and diff headers
      --hint <HINT>
          What belongs in each hole (else: text after the marker on its line)
      --instruction-file <PATH>
          Read what belongs in each hole from a UTF-8 file (conflicts with --hint)
      --marker <MARKER>
          [default: MERCURY:FILL]
  -c, --context <CONTEXT>
          Read-only reference file, directory, glob pattern, or HTTP(S) URL to include (repeatable)
      --include-ignored
          Include .gitignore-ignored and hidden files when expanding target, --context, or --watch directories or globs
      --system <SYSTEM>
          Additional instructions appended to the fill system prompt
      --system-file <PATH>
          Read additional instructions appended to the fill system prompt from a UTF-8 file
      --no-instructions
          Skip project and global config instructions for this call
      --max-tokens <MAX_TOKENS>
          Maximum completion tokens per hole
      --watch
          Poll files, directories, or globs for saves containing the fill marker and run fills automatically (incompatible with --confirm)
      --interval-ms <INTERVAL_MS>
          Polling interval in milliseconds for --watch (default: 400, minimum: 100) [default: 400]
  -w, --write
          Write changes to disk (default: print a unified diff)
      --confirm
          Interactively confirm each changed file's diff before writing (requires a TTY; conflicts with --write, --json, and --watch)
      --verify <VERIFY>
          After writing, run this shell command; if it fails, every change is rolled back. Implies --write unless --confirm is set
      --verify-retries <N>
          Re-prompt the model with failing --verify output up to N times before rolling back (0-5; requires --verify) [default: 0]
      --keep-passing
          When --verify fails, revert only the files that make it fail and keep the rest (exit 4). Re-runs the command up to 12 times to find them
      --require-clean-git
          Refuse to write if any target file has uncommitted or untracked git changes
      --auto-commit
          Automatically stage and commit written files after verified writes
      --no-auto-commit
          Disable git auto-commit for this run (overrides `auto_commit = true` in config)
      --commit-message <MSG>
          Custom git commit message when auto-committing (implies --auto-commit unless --no-auto-commit is set)
      --no-undo
          Skip saving a pre-write undo snapshot for this run
      --verify-timeout <VERIFY_TIMEOUT>
          Seconds before the verify command is killed [default: 600]
  -h, --help
          Print help
```

Global options: `--provider`, `--model`, `--config`, `--json`, `--quiet`, `--verbose`, `--max-cost`, `--concurrency`, `--temperature`, `--extra`, `--profile`, `--color`, `--dry-run`, `--no-log`, `--no-progress`, `--cache`, `--no-cache`

## mercury batch

```text
Run many edit/fill/gen jobs from a JSONL file (`-` or omitted: stdin). Emits JSONL (one JSON object with --json)

Usage: mercury batch [OPTIONS] [FILE]

Arguments:
  [FILE]

Options:
      --no-instructions
          Skip project and global config instructions for all jobs in this batch
      --no-edit-guards
          Bypass post-merge edit safety guards (placeholder markers, truncation, dropped imports) for edit jobs
      --failed-out <PATH>
          Atomically write original JSONL lines for failed, skipped, or verify-reverted jobs to this path (empty file when all succeed; skipped in --dry-run)
      --fail-fast
          Stop launching new queued jobs after the first failure or truncation (in-flight jobs finish)
  -w, --write
          Write changes to disk (default: print a unified diff)
      --confirm
          Interactively confirm each changed file's diff before writing (requires a TTY; conflicts with --write, --json, and --watch)
      --verify <VERIFY>
          After writing, run this shell command; if it fails, every change is rolled back. Implies --write unless --confirm is set
      --verify-retries <N>
          Re-prompt the model with failing --verify output up to N times before rolling back (0-5; requires --verify) [default: 0]
      --keep-passing
          When --verify fails, revert only the files that make it fail and keep the rest (exit 4). Re-runs the command up to 12 times to find them
      --require-clean-git
          Refuse to write if any target file has uncommitted or untracked git changes
      --auto-commit
          Automatically stage and commit written files after verified writes
      --no-auto-commit
          Disable git auto-commit for this run (overrides `auto_commit = true` in config)
      --commit-message <MSG>
          Custom git commit message when auto-committing (implies --auto-commit unless --no-auto-commit is set)
      --no-undo
          Skip saving a pre-write undo snapshot for this run
      --verify-timeout <VERIFY_TIMEOUT>
          Seconds before the verify command is killed [default: 600]
  -h, --help
          Print help
```

Global options: `--provider`, `--model`, `--config`, `--json`, `--quiet`, `--verbose`, `--max-cost`, `--concurrency`, `--temperature`, `--extra`, `--profile`, `--dry-run`, `--no-log`, `--no-progress`, `--cache`, `--no-cache`

## mercury mcp

```text
Serve as an MCP tool server on stdio (for Claude Code, Codex, Cursor, ...)

Usage: mercury mcp [OPTIONS]

Options:
      --verify-timeout <VERIFY_TIMEOUT>  Seconds before the verify command is killed [default: 600]
  -h, --help                             Print help
```

Global options: `--provider`, `--model`, `--config`, `--quiet`, `--verbose`, `--max-cost`, `--concurrency`, `--temperature`, `--extra`, `--profile`, `--dry-run`, `--no-log`, `--cache`, `--no-cache`

## mercury doctor

```text
Check configuration and ping each provider

Usage: mercury doctor [OPTIONS]

Options:
  -h, --help  Print help
```

Global options: `--provider`, `--model`, `--config`, `--json`, `--quiet`, `--verbose`, `--concurrency`, `--extra`, `--profile`

## mercury bench

```text
Benchmark configured providers for latency, throughput, cost, and quality

Usage: mercury bench [OPTIONS]

Options:
      --runs <RUNS>  Number of probe runs per provider (reports median latency and average throughput) [default: 1]
  -h, --help         Print help
```

Global options: `--provider`, `--model`, `--config`, `--json`, `--quiet`, `--verbose`, `--max-cost`, `--concurrency`, `--temperature`, `--extra`, `--profile`

## mercury providers

```text
List configured providers (with -v, also extra request fields and profile values; with --models, also query live models)

Usage: mercury providers [OPTIONS]

Options:
      --models  Query each ready provider's `/models` endpoint and include live model summaries
  -h, --help    Print help
```

Global options: `--provider`, `--config`, `--json`, `--verbose`

## mercury models

```text
List live models advertised by configured providers (`GET {base_url}/models`)

Usage: mercury models [OPTIONS]

Options:
  -q, --query <TERM>  Filter model IDs by case-insensitive substring (repeatable; all terms must match)
  -h, --help          Print help
```

Global options: `--provider`, `--model`, `--config`, `--json`, `--verbose`

## mercury config

```text
Inspect and update resolved config paths, merged settings, and effective sources offline

Usage: mercury config [OPTIONS] [COMMAND]

Commands:
  show   Show merged settings, effective sources, and redacted provider config (default)
  path   Show resolved config file paths and whether they exist
  get    Get the effective value and source layer for a setting key
  set    Validate and set a config setting in the global, project, or explicit config file
  unset  Remove a config setting from the global, project, or explicit config file
  help   Print this message or the help of the given subcommand(s)

Options:
  -h, --help  Print help
```

Global options: `--config`, `--json`, `--verbose`

### mercury config show

```text
Show merged settings, effective sources, and redacted provider config (default)

Usage: mercury config show [OPTIONS]

Options:
  -h, --help  Print help
```

Global options: `--config`, `--json`, `--verbose`

### mercury config path

```text
Show resolved config file paths and whether they exist

Usage: mercury config path [OPTIONS]

Options:
  -h, --help  Print help
```

Global options: `--config`, `--json`, `--verbose`

### mercury config get

```text
Get the effective value and source layer for a setting key

Usage: mercury config get [OPTIONS] <KEY>

Arguments:
  <KEY>  Dot-separated setting key (e.g. history, cache.enabled, logging.content, providers.zenmux.model)

Options:
  -h, --help  Print help
```

Global options: `--config`, `--json`, `--verbose`

### mercury config set

```text
Validate and set a config setting in the global, project, or explicit config file

Usage: mercury config set [OPTIONS] <KEY> <VALUE>...

Arguments:
  <KEY>       Dot-separated setting key (e.g. history, cache.enabled, concurrency, providers.zenmux.timeout_secs)
  <VALUE>...  Value to set (for `fallback`, pass a comma-separated list or multiple provider names)

Options:
      --global   Write to the global config file (default when neither --project nor --config is passed)
      --project  Write to the project `.mercury.toml` (existing ancestor `.mercury.toml` or `./.mercury.toml`)
  -h, --help     Print help
```

Global options: `--config`, `--json`, `--verbose`

### mercury config unset

```text
Remove a config setting from the global, project, or explicit config file

Usage: mercury config unset [OPTIONS] <KEY>

Arguments:
  <KEY>  Dot-separated setting key to remove

Options:
      --global   Edit the global config file (default when neither --project nor --config is passed)
      --project  Edit the project `.mercury.toml` (existing ancestor `.mercury.toml` or `./.mercury.toml`)
  -h, --help     Print help
```

Global options: `--config`, `--json`, `--verbose`

## mercury init

```text
Write a starter config (./.mercury.toml, --config PATH, or the global config with --global), or register mercury in an MCP host config with --mcp

Usage: mercury init [OPTIONS]

Options:
      --global           Write to the global config path (~/.config/mercury/config.toml, ~/.claude.json, ~/.cursor/mcp.json, ~/.gemini/settings.json, or ~/.config/zed/settings.json; not supported with --mcp vscode)
      --force            Overwrite an existing config file or differing `mercury` MCP server entry
      --mcp <HOST>       Register `mercury mcp` in a host MCP config (claude, codex, cursor, vscode, windsurf, gemini, or zed) [possible values: claude, codex, cursor, vscode, windsurf, gemini, zed]
  -y, --non-interactive  Skip interactive prompts and write the static starter config template [aliases: --yes]
  -h, --help             Print help
```

Global options: `--config`, `--json`, `--quiet`, `--color`, `--dry-run`

## mercury logs

```text
Inspect, filter, summarize, or clear the JSONL request log

Usage: mercury logs [OPTIONS] [COMMAND]

Commands:
  path   Print the resolved request log file path
  clear  Remove the request log file
  help   Print this message or the help of the given subcommand(s)

Options:
  -n, --limit <LIMIT>    Maximum number of most recent entries to show (default: 20, or all with --stats)
      --since <SINCE>    Only include entries since a relative duration (e.g. 30m, 24h, 7d) or ISO-8601 UTC timestamp
      --status <STATUS>  Only include entries with this status (ok or error) [possible values: ok, error]
      --source <SOURCE>  Only include entries from this source (cli or mcp) [possible values: cli, mcp]
      --query <TEXT>     Case-insensitive substring search across prompt, response, error, and error_code
  -r, --response         Print the raw response text of the most recent matching entry
  -x, --extract          Extract the first fenced code block from the most recent matching entry's response
      --stats            Show aggregated call counts, tokens, spend, and fallbacks grouped by provider
  -h, --help             Print help
```

Global options: `--provider`, `--model`, `--config`, `--json`, `--quiet`, `--no-log`

### mercury logs path

```text
Print the resolved request log file path

Usage: mercury logs path [OPTIONS]

Options:
  -h, --help  Print help
```

Global options: `--provider`, `--model`, `--config`, `--json`, `--quiet`, `--no-log`

### mercury logs clear

```text
Remove the request log file

Usage: mercury logs clear [OPTIONS]

Options:
  -h, --help  Print help
```

Global options: `--provider`, `--model`, `--config`, `--json`, `--quiet`, `--no-log`

## mercury conversations

```text
List, inspect, delete, or clear saved `mercury gen` conversations

Usage: mercury conversations [OPTIONS] [COMMAND]

Commands:
  list    List saved conversations ordered by most recent activity (default)
  show    Show all turns of a saved conversation in chronological order
  delete  Delete a single saved conversation by ID
  clear   Remove the conversation store file
  path    Print the resolved conversation store file path
  help    Print this message or the help of the given subcommand(s)

Options:
  -n, --limit <LIMIT>  Maximum number of most recent conversations to show (for default list)
      --query <TEXT>   Case-insensitive substring search across prompt and response text (for default list)
  -h, --help           Print help
```

Global options: `--config`, `--json`, `--no-log`

### mercury conversations list

```text
List saved conversations ordered by most recent activity (default)

Usage: mercury conversations list [OPTIONS]

Options:
  -n, --limit <LIMIT>  Maximum number of most recent conversations to show
      --query <TEXT>   Case-insensitive substring search across prompt and response text
  -h, --help           Print help
```

Global options: `--config`, `--json`, `--no-log`

### mercury conversations show

```text
Show all turns of a saved conversation in chronological order

Usage: mercury conversations show [OPTIONS] [ID]

Arguments:
  [ID]  Conversation ID to inspect (omit when using --last)

Options:
      --last  Show the most recently active conversation
  -h, --help  Print help
```

Global options: `--config`, `--json`, `--no-log`

### mercury conversations delete

```text
Delete a single saved conversation by ID

Usage: mercury conversations delete [OPTIONS] <ID>

Arguments:
  <ID>  Conversation ID to remove

Options:
  -h, --help  Print help
```

Global options: `--config`, `--json`, `--no-log`

### mercury conversations clear

```text
Remove the conversation store file

Usage: mercury conversations clear [OPTIONS]

Options:
  -h, --help  Print help
```

Global options: `--config`, `--json`, `--no-log`

### mercury conversations path

```text
Print the resolved conversation store file path

Usage: mercury conversations path [OPTIONS]

Options:
  -h, --help  Print help
```

Global options: `--config`, `--json`, `--no-log`

## mercury keys

```text
Manage stored provider API keys in a 0o600 user file

Usage: mercury keys [OPTIONS] <COMMAND>

Commands:
  set     Save an API key for a provider or environment variable name (prompts with hidden input, or reads piped stdin)
  list    List stored API keys with masked previews and active source status
  remove  Remove a stored API key by provider or environment variable name
  path    Print the resolved key store file path and whether it exists
  help    Print this message or the help of the given subcommand(s)

Options:
  -h, --help  Print help
```

Global options: `--config`, `--json`

### mercury keys set

```text
Save an API key for a provider or environment variable name (prompts with hidden input, or reads piped stdin)

Usage: mercury keys set [OPTIONS] <NAME>

Arguments:
  <NAME>  Provider name (e.g. zenmux, openrouter) or environment variable name (e.g. ZENMUX_API_KEY)

Options:
  -h, --help  Print help
```

Global options: `--config`, `--json`

### mercury keys list

```text
List stored API keys with masked previews and active source status

Usage: mercury keys list [OPTIONS]

Options:
  -h, --help  Print help
```

Global options: `--config`, `--json`

### mercury keys remove

```text
Remove a stored API key by provider or environment variable name

Usage: mercury keys remove [OPTIONS] <NAME>

Arguments:
  <NAME>  Provider name (e.g. zenmux, openrouter) or environment variable name (e.g. ZENMUX_API_KEY)

Options:
  -h, --help  Print help
```

Global options: `--config`, `--json`

### mercury keys path

```text
Print the resolved key store file path and whether it exists

Usage: mercury keys path [OPTIONS]

Options:
  -h, --help  Print help
```

Global options: `--config`, `--json`

## mercury cache

```text
Inspect or clear the disk response cache

Usage: mercury cache [OPTIONS] <COMMAND>

Commands:
  stats  Show cache entry counts, disk usage, and TTL settings
  prune  Remove expired and invalid cached response files, keeping valid entries
  clear  Remove all cached response files
  path   Print the resolved cache directory path
  help   Print this message or the help of the given subcommand(s)

Options:
  -h, --help  Print help
```

Global options: `--config`, `--json`, `--cache`, `--no-cache`

### mercury cache stats

```text
Show cache entry counts, disk usage, and TTL settings

Usage: mercury cache stats [OPTIONS]

Options:
  -h, --help  Print help
```

Global options: `--config`, `--json`, `--cache`, `--no-cache`

### mercury cache prune

```text
Remove expired and invalid cached response files, keeping valid entries

Usage: mercury cache prune [OPTIONS]

Options:
  -h, --help  Print help
```

Global options: `--config`, `--json`, `--cache`, `--no-cache`

### mercury cache clear

```text
Remove all cached response files

Usage: mercury cache clear [OPTIONS]

Options:
  -h, --help  Print help
```

Global options: `--config`, `--json`, `--cache`, `--no-cache`

### mercury cache path

```text
Print the resolved cache directory path

Usage: mercury cache path [OPTIONS]

Options:
  -h, --help  Print help
```

Global options: `--config`, `--json`, `--cache`, `--no-cache`

## mercury undo

```text
Restore or inspect files modified by write runs in this workspace

Usage: mercury undo [OPTIONS]

Options:
      --force             Overwrite files even if they changed on disk after mercury wrote them
      --list              List all retained undo snapshots for this workspace (newest first)
      --id <SNAPSHOT_ID>  Target a specific retained snapshot by ID (default: most recent)
      --diff              Preview the unified revert diff without modifying files or consuming the snapshot
  -h, --help              Print help
```

Global options: `--config`, `--json`, `--concurrency`, `--color`, `--dry-run`

## mercury completions

```text
Generate shell completion scripts

Usage: mercury completions [OPTIONS] <SHELL>

Arguments:
  <SHELL>  Target shell [possible values: bash, elvish, fish, powershell, zsh]

Options:
  -h, --help  Print help
```

Global options: `--config`
