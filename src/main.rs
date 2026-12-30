use std::ffi::OsStr;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use clap::{Args, CommandFactory, FromArgMatches, Parser, Subcommand, ValueEnum};
use serde::Serialize;
use serde_json::{json, Value};
use tokio::io::{AsyncBufRead, AsyncBufReadExt};

use mercury::batch;
use mercury::bench::{self, BenchOptions};
use mercury::cache::{self, ResponseCache};
use mercury::chat::{self, ChatConfig};
use mercury::config::{self, Config};
use mercury::conversations::{self, ConversationTurn, MAX_CONVERSATIONS};
use mercury::init_wizard;
use mercury::keys::{self, KeySource};
use mercury::logs::{self, LogFilter, LogSource, LogStatus, RequestLogger};
use mercury::mcp;
use mercury::mcp_setup::{self, McpHost};
use mercury::ops::{
    self, DryRunPreview, ExecOverrides, FileJob, FileReport, FileTask, ProgressEvent, RunOptions,
    RunReport, VerifyOptions, VerifyReport,
};
use mercury::provider::{ChatOptions, Client, Ledger, Message};
use mercury::tasks::{self, GenRequest};
use mercury::templates;
use mercury::undo;
use mercury::watch::{self, WatchState};
use mercury::{ErrorInfo, UsageError};

/// Exit codes are part of the agent-facing contract.
mod exit {
    pub const OK: u8 = 0;
    pub const ERROR: u8 = 1;
    pub const USAGE: u8 = 2;
    pub const VERIFY_FAILED: u8 = 3;
    pub const PARTIAL: u8 = 4;
    pub const SIGINT: u8 = 130;
    #[cfg_attr(not(unix), allow(dead_code))]
    pub const SIGTERM: u8 = 143;
}

#[derive(Parser)]
#[command(
    name = "mercury",
    version,
    about = "Fast, cheap code-generation worker for AI agents (diffusion LLMs first, any OpenAI-compatible API as fallback)",
    after_help = "Exit codes: 0 ok · 1 error · 2 usage · 3 verify failed (changes rolled back) · 4 some jobs failed or output truncated · 130 SIGINT · 143 SIGTERM\n\
Docs: https://github.com/denster32/mercury-cli#readme"
)]
struct Cli {
    #[command(flatten)]
    global: Global,
    #[command(subcommand)]
    command: Command,
}

#[derive(ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ColorChoice {
    #[default]
    Auto,
    Always,
    Never,
}

#[derive(Args, Clone)]
#[command(next_help_heading = "Global Options")]
struct Global {
    /// Provider name (local, zenmux, openrouter, or one from config). Default: config, else auto.
    #[arg(short, long, global = true, env = "MERCURY_PROVIDER")]
    provider: Option<String>,
    /// Override the provider's model id (or a configured/built-in alias from `[aliases]`).
    #[arg(short, long, global = true, env = "MERCURY_MODEL")]
    model: Option<String>,
    /// Use this config file instead of the global + project config (for `init`, write to this path).
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    /// Emit machine-readable JSON on stdout.
    #[arg(long, global = true)]
    json: bool,
    /// Suppress the stats line on stderr.
    #[arg(short, long, global = true)]
    quiet: bool,
    /// Emit redacted HTTP diagnostics (URL, status, retries, fallbacks, error bodies) on stderr.
    #[arg(
        short,
        long,
        global = true,
        env = "MERCURY_VERBOSE",
        value_parser = clap::builder::BoolishValueParser::new(),
        conflicts_with = "quiet"
    )]
    verbose: bool,
    /// Stop issuing requests once this invocation has spent this many USD.
    #[arg(long, global = true, allow_hyphen_values = true, value_parser = parse_max_cost)]
    max_cost: Option<f64>,
    /// Max concurrent requests.
    #[arg(short = 'j', long, global = true)]
    concurrency: Option<usize>,
    /// Sampling temperature.
    #[arg(short, long, global = true)]
    temperature: Option<f32>,
    /// Extra request-body field, KEY=VALUE (VALUE parsed as JSON when possible). Repeatable.
    /// Useful for diffusion sampler knobs, e.g. --extra steps=32.
    #[arg(long = "extra", global = true, value_name = "KEY=VALUE")]
    extra: Vec<String>,
    /// Apply a named sampler profile (`[providers.NAME.profiles.PROFILE]`) to
    /// every provider that defines it; others run with their defaults.
    #[arg(long, global = true, env = "MERCURY_PROFILE", value_name = "PROFILE")]
    profile: Option<String>,
    /// When to colorize diff output (auto, always, never). Respects NO_COLOR in auto mode.
    #[arg(long, global = true, value_enum, default_value_t = ColorChoice::Auto)]
    color: ColorChoice,
    /// Preview resolved targets, prompts, and estimated cost without calling a model or modifying files.
    #[arg(long, global = true)]
    dry_run: bool,
    /// Disable persisting request records to the JSONL log file for this invocation. Respects MERCURY_NO_LOG.
    #[arg(long, global = true)]
    no_log: bool,
    /// Disable live progress updates on stderr.
    #[arg(long, global = true)]
    no_progress: bool,
    /// Reuse cached completions on disk for identical requests. Respects MERCURY_CACHE.
    #[arg(long, global = true, conflicts_with = "no_cache")]
    cache: bool,
    /// Bypass the disk response cache for this invocation (overrides MERCURY_CACHE and config).
    #[arg(long, global = true, conflicts_with = "cache")]
    no_cache: bool,
}

#[derive(Subcommand)]
enum Command {
    /// Generate text or code from a prompt (reads stdin when PROMPT is omitted or `-`; appends piped or redirected stdin when PROMPT or `--prompt-file` is provided).
    Gen {
        prompt: Option<String>,
        /// Read the prompt from a UTF-8 file.
        #[arg(long, value_name = "PATH", conflicts_with = "prompt")]
        prompt_file: Option<PathBuf>,
        /// Context file, directory, glob pattern, or HTTP(S) URL to include (repeatable).
        #[arg(short, long = "context")]
        context: Vec<PathBuf>,
        /// Include .gitignore-ignored and hidden files when expanding --context directories or globs.
        #[arg(long)]
        include_ignored: bool,
        /// System prompt.
        #[arg(long)]
        system: Option<String>,
        /// Read the system prompt from a UTF-8 file.
        #[arg(long, value_name = "PATH", conflicts_with = "system")]
        system_file: Option<PathBuf>,
        /// Skip project and global config instructions for this call.
        #[arg(long)]
        no_instructions: bool,
        /// Return only the code from the first fenced block.
        #[arg(long)]
        code: bool,
        /// Enforce structured JSON output matching a JSON Schema (file path or inline JSON object).
        #[arg(long, value_name = "SCHEMA_OR_FILE", conflicts_with_all = ["code", "stream"])]
        schema: Option<String>,
        #[arg(long)]
        max_tokens: Option<u32>,
        /// Print text as it arrives (SSE). Not combinable with --code, --schema, --json, --output, or --dry-run.
        #[arg(long, conflicts_with_all = ["code", "schema"])]
        stream: bool,
        /// Write generated output atomically to this file (refuses truncated or empty output).
        #[arg(short, long, value_name = "PATH", conflicts_with = "stream")]
        output: Option<PathBuf>,
        #[command(flatten)]
        tpl: TemplateArgs,
        /// Refuse to write if the target output file has uncommitted or untracked git changes (requires --output).
        #[arg(long)]
        require_clean_git: bool,
        /// Skip saving a pre-write undo snapshot for this run (requires --output).
        #[arg(long)]
        no_undo: bool,
        /// Continue the most recent `mercury gen` conversation (needs `history = true` in config).
        #[arg(long = "continue", conflicts_with = "cid")]
        continue_last: bool,
        /// Resume a saved `mercury gen` conversation by ID (needs `history = true` in config).
        #[arg(long = "cid", visible_alias = "conversation", value_name = "ID")]
        cid: Option<String>,
    },
    /// Start an interactive multi-turn chat REPL (slash commands: /help, /reset, /multi, /exit, /quit).
    Chat {
        /// Context file, directory, or glob pattern to include on the first turn (repeatable).
        #[arg(short, long = "context")]
        context: Vec<PathBuf>,
        /// Include .gitignore-ignored and hidden files when expanding --context directories or globs.
        #[arg(long)]
        include_ignored: bool,
        /// System prompt.
        #[arg(long)]
        system: Option<String>,
        /// Skip project and global config instructions for this session.
        #[arg(long)]
        no_instructions: bool,
        /// Maximum completion tokens per turn.
        #[arg(long)]
        max_tokens: Option<u32>,
        /// Continue the most recent saved conversation (needs `history = true` in config).
        #[arg(long = "continue", conflicts_with = "cid")]
        continue_last: bool,
        /// Resume a saved conversation by ID (needs `history = true` in config).
        #[arg(long = "cid", visible_alias = "conversation", value_name = "ID")]
        cid: Option<String>,
        /// Disable token streaming and print each reply only after completion.
        #[arg(long)]
        no_stream: bool,
    },
    /// Apply one instruction to one or more files, directories, or globs (in parallel), or `-` to filter stdin to stdout. Prints diffs unless --write.
    Edit {
        /// Target file, directory, or glob patterns to edit (`-` reads a single file from stdin and writes the edited code to stdout).
        #[arg(required = true)]
        files: Vec<PathBuf>,
        /// Virtual file path when reading target source from stdin (`-`), used for language detection and diff headers.
        #[arg(long, value_name = "PATH")]
        filename: Option<PathBuf>,
        /// The change to make (`-` reads it from stdin; optional when --instruction-file or --template is set).
        #[arg(
            short,
            long,
            required_unless_present_any = ["instruction_file", "template"],
            conflicts_with = "instruction_file"
        )]
        instruction: Option<String>,
        /// Read the change instruction from a UTF-8 file (conflicts with --instruction).
        #[arg(
            long,
            value_name = "PATH",
            required_unless_present_any = ["instruction", "template"],
            conflicts_with = "instruction"
        )]
        instruction_file: Option<PathBuf>,
        /// Only rewrite this 1-based inclusive line range, START:END.
        #[arg(short, long, conflicts_with_all = ["regex", "symbol"])]
        lines: Option<String>,
        /// Only rewrite the lines enclosing the unique regex match.
        #[arg(long, conflicts_with_all = ["lines", "symbol"])]
        regex: Option<String>,
        /// Only rewrite the declaration block for this symbol name.
        #[arg(long, conflicts_with_all = ["lines", "regex"])]
        symbol: Option<String>,
        /// Read-only reference file, directory, glob pattern, or HTTP(S) URL to include (repeatable).
        #[arg(short, long = "context")]
        context: Vec<PathBuf>,
        /// Include .gitignore-ignored and hidden files when expanding target or --context directories or globs.
        #[arg(long)]
        include_ignored: bool,
        /// Additional instructions appended to the edit system prompt.
        #[arg(long)]
        system: Option<String>,
        /// Read additional instructions appended to the edit system prompt from a UTF-8 file.
        #[arg(long, value_name = "PATH", conflicts_with = "system")]
        system_file: Option<PathBuf>,
        /// Skip project and global config instructions for this call.
        #[arg(long)]
        no_instructions: bool,
        /// Maximum completion tokens per file (default: sized from the region rewritten).
        #[arg(long)]
        max_tokens: Option<u32>,
        /// Bypass post-merge edit safety guards (placeholder markers, truncation, dropped imports).
        #[arg(long)]
        no_edit_guards: bool,
        #[command(flatten)]
        tpl: TemplateArgs,
        #[command(flatten)]
        apply: ApplyArgs,
    },
    /// Fill lines containing the marker (default MERCURY:FILL) in one or more files, directories, or globs (in parallel), or `-` to filter stdin to stdout.
    Fill {
        /// Target file, directory, or glob patterns to fill (`-` reads a single file from stdin and writes the filled code to stdout; or files, directories, or globs to watch when --watch is set, defaulting to `.`).
        #[arg(required_unless_present = "watch")]
        files: Vec<PathBuf>,
        /// Virtual file path when reading target source from stdin (`-`), used for language detection and diff headers.
        #[arg(long, value_name = "PATH")]
        filename: Option<PathBuf>,
        /// What belongs in each hole (else: text after the marker on its line).
        #[arg(long)]
        hint: Option<String>,
        /// Read what belongs in each hole from a UTF-8 file (conflicts with --hint).
        #[arg(long, value_name = "PATH", conflicts_with = "hint")]
        instruction_file: Option<PathBuf>,
        #[arg(long, default_value = tasks::DEFAULT_FILL_MARKER, value_parser = non_empty_marker)]
        marker: String,
        /// Read-only reference file, directory, glob pattern, or HTTP(S) URL to include (repeatable).
        #[arg(short, long = "context")]
        context: Vec<PathBuf>,
        /// Include .gitignore-ignored and hidden files when expanding target, --context, or --watch directories or globs.
        #[arg(long)]
        include_ignored: bool,
        /// Additional instructions appended to the fill system prompt.
        #[arg(long)]
        system: Option<String>,
        /// Read additional instructions appended to the fill system prompt from a UTF-8 file.
        #[arg(long, value_name = "PATH", conflicts_with = "system")]
        system_file: Option<PathBuf>,
        /// Skip project and global config instructions for this call.
        #[arg(long)]
        no_instructions: bool,
        #[arg(long)]
        max_tokens: Option<u32>,
        /// Poll files, directories, or globs for saves containing the fill marker and run fills automatically (incompatible with --confirm).
        #[arg(long)]
        watch: bool,
        /// Polling interval in milliseconds for --watch (default: 400, minimum: 100).
        #[arg(long, default_value_t = watch::DEFAULT_INTERVAL_MS)]
        interval_ms: u64,
        #[command(flatten)]
        tpl: TemplateArgs,
        #[command(flatten)]
        apply: ApplyArgs,
    },
    /// Run many edit/fill/gen jobs from a JSONL file (`-` or omitted: stdin). Emits JSONL (one JSON object with --json).
    Batch {
        file: Option<PathBuf>,
        /// Skip project and global config instructions for all jobs in this batch.
        #[arg(long)]
        no_instructions: bool,
        /// Bypass post-merge edit safety guards (placeholder markers, truncation, dropped imports) for edit jobs.
        #[arg(long)]
        no_edit_guards: bool,
        /// Atomically write original JSONL lines for failed, skipped, or verify-reverted jobs to this path (empty file when all succeed; skipped in --dry-run).
        #[arg(long, value_name = "PATH")]
        failed_out: Option<PathBuf>,
        /// Stop launching new queued jobs after the first failure or truncation (in-flight jobs finish).
        #[arg(long)]
        fail_fast: bool,
        #[command(flatten)]
        apply: ApplyArgs,
    },
    /// Serve as an MCP tool server on stdio (for Claude Code, Codex, Cursor, ...).
    Mcp {
        #[command(flatten)]
        timeout: VerifyTimeoutArgs,
    },
    /// Check configuration and ping each provider.
    Doctor,
    /// Benchmark configured providers for latency, throughput, cost, and quality.
    Bench {
        /// Number of probe runs per provider (reports median latency and average throughput).
        #[arg(long, default_value_t = 1)]
        runs: u32,
    },
    /// List configured providers (with -v, also extra request fields and profile values; with --models, also query live models).
    Providers {
        /// Query each ready provider's `/models` endpoint and include live model summaries.
        #[arg(long)]
        models: bool,
    },
    /// List live models advertised by configured providers (`GET {base_url}/models`).
    Models {
        /// Filter model IDs by case-insensitive substring (repeatable; all terms must match).
        #[arg(long = "query", value_name = "TERM")]
        query: Vec<String>,
    },
    /// List configured prompt templates or inspect one offline.
    Templates {
        #[command(subcommand)]
        action: Option<TemplatesCommand>,
    },
    /// Inspect and update resolved config paths, merged settings, and effective sources offline.
    Config {
        #[command(subcommand)]
        action: Option<ConfigCommand>,
    },
    /// Write a starter config (./.mercury.toml, --config PATH, or the global config with --global), or register mercury in an MCP host config with --mcp.
    Init {
        /// Write to the global config path (~/.config/mercury/config.toml, ~/.claude.json, ~/.cursor/mcp.json, ~/.gemini/settings.json, or ~/.config/zed/settings.json; not supported with --mcp vscode).
        #[arg(long)]
        global: bool,
        /// Overwrite an existing config file or differing `mercury` MCP server entry.
        #[arg(long)]
        force: bool,
        /// Register `mercury mcp` in a host MCP config (claude, codex, cursor, vscode, windsurf, gemini, or zed).
        #[arg(long, value_enum, value_name = "HOST")]
        mcp: Option<McpHost>,
        /// Skip interactive prompts and write the static starter config template.
        #[arg(short = 'y', long, visible_alias = "yes")]
        non_interactive: bool,
    },
    /// Inspect, filter, summarize, or clear the JSONL request log.
    Logs {
        #[command(subcommand)]
        action: Option<LogsAction>,
        /// Maximum number of most recent entries to show (default: 20, or all with --stats).
        #[arg(short = 'n', long)]
        limit: Option<usize>,
        /// Only include entries since a relative duration (e.g. 30m, 24h, 7d) or ISO-8601 UTC timestamp.
        #[arg(long)]
        since: Option<String>,
        /// Only include entries with this status (ok or error).
        #[arg(long, value_enum)]
        status: Option<LogStatus>,
        /// Only include entries from this source (cli or mcp).
        #[arg(long, value_enum)]
        source: Option<LogSource>,
        /// Case-insensitive substring search across prompt, response, error, and error_code.
        #[arg(long, value_name = "TEXT")]
        query: Option<String>,
        /// Print the raw response text of the most recent matching entry.
        #[arg(short = 'r', long)]
        response: bool,
        /// Extract the first fenced code block from the most recent matching entry's response.
        #[arg(short = 'x', long)]
        extract: bool,
        /// Show aggregated call counts, tokens, spend, and fallbacks grouped by provider.
        #[arg(long)]
        stats: bool,
    },
    /// Manage stored provider API keys in a 0o600 user file.
    Keys {
        #[command(subcommand)]
        action: KeysAction,
    },
    /// Inspect or clear the disk response cache.
    Cache {
        #[command(subcommand)]
        action: CacheAction,
    },
    /// Restore or inspect files modified by write runs in this workspace.
    Undo {
        /// Overwrite files even if they changed on disk after mercury wrote them.
        #[arg(long)]
        force: bool,
        /// List all retained undo snapshots for this workspace (newest first).
        #[arg(long, conflicts_with_all = ["id", "force", "diff"])]
        list: bool,
        /// Target a specific retained snapshot by ID (default: most recent).
        #[arg(long, value_name = "SNAPSHOT_ID")]
        id: Option<String>,
        /// Preview the unified revert diff without modifying files or consuming the snapshot.
        #[arg(long)]
        diff: bool,
    },
    /// Generate shell completion scripts.
    #[command(alias = "completion")]
    Completions {
        /// Target shell.
        shell: clap_complete::Shell,
    },
}

#[derive(Subcommand, Clone, Debug)]
enum KeysAction {
    /// Save an API key for a provider or environment variable name (prompts with hidden input, or reads piped stdin).
    Set {
        /// Provider name (e.g. zenmux, openrouter) or environment variable name (e.g. ZENMUX_API_KEY).
        name: String,
    },
    /// List stored API keys with masked previews and active source status.
    List,
    /// Remove a stored API key by provider or environment variable name.
    Remove {
        /// Provider name (e.g. zenmux, openrouter) or environment variable name (e.g. ZENMUX_API_KEY).
        name: String,
    },
    /// Print the resolved key store file path and whether it exists.
    Path,
}

#[derive(Subcommand, Clone, Debug)]
enum LogsAction {
    /// Print the resolved request log file path.
    Path,
    /// Remove the request log file.
    Clear,
}

#[derive(Subcommand, Clone, Copy, Debug, PartialEq, Eq)]
enum CacheAction {
    /// Show cache entry counts, disk usage, and TTL settings.
    Stats,
    /// Remove expired and invalid cached response files, keeping valid entries.
    Prune,
    /// Remove all cached response files.
    Clear,
    /// Print the resolved cache directory path.
    Path,
}

#[derive(Subcommand, Clone, Debug, PartialEq, Eq)]
enum ConfigCommand {
    /// Show merged settings, effective sources, and redacted provider config (default).
    Show,
    /// Show resolved config file paths and whether they exist.
    Path,
    /// Get the effective value and source layer for a setting key.
    Get {
        /// Dot-separated setting key (e.g. history, cache.enabled, logging.content, providers.zenmux.model).
        key: String,
    },
    /// Validate and set a config setting in the global, project, or explicit config file.
    Set {
        /// Dot-separated setting key (e.g. history, cache.enabled, concurrency, providers.zenmux.timeout_secs).
        key: String,
        /// Value to set (for `fallback`, pass a comma-separated list or multiple provider names).
        #[arg(required = true, num_args = 1.., allow_hyphen_values = true)]
        value: Vec<String>,
        /// Write to the global config file (default when neither --project nor --config is passed).
        #[arg(long, conflicts_with = "project")]
        global: bool,
        /// Write to the project `.mercury.toml` (existing ancestor `.mercury.toml` or `./.mercury.toml`).
        #[arg(long, conflicts_with = "global")]
        project: bool,
    },
    /// Remove a config setting from the global, project, or explicit config file.
    Unset {
        /// Dot-separated setting key to remove.
        key: String,
        /// Edit the global config file (default when neither --project nor --config is passed).
        #[arg(long, conflicts_with = "project")]
        global: bool,
        /// Edit the project `.mercury.toml` (existing ancestor `.mercury.toml` or `./.mercury.toml`).
        #[arg(long, conflicts_with = "global")]
        project: bool,
    },
}

#[derive(Subcommand, Clone, Debug, PartialEq, Eq)]
enum TemplatesCommand {
    /// Show full details for a single named template.
    Show {
        /// Template name.
        name: String,
    },
}

#[derive(Args, Clone, Default, Debug)]
struct TemplateArgs {
    /// Named prompt template from config (`[templates.<name>]`).
    #[arg(long, value_name = "NAME")]
    template: Option<String>,
    /// Template variable substitution, KEY=VALUE (repeatable; requires --template).
    #[arg(long = "var", value_name = "KEY=VALUE")]
    vars: Vec<String>,
}

#[derive(Args, Clone, Copy, Debug)]
struct VerifyTimeoutArgs {
    /// Seconds before the verify command is killed.
    #[arg(long, default_value_t = ops::DEFAULT_VERIFY_TIMEOUT_SECS)]
    verify_timeout: u64,
}

#[derive(Args, Clone)]
struct ApplyArgs {
    /// Write changes to disk (default: print a unified diff).
    #[arg(short, long)]
    write: bool,
    /// Interactively confirm each changed file's diff before writing (requires a TTY; conflicts with --write, --json, and --watch).
    #[arg(long, conflicts_with = "write")]
    confirm: bool,
    /// After writing, run this shell command; if it fails, every change is rolled back. Implies --write unless --confirm is set.
    #[arg(long)]
    verify: Option<String>,
    /// Re-prompt the model with failing --verify output up to N times before rolling back (0-5; requires --verify).
    #[arg(
        long,
        default_value_t = 0,
        value_name = "N",
        value_parser = clap::value_parser!(u32).range(0..=ops::MAX_VERIFY_RETRIES as i64)
    )]
    verify_retries: u32,
    /// Refuse to write if any target file has uncommitted or untracked git changes.
    #[arg(long)]
    require_clean_git: bool,
    /// Automatically stage and commit written files after verified writes.
    #[arg(long, conflicts_with = "no_auto_commit")]
    auto_commit: bool,
    /// Disable git auto-commit for this run (overrides `auto_commit = true` in config).
    #[arg(long, conflicts_with = "auto_commit")]
    no_auto_commit: bool,
    /// Custom git commit message when auto-committing (implies --auto-commit unless --no-auto-commit is set).
    #[arg(long, value_name = "MSG")]
    commit_message: Option<String>,
    /// Skip saving a pre-write undo snapshot for this run.
    #[arg(long)]
    no_undo: bool,
    #[command(flatten)]
    timeout: VerifyTimeoutArgs,
}

impl ApplyArgs {
    fn effective_auto_commit(&self, cfg_default: bool) -> bool {
        if self.no_auto_commit {
            false
        } else if self.auto_commit || self.commit_message.is_some() {
            true
        } else {
            cfg_default
        }
    }

    fn validate_commit_message(&self) -> Result<()> {
        if let Some(msg) = self.commit_message.as_deref() {
            if msg.trim().is_empty() {
                return Err(UsageError::new("--commit-message must not be empty").into());
            }
        }
        Ok(())
    }

    fn into_verify_options(self) -> VerifyOptions {
        VerifyOptions {
            write: self.write,
            verify: self.verify,
            verify_timeout: Some(self.timeout.verify_timeout),
            verify_retries: self.verify_retries,
        }
    }
}

fn parse_extra(items: &[String]) -> Result<serde_json::Map<String, Value>> {
    let mut map = serde_json::Map::new();
    for item in items {
        let Some((k, v)) = item.split_once('=') else {
            return Err(UsageError::new(format!("--extra expects KEY=VALUE, got `{item}`")).into());
        };
        let key = k.trim();
        if key.is_empty() {
            return Err(UsageError::new(format!(
                "--extra expects non-empty KEY in KEY=VALUE, got `{item}`"
            ))
            .into());
        }
        let value = serde_json::from_str(v).unwrap_or_else(|_| Value::String(v.to_string()));
        map.insert(key.to_string(), value);
    }
    Ok(map)
}

async fn read_stdin(shutdown: &ops::ShutdownRx) -> Result<String> {
    use tokio::io::AsyncReadExt;
    let mut rx = Some(shutdown.clone());
    let mut s = String::new();
    let mut stdin = tokio::io::stdin();
    tokio::select! {
        biased;
        sig = ops::wait_for_shutdown(&mut rx) => {
            bail!("interrupted by {}", ops::signal_label(sig));
        }
        res = stdin.read_to_string(&mut s) => {
            res?;
            Ok(s)
        }
    }
}

/// How long `gen PROMPT` waits for the first byte on a socket stdin.
const SOCKET_STDIN_GRACE: Duration = Duration::from_secs(1);
/// How long `gen PROMPT` waits on a silent pipe before saying what it waits for.
const PIPE_STDIN_NOTICE: Duration = Duration::from_secs(3);

/// Agent hosts built on Node (Claude Code among them) hand child processes an
/// open socket as stdin and never write to it. Shell pipelines use a pipe.
#[cfg(unix)]
fn stdin_is_socket() -> bool {
    use std::os::fd::AsFd;
    use std::os::unix::fs::FileTypeExt;
    std::io::stdin()
        .as_fd()
        .try_clone_to_owned()
        .and_then(|fd| std::fs::File::from(fd).metadata())
        .is_ok_and(|m| m.file_type().is_socket())
}

#[cfg(not(unix))]
fn stdin_is_socket() -> bool {
    false
}

/// Read stdin that is only *appended* to a prompt given another way. An open
/// but silent socket is skipped after a short grace; a silent pipe is still
/// read to the end, with a note saying why nothing is happening.
async fn read_extra_stdin(shutdown: &ops::ShutdownRx, quiet: bool) -> Result<String> {
    use std::io::Read;
    if std::io::stdin().is_terminal() {
        return Ok(String::new());
    }
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<std::io::Result<Vec<u8>>>();
    // A detached thread, not `tokio::io::stdin()`: a read that never returns
    // must not keep the runtime from shutting down.
    std::thread::spawn(move || {
        let mut stdin = std::io::stdin().lock();
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            let msg = match stdin.read(&mut buf) {
                Ok(0) => return,
                Ok(n) => Ok(buf[..n].to_vec()),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => Err(e),
            };
            let stop = msg.is_err();
            if tx.send(msg).is_err() || stop {
                return;
            }
        }
    });
    let socket = stdin_is_socket();
    let wait = if socket {
        SOCKET_STDIN_GRACE
    } else {
        PIPE_STDIN_NOTICE
    };
    let silence = tokio::time::sleep(wait);
    tokio::pin!(silence);
    let mut waiting = true;
    let mut signal = Some(shutdown.clone());
    let mut data = Vec::new();
    loop {
        tokio::select! {
            biased;
            sig = ops::wait_for_shutdown(&mut signal) => {
                bail!("interrupted by {}", ops::signal_label(sig));
            }
            chunk = rx.recv() => match chunk {
                Some(chunk) => {
                    waiting = false;
                    data.extend_from_slice(&chunk?);
                }
                None => break,
            },
            () = &mut silence, if waiting => {
                waiting = false;
                if socket {
                    break;
                }
                if !quiet {
                    eprintln!(
                        "mercury: waiting for piped stdin to append to the prompt (redirect from /dev/null if there is none)"
                    );
                }
            }
        }
    }
    String::from_utf8(data).context("stdin is not valid UTF-8")
}

struct Ctx {
    cfg: Config,
    g: Global,
    shutdown: ops::ShutdownRx,
}

fn logging_enabled_for(cfg: &Config, g: &Global) -> bool {
    !g.no_log && !config::no_log_env() && cfg.logging.enabled
}

fn cache_enabled_for(cfg: &Config, g: &Global) -> bool {
    if g.no_cache {
        false
    } else if g.cache {
        true
    } else if let Some(env_val) = config::cache_env() {
        env_val
    } else {
        cfg.cache.enabled
    }
}

fn response_cache_for(cfg: &Config, g: &Global) -> Result<Option<Arc<ResponseCache>>> {
    if !cache_enabled_for(cfg, g) || g.dry_run {
        return Ok(None);
    }
    let Some(dir) = cfg.resolve_cache_dir()? else {
        return Ok(None);
    };
    Ok(Some(Arc::new(ResponseCache::new(dir, cfg.cache.ttl_secs))))
}

fn logger_for(cfg: &Config, g: &Global, source: LogSource) -> Result<Option<Arc<RequestLogger>>> {
    if !logging_enabled_for(cfg, g) {
        return Ok(None);
    }
    let Some(path) = cfg.resolve_log_path()? else {
        return Ok(None);
    };
    Ok(Some(Arc::new(RequestLogger::new(
        path,
        source,
        cfg.logging.content,
        cfg.logging.max_chars,
        g.quiet,
    ))))
}

fn build_client_with_http(
    cfg: &Config,
    g: &Global,
    shutdown: &ops::ShutdownRx,
    source: LogSource,
    http: reqwest::Client,
    extra: serde_json::Map<String, Value>,
) -> Result<Client> {
    build_client_with_http_and_overrides(cfg, g, shutdown, source, http, extra, None, None, None)
}

#[allow(clippy::too_many_arguments)]
fn build_client_with_http_and_overrides(
    cfg: &Config,
    g: &Global,
    shutdown: &ops::ShutdownRx,
    source: LogSource,
    http: reqwest::Client,
    extra: serde_json::Map<String, Value>,
    template_provider: Option<&str>,
    template_model: Option<&str>,
    template_profile: Option<&str>,
) -> Result<Client> {
    let provider = g.provider.as_deref().or(template_provider);
    let model = g.model.as_deref().or(template_model);
    let profile = g.profile.as_deref().or(template_profile);
    let resolved = cfg.resolve_model_target(provider, model);
    let mut candidates = cfg.candidates(resolved.provider)?;
    for (_, p) in candidates.iter_mut() {
        p.apply_model_override(resolved.model);
    }
    let ledger = Ledger::new(g.max_cost.or(cfg.max_cost_usd));
    let mut client = Client::new_with_http(http, candidates, ledger)
        .with_config(Arc::new(cfg.clone()))
        .with_logger(logger_for(cfg, g, source)?)
        .with_cache(response_cache_for(cfg, g)?)
        .with_shutdown(Some(shutdown.clone()));
    client.extra = extra;
    client.verbose = g.verbose;
    client.with_optional_profile(profile)
}

fn build_mcp_options(
    cfg: &Config,
    g: &Global,
    verify_timeout: Duration,
    shutdown: &ops::ShutdownRx,
) -> RunOptions {
    let concurrency = g.concurrency.unwrap_or(cfg.concurrency).max(1);
    let mut base = mcp::default_options(concurrency);
    base.dry_run = g.dry_run;
    base.instructions = cfg.instructions.clone();
    base.temperature = g.temperature;
    base.verify_timeout = verify_timeout;
    base.require_clean_git = cfg.require_clean_git;
    base.auto_commit = cfg.auto_commit;
    base.undo = cfg.undo;
    base.shutdown = Some(shutdown.clone());
    base
}

impl Ctx {
    fn logging_enabled(&self) -> bool {
        logging_enabled_for(&self.cfg, &self.g)
    }

    fn cache_enabled(&self) -> bool {
        cache_enabled_for(&self.cfg, &self.g)
    }

    fn client(&self) -> Result<Client> {
        self.client_with_source(LogSource::Cli)
    }

    fn client_with_source(&self, source: LogSource) -> Result<Client> {
        self.client_with_overrides(source, None, None, None)
    }

    fn client_with_overrides(
        &self,
        source: LogSource,
        template_provider: Option<&str>,
        template_model: Option<&str>,
        template_profile: Option<&str>,
    ) -> Result<Client> {
        let extra = parse_extra(&self.g.extra)?;
        build_client_with_http_and_overrides(
            &self.cfg,
            &self.g,
            &self.shutdown,
            source,
            Client::default_http_client(),
            extra,
            template_provider,
            template_model,
            template_profile,
        )
    }

    fn concurrency(&self) -> usize {
        self.g.concurrency.unwrap_or(self.cfg.concurrency).max(1)
    }

    fn stats(&self, line: &str) {
        if !self.g.quiet {
            eprintln!("mercury: {line}");
        }
    }

    fn warn(&self, line: &str) {
        eprintln!("mercury: {line}");
    }
}

#[derive(Serialize)]
struct GenJsonOutput<'a> {
    ok: bool,
    #[serde(flatten)]
    result: &'a tasks::GenResult,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    written: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    conversation_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    #[serde(flatten)]
    error_info: Option<ErrorInfo>,
}

impl<'a> GenJsonOutput<'a> {
    fn new(
        result: &'a tasks::GenResult,
        output_path: Option<String>,
        written: Option<bool>,
        conversation_id: Option<String>,
    ) -> Self {
        let (error, error_info) = if result.truncated {
            (
                Some(mercury::OUTPUT_TRUNCATED_MSG.to_string()),
                Some(ErrorInfo::output_truncated()),
            )
        } else {
            (None, None)
        };
        Self {
            ok: !result.truncated,
            result,
            output_path,
            written,
            conversation_id,
            error,
            error_info,
        }
    }
}

fn fmt_cost(c: Option<f64>) -> String {
    c.map(|c| format!("${c:.4}"))
        .unwrap_or_else(|| "cost n/a".into())
}

fn format_verify_retry_suffix(v: &VerifyReport) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(n) = v.retries_used {
        parts.push(format!("retries_used={n}"));
    }
    if let Some(reason) = v.stop_reason.as_deref() {
        parts.push(format!("stop_reason={reason}"));
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!(" ({})", parts.join(", "))
    }
}

fn write_verify_status(verify: Option<&VerifyReport>, quiet: bool, stderr: &mut impl Write) {
    if let Some(v) = verify {
        let retry_suffix = format_verify_retry_suffix(v);
        if v.passed {
            if !quiet {
                let _ = writeln!(
                    stderr,
                    "mercury: verify passed: {}{retry_suffix}",
                    v.command
                );
            }
        } else if v.revert_errors.is_empty() {
            let _ = writeln!(
                stderr,
                "mercury: verify FAILED ({}), all changes rolled back{retry_suffix}:",
                v.command
            );
            for err in &v.repair_errors {
                match err.path.as_deref() {
                    Some(path) => {
                        let _ = writeln!(stderr, "mercury: repair error ({path}): {}", err.error);
                    }
                    None => {
                        let _ = writeln!(stderr, "mercury: repair error: {}", err.error);
                    }
                }
            }
            if !v.output_tail.is_empty() || v.repair_errors.is_empty() {
                let _ = writeln!(stderr, "{}", v.output_tail);
            }
        } else {
            let _ = writeln!(
                stderr,
                "mercury: verify FAILED ({}), rollback FAILED for {} file(s){retry_suffix}:",
                v.command,
                v.revert_errors.len()
            );
            for err in &v.repair_errors {
                match err.path.as_deref() {
                    Some(path) => {
                        let _ = writeln!(stderr, "mercury: repair error ({path}): {}", err.error);
                    }
                    None => {
                        let _ = writeln!(stderr, "mercury: repair error: {}", err.error);
                    }
                }
            }
            for err in &v.revert_errors {
                let _ = writeln!(
                    stderr,
                    "mercury: rollback failed for {}: {}",
                    err.path, err.error
                );
            }
            if !v.output_tail.is_empty() {
                let _ = writeln!(stderr, "{}", v.output_tail);
            }
        }
    }
}

fn print_verify_status(verify: Option<&VerifyReport>, quiet: bool) {
    write_verify_status(verify, quiet, &mut std::io::stderr());
}

async fn write_failed_out(
    path: Option<&Path>,
    dry_run: bool,
    raw_lines: &[String],
    results: &[Value],
) -> Option<anyhow::Error> {
    let path = path.filter(|_| !dry_run)?;
    let content = batch::failed_jsonl(raw_lines, results);
    ops::write_atomic(path, &content)
        .await
        .with_context(|| format!("writing --failed-out {}", path.display()))
        .err()
}

fn is_length_truncation_error(error_code: Option<&str>, err: Option<&str>) -> bool {
    error_code == Some("output_truncated")
        || err.is_some_and(|e| e.contains("finish_reason=length"))
}

fn is_batch_result_truncated(r: &Value) -> bool {
    r["truncated"].as_bool().unwrap_or(false)
        || is_length_truncation_error(r["error_code"].as_str(), r["error"].as_str())
}

fn classify_exit(
    verify: Option<&VerifyReport>,
    all_ok: bool,
    any_ok: bool,
    any_truncated: bool,
) -> u8 {
    if let Some(v) = verify.filter(|v| !v.passed) {
        if v.revert_errors.is_empty() {
            exit::VERIFY_FAILED
        } else {
            exit::ERROR
        }
    } else if all_ok {
        exit::OK
    } else if any_ok || any_truncated {
        exit::PARTIAL
    } else {
        exit::ERROR
    }
}

fn no_color_env() -> bool {
    std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty())
}

fn should_color(choice: ColorChoice, is_tty: bool, no_color: bool) -> bool {
    match choice {
        ColorChoice::Always => true,
        ColorChoice::Never => false,
        ColorChoice::Auto => is_tty && !no_color,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConfirmAction {
    Yes,
    No,
    All,
    Quit,
}

fn parse_confirm_reply(line: &str) -> Option<ConfirmAction> {
    match line.trim().to_ascii_lowercase().as_str() {
        "" | "n" | "no" => Some(ConfirmAction::No),
        "y" | "yes" => Some(ConfirmAction::Yes),
        "a" | "all" => Some(ConfirmAction::All),
        "q" | "quit" => Some(ConfirmAction::Quit),
        _ => None,
    }
}

struct ConfirmCandidate<'a> {
    path: &'a str,
    ok: bool,
    changed: bool,
    diff: &'a str,
}

async fn confirm_candidates(
    entries: &[ConfirmCandidate<'_>],
    color: bool,
    input: &mut (impl AsyncBufRead + Unpin),
    err: &mut impl Write,
    shutdown: &mut Option<ops::ShutdownRx>,
) -> Vec<bool> {
    let mut selected = vec![false; entries.len()];
    let mut approve_all = false;
    let mut line = String::new();
    for (idx, item) in entries.iter().enumerate() {
        if shutdown.as_ref().and_then(|rx| *rx.borrow()).is_some() {
            return vec![false; entries.len()];
        }
        if !item.ok || !item.changed {
            continue;
        }
        if approve_all {
            selected[idx] = true;
            continue;
        }
        if color {
            let _ = write!(err, "{}", tasks::colorize_diff(item.diff));
        } else {
            let _ = write!(err, "{}", item.diff);
        }
        if !item.diff.ends_with('\n') {
            let _ = writeln!(err);
        }
        let (added, removed) = tasks::diff_stats(item.diff);
        loop {
            if shutdown.as_ref().and_then(|rx| *rx.borrow()).is_some() {
                return vec![false; entries.len()];
            }
            let _ = write!(
                err,
                "Apply changes to {} (+{added}/-{removed})? [y/N/a/q] ",
                item.path
            );
            let _ = err.flush();
            line.clear();
            let read = tokio::select! {
                biased;
                _ = ops::wait_for_shutdown(shutdown) => return vec![false; entries.len()],
                res = input.read_line(&mut line) => res,
            };
            match read {
                Ok(0) | Err(_) => return selected,
                Ok(_) => match parse_confirm_reply(&line) {
                    Some(ConfirmAction::Yes) => {
                        selected[idx] = true;
                        break;
                    }
                    Some(ConfirmAction::No) => break,
                    Some(ConfirmAction::All) => {
                        selected[idx] = true;
                        approve_all = true;
                        break;
                    }
                    Some(ConfirmAction::Quit) => return selected,
                    None => {
                        let _ = writeln!(err, "mercury: please answer y, n, a, or q");
                    }
                },
            }
        }
    }
    selected
}

/// Interactive `--confirm` prompt for a `--verify-retries` repair round.
fn confirm_repair_prompt<'r>(
    entries: &'r [(&'r Path, &'r FileReport)],
    color: bool,
    shutdown: ops::ShutdownRx,
) -> futures::future::BoxFuture<'r, Vec<bool>> {
    Box::pin(async move {
        let mut stdin = tokio::io::BufReader::new(tokio::io::stdin());
        let mut stderr = std::io::stderr();
        let mut shutdown = Some(shutdown);
        confirm_file_changes(entries, color, &mut stdin, &mut stderr, &mut shutdown).await
    })
}

async fn confirm_file_changes(
    entries: &[(&Path, &FileReport)],
    color: bool,
    input: &mut (impl AsyncBufRead + Unpin),
    err: &mut impl Write,
    shutdown: &mut Option<ops::ShutdownRx>,
) -> Vec<bool> {
    let candidates: Vec<ConfirmCandidate<'_>> = entries
        .iter()
        .map(|(_, report)| ConfirmCandidate {
            path: &report.path,
            ok: report.ok,
            changed: report.changed,
            diff: &report.diff,
        })
        .collect();
    confirm_candidates(&candidates, color, input, err, shutdown).await
}

const MAX_PROGRESS_LABEL_CHARS: usize = 40;

fn should_show_progress(
    is_tty: bool,
    quiet: bool,
    json: bool,
    verbose: bool,
    no_progress: bool,
) -> bool {
    is_tty && !quiet && !json && !verbose && !no_progress
}

fn truncate_progress_label(label: &str, max_chars: usize) -> String {
    let clean: String = label
        .chars()
        .map(|c| if matches!(c, '\r' | '\n') { ' ' } else { c })
        .collect();
    let trimmed = clean.trim();
    let char_count = trimmed.chars().count();
    if char_count <= max_chars {
        return trimmed.to_string();
    }
    if max_chars <= 3 {
        return trimmed.chars().take(max_chars).collect();
    }
    let keep = max_chars - 3;
    if trimmed.contains('/') || trimmed.contains('\\') {
        let tail: String = trimmed.chars().skip(char_count - keep).collect();
        format!("...{tail}")
    } else {
        let head: String = trimmed.chars().take(keep).collect();
        format!("{head}...")
    }
}

fn format_progress_line(event: &ProgressEvent, elapsed: Duration) -> String {
    let pct = event
        .completed
        .saturating_mul(100)
        .checked_div(event.total)
        .unwrap_or(0);
    let label = truncate_progress_label(&event.label, MAX_PROGRESS_LABEL_CHARS);
    if label.is_empty() {
        format!(
            "mercury: {}/{} ({pct}%) · {} failed · {:.1}s",
            event.completed,
            event.total,
            event.failed,
            elapsed.as_secs_f64()
        )
    } else {
        format!(
            "mercury: {}/{} ({pct}%) · {} failed · {:.1}s · {label}",
            event.completed,
            event.total,
            event.failed,
            elapsed.as_secs_f64()
        )
    }
}

struct TtyProgress<W: Write> {
    enabled: bool,
    started: std::time::Instant,
    rendered: bool,
    writer: W,
}

impl TtyProgress<std::io::Stderr> {
    fn stderr(ctx: &Ctx) -> Self {
        let enabled = should_show_progress(
            std::io::stderr().is_terminal(),
            ctx.g.quiet,
            ctx.g.json,
            ctx.g.verbose,
            ctx.g.no_progress,
        );
        Self::with_writer(enabled, std::time::Instant::now(), std::io::stderr())
    }
}

impl<W: Write> TtyProgress<W> {
    fn with_writer(enabled: bool, started: std::time::Instant, writer: W) -> Self {
        Self {
            enabled,
            started,
            rendered: false,
            writer,
        }
    }

    fn update(&mut self, event: &ProgressEvent) {
        if !self.enabled || event.total == 0 {
            return;
        }
        let line = format_progress_line(event, self.started.elapsed());
        let _ = write!(self.writer, "\r\x1b[2K{line}");
        let _ = self.writer.flush();
        self.rendered = true;
    }

    fn finish(&mut self) {
        if self.rendered {
            let _ = write!(self.writer, "\r\x1b[2K");
            let _ = self.writer.flush();
            self.rendered = false;
        }
    }
}

impl<W: Write> Drop for TtyProgress<W> {
    fn drop(&mut self) {
        self.finish();
    }
}

fn fmt_dry_run_summary(label: &str, p: &DryRunPreview) -> String {
    let target = if let Some(r) = &p.lines {
        format!(" (lines {r})")
    } else if let Some(l) = p.line {
        format!(" (line {l})")
    } else {
        String::new()
    };
    let e = &p.estimate;
    format!(
        "dry-run {label}{target} · {}/{}{} · ~{} in + <={} out tok · {}",
        e.provider,
        e.model,
        if e.diffusion { " (diffusion)" } else { "" },
        e.prompt_tokens,
        e.max_completion_tokens,
        fmt_cost(e.cost_usd),
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputMode {
    Diff,
    Write,
    StdinFilter,
}

fn print_report(ctx: &Ctx, report: &RunReport, mode: OutputMode) -> u8 {
    print_report_with_json_mode(ctx, report, mode, false)
}

fn print_report_with_json_mode(
    ctx: &Ctx,
    report: &RunReport,
    mode: OutputMode,
    compact_json: bool,
) -> u8 {
    let color = should_color(ctx.g.color, std::io::stdout().is_terminal(), no_color_env());
    if ctx.g.json {
        let encoded = if compact_json {
            serde_json::to_string(report)
        } else {
            serde_json::to_string_pretty(report)
        };
        println!("{}", encoded.unwrap_or_default());
        let _ = std::io::stdout().flush();
    } else {
        for f in &report.files {
            if let Some(e) = &f.error {
                eprintln!("mercury: error: {e}");
            } else if let Some(p) = &f.dry_run {
                println!("{}", fmt_dry_run_summary(&f.path, p));
            } else if mode == OutputMode::StdinFilter {
                if let Some(content) = &f.new_content {
                    print!("{content}");
                }
            } else if mode == OutputMode::Diff {
                if f.changed {
                    if color {
                        print!("{}", tasks::colorize_diff(&f.diff));
                    } else {
                        print!("{}", f.diff);
                    }
                } else {
                    ctx.stats(&format!("no change to {}", f.path));
                }
            } else if f.reverted {
                ctx.stats(&format!("reverted {}", f.path));
            } else if f.written {
                let (added, removed) = tasks::diff_stats(&f.diff);
                ctx.stats(&format!("wrote {} +{added}/-{removed}", f.path));
            } else if !f.changed {
                ctx.stats(&format!("no change to {}", f.path));
            } else {
                ctx.stats(&format!("skipped {}", f.path));
            }
        }
        print_verify_status(report.verify.as_ref(), ctx.g.quiet);
        if report.undo_saved {
            ctx.stats("run `mercury undo` to revert");
        }
        if let Some(c) = &report.commit {
            let short: String = c.hash.chars().take(7).collect();
            ctx.stats(&format!("committed {short} {}", c.message));
        }
        if let Some(err) = &report.error {
            eprintln!("mercury: error: {err}");
        }
    }
    if report.dry_run {
        if let Some(p) = report.files.iter().find_map(|f| f.dry_run.as_ref()) {
            ctx.stats(&format!(
                "dry-run: {} file(s) · {}/{}{} · ~{} in + <={} out tok · {}",
                report.files.len(),
                p.estimate.provider,
                p.estimate.model,
                if p.estimate.diffusion {
                    " (diffusion)"
                } else {
                    ""
                },
                report.usage.prompt_tokens,
                report.usage.completion_tokens,
                fmt_cost(report.usage.cost_usd),
            ));
        }
    } else if let Some(m) = report.files.iter().find_map(|f| f.meta.as_ref()) {
        let (added, removed) = report.files.iter().fold((0usize, 0usize), |(a, r), f| {
            let (fa, fr) = tasks::diff_stats(&f.diff);
            (a + fa, r + fr)
        });
        let total_meta = report.files.iter().filter(|f| f.meta.is_some()).count();
        let cached_count = report
            .files
            .iter()
            .filter(|f| f.meta.as_ref().is_some_and(|fm| fm.cached))
            .count();
        let cached_suffix = if cached_count == 0 {
            String::new()
        } else if cached_count == total_meta {
            " (cached)".to_string()
        } else {
            format!(" ({cached_count}/{total_meta} cached)")
        };
        ctx.stats(&format!(
            "{} file(s) · {}/{}{} · {} in + {} out tok · {:.1}s · {} · +{added}/-{removed}{cached_suffix}",
            report.files.len(),
            m.provider,
            m.model,
            if m.diffusion { " (diffusion)" } else { "" },
            report.usage.prompt_tokens,
            report.usage.completion_tokens,
            report.wall_ms as f64 / 1000.0,
            fmt_cost(report.usage.cost_usd),
        ));
    }
    let any_ok = report.files.iter().any(|f| f.ok);
    let any_truncated = report.files.iter().any(|f| {
        is_length_truncation_error(
            f.error_info.as_ref().map(|e| e.error_code.as_str()),
            f.error.as_deref(),
        )
    });
    if report.verify.as_ref().is_none_or(|v| v.passed) && report.error.is_some() {
        return exit::ERROR;
    }
    classify_exit(report.verify.as_ref(), report.ok, any_ok, any_truncated)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CommandCapabilities {
    name: &'static str,
    provider: bool,
    model: bool,
    config: bool,
    json: bool,
    quiet: bool,
    verbose: bool,
    max_cost: bool,
    concurrency: bool,
    temperature: bool,
    extra: bool,
    profile: bool,
    color: bool,
    dry_run: bool,
    no_log: bool,
    no_progress: bool,
    cache: bool,
    no_cache: bool,
}

impl CommandCapabilities {
    const NONE: Self = Self {
        name: "",
        provider: false,
        model: false,
        config: true,
        json: false,
        quiet: false,
        verbose: false,
        max_cost: false,
        concurrency: false,
        temperature: false,
        extra: false,
        profile: false,
        color: false,
        dry_run: false,
        no_log: false,
        no_progress: false,
        cache: false,
        no_cache: false,
    };

    const ALL: Self = Self {
        name: "",
        provider: true,
        model: true,
        config: true,
        json: true,
        quiet: true,
        verbose: true,
        max_cost: true,
        concurrency: true,
        temperature: true,
        extra: true,
        profile: true,
        color: true,
        dry_run: true,
        no_log: true,
        no_progress: true,
        cache: true,
        no_cache: true,
    };
}

type FlagCapFn = fn(&CommandCapabilities) -> bool;

const GLOBAL_FLAGS: &[(&str, &str, FlagCapFn)] = &[
    ("provider", "--provider", |c| c.provider),
    ("model", "--model", |c| c.model),
    ("config", "--config", |c| c.config),
    ("json", "--json", |c| c.json),
    ("quiet", "--quiet", |c| c.quiet),
    ("verbose", "--verbose", |c| c.verbose),
    ("max_cost", "--max-cost", |c| c.max_cost),
    ("concurrency", "--concurrency", |c| c.concurrency),
    ("temperature", "--temperature", |c| c.temperature),
    ("extra", "--extra", |c| c.extra),
    ("profile", "--profile", |c| c.profile),
    ("color", "--color", |c| c.color),
    ("dry_run", "--dry-run", |c| c.dry_run),
    ("no_log", "--no-log", |c| c.no_log),
    ("no_progress", "--no-progress", |c| c.no_progress),
    ("cache", "--cache", |c| c.cache),
    ("no_cache", "--no-cache", |c| c.no_cache),
];

const COMMAND_CAPABILITIES: &[CommandCapabilities] = &[
    CommandCapabilities {
        name: "gen",
        concurrency: false,
        color: false,
        no_progress: false,
        ..CommandCapabilities::ALL
    },
    CommandCapabilities {
        name: "chat",
        dry_run: false,
        json: false,
        concurrency: false,
        color: false,
        no_progress: false,
        ..CommandCapabilities::ALL
    },
    CommandCapabilities {
        name: "edit",
        ..CommandCapabilities::ALL
    },
    CommandCapabilities {
        name: "fill",
        ..CommandCapabilities::ALL
    },
    CommandCapabilities {
        name: "batch",
        color: false,
        ..CommandCapabilities::ALL
    },
    CommandCapabilities {
        name: "mcp",
        json: false,
        color: false,
        no_progress: false,
        ..CommandCapabilities::ALL
    },
    CommandCapabilities {
        name: "doctor",
        max_cost: false,
        temperature: false,
        color: false,
        dry_run: false,
        no_log: false,
        no_progress: false,
        cache: false,
        no_cache: false,
        ..CommandCapabilities::ALL
    },
    CommandCapabilities {
        name: "bench",
        color: false,
        dry_run: false,
        no_log: false,
        no_progress: false,
        cache: false,
        no_cache: false,
        ..CommandCapabilities::ALL
    },
    CommandCapabilities {
        name: "providers",
        provider: true,
        json: true,
        verbose: true,
        ..CommandCapabilities::NONE
    },
    CommandCapabilities {
        name: "models",
        provider: true,
        model: true,
        json: true,
        verbose: true,
        ..CommandCapabilities::NONE
    },
    CommandCapabilities {
        name: "templates",
        json: true,
        ..CommandCapabilities::NONE
    },
    CommandCapabilities {
        name: "config",
        json: true,
        verbose: true,
        ..CommandCapabilities::NONE
    },
    CommandCapabilities {
        name: "init",
        json: true,
        quiet: true,
        color: true,
        dry_run: true,
        ..CommandCapabilities::NONE
    },
    CommandCapabilities {
        name: "logs",
        provider: true,
        model: true,
        json: true,
        quiet: true,
        no_log: true,
        ..CommandCapabilities::NONE
    },
    CommandCapabilities {
        name: "keys",
        json: true,
        ..CommandCapabilities::NONE
    },
    CommandCapabilities {
        name: "cache",
        json: true,
        cache: true,
        no_cache: true,
        ..CommandCapabilities::NONE
    },
    CommandCapabilities {
        name: "undo",
        json: true,
        concurrency: true,
        color: true,
        dry_run: true,
        ..CommandCapabilities::NONE
    },
    CommandCapabilities {
        name: "completions",
        ..CommandCapabilities::NONE
    },
];

fn command_capabilities(name: &str) -> Option<&'static CommandCapabilities> {
    COMMAND_CAPABILITIES.iter().find(|cap| cap.name == name)
}

impl Command {
    fn subcommand_name(&self) -> &'static str {
        match self {
            Command::Gen { .. } => "gen",
            Command::Chat { .. } => "chat",
            Command::Edit { .. } => "edit",
            Command::Fill { .. } => "fill",
            Command::Batch { .. } => "batch",
            Command::Mcp { .. } => "mcp",
            Command::Doctor => "doctor",
            Command::Bench { .. } => "bench",
            Command::Providers { .. } => "providers",
            Command::Models { .. } => "models",
            Command::Templates { .. } => "templates",
            Command::Config { .. } => "config",
            Command::Init { .. } => "init",
            Command::Logs { .. } => "logs",
            Command::Keys { .. } => "keys",
            Command::Cache { .. } => "cache",
            Command::Undo { .. } => "undo",
            Command::Completions { .. } => "completions",
        }
    }

    fn capabilities(&self) -> &'static CommandCapabilities {
        command_capabilities(self.subcommand_name())
            .expect("every Command variant must have an entry in COMMAND_CAPABILITIES")
    }

    fn confirm_requested(&self) -> bool {
        match self {
            Command::Edit { apply, .. }
            | Command::Fill { apply, .. }
            | Command::Batch { apply, .. } => apply.confirm,
            _ => false,
        }
    }
}

fn add_arg_recursive(mut cmd: clap::Command, arg: &clap::Arg) -> clap::Command {
    cmd = cmd.arg(arg.clone());
    let sub_names: Vec<String> = cmd
        .get_subcommands()
        .map(|s| s.get_name().to_string())
        .collect();
    for sub_name in sub_names {
        cmd = cmd.mut_subcommand(&sub_name, |sub| add_arg_recursive(sub, arg));
    }
    cmd
}

/// Give `models` the `-q` short flag for `--query` while keeping `--quiet` parseable
/// long-only on `models` (and `-q`/`--quiet` available before the subcommand and on all other commands).
fn configure_models_short_query(cmd: clap::Command) -> clap::Command {
    cmd.mut_subcommand("models", |sub| {
        sub.mut_arg("quiet", |a| a.short(None))
            .mut_arg("query", |a| a.short('q'))
    })
}

fn cli_command() -> clap::Command {
    let mut cmd = Cli::command();
    let hidden_args: Vec<(FlagCapFn, clap::Arg)> = GLOBAL_FLAGS
        .iter()
        .map(|&(id, _, supported)| {
            let arg = cmd
                .get_arguments()
                .find(|a| a.get_id() == id)
                .unwrap_or_else(|| panic!("global arg `{id}` must exist"))
                .clone()
                .hide(true);
            (supported, arg)
        })
        .collect();
    for cap in COMMAND_CAPABILITIES {
        for (supported, arg) in &hidden_args {
            if !supported(cap) {
                cmd = cmd.mut_subcommand(cap.name, |sub| add_arg_recursive(sub, arg));
            }
        }
    }
    configure_models_short_query(cmd)
}

/// Build a command tree for `clap_complete` where each global flag is only attached to
/// subcommands whose `COMMAND_CAPABILITIES` entry allows it (`clap_complete` ignores `hide(true)`).
fn completions_command() -> clap::Command {
    let mut cmd = Cli::command();
    let mut sub_args = Vec::with_capacity(GLOBAL_FLAGS.len());
    for &(id, _, supported) in GLOBAL_FLAGS {
        cmd = cmd.mut_arg(id, |a| a.global(false));
        let mut arg = cmd
            .get_arguments()
            .find(|a| a.get_id() == id)
            .unwrap_or_else(|| panic!("global arg `{id}` must exist"))
            .clone();
        if id == "verbose" {
            let mut clean = clap::Arg::new("verbose")
                .short('v')
                .long("verbose")
                .action(clap::ArgAction::SetTrue);
            if let Some(help) = arg.get_help() {
                clean = clean.help(help.clone());
            }
            arg = clean;
        }
        sub_args.push((supported, arg));
    }
    for cap in COMMAND_CAPABILITIES {
        for (supported, arg) in &sub_args {
            if supported(cap) {
                cmd = cmd.mut_subcommand(cap.name, |sub| add_arg_recursive(sub, arg));
            }
        }
    }
    cmd.mut_subcommand("models", |sub| sub.mut_arg("query", |a| a.short('q')))
}

#[allow(clippy::too_many_arguments)]
async fn run_init(
    global: bool,
    force: bool,
    mcp: Option<McpHost>,
    non_interactive: bool,
    config_path: Option<PathBuf>,
    dry_run: bool,
    json: bool,
    quiet: bool,
    color: ColorChoice,
    shutdown: ops::ShutdownRx,
) -> Result<u8> {
    let use_color = should_color(color, std::io::stdout().is_terminal(), no_color_env());
    if let Some(host) = mcp {
        let cfg = Config::load(config_path.as_deref())?;
        let (report, preview_diff) =
            mcp_setup::run_mcp_setup(host, global, force, dry_run, &cfg, config_path.as_deref())
                .await?;
        if json {
            println!("{}", serde_json::to_string_pretty(&report)?);
        } else if dry_run {
            let env_summary = if report.env_keys.is_empty() {
                "(none)".to_string()
            } else {
                report.env_keys.join(", ")
            };
            if report.changed {
                println!(
                    "dry-run: would update {} (mcp: {})",
                    report.path, report.host
                );
                println!("command: {} {}", report.command, report.args.join(" "));
                println!("env keys: {env_summary}");
                if !preview_diff.is_empty() {
                    if use_color {
                        print!("{}", tasks::colorize_diff(&preview_diff));
                    } else {
                        print!("{preview_diff}");
                    }
                }
            } else {
                println!(
                    "dry-run: {} already up to date (mcp: {})",
                    report.path, report.host
                );
            }
        } else if report.written {
            println!("wrote {} (mcp: {})", report.path, report.host);
        } else {
            println!("{} already up to date (mcp: {})", report.path, report.host);
        }
        if !json && !quiet && report.env_keys.is_empty() {
            println!(
                "\nNote: no provider environment variables were forwarded.\nNext steps:\n  1. Export a provider key or local server URL:\n     export ZENMUX_API_KEY=...      # hosted LLaDA 2.1 diffusion LLM\n     export OPENROUTER_API_KEY=...  # fast autoregressive fallback\n     export MERCURY_LOCAL_URL=http://127.0.0.1:30000/v1  # your own server\n  2. Re-run `mercury init --mcp {}{} --force` to forward them, then run `mercury doctor` to verify your setup.",
                report.host,
                if global { " --global" } else { "" },
            );
        }
        return Ok(exit::OK);
    }

    let path = if let Some(path) = config_path {
        path
    } else if global {
        config::global_config_path().context("cannot locate a home directory")?
    } else {
        PathBuf::from(config::PROJECT_CONFIG_NAME)
    };
    let path_str = path.display().to_string();
    if path.exists() && !force {
        bail!("{path_str} already exists (use --force to overwrite)");
    }
    let interactive = !non_interactive
        && !dry_run
        && !json
        && !quiet
        && std::io::stdin().is_terminal()
        && std::io::stdout().is_terminal();
    if interactive {
        let mut reader = tokio::io::BufReader::new(tokio::io::stdin());
        let mut writer = std::io::stdout();
        let wizard = init_wizard::run_wizard(&mut reader, &mut writer, Some(shutdown)).await?;
        ops::write_atomic(&path, &wizard.toml).await?;
        print!("{}", init_wizard::format_next_steps(&path, &wizard));
        return Ok(exit::OK);
    }
    let existing = match tokio::fs::read_to_string(&path).await {
        Ok(text) => Some(text),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e).with_context(|| format!("reading {path_str}")),
    };
    let changed = existing.as_deref() != Some(config::STARTER_CONFIG);
    let written = if !dry_run {
        ops::write_atomic(&path, config::STARTER_CONFIG).await?;
        true
    } else {
        false
    };
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "ok": true,
                "path": path_str,
                "dry_run": dry_run,
                "changed": changed,
                "written": written,
            }))?
        );
    } else if dry_run {
        if changed {
            println!("dry-run: would write {path_str}");
            let diff = tasks::unified_diff(
                &path_str,
                existing.as_deref().unwrap_or(""),
                config::STARTER_CONFIG,
            );
            if !diff.is_empty() {
                if use_color {
                    print!("{}", tasks::colorize_diff(&diff));
                } else {
                    print!("{diff}");
                }
            }
        } else {
            println!("dry-run: {path_str} already up to date");
        }
    } else {
        println!("wrote {path_str}");
        if !quiet {
            println!(
                "\nNext steps:\n  1. Save a provider key once (or export env vars / uncomment a provider in {}):\n     mercury keys set zenmux        # hosted LLaDA 2.1 diffusion LLM\n     mercury keys set openrouter    # fast autoregressive fallback\n     export ZENMUX_API_KEY=...      # or set via environment variable\n     export OPENROUTER_API_KEY=...  # or set via environment variable\n     export MERCURY_LOCAL_URL=http://127.0.0.1:30000/v1  # your own server\n  2. Run `mercury doctor` to verify your setup.",
                path_str
            );
        }
    }
    Ok(exit::OK)
}

struct ResolvedConversationState {
    save_history: bool,
    conversations_path: Option<PathBuf>,
    resume_cid: Option<String>,
    history: Vec<Message>,
    prior_system: Option<String>,
}

async fn resolve_conversation_state(
    ctx: &Ctx,
    continue_last: bool,
    cid: Option<&str>,
) -> Result<ResolvedConversationState> {
    // Conversation history is opt-in (`history = true` in config) and
    // never written when request logging is turned off with --no-log.
    let history_on = ctx.cfg.history;
    let save_history = history_on && !ctx.g.no_log && !config::no_log_env();
    if (continue_last || cid.is_some()) && !history_on {
        return Err(UsageError::new(
            "conversation history is off; set `history = true` in your Mercury config (for example ~/.config/mercury/config.toml) to use --continue or --cid",
        )
        .into());
    }
    let conversations_path = if history_on {
        config::resolve_conversations_path()?
    } else {
        None
    };
    let resolved_conv = if continue_last || cid.is_some() {
        let Some(conv_path) = conversations_path.as_deref() else {
            return Err(UsageError::new(
                "cannot locate conversation store (set HOME, XDG_STATE_HOME, or MERCURY_CONVERSATIONS_FILE)",
            )
            .into());
        };
        conversations::resolve_history(conv_path, continue_last, cid).await?
    } else {
        None
    };
    let (resume_cid, history, prior_system) = match resolved_conv {
        Some(conv) => (Some(conv.conversation_id), conv.history, conv.last_system),
        None => (None, Vec::new(), None),
    };
    Ok(ResolvedConversationState {
        save_history,
        conversations_path,
        resume_cid,
        history,
        prior_system,
    })
}

async fn run(cli: Cli, shutdown: ops::ShutdownRx) -> Result<u8> {
    match cli.command {
        Command::Init {
            global,
            force,
            mcp,
            non_interactive,
        } => {
            return run_init(
                global,
                force,
                mcp,
                non_interactive,
                cli.global.config,
                cli.global.dry_run,
                cli.global.json,
                cli.global.quiet,
                cli.global.color,
                shutdown,
            )
            .await;
        }
        Command::Config {
            action: Some(ConfigCommand::Path),
        } => return run_config_path(cli.global.config.as_deref(), cli.global.json),
        Command::Config {
            action:
                Some(ConfigCommand::Set {
                    key,
                    value,
                    global,
                    project,
                }),
        } => {
            return run_config_set(
                &key,
                &value,
                global,
                project,
                cli.global.config.as_deref(),
                cli.global.json,
            )
            .await;
        }
        Command::Config {
            action:
                Some(ConfigCommand::Unset {
                    key,
                    global,
                    project,
                }),
        } => {
            return run_config_unset(
                &key,
                global,
                project,
                cli.global.config.as_deref(),
                cli.global.json,
            )
            .await;
        }
        Command::Keys {
            action: KeysAction::Path,
        } => return run_keys_path(cli.global.json),
        Command::Undo {
            force,
            list,
            id,
            diff,
        } => {
            return run_undo(
                force,
                list,
                id.as_deref(),
                diff,
                cli.global.dry_run,
                cli.global.json,
                cli.global.color,
                cli.global.concurrency.unwrap_or(8).max(1),
            )
            .await;
        }
        Command::Completions { shell } => {
            clap_complete::generate(
                shell,
                &mut completions_command(),
                "mercury",
                &mut std::io::stdout(),
            );
            return Ok(exit::OK);
        }
        _ => {}
    }

    let cfg = Config::load(cli.global.config.as_deref())?;
    let ctx = Ctx {
        cfg,
        g: cli.global,
        shutdown,
    };

    match cli.command {
        Command::Gen {
            prompt,
            prompt_file,
            context,
            include_ignored,
            system,
            system_file,
            no_instructions,
            code,
            schema,
            max_tokens,
            stream,
            output,
            tpl,
            require_clean_git,
            no_undo,
            continue_last,
            cid,
        } => {
            if output.is_none() {
                if require_clean_git {
                    return Err(UsageError::new("--require-clean-git requires --output").into());
                }
                if no_undo {
                    return Err(UsageError::new("--no-undo requires --output").into());
                }
            }
            let tpl_vars = templates::parse_var_args(&tpl.vars)?;
            let tpl_ref = match tpl.template.as_deref() {
                Some(name) => Some((name, ctx.cfg.get_template(name)?)),
                None => None,
            };
            let tpl_system = match tpl_ref {
                Some((name, t)) => {
                    templates::render_opt(name, t.system.as_deref(), &tpl_vars, &t.defaults)?
                }
                None => None,
            };
            let tpl_prompt = match tpl_ref {
                Some((name, t)) => {
                    templates::render_opt(name, t.prompt.as_deref(), &tpl_vars, &t.defaults)?
                }
                None => None,
            };
            let explicit_prompt = if let Some(path) = prompt_file {
                let file_prompt = match read_prompt_file("--prompt-file", &path) {
                    Ok(content) => content,
                    Err(msg) => {
                        return Ok(emit_usage_error(
                            &msg,
                            ctx.g.json,
                            &mut std::io::stdout(),
                            &mut std::io::stderr(),
                        ));
                    }
                };
                if file_prompt.trim().is_empty() {
                    return Ok(emit_usage_error(
                        "empty prompt",
                        ctx.g.json,
                        &mut std::io::stdout(),
                        &mut std::io::stderr(),
                    ));
                }
                let stdin = read_extra_stdin(&ctx.shutdown, ctx.g.quiet).await?;
                if stdin.trim().is_empty() {
                    Some(file_prompt)
                } else {
                    Some(format!("{file_prompt}\n\n{stdin}"))
                }
            } else {
                match prompt.as_deref() {
                    Some("-") => Some(read_stdin(&ctx.shutdown).await?),
                    None => {
                        if tpl_prompt.as_deref().is_some_and(|s| !s.trim().is_empty()) {
                            let stdin = read_extra_stdin(&ctx.shutdown, ctx.g.quiet).await?;
                            if stdin.trim().is_empty() {
                                None
                            } else {
                                Some(stdin)
                            }
                        } else if !std::io::stdin().is_terminal() {
                            Some(read_stdin(&ctx.shutdown).await?)
                        } else {
                            None
                        }
                    }
                    Some(p) => {
                        let stdin = read_extra_stdin(&ctx.shutdown, ctx.g.quiet).await?;
                        if stdin.trim().is_empty() {
                            Some(p.to_string())
                        } else if p.trim().is_empty() {
                            Some(stdin)
                        } else {
                            Some(format!("{p}\n\n{stdin}"))
                        }
                    }
                }
            };
            let Some(prompt) =
                templates::merge_prompt(tpl_prompt.as_deref(), explicit_prompt.as_deref())
            else {
                return Ok(emit_usage_error(
                    "empty prompt",
                    ctx.g.json,
                    &mut std::io::stdout(),
                    &mut std::io::stderr(),
                ));
            };
            let explicit_system = match resolve_system_arg(system, system_file) {
                Ok(s) => s,
                Err(msg) => {
                    return Ok(emit_usage_error(
                        &msg,
                        ctx.g.json,
                        &mut std::io::stdout(),
                        &mut std::io::stderr(),
                    ));
                }
            };
            let system = templates::merge_system(tpl_system.as_deref(), explicit_system.as_deref());
            let no_instructions = no_instructions
                || tpl_ref
                    .and_then(|(_, t)| t.no_instructions)
                    .unwrap_or(false);
            let effective_code = if schema.is_some() {
                false
            } else {
                code || tpl_ref.and_then(|(_, t)| t.code).unwrap_or(false)
            };
            let effective_schema = if code {
                None
            } else {
                schema.or_else(|| tpl_ref.and_then(|(_, t)| t.schema.clone()))
            };
            if effective_code && effective_schema.is_some() {
                return Err(UsageError::new("template cannot set both `code` and `schema`").into());
            }
            if stream && effective_code {
                return Err(UsageError::new(
                    "gen --stream cannot be combined with template `code = true`",
                )
                .into());
            }
            if stream && effective_schema.is_some() {
                return Err(UsageError::new(
                    "gen --stream cannot be combined with template `schema`",
                )
                .into());
            }
            let schema = match effective_schema {
                Some(raw) => match tasks::load_compiled_schema(&raw) {
                    Ok(s) => Some(s),
                    Err(e) => {
                        return Ok(emit_usage_error(
                            &format!("{e:#}"),
                            ctx.g.json,
                            &mut std::io::stdout(),
                            &mut std::io::stderr(),
                        ));
                    }
                },
                None => None,
            };
            if let Some(output_path) = &output {
                ops::validate_output_path(output_path)?;
                let effective_clean_git = require_clean_git || ctx.cfg.require_clean_git;
                if !ctx.g.dry_run && effective_clean_git {
                    undo::check_clean_git(std::slice::from_ref(output_path)).await?;
                }
            }
            let conv = resolve_conversation_state(&ctx, continue_last, cid.as_deref()).await?;
            let (resume_cid, history, prior_system) =
                (conv.resume_cid, conv.history, conv.prior_system);
            let save_history = conv.save_history;
            let conversations_path = conv.conversations_path;
            let instructions = (!no_instructions)
                .then(|| ctx.cfg.instructions.clone())
                .flatten();
            let effective_system_arg = system.or_else(|| {
                if !no_instructions && instructions.is_none() {
                    prior_system
                } else {
                    None
                }
            });
            let client = ctx.client_with_overrides(
                LogSource::Cli,
                tpl_ref.and_then(|(_, t)| t.provider.as_deref()),
                tpl_ref.and_then(|(_, t)| t.model.as_deref()),
                tpl_ref.and_then(|(_, t)| t.profile.as_deref()),
            )?;
            let req = GenRequest {
                prompt,
                system: effective_system_arg,
                instructions,
                context: ops::read_context_with_options(
                    &context,
                    ops::ContextOptions::with_urls(include_ignored),
                )
                .await?,
                history,
                code_only: effective_code,
                schema,
                max_tokens: max_tokens.or_else(|| tpl_ref.and_then(|(_, t)| t.max_tokens)),
                temperature: ctx
                    .g
                    .temperature
                    .or_else(|| tpl_ref.and_then(|(_, t)| t.temperature)),
            };
            if ctx.g.dry_run {
                let preview = DryRunPreview::for_gen(&client, &req)?;
                if ctx.g.json {
                    let val = preview.to_json_envelope()?;
                    println!("{}", serde_json::to_string_pretty(&val)?);
                } else {
                    println!("{}", fmt_dry_run_summary("gen", &preview));
                }
                return Ok(exit::OK);
            }
            let (prepared_messages, _) = tasks::prepare_gen(&req);
            let sent_system = prepared_messages
                .first()
                .filter(|m| m.role == "system")
                .map(|m| m.content.clone());
            let sent_user = prepared_messages
                .last()
                .map(|m| m.content.clone())
                .unwrap_or_else(|| req.prompt.clone());
            let r = if stream {
                let mut ends_with_newline = true;
                let mut print = |delta: &str| {
                    let mut out = std::io::stdout();
                    let _ = out.write_all(delta.as_bytes());
                    let _ = out.flush();
                    ends_with_newline = delta.ends_with('\n');
                };
                let r = tasks::generate_stream(&client, &req, &mut print).await;
                // Finish the last line (also after a mid-stream error).
                if !ends_with_newline {
                    println!();
                }
                r?
            } else {
                tasks::generate(&client, &req).await?
            };
            let mut output_meta: Option<(String, bool)> = None;
            let mut undo_saved = false;
            let record_undo = !no_undo && ctx.cfg.undo;
            if let Some(output_path) = output {
                let display = output_path.display().to_string();
                let mut written = false;
                if !r.truncated {
                    if r.output.trim().is_empty() {
                        bail!("{display}: model returned empty output; refusing to write");
                    }
                    let original = if record_undo {
                        match tokio::fs::read_to_string(&output_path).await {
                            Ok(text) => Some(text),
                            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                            Err(e) => {
                                return Err(e).with_context(|| {
                                    format!("reading {display} before writing undo snapshot")
                                });
                            }
                        }
                    } else {
                        None
                    };
                    ops::write_atomic(&output_path, &r.output).await?;
                    written = true;
                    if record_undo {
                        undo_saved = ops::save_single_file_undo_snapshot(
                            "gen",
                            &output_path,
                            original,
                            &r.output,
                        )
                        .await;
                    }
                }
                output_meta = Some((display, written));
            }
            let saved_cid = if save_history && !r.truncated && !r.output.trim().is_empty() {
                if let Some(conv_path) = conversations_path.as_deref() {
                    let secrets: Vec<String> = ctx
                        .cfg
                        .providers
                        .values()
                        .flat_map(|p| p.secret_values())
                        .collect();
                    let turn = ConversationTurn {
                        conversation_id: resume_cid.unwrap_or_default(),
                        timestamp: logs::now_utc_iso(),
                        provider: r.meta.provider.clone(),
                        model: r.meta.model.clone(),
                        system: sent_system,
                        user: sent_user,
                        assistant: r.output.clone(),
                    };
                    match conversations::save_turn(conv_path, turn, &secrets, MAX_CONVERSATIONS)
                        .await
                    {
                        Ok(saved) => Some(saved.conversation_id),
                        Err(e) => {
                            ctx.warn(&format!("warning: failed to save conversation: {e:#}"));
                            None
                        }
                    }
                } else {
                    None
                }
            } else {
                None
            };
            if ctx.g.json {
                let (output_path, written) = match &output_meta {
                    Some((path, written)) => (Some(path.clone()), Some(*written)),
                    None => (None, None),
                };
                println!(
                    "{}",
                    serde_json::to_string_pretty(&GenJsonOutput::new(
                        &r,
                        output_path,
                        written,
                        saved_cid.clone(),
                    ))?
                );
            } else if let Some((path, written)) = &output_meta {
                if *written {
                    ctx.stats(&format!("wrote {path}"));
                    if undo_saved {
                        ctx.stats("run `mercury undo` to revert");
                    }
                }
            } else if !stream {
                println!("{}", r.output);
            }
            ctx.stats(&format!(
                "{}/{}{} · {} out tok · {:.1}s{} · {}{}{}",
                r.meta.provider,
                r.meta.model,
                if r.meta.diffusion { " (diffusion)" } else { "" },
                r.meta.usage.completion_tokens,
                r.meta.latency_ms as f64 / 1000.0,
                r.meta
                    .tokens_per_sec
                    .map(|t| format!(" · {t:.0} tok/s"))
                    .unwrap_or_default(),
                fmt_cost(r.meta.usage.cost_usd),
                saved_cid
                    .as_deref()
                    .map(|id| format!(" · cid {id}"))
                    .unwrap_or_default(),
                if r.meta.cached { " (cached)" } else { "" },
            ));
            if r.truncated {
                if let Some((path, _)) = &output_meta {
                    ctx.warn(&format!(
                        "warning: output hit max_tokens and was cut off; {path} not written"
                    ));
                } else {
                    ctx.warn("warning: output hit max_tokens and was cut off");
                }
                return Ok(exit::PARTIAL);
            }
            Ok(exit::OK)
        }
        Command::Chat {
            context,
            include_ignored,
            system,
            no_instructions,
            max_tokens,
            continue_last,
            cid,
            no_stream,
        } => {
            let conv = resolve_conversation_state(&ctx, continue_last, cid.as_deref()).await?;
            let instructions = (!no_instructions)
                .then(|| ctx.cfg.instructions.clone())
                .flatten();
            let initial_system = system.clone().or_else(|| {
                if !no_instructions && instructions.is_none() {
                    conv.prior_system
                } else {
                    None
                }
            });
            let initial_context = ops::read_context_with_options(
                &context,
                ops::ContextOptions {
                    include_ignored,
                    allow_urls: true,
                },
            )
            .await?;
            let secrets: Vec<String> = ctx
                .cfg
                .providers
                .values()
                .flat_map(|p| p.secret_values())
                .collect();
            let client = ctx.client()?;
            let cfg = ChatConfig {
                base_system: system,
                initial_system,
                instructions,
                initial_context,
                max_tokens,
                temperature: ctx.g.temperature,
                stream: !no_stream,
                quiet: ctx.g.quiet,
                history: conv.history,
                conversation_id: conv.resume_cid,
                conversations_path: conv
                    .save_history
                    .then_some(conv.conversations_path)
                    .flatten(),
                secrets,
            };
            let mut reader = tokio::io::BufReader::new(tokio::io::stdin());
            let mut stdout = std::io::stdout();
            let mut stderr = std::io::stderr();
            chat::run_repl(
                &client,
                cfg,
                &mut reader,
                &mut stdout,
                &mut stderr,
                Some(ctx.shutdown.clone()),
            )
            .await
        }
        Command::Edit {
            files,
            filename,
            instruction,
            instruction_file,
            lines,
            regex,
            symbol,
            context,
            include_ignored,
            system,
            system_file,
            no_instructions,
            max_tokens,
            no_edit_guards,
            tpl,
            apply,
        } => {
            let stdin_target = has_stdin_target(&files);
            let tpl_vars = templates::parse_var_args(&tpl.vars)?;
            let tpl_ref = match tpl.template.as_deref() {
                Some(name) => Some((name, ctx.cfg.get_template(name)?)),
                None => None,
            };
            let tpl_system = match tpl_ref {
                Some((name, t)) => {
                    templates::render_opt(name, t.system.as_deref(), &tpl_vars, &t.defaults)?
                }
                None => None,
            };
            let explicit_instruction = if let Some(path) = instruction_file {
                match read_prompt_file("--instruction-file", &path) {
                    Ok(content) => Some(content),
                    Err(msg) => {
                        return Ok(emit_usage_error(
                            &msg,
                            ctx.g.json,
                            &mut std::io::stdout(),
                            &mut std::io::stderr(),
                        ));
                    }
                }
            } else {
                match instruction.as_deref() {
                    Some("-") => Some(read_stdin(&ctx.shutdown).await?),
                    Some(_) => instruction,
                    None => None,
                }
            };
            let tpl_instruction = match tpl_ref {
                Some((name, t)) if explicit_instruction.is_none() => {
                    templates::render_opt(name, t.instruction.as_deref(), &tpl_vars, &t.defaults)?
                }
                _ => None,
            };
            let instruction = explicit_instruction.or(tpl_instruction).unwrap_or_default();
            if instruction.trim().is_empty() {
                return Ok(emit_usage_error(
                    "empty instruction",
                    ctx.g.json,
                    &mut std::io::stdout(),
                    &mut std::io::stderr(),
                ));
            }
            let explicit_system = match resolve_system_arg(system, system_file) {
                Ok(s) => s,
                Err(msg) => {
                    return Ok(emit_usage_error(
                        &msg,
                        ctx.g.json,
                        &mut std::io::stdout(),
                        &mut std::io::stderr(),
                    ));
                }
            };
            let system = templates::merge_system(tpl_system.as_deref(), explicit_system.as_deref());
            let no_instructions = no_instructions
                || tpl_ref
                    .and_then(|(_, t)| t.no_instructions)
                    .unwrap_or(false);
            tasks::validate_edit_selectors(lines.as_deref(), regex.as_deref(), symbol.as_deref())?;
            let task = FileTask::Edit {
                instruction,
                lines: lines.clone(),
                regex,
                symbol,
                system,
                no_instructions,
                skip_safety_guards: no_edit_guards,
            };
            let ctx_files = ops::read_context_with_options(
                &context,
                ops::ContextOptions::with_urls(include_ignored),
            )
            .await?;
            let effective_max_tokens =
                max_tokens.or_else(|| tpl_ref.and_then(|(_, t)| t.max_tokens));
            if stdin_target {
                let original = read_stdin(&ctx.shutdown).await?;
                let job = FileJob {
                    path: filename.unwrap_or_else(|| PathBuf::from("-")),
                    task,
                };
                return run_stdin_file_job(
                    &ctx,
                    job,
                    original,
                    ctx_files,
                    effective_max_tokens,
                    tpl_ref.map(|(_, t)| t),
                )
                .await;
            }
            let files = ops::expand_targets(
                &files,
                ops::TargetOptions {
                    include_ignored,
                    ..Default::default()
                },
            )
            .await?;
            tasks::validate_lines_target_count(lines.as_deref(), files.len())?;
            let jobs: Vec<FileJob> = files
                .into_iter()
                .map(|path| FileJob {
                    path,
                    task: task.clone(),
                })
                .collect();
            run_file_jobs(
                &ctx,
                "edit",
                jobs,
                apply,
                ctx_files,
                effective_max_tokens,
                tpl_ref.map(|(_, t)| t),
            )
            .await
        }
        Command::Fill {
            files,
            filename,
            hint,
            instruction_file,
            marker,
            context,
            include_ignored,
            system,
            system_file,
            no_instructions,
            max_tokens,
            tpl,
            watch,
            interval_ms,
            apply,
        } => {
            let stdin_target = has_stdin_target(&files);
            let tpl_vars = templates::parse_var_args(&tpl.vars)?;
            let tpl_ref = match tpl.template.as_deref() {
                Some(name) => Some((name, ctx.cfg.get_template(name)?)),
                None => None,
            };
            let tpl_system = match tpl_ref {
                Some((name, t)) => {
                    templates::render_opt(name, t.system.as_deref(), &tpl_vars, &t.defaults)?
                }
                None => None,
            };
            let explicit_hint = match (hint, instruction_file) {
                (Some(h), None) => Some(h),
                (None, Some(path)) => match read_prompt_file("--instruction-file", &path) {
                    Ok(content) => {
                        if content.trim().is_empty() {
                            return Ok(emit_usage_error(
                                "empty instruction",
                                ctx.g.json,
                                &mut std::io::stdout(),
                                &mut std::io::stderr(),
                            ));
                        }
                        Some(content)
                    }
                    Err(msg) => {
                        return Ok(emit_usage_error(
                            &msg,
                            ctx.g.json,
                            &mut std::io::stdout(),
                            &mut std::io::stderr(),
                        ));
                    }
                },
                (None, None) => None,
                (Some(_), Some(_)) => unreachable!("clap conflicts_with prevents both"),
            };
            let tpl_hint = match tpl_ref {
                Some((name, t)) if explicit_hint.is_none() => {
                    templates::render_opt(name, t.hint.as_deref(), &tpl_vars, &t.defaults)?
                }
                _ => None,
            };
            let hint = explicit_hint.or(tpl_hint);
            let explicit_system = match resolve_system_arg(system, system_file) {
                Ok(s) => s,
                Err(msg) => {
                    return Ok(emit_usage_error(
                        &msg,
                        ctx.g.json,
                        &mut std::io::stdout(),
                        &mut std::io::stderr(),
                    ));
                }
            };
            let system = templates::merge_system(tpl_system.as_deref(), explicit_system.as_deref());
            let no_instructions = no_instructions
                || tpl_ref
                    .and_then(|(_, t)| t.no_instructions)
                    .unwrap_or(false);
            let task = FileTask::Fill {
                marker: Some(marker.clone()),
                hint,
                system,
                no_instructions,
            };
            let ctx_files = ops::read_context_with_options(
                &context,
                ops::ContextOptions::with_urls(include_ignored),
            )
            .await?;
            let effective_max_tokens =
                max_tokens.or_else(|| tpl_ref.and_then(|(_, t)| t.max_tokens));
            if watch {
                let roots = if files.is_empty() {
                    vec![PathBuf::from(".")]
                } else {
                    files
                };
                return run_fill_watch(
                    &ctx,
                    WatchState::new(roots, include_ignored, marker)?,
                    Duration::from_millis(interval_ms),
                    task,
                    apply,
                    ctx_files,
                    effective_max_tokens,
                    tpl_ref.map(|(_, t)| t),
                )
                .await;
            }
            if stdin_target {
                let original = read_stdin(&ctx.shutdown).await?;
                let job = FileJob {
                    path: filename.unwrap_or_else(|| PathBuf::from("-")),
                    task,
                };
                return run_stdin_file_job(
                    &ctx,
                    job,
                    original,
                    ctx_files,
                    effective_max_tokens,
                    tpl_ref.map(|(_, t)| t),
                )
                .await;
            }
            let files = ops::expand_targets(
                &files,
                ops::TargetOptions {
                    include_ignored,
                    fill_marker: Some(marker.clone()),
                    ..Default::default()
                },
            )
            .await?;
            let jobs = files
                .into_iter()
                .map(|path| FileJob {
                    path,
                    task: task.clone(),
                })
                .collect();
            run_file_jobs(
                &ctx,
                "fill",
                jobs,
                apply,
                ctx_files,
                effective_max_tokens,
                tpl_ref.map(|(_, t)| t),
            )
            .await
        }
        Command::Batch {
            file,
            no_instructions,
            no_edit_guards,
            failed_out,
            fail_fast,
            apply,
        } => {
            if let Some(path) = failed_out.as_deref() {
                ops::validate_output_path(path)?;
            }
            let input = match file {
                Some(p) if p.as_os_str() != "-" => std::fs::read_to_string(&p)
                    .with_context(|| format!("reading {}", p.display()))?,
                _ => read_stdin(&ctx.shutdown).await?,
            };
            let jobs = batch::parse_with_templates(&input, &ctx.cfg.templates).await?;
            let n = jobs.len();
            let raw_lines: Vec<String> = if failed_out.is_some() && !ctx.g.dry_run {
                jobs.iter().map(|j| j.raw_line().to_string()).collect()
            } else {
                Vec::new()
            };
            apply.validate_commit_message()?;
            let confirm = apply.confirm;
            let require_clean_git = apply.require_clean_git || ctx.cfg.require_clean_git;
            let auto_commit = apply.effective_auto_commit(ctx.cfg.auto_commit);
            let commit_message = apply.commit_message.clone();
            let record_undo = !apply.no_undo && ctx.cfg.undo;
            let verify = apply.into_verify_options();
            if (verify.effective_write() || confirm) && !ctx.g.dry_run && require_clean_git {
                let targets: Vec<PathBuf> = jobs
                    .iter()
                    .filter_map(|j| match j {
                        batch::Job::File { job, .. } => Some(job.path.clone()),
                        batch::Job::Gen { .. } => None,
                    })
                    .collect();
                undo::check_clean_git(&targets).await?;
            }
            let client = ctx.client()?;
            let opts = RunOptions {
                dry_run: ctx.g.dry_run,
                concurrency: ctx.concurrency(),
                instructions: (!no_instructions)
                    .then(|| ctx.cfg.instructions.clone())
                    .flatten(),
                temperature: ctx.g.temperature,
                skip_safety_guards: no_edit_guards,
                fail_fast,
                auto_commit,
                commit_message,
                commit_command: Some("batch".to_string()),
                undo_command: record_undo.then(|| "batch".to_string()),
                shutdown: Some(ctx.shutdown.clone()),
                ..Default::default()
            }
            .with_overrides(&ExecOverrides::default(), Some(&verify));
            let started = std::time::Instant::now();
            let batch_ctx = batch::BatchClientContext {
                cfg: &ctx.cfg,
                explicit_provider: ctx.g.provider.is_some(),
                explicit_model: ctx.g.model.as_deref(),
            };
            let report = if confirm {
                let color =
                    should_color(ctx.g.color, std::io::stderr().is_terminal(), no_color_env());
                let progress = std::cell::RefCell::new(TtyProgress::stderr(&ctx));
                let report = batch::run_with_confirm_and_context_with_progress(
                    &client,
                    jobs,
                    &opts,
                    Some(&batch_ctx),
                    |entries| {
                        progress.borrow_mut().finish();
                        let shutdown = ctx.shutdown.clone();
                        Box::pin(async move {
                            let mut stdin = tokio::io::BufReader::new(tokio::io::stdin());
                            let mut stderr = std::io::stderr();
                            let mut shutdown = Some(shutdown);
                            confirm_file_changes(
                                entries,
                                color,
                                &mut stdin,
                                &mut stderr,
                                &mut shutdown,
                            )
                            .await
                        })
                    },
                    Some(|event: ProgressEvent| {
                        progress.borrow_mut().update(&event);
                    }),
                )
                .await;
                progress.borrow_mut().finish();
                report
            } else {
                let mut progress = TtyProgress::stderr(&ctx);
                let report = batch::run_with_report_and_context_with_progress(
                    &client,
                    jobs,
                    &opts,
                    Some(&batch_ctx),
                    |event| {
                        progress.update(&event);
                    },
                )
                .await;
                progress.finish();
                report
            };
            let failed = report
                .results
                .iter()
                .filter(|r| !r["ok"].as_bool().unwrap_or(false))
                .count();
            let failed_out_err = if ctx.g.json {
                let err = write_failed_out(
                    failed_out.as_deref(),
                    ctx.g.dry_run,
                    &raw_lines,
                    &report.results,
                )
                .await;
                // One object, like `edit --json`: verify and any --failed-out error land in the payload, not on stderr.
                let (mut body, _) = report.to_json_envelope(ctx.g.dry_run)?;
                if let Some(e) = &err {
                    body["ok"] = json!(false);
                    body["error"] = json!(format!("{e:#}"));
                }
                println!("{}", serde_json::to_string_pretty(&body)?);
                err
            } else {
                for r in &report.results {
                    println!("{r}");
                }
                print_verify_status(report.verify.as_ref(), ctx.g.quiet);
                if report.undo_saved {
                    ctx.stats("run `mercury undo` to revert");
                }
                if let Some(c) = &report.commit {
                    let short: String = c.hash.chars().take(7).collect();
                    ctx.stats(&format!("committed {short} {}", c.message));
                }
                if let Some(err) = &report.error {
                    eprintln!("mercury: error: {err}");
                }
                write_failed_out(
                    failed_out.as_deref(),
                    ctx.g.dry_run,
                    &raw_lines,
                    &report.results,
                )
                .await
            };
            if ctx.g.dry_run {
                let est_cost = report
                    .results
                    .iter()
                    .filter_map(|r| r["dry_run"]["cost_usd"].as_f64())
                    .reduce(|a, b| a + b);
                ctx.stats(&format!(
                    "dry-run batch: {n} job(s), {failed} failed · {}",
                    fmt_cost(est_cost)
                ));
            } else {
                ctx.stats(&format!(
                    "batch: {n} job(s), {failed} failed · {:.1}s · spent ${:.4}",
                    started.elapsed().as_secs_f64(),
                    client.ledger.spent()
                ));
            }
            if let Some(err) = failed_out_err {
                if !ctx.g.json {
                    eprintln!("mercury: error: {err:#}");
                }
                return Ok(exit::ERROR);
            }
            if report.verify.as_ref().is_none_or(|v| v.passed) && report.error.is_some() {
                return Ok(exit::ERROR);
            }
            let any_ok = report
                .results
                .iter()
                .any(|r| r["ok"].as_bool().unwrap_or(false));
            let any_truncated = report.results.iter().any(is_batch_result_truncated);
            let code = classify_exit(report.verify.as_ref(), failed == 0, any_ok, any_truncated);
            Ok(code)
        }
        Command::Mcp { timeout } => {
            let extra = parse_extra(&ctx.g.extra)?;
            let verify_timeout = Duration::from_secs(timeout.verify_timeout);
            let base = build_mcp_options(&ctx.cfg, &ctx.g, verify_timeout, &ctx.shutdown);
            let explicit_config = ctx.g.config.clone();
            let g = ctx.g;
            let shutdown = ctx.shutdown;
            let resolver = Arc::new(mcp::ReloadingClientResolver::new(
                explicit_config,
                Client::default_http_client(),
                move |cfg, http| {
                    let client = build_client_with_http(
                        cfg,
                        &g,
                        &shutdown,
                        LogSource::Mcp,
                        http,
                        extra.clone(),
                    )?;
                    let resolved_base = build_mcp_options(cfg, &g, verify_timeout, &shutdown);
                    Ok(mcp::ResolvedClient {
                        client,
                        base: resolved_base,
                    })
                },
            ));
            mcp::serve(resolver, base).await?;
            Ok(exit::OK)
        }
        Command::Providers { models } => run_providers(&ctx, models).await,
        Command::Models { query } => run_models(&ctx, &query).await,
        Command::Templates { action } => run_templates(&ctx, action),
        Command::Config { action } => match action.unwrap_or(ConfigCommand::Show) {
            ConfigCommand::Show => run_config_show(&ctx),
            ConfigCommand::Get { key } => run_config_get(&ctx, &key),
            ConfigCommand::Path | ConfigCommand::Set { .. } | ConfigCommand::Unset { .. } => {
                unreachable!("handled before config load")
            }
        },
        Command::Doctor => doctor(&ctx).await,
        Command::Bench { runs } => run_bench(&ctx, runs).await,
        Command::Logs {
            action,
            limit,
            since,
            status,
            source,
            query,
            response,
            extract,
            stats,
        } => run_logs(
            &ctx,
            LogsRunArgs {
                action,
                limit,
                since: since.as_deref(),
                status,
                source,
                query: query.as_deref(),
                response,
                extract,
                stats,
            },
        ),
        Command::Keys { action } => run_keys(&ctx, action).await,
        Command::Cache { action } => run_cache(&ctx, action),
        Command::Init { .. } | Command::Undo { .. } | Command::Completions { .. } => {
            unreachable!("handled before config load")
        }
    }
}

enum ProviderModelsStatus {
    Ok {
        models: Vec<String>,
        latency_ms: u64,
    },
    Unready {
        status: &'static str,
        detail: String,
    },
    Error {
        detail: String,
        info: ErrorInfo,
    },
}

fn attach_error_info_fields(row: &mut Value, info: &ErrorInfo) {
    row["error_code"] = json!(info.error_code);
    row["retryable"] = json!(info.retryable);
    if let Some(http_status) = info.http_status {
        row["http_status"] = json!(http_status);
    }
    if let Some(retry_after_ms) = info.retry_after_ms {
        row["retry_after_ms"] = json!(retry_after_ms);
    }
}

fn matches_model_queries(model_id: &str, queries: &[String]) -> bool {
    if queries.is_empty() {
        return true;
    }
    let lower = model_id.to_lowercase();
    queries.iter().all(|q| lower.contains(&q.to_lowercase()))
}

async fn probe_provider_models(
    ctx: &Ctx,
    targets: Vec<(String, config::Provider)>,
    explicit_target: bool,
) -> Vec<(String, config::Provider, ProviderModelsStatus)> {
    let mut client =
        Client::new(Vec::new(), Ledger::new(None)).with_shutdown(Some(ctx.shutdown.clone()));
    client.verbose = ctx.g.verbose;
    let probes = targets.into_iter().map(|(name, provider)| {
        let client = &client;
        async move {
            let status = if let Some((code, detail)) = ctx
                .cfg
                .provider_readiness_for(&name, explicit_target)
                .unready_status(&provider)
            {
                ProviderModelsStatus::Unready {
                    status: code,
                    detail,
                }
            } else {
                match client.list_models(&name, &provider).await {
                    Ok(list) => ProviderModelsStatus::Ok {
                        models: list.models,
                        latency_ms: list.latency_ms,
                    },
                    Err(e) => ProviderModelsStatus::Error {
                        info: ErrorInfo::from_provider(&e),
                        detail: e.to_string(),
                    },
                }
            };
            (name, provider, status)
        }
    });
    futures::future::join_all(probes).await
}

fn format_live_models_summary(models: &[String], configured_model: &str) -> String {
    let configured_available = models.iter().any(|id| id == configured_model);
    let missing_note = if configured_available {
        String::new()
    } else {
        format!("  [configured `{configured_model}` not listed]")
    };
    if models.is_empty() {
        return format!("(none){missing_note}");
    }
    const MAX_PREVIEW: usize = 5;
    let preview: Vec<String> = models
        .iter()
        .take(MAX_PREVIEW)
        .map(|id| {
            if id == configured_model {
                format!("{id}*")
            } else {
                id.clone()
            }
        })
        .collect();
    if models.len() > MAX_PREVIEW {
        format!(
            "{} (+{} more; {} total){missing_note}",
            preview.join(", "),
            models.len() - MAX_PREVIEW,
            models.len()
        )
    } else {
        format!("{}{missing_note}", preview.join(", "))
    }
}

async fn run_providers(ctx: &Ctx, with_models: bool) -> Result<u8> {
    let verbose = ctx.g.verbose;
    let explicit_target = matches!(ctx.g.provider.as_deref(), Some(name) if name != "auto");
    let selected = ctx.cfg.select_providers(ctx.g.provider.as_deref())?;
    let live_results: std::collections::BTreeMap<String, ProviderModelsStatus> = if with_models {
        probe_provider_models(ctx, selected.clone(), explicit_target)
            .await
            .into_iter()
            .map(|(name, _, status)| (name, status))
            .collect()
    } else {
        std::collections::BTreeMap::new()
    };
    let mut ok_count = 0usize;
    let mut error_count = 0usize;
    for status in live_results.values() {
        match status {
            ProviderModelsStatus::Ok { .. } => ok_count += 1,
            ProviderModelsStatus::Error { .. } => error_count += 1,
            ProviderModelsStatus::Unready { .. } => {}
        }
    }
    let overall_ok = if with_models {
        ok_count > 0 && error_count == 0
    } else {
        true
    };

    let rows: Vec<Value> = selected
        .iter()
        .map(|(name, p)| {
            let profile_params: std::collections::BTreeMap<_, _> = p
                .profiles
                .iter()
                .map(|(k, v)| (k.clone(), config::redact_toml_map(v)))
                .collect();
            let mut row = json!({
                "name": name,
                "base_url": config::redact_url(&p.base_url),
                "model": p.model,
                "diffusion": p.diffusion,
                "api_key_env": p.api_key_env,
                "api_key_source": p.api_key_source(),
                "profiles": p.profiles.keys().collect::<Vec<_>>(),
                "ready": ctx.cfg.is_provider_ready(name),
                "price_in_per_mtok": p.price_in_per_mtok,
                "price_out_per_mtok": p.price_out_per_mtok,
                "request_usage_cost": p.request_usage_cost,
                "timeout_secs": p.timeout_secs,
                "auth_header": p.auth_header,
                "auth_prefix": p.auth_prefix,
                "headers": config::redact_headers_map(&p.headers),
                "extra": config::redact_toml_map(&p.extra),
                "profile_params": profile_params,
            });
            if let Some(live) = live_results.get(name) {
                match live {
                    ProviderModelsStatus::Ok { models, latency_ms } => {
                        let available = models.iter().any(|id| id == &p.model);
                        row["models_status"] = json!("ok");
                        row["models_latency_ms"] = json!(latency_ms);
                        row["configured_model_available"] = json!(available);
                        row["live_models"] = json!(models);
                    }
                    ProviderModelsStatus::Unready { status, detail } => {
                        row["models_status"] = json!(status);
                        row["configured_model_available"] = json!(false);
                        row["live_models"] = json!([]);
                        row["models_detail"] = json!(detail);
                    }
                    ProviderModelsStatus::Error { detail, info } => {
                        row["models_status"] = json!("error");
                        row["configured_model_available"] = json!(false);
                        row["live_models"] = json!([]);
                        row["models_error"] = json!(detail);
                        row["models_detail"] = json!(detail);
                        attach_error_info_fields(&mut row, info);
                    }
                }
            }
            row
        })
        .collect();
    if ctx.g.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "ok": overall_ok,
                "default": ctx.cfg.default,
                "fallback": ctx.cfg.fallback,
                "providers": rows
            }))?
        );
    } else {
        println!(
            "default: {}   fallback: {}",
            ctx.cfg.default,
            ctx.cfg.fallback.join(" → ")
        );
        let entries: Vec<(&String, &config::Provider, String)> = selected
            .iter()
            .map(|(name, p)| {
                let status = if ctx.cfg.is_provider_ready(name) {
                    match p.api_key_source() {
                        Some(KeySource::Store) => "ready (keys)".to_string(),
                        _ => "ready".to_string(),
                    }
                } else if name == "local" && !ctx.cfg.is_local_configured() {
                    "not configured".to_string()
                } else if let Some(var) = p.api_key_env.as_deref().filter(|s| !s.is_empty()) {
                    format!("no ${var}")
                } else {
                    "no key".to_string()
                };
                (name, p, status)
            })
            .collect();
        let status_width = entries
            .iter()
            .map(|(_, _, status)| status.len())
            .max()
            .unwrap_or(14)
            .max(14);
        for (name, p, status) in entries {
            let mut meta = vec![format_provider_pricing(p)];
            if p.request_usage_cost {
                meta.push("usage-cost".to_string());
            }
            if let Some(secs) = p.timeout_secs {
                meta.push(format!("timeout {secs}s"));
            }
            println!(
                "{:<12} {:<status_width$} {:<10} {}  ({})  {}",
                name,
                status,
                if p.diffusion { "diffusion" } else { "autoreg" },
                p.model,
                config::redact_url(&p.base_url),
                meta.join("  "),
            );
            if !p.profiles.is_empty() {
                let profiles: Vec<&str> = p.profiles.keys().map(String::as_str).collect();
                println!("{:<12} profiles: {}", "", profiles.join(", "));
            }
            if verbose {
                if let Some(ref auth_header) = p.auth_header {
                    match p.auth_prefix.as_deref() {
                        Some(prefix) => {
                            println!("{:<12} auth_header: {auth_header} (prefix: {prefix:?})", "")
                        }
                        None => println!("{:<12} auth_header: {auth_header}", ""),
                    }
                } else if let Some(ref prefix) = p.auth_prefix {
                    println!("{:<12} auth_prefix: {prefix:?}", "");
                }
                if !p.headers.is_empty() {
                    let redacted_headers = config::redact_headers_map(&p.headers);
                    println!(
                        "{:<12} headers: {}",
                        "",
                        format_string_map(&redacted_headers)
                    );
                }
                if !p.extra.is_empty() {
                    let redacted_extra = config::redact_toml_map(&p.extra);
                    println!("{:<12} extra: {}", "", format_toml_map(&redacted_extra));
                }
                for (prof_name, fields) in &p.profiles {
                    if !fields.is_empty() {
                        let redacted_fields = config::redact_toml_map(fields);
                        println!(
                            "{:<12} profile {prof_name}: {}",
                            "",
                            format_toml_map(&redacted_fields)
                        );
                    }
                }
            }
            if let Some(live) = live_results.get(name) {
                match live {
                    ProviderModelsStatus::Ok { models, .. } => {
                        println!(
                            "{:<12} models: {}",
                            "",
                            format_live_models_summary(models, &p.model)
                        );
                    }
                    ProviderModelsStatus::Error { detail, .. } => {
                        println!("{:<12} models: error ({detail})", "");
                    }
                    ProviderModelsStatus::Unready { .. } => {}
                }
            }
        }
    }
    Ok(if !with_models || overall_ok {
        exit::OK
    } else if ok_count > 0 {
        exit::PARTIAL
    } else {
        exit::ERROR
    })
}

async fn run_models(ctx: &Ctx, queries: &[String]) -> Result<u8> {
    let resolved = ctx
        .cfg
        .resolve_model_target(ctx.g.provider.as_deref(), ctx.g.model.as_deref());
    let explicit_target = matches!(resolved.provider, Some(name) if name != "auto");
    let mut targets = ctx.cfg.select_providers(resolved.provider)?;
    for (_, p) in &mut targets {
        p.apply_model_override(resolved.model);
    }

    let results = probe_provider_models(ctx, targets, explicit_target).await;
    let mut rows = Vec::with_capacity(results.len());
    let mut ok_count = 0usize;
    let mut error_count = 0usize;

    for (name, provider, status) in results {
        let redacted_url = config::redact_url(&provider.base_url);
        let mut row = json!({
            "name": name,
            "base_url": redacted_url,
            "configured_model": provider.model,
        });
        match status {
            ProviderModelsStatus::Ok { models, latency_ms } => {
                ok_count += 1;
                let configured_available = models.iter().any(|id| id == &provider.model);
                let filtered: Vec<String> = models
                    .into_iter()
                    .filter(|id| matches_model_queries(id, queries))
                    .collect();
                row["status"] = json!("ok");
                row["latency_ms"] = json!(latency_ms);
                row["configured_model_available"] = json!(configured_available);
                row["models"] = json!(filtered);

                if !ctx.g.json {
                    let cfg_note = if configured_available {
                        String::new()
                    } else {
                        format!("  [configured `{}` not listed]", provider.model)
                    };
                    println!(
                        "{name} ({redacted_url})  {} model(s)  {latency_ms}ms{cfg_note}",
                        filtered.len()
                    );
                    if filtered.is_empty() {
                        if queries.is_empty() {
                            println!("  (no models returned)");
                        } else {
                            println!("  (no models matched query)");
                        }
                    } else {
                        for id in &filtered {
                            if id == &provider.model {
                                println!("  {id}  (configured)");
                            } else {
                                println!("  {id}");
                            }
                        }
                    }
                }
            }
            ProviderModelsStatus::Unready { status, detail } => {
                row["status"] = json!(status);
                row["configured_model_available"] = json!(false);
                row["models"] = json!([]);
                row["detail"] = json!(detail);
                if !ctx.g.json {
                    println!("{name} ({status}): {detail}");
                }
            }
            ProviderModelsStatus::Error { detail, info } => {
                error_count += 1;
                row["status"] = json!("error");
                row["configured_model_available"] = json!(false);
                row["models"] = json!([]);
                row["error"] = json!(detail);
                row["detail"] = json!(detail);
                attach_error_info_fields(&mut row, &info);
                if !ctx.g.json {
                    println!("{name} (error): {detail}");
                }
            }
        }
        rows.push(row);
    }

    let overall_ok = ok_count > 0 && error_count == 0;
    if ctx.g.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "ok": overall_ok,
                "queries": queries,
                "providers": rows,
            }))?
        );
    } else if ok_count == 0 && error_count == 0 {
        print_no_provider_hints();
    }

    Ok(if overall_ok {
        exit::OK
    } else if ok_count > 0 {
        exit::PARTIAL
    } else {
        exit::ERROR
    })
}

fn format_provider_pricing(p: &config::Provider) -> String {
    match (p.price_in_per_mtok, p.price_out_per_mtok) {
        (Some(pin), Some(pout)) => format!("${pin:.2}/${pout:.2}"),
        (Some(pin), None) => format!("${pin:.2}/?"),
        (None, Some(pout)) => format!("?/${pout:.2}"),
        (None, None) => "unpriced".to_string(),
    }
}

fn format_toml_map(map: &std::collections::BTreeMap<String, Value>) -> String {
    map.iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn format_string_map(map: &std::collections::BTreeMap<String, String>) -> String {
    map.iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

#[allow(clippy::too_many_arguments)]
async fn run_undo(
    force: bool,
    list: bool,
    snapshot_id: Option<&str>,
    diff: bool,
    dry_run: bool,
    json_out: bool,
    color_choice: ColorChoice,
    concurrency: usize,
) -> Result<u8> {
    let undo_dir = config::default_undo_dir()
        .context("cannot resolve undo state directory (set XDG_STATE_HOME or HOME)")?;
    let cwd = std::env::current_dir().context("cannot determine current working directory")?;
    let workspace_root = undo::resolve_workspace_root(&cwd);

    if list {
        let listed = undo::list_snapshots(&undo_dir, &workspace_root).await?;
        if json_out {
            println!("{}", serde_json::to_string_pretty(&listed)?);
        } else if listed.snapshots.is_empty() {
            if undo::is_git_workspace(&workspace_root) {
                println!("no undo snapshots found for workspace {}", listed.workspace);
            } else {
                println!(
                    "no undo snapshots found for workspace {} (outside a git repository, undo snapshots are scoped to the exact working directory where the write ran)",
                    listed.workspace
                );
            }
        } else {
            for snap in &listed.snapshots {
                println!(
                    "{}  {}  {}  {} file(s)",
                    snap.timestamp,
                    snap.id,
                    snap.command,
                    snap.files.len()
                );
                for path in &snap.files {
                    println!("  {path}");
                }
            }
        }
        return Ok(exit::OK);
    }

    let preview = dry_run || diff;
    let report = undo::restore_snapshot(
        &undo_dir,
        &workspace_root,
        snapshot_id,
        force,
        preview,
        preview,
        concurrency,
    )
    .await?;

    if json_out {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else if preview {
        let color = should_color(
            color_choice,
            std::io::stdout().is_terminal(),
            no_color_env(),
        );
        if dry_run {
            if !report.restored.is_empty() || report.removed.is_empty() {
                println!(
                    "dry-run: would restore {} file(s) from {} snapshot {}:",
                    report.restored.len(),
                    report.command,
                    report.snapshot_id
                );
                for path in &report.restored {
                    println!("  {path}");
                }
            }
            if !report.removed.is_empty() {
                println!(
                    "dry-run: would remove {} file(s) from {} snapshot {}:",
                    report.removed.len(),
                    report.command,
                    report.snapshot_id
                );
                for path in &report.removed {
                    println!("  {path}");
                }
            }
        }
        if let Some(diffs) = &report.diffs {
            for entry in diffs {
                if entry.diff.is_empty() {
                    continue;
                }
                if color {
                    print!("{}", tasks::colorize_diff(&entry.diff));
                } else {
                    print!("{}", entry.diff);
                }
            }
        }
    } else {
        let prefix = if report.dry_run {
            "dry-run: would "
        } else {
            ""
        };
        if !report.restored.is_empty() || report.removed.is_empty() {
            let verb = if report.dry_run {
                "restore"
            } else {
                "restored"
            };
            println!(
                "{prefix}{verb} {} file(s) from {} snapshot {}:",
                report.restored.len(),
                report.command,
                report.snapshot_id
            );
            for path in &report.restored {
                println!("  {path}");
            }
        }
        if !report.removed.is_empty() {
            let verb = if report.dry_run { "remove" } else { "removed" };
            println!(
                "{prefix}{verb} {} file(s) from {} snapshot {}:",
                report.removed.len(),
                report.command,
                report.snapshot_id
            );
            for path in &report.removed {
                println!("  {path}");
            }
        }
    }
    Ok(exit::OK)
}

fn file_run_options(
    ctx: &Ctx,
    command_kind: &str,
    record_undo: bool,
    verify: &VerifyOptions,
    context: Vec<(String, String)>,
    max_tokens: Option<u32>,
    tpl: Option<&config::TemplateConfig>,
) -> RunOptions {
    RunOptions {
        dry_run: ctx.g.dry_run,
        concurrency: ctx.concurrency(),
        context,
        instructions: ctx.cfg.instructions.clone(),
        temperature: ctx
            .g
            .temperature
            .or_else(|| tpl.and_then(|t| t.temperature)),
        max_tokens,
        skip_safety_guards: false,
        undo_command: record_undo.then(|| command_kind.to_string()),
        shutdown: Some(ctx.shutdown.clone()),
        ..Default::default()
    }
    .with_overrides(&ExecOverrides::default(), Some(verify))
}

async fn run_file_jobs(
    ctx: &Ctx,
    command_kind: &str,
    jobs: Vec<FileJob>,
    apply: ApplyArgs,
    context: Vec<(String, String)>,
    max_tokens: Option<u32>,
    tpl: Option<&config::TemplateConfig>,
) -> Result<u8> {
    apply.validate_commit_message()?;
    let confirm = apply.confirm;
    let require_clean_git = apply.require_clean_git || ctx.cfg.require_clean_git;
    let auto_commit = apply.effective_auto_commit(ctx.cfg.auto_commit);
    let commit_message = apply.commit_message.clone();
    let commit_detail = jobs.first().and_then(|j| match &j.task {
        FileTask::Edit { instruction, .. } => Some(instruction.clone()),
        FileTask::Fill { hint, .. } => hint.clone(),
    });
    let record_undo = !apply.no_undo && ctx.cfg.undo;
    let verify = apply.into_verify_options();
    let write = verify.effective_write();
    if (write || confirm) && !ctx.g.dry_run && require_clean_git {
        let targets: Vec<PathBuf> = jobs.iter().map(|j| j.path.clone()).collect();
        undo::check_clean_git(&targets).await?;
    }
    let client = ctx.client_with_overrides(
        LogSource::Cli,
        tpl.and_then(|t| t.provider.as_deref()),
        tpl.and_then(|t| t.model.as_deref()),
        tpl.and_then(|t| t.profile.as_deref()),
    )?;
    let base_opts = RunOptions {
        dry_run: ctx.g.dry_run,
        concurrency: ctx.concurrency(),
        context,
        instructions: ctx.cfg.instructions.clone(),
        temperature: ctx
            .g
            .temperature
            .or_else(|| tpl.and_then(|t| t.temperature)),
        max_tokens,
        skip_safety_guards: false,
        auto_commit,
        commit_message,
        commit_command: Some(command_kind.to_string()),
        commit_detail,
        undo_command: record_undo.then(|| command_kind.to_string()),
        shutdown: Some(ctx.shutdown.clone()),
        ..Default::default()
    };
    let mut progress = TtyProgress::stderr(ctx);
    let report = if confirm {
        let gen_opts = RunOptions {
            write: false,
            check_duplicates: true,
            verify: None,
            ..base_opts.clone()
        };
        let mut report = ops::run_jobs_with_progress(&client, &jobs, &gen_opts, |event| {
            progress.update(&event);
        })
        .await;
        progress.finish();
        if !report.dry_run && ctx.shutdown.borrow().is_none() {
            let color = should_color(ctx.g.color, std::io::stderr().is_terminal(), no_color_env());
            let selected = {
                let readonly: Vec<(&Path, &FileReport)> = jobs
                    .iter()
                    .map(|j| j.path.as_path())
                    .zip(report.files.iter())
                    .collect();
                let mut stdin = tokio::io::BufReader::new(tokio::io::stdin());
                let mut stderr = std::io::stderr();
                let mut shutdown = Some(ctx.shutdown.clone());
                confirm_file_changes(&readonly, color, &mut stdin, &mut stderr, &mut shutdown).await
            };
            let repair_shutdown = ctx.shutdown.clone();
            let commit_opts = base_opts.with_overrides(&ExecOverrides::default(), Some(&verify));
            let post = ops::commit_selected_jobs_with_retries(
                &client,
                &jobs,
                &mut report.files,
                &selected,
                &commit_opts,
                &mut report.usage,
                // Repair rounds ask again for each repaired file.
                |entries| confirm_repair_prompt(entries, color, repair_shutdown.clone()),
            )
            .await;
            report.verify = post.verify;
            report.undo_saved = post.undo_saved;
            report.commit = post.commit;
            report.error = post.commit_error;
            report.ok = ctx.shutdown.borrow().is_none()
                && report.files.iter().all(|f| f.ok)
                && report.verify.as_ref().is_none_or(|v| v.passed)
                && report.error.is_none();
        }
        report
    } else {
        let opts = base_opts.with_overrides(&ExecOverrides::default(), Some(&verify));
        let report = ops::run_jobs_with_progress(&client, &jobs, &opts, |event| {
            progress.update(&event);
        })
        .await;
        progress.finish();
        report
    };
    let mode = if write || confirm {
        OutputMode::Write
    } else {
        OutputMode::Diff
    };
    Ok(print_report(ctx, &report, mode))
}

fn is_budget_error(err: Option<&str>) -> bool {
    err.is_some_and(|e| e.contains("spend limit exceeded") || e.contains("spend limit reached"))
}

#[allow(clippy::too_many_arguments)]
async fn run_fill_watch(
    ctx: &Ctx,
    mut state: WatchState,
    interval: Duration,
    task: FileTask,
    apply: ApplyArgs,
    context: Vec<(String, String)>,
    max_tokens: Option<u32>,
    tpl: Option<&config::TemplateConfig>,
) -> Result<u8> {
    let require_clean_git = apply.require_clean_git || ctx.cfg.require_clean_git;
    apply.validate_commit_message()?;
    let auto_commit = apply.effective_auto_commit(ctx.cfg.auto_commit);
    let commit_message = apply.commit_message.clone();
    let commit_detail = match &task {
        FileTask::Edit { instruction, .. } => Some(instruction.clone()),
        FileTask::Fill { hint, .. } => hint.clone(),
    };
    let record_undo = !apply.no_undo && ctx.cfg.undo;
    let verify = apply.into_verify_options();
    let write = verify.effective_write();
    let mode = if write {
        OutputMode::Write
    } else {
        OutputMode::Diff
    };
    let client = ctx.client_with_overrides(
        LogSource::Cli,
        tpl.and_then(|t| t.provider.as_deref()),
        tpl.and_then(|t| t.model.as_deref()),
        tpl.and_then(|t| t.profile.as_deref()),
    )?;
    let mut opts = file_run_options(ctx, "fill", record_undo, &verify, context, max_tokens, tpl);
    opts.auto_commit = auto_commit;
    opts.commit_message = commit_message;
    opts.commit_command = Some("fill".to_string());
    opts.commit_detail = commit_detail;
    let mut stop_rx = ctx.shutdown.clone();
    ctx.stats(&format!(
        "watching {} file(s) every {}ms (Ctrl+C to stop)",
        state.tracked_count(),
        interval.as_millis()
    ));
    let (mut cycles, mut budget_stopped, mut any_ok) = (0usize, false, false);
    while stop_rx.borrow().is_none() {
        tokio::select! {
            biased;
            _ = stop_rx.changed() => break,
            _ = tokio::time::sleep(interval) => {}
        }
        if stop_rx.borrow().is_some() {
            break;
        }
        let mut poll_task = tokio::task::spawn_blocking(move || {
            let triggered = state.poll();
            (state, triggered)
        });
        let triggered = tokio::select! {
            biased;
            _ = stop_rx.changed() => {
                poll_task.abort();
                break;
            }
            res = &mut poll_task => match res {
                Ok((next_state, triggered)) => {
                    state = next_state;
                    triggered
                }
                Err(err) if err.is_panic() => std::panic::resume_unwind(err.into_panic()),
                Err(_) => break,
            },
        };
        if triggered.is_empty() {
            continue;
        }
        if let Err(err) = client.ledger.check() {
            if ctx.g.json {
                let envelope = ErrorInfo::from_provider(&err).to_error_envelope(&err.to_string());
                println!("{envelope}");
                let _ = std::io::stdout().flush();
            } else {
                eprintln!("mercury: error: {err}");
            }
            budget_stopped = true;
            break;
        }
        if write && !ctx.g.dry_run && require_clean_git {
            let targets: Vec<PathBuf> = triggered.iter().map(|t| t.path.clone()).collect();
            if let Err(err) = undo::check_clean_git(&targets).await {
                let err_msg = err.to_string();
                let err_info = mercury::ErrorInfo::from_anyhow(&err);
                let report = RunReport {
                    ok: false,
                    dry_run: false,
                    files: triggered
                        .iter()
                        .map(|t| FileReport::failed(&t.path, &err_msg, Some(err_info.clone())))
                        .collect(),
                    verify: None,
                    commit: None,
                    error: None,
                    usage: mercury::provider::Usage::default(),
                    wall_ms: 0,
                    undo_saved: false,
                };
                state.record_report(&triggered, &report);
                cycles += 1;
                print_report_with_json_mode(ctx, &report, mode, true);
                let _ = std::io::stdout().flush();
                let _ = std::io::stderr().flush();
                continue;
            }
        }
        let jobs: Vec<FileJob> = triggered
            .iter()
            .map(|t| FileJob {
                path: t.path.clone(),
                task: task.clone(),
            })
            .collect();
        let report = ops::run_jobs(&client, &jobs, &opts).await;
        if report.files.iter().any(|f| f.ok) {
            any_ok = true;
        }
        state.record_report(&triggered, &report);
        cycles += 1;
        print_report_with_json_mode(ctx, &report, mode, true);
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
        if client.ledger.check().is_err()
            || report
                .files
                .iter()
                .any(|f| is_budget_error(f.error.as_deref()))
        {
            budget_stopped = true;
            break;
        }
    }
    let reason = if budget_stopped {
        "spend limit reached"
    } else {
        "stopped"
    };
    ctx.stats(&format!(
        "watch {reason}: {cycles} cycle(s) · spent ${:.4}",
        client.ledger.spent()
    ));
    if budget_stopped {
        Ok(if any_ok { exit::PARTIAL } else { exit::ERROR })
    } else {
        Ok(exit::OK)
    }
}

async fn run_stdin_file_job(
    ctx: &Ctx,
    job: FileJob,
    original: String,
    context: Vec<(String, String)>,
    max_tokens: Option<u32>,
    tpl: Option<&config::TemplateConfig>,
) -> Result<u8> {
    let client = ctx.client_with_overrides(
        LogSource::Cli,
        tpl.and_then(|t| t.provider.as_deref()),
        tpl.and_then(|t| t.model.as_deref()),
        tpl.and_then(|t| t.profile.as_deref()),
    )?;
    let opts = RunOptions {
        dry_run: ctx.g.dry_run,
        concurrency: ctx.concurrency(),
        context,
        instructions: ctx.cfg.instructions.clone(),
        temperature: ctx
            .g
            .temperature
            .or_else(|| tpl.and_then(|t| t.temperature)),
        max_tokens,
        skip_safety_guards: false,
        shutdown: Some(ctx.shutdown.clone()),
        ..Default::default()
    };
    let report = ops::run_in_memory_job(&client, &job, original, &opts).await;
    Ok(print_report(ctx, &report, OutputMode::StdinFilter))
}

#[derive(Serialize)]
struct TemplateEntryJson<'a> {
    name: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    source: Option<config::ConfigSource>,
    variables: Vec<String>,
    #[serde(flatten)]
    template: &'a config::TemplateConfig,
}

fn run_templates(ctx: &Ctx, action: Option<TemplatesCommand>) -> Result<u8> {
    match action {
        None => {
            if ctx.g.json {
                let rows: Vec<TemplateEntryJson<'_>> = ctx
                    .cfg
                    .templates
                    .iter()
                    .map(|(name, tpl)| TemplateEntryJson {
                        name,
                        source: ctx.cfg.template_source(name),
                        variables: templates::template_variables(tpl),
                        template: tpl,
                    })
                    .collect();
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "templates": rows,
                    }))?
                );
            } else if ctx.cfg.templates.is_empty() {
                println!("no templates configured (define [templates.<name>] in .mercury.toml or ~/.config/mercury/config.toml)");
            } else {
                let name_width = ctx
                    .cfg
                    .templates
                    .keys()
                    .map(String::len)
                    .max()
                    .unwrap_or(10)
                    .max(10);
                for (name, tpl) in &ctx.cfg.templates {
                    let src = ctx
                        .cfg
                        .template_source(name)
                        .map(|s| format!("[{s}]"))
                        .unwrap_or_default();
                    let vars = templates::template_variables(tpl);
                    let mut parts = Vec::new();
                    if let Some(desc) = tpl.description.as_deref().filter(|s| !s.trim().is_empty())
                    {
                        parts.push(desc.to_string());
                    }
                    if !vars.is_empty() {
                        parts.push(format!("vars: {}", vars.join(", ")));
                    }
                    if let Some(p) = &tpl.provider {
                        parts.push(format!("provider: {p}"));
                    }
                    if let Some(m) = &tpl.model {
                        parts.push(format!("model: {m}"));
                    }
                    if let Some(pr) = &tpl.profile {
                        parts.push(format!("profile: {pr}"));
                    }
                    if tpl.schema.is_some() {
                        parts.push("schema".to_string());
                    } else if tpl.code == Some(true) {
                        parts.push("code".to_string());
                    }
                    let summary = parts.join(" · ");
                    if summary.is_empty() {
                        println!("{name:<name_width$}  {src}");
                    } else {
                        println!("{name:<name_width$}  {src:<10}  {summary}");
                    }
                }
            }
            Ok(exit::OK)
        }
        Some(TemplatesCommand::Show { name }) => {
            let tpl = ctx.cfg.get_template(&name)?;
            let source = ctx.cfg.template_source(&name);
            let vars = templates::template_variables(tpl);
            if ctx.g.json {
                let entry = TemplateEntryJson {
                    name: &name,
                    source,
                    variables: vars,
                    template: tpl,
                };
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "template": entry,
                    }))?
                );
            } else {
                println!("name:            {name}");
                if let Some(src) = source {
                    println!("source:          {src}");
                }
                if let Some(desc) = &tpl.description {
                    println!("description:     {desc}");
                }
                if !vars.is_empty() {
                    println!("variables:       {}", vars.join(", "));
                }
                if !tpl.defaults.is_empty() {
                    let defs = tpl
                        .defaults
                        .iter()
                        .map(|(k, v)| format!("{k}={v}"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    println!("defaults:        {defs}");
                }
                if let Some(v) = &tpl.provider {
                    println!("provider:        {v}");
                }
                if let Some(v) = &tpl.model {
                    println!("model:           {v}");
                }
                if let Some(v) = &tpl.profile {
                    println!("profile:         {v}");
                }
                if let Some(v) = tpl.temperature {
                    println!("temperature:     {v}");
                }
                if let Some(v) = tpl.max_tokens {
                    println!("max_tokens:      {v}");
                }
                if let Some(v) = tpl.code {
                    println!("code:            {v}");
                }
                if let Some(v) = &tpl.schema {
                    println!("schema:          {v}");
                }
                if let Some(v) = tpl.no_instructions {
                    println!("no_instructions: {v}");
                }
                for (label, text) in [
                    ("system", &tpl.system),
                    ("prompt", &tpl.prompt),
                    ("instruction", &tpl.instruction),
                    ("hint", &tpl.hint),
                ] {
                    if let Some(body) = text {
                        println!("\n{label}:");
                        for line in body.lines() {
                            println!("  {line}");
                        }
                    }
                }
            }
            Ok(exit::OK)
        }
    }
}

#[derive(Serialize)]
struct ConfigPathJson<'a> {
    ok: bool,
    #[serde(flatten)]
    paths: &'a config::ConfigPathsReport,
}

#[derive(Serialize)]
struct ConfigShowJson<'a> {
    ok: bool,
    #[serde(flatten)]
    report: &'a config::ConfigReport,
}

#[derive(Serialize)]
struct ConfigGetJson<'a> {
    ok: bool,
    #[serde(flatten)]
    result: &'a config::ConfigGetResult,
}

#[derive(Serialize)]
struct ConfigSetJson {
    ok: bool,
    key: String,
    value: Value,
    path: String,
    changed: bool,
}

#[derive(Serialize)]
struct ConfigUnsetJson {
    ok: bool,
    key: String,
    path: String,
    changed: bool,
}

fn format_path_status(entry: &config::ConfigPathEntry) -> &'static str {
    if entry.active {
        "active"
    } else if entry.exists {
        "exists (ignored)"
    } else if entry.path.is_some() {
        "missing"
    } else {
        "unavailable"
    }
}

fn run_config_path(explicit: Option<&std::path::Path>, json_out: bool) -> Result<u8> {
    let cwd = std::env::current_dir().ok();
    let paths = config::resolve_paths(explicit, cwd.as_deref());
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&ConfigPathJson {
                ok: true,
                paths: &paths,
            })?
        );
    } else {
        if let Some(ref e) = paths.explicit {
            println!(
                "explicit: {}  ({})",
                e.path.as_deref().unwrap_or("(none)"),
                format_path_status(e)
            );
        }
        println!(
            "global:   {}  ({})",
            paths.global.path.as_deref().unwrap_or("(unavailable)"),
            format_path_status(&paths.global)
        );
        println!(
            "project:  {}  ({})",
            paths.project.path.as_deref().unwrap_or("(unavailable)"),
            format_path_status(&paths.project)
        );
    }
    Ok(exit::OK)
}

fn run_config_show(ctx: &Ctx) -> Result<u8> {
    let cwd = std::env::current_dir().ok();
    let report = ctx.cfg.inspect(ctx.g.config.as_deref(), cwd.as_deref());
    if ctx.g.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&ConfigShowJson {
                ok: true,
                report: &report,
            })?
        );
    } else {
        let src = |k: &str| {
            report
                .setting_sources
                .get(k)
                .copied()
                .unwrap_or(config::ConfigSource::Preset)
        };
        println!(
            "sources:       {}",
            if report.sources.is_empty() {
                "(none, using built-in presets)".to_string()
            } else {
                report.sources.join(", ")
            }
        );
        println!("default:       {}  [{}]", report.default, src("default"));
        println!(
            "fallback:      {}  [{}]",
            report.fallback.join(" → "),
            src("fallback")
        );
        println!(
            "concurrency:   {}  [{}]",
            report.concurrency,
            src("concurrency")
        );
        println!(
            "max_cost_usd:  {}  [{}]",
            report
                .max_cost_usd
                .map(|c| format!("${c:.4}"))
                .unwrap_or_else(|| "none".to_string()),
            src("max_cost_usd")
        );
        println!(
            "require_clean_git: {}  [{}]",
            report.require_clean_git,
            src("require_clean_git")
        );
        println!(
            "auto_commit:   {}  [{}]",
            report.auto_commit,
            src("auto_commit")
        );
        println!("undo:          {}  [{}]", report.undo, src("undo"));
        println!("history:       {}  [{}]", report.history, src("history"));
        let log_src = |k: &str| {
            report
                .logging
                .field_sources
                .get(k)
                .copied()
                .unwrap_or(config::ConfigSource::Preset)
        };
        println!("\nlogging:");
        println!(
            "  enabled:     {}  [{}]",
            report.logging.enabled,
            log_src("enabled")
        );
        println!(
            "  path:        {}  [{}]",
            report.logging.path.as_deref().unwrap_or("(unavailable)"),
            log_src("path")
        );
        println!(
            "  content:     {}  [{}]",
            report.logging.content,
            log_src("content")
        );
        println!(
            "  max_chars:   {}  [{}]",
            report.logging.max_chars,
            log_src("max_chars")
        );
        let cache_src = |k: &str| {
            report
                .cache
                .field_sources
                .get(k)
                .copied()
                .unwrap_or(config::ConfigSource::Preset)
        };
        println!("\ncache:");
        println!(
            "  enabled:     {}  [{}]",
            report.cache.enabled,
            cache_src("enabled")
        );
        println!(
            "  dir:         {}  [{}]",
            report.cache.dir.as_deref().unwrap_or("(unavailable)"),
            cache_src("dir")
        );
        println!(
            "  ttl_secs:    {}  [{}]",
            report.cache.ttl_secs,
            cache_src("ttl_secs")
        );
        if report.instructions.configured {
            let source_tag = report
                .instructions
                .source
                .map(|s| format!("  [{s}]"))
                .unwrap_or_default();
            println!(
                "\ninstructions:{}  ({} chars)",
                source_tag, report.instructions.char_count
            );
            if let Some(file) = &report.instructions.file {
                println!("  file:        {file}");
            }
            if ctx.g.verbose {
                if let Some(text) = &report.instructions.text {
                    println!("  text:");
                    for line in text.lines() {
                        println!("    {line}");
                    }
                }
            } else if let Some(preview) = &report.instructions.preview {
                println!("  preview:     {preview}");
            }
        } else {
            println!("\ninstructions:  none");
        }
        if report.aliases.is_empty() {
            println!("\naliases:       none");
        } else {
            println!("\naliases:");
            for (name, alias) in &report.aliases {
                println!("  {:<12} {}  [{}]", name, alias.target, alias.source);
            }
        }
        println!("\nproviders:");
        for p in report.providers.values() {
            let status = if p.ready {
                "ready"
            } else if p.name == "local" && !report.local_configured {
                "not configured"
            } else {
                "no key"
            };
            println!(
                "  {:<12} {:<14} {:<10} {}  ({})  [{}]",
                p.name,
                status,
                if p.diffusion { "diffusion" } else { "autoreg" },
                p.model,
                p.base_url,
                p.source,
            );
            let mut details = Vec::new();
            match &p.api_key_env {
                Some(env_name) => {
                    let state = match p.api_key_source {
                        Some(KeySource::Env) => "set",
                        Some(KeySource::Store) => "set via keys.json",
                        None => "unset",
                    };
                    details.push(format!("auth: ${env_name} ({state})"));
                }
                None => details.push("auth: none".to_string()),
            }
            if let Some(ref auth_header) = p.auth_header {
                details.push(format!("auth_header: {auth_header}"));
            }
            if let Some(ref auth_prefix) = p.auth_prefix {
                details.push(format!("auth_prefix: {auth_prefix:?}"));
            }
            if let Some(t) = p.timeout_secs {
                details.push(format!("timeout: {t}s"));
            }
            if p.price_in_per_mtok.is_some() || p.price_out_per_mtok.is_some() {
                details.push(format!(
                    "price: ${:.2}/${:.2} per Mtok",
                    p.price_in_per_mtok.unwrap_or(0.0),
                    p.price_out_per_mtok.unwrap_or(0.0)
                ));
            }
            if p.request_usage_cost {
                details.push("usage_cost: true".to_string());
            }
            println!("    {}", details.join("   "));
            if !p.headers.is_empty() {
                println!("    headers: {}", serde_json::to_string(&p.headers)?);
            }
            if !p.extra.is_empty() {
                println!("    extra: {}", serde_json::to_string(&p.extra)?);
            }
            if !p.profiles.is_empty() {
                let profiles: Vec<String> = p
                    .profiles
                    .iter()
                    .map(|(k, v)| format!("{k}={}", serde_json::to_string(v).unwrap_or_default()))
                    .collect();
                println!("    profiles: {}", profiles.join(", "));
            }
        }
    }
    Ok(exit::OK)
}

fn run_config_get(ctx: &Ctx, raw_key: &str) -> Result<u8> {
    let key = config::ConfigKey::parse(raw_key)?;
    let cwd = std::env::current_dir().ok();
    let result = ctx
        .cfg
        .get_setting(&key, ctx.g.config.as_deref(), cwd.as_deref())?;
    if ctx.g.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&ConfigGetJson {
                ok: true,
                result: &result,
            })?
        );
    } else if let Some(source) = result.source {
        println!("{}  [{source}]", result.display_value());
    } else {
        println!("{}", result.display_value());
    }
    Ok(exit::OK)
}

async fn run_config_set(
    raw_key: &str,
    raw_values: &[String],
    global: bool,
    project: bool,
    explicit: Option<&Path>,
    json_out: bool,
) -> Result<u8> {
    let key = config::ConfigKey::parse(raw_key)?;
    let value = config::ConfigValue::parse_for_key(&key, raw_values)?;
    let cwd = std::env::current_dir().ok();
    let target = config::resolve_edit_target(explicit, global, project, cwd.as_deref())?;
    let existing = match tokio::fs::read_to_string(&target).await {
        Ok(content) => content,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => {
            return Err(e).with_context(|| format!("reading config file {}", target.display()));
        }
    };
    let rendered = config::apply_config_set(&existing, &key, &value)?;
    let changed = rendered != existing || !target.exists();
    if changed {
        ops::write_atomic(&target, &rendered).await?;
    }
    let path_str = target.display().to_string();
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&ConfigSetJson {
                ok: true,
                key: key.canonical(),
                value: value.to_redacted_json(&key),
                path: path_str,
                changed,
            })?
        );
    } else {
        println!(
            "Set {} = {} in {}",
            key.canonical(),
            value.display_redacted(&key),
            path_str
        );
    }
    Ok(exit::OK)
}

async fn run_config_unset(
    raw_key: &str,
    global: bool,
    project: bool,
    explicit: Option<&Path>,
    json_out: bool,
) -> Result<u8> {
    let key = config::ConfigKey::parse(raw_key)?;
    let cwd = std::env::current_dir().ok();
    let target = config::resolve_edit_target(explicit, global, project, cwd.as_deref())?;
    let (existing, existed) = match tokio::fs::read_to_string(&target).await {
        Ok(content) => (content, true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (String::new(), false),
        Err(e) => {
            return Err(e).with_context(|| format!("reading config file {}", target.display()));
        }
    };
    let (rendered, changed) = if existed {
        config::apply_config_unset(&existing, &key)?
    } else {
        // Still validate that the key is writable (e.g. reject nested provider tables).
        let _ = config::apply_config_unset("", &key)?;
        (String::new(), false)
    };
    if changed {
        ops::write_atomic(&target, &rendered).await?;
    }
    let path_str = target.display().to_string();
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&ConfigUnsetJson {
                ok: true,
                key: key.canonical(),
                path: path_str,
                changed,
            })?
        );
    } else if changed {
        println!("Unset {} in {}", key.canonical(), path_str);
    } else {
        println!("{} is not set in {}", key.canonical(), path_str);
    }
    Ok(exit::OK)
}

async fn doctor(ctx: &Ctx) -> Result<u8> {
    let resolved = ctx
        .cfg
        .resolve_model_target(ctx.g.provider.as_deref(), ctx.g.model.as_deref());
    let explicit_target = matches!(resolved.provider, Some(name) if name != "auto");
    let targets = ctx.cfg.select_providers(resolved.provider)?;
    // Bad --extra or --profile values fail before any probe is sent.
    let extra = parse_extra(&ctx.g.extra)?;
    let profile = config::normalize_profile(ctx.g.profile.as_deref());
    if let Some(profile) = profile {
        config::validate_profile(&targets, profile)?;
    }

    let config_files: Vec<String> = ctx
        .cfg
        .sources
        .iter()
        .map(|p| p.display().to_string())
        .collect();
    let mut rows = Vec::new();
    println_if(
        !ctx.g.json && !ctx.g.quiet,
        &format!(
            "config files: {}",
            if config_files.is_empty() {
                "(none, using built-in presets)".to_string()
            } else {
                config_files.join(", ")
            }
        ),
    );
    if !ctx.g.json && !ctx.g.quiet {
        if let Some(keys_path) = keys::default_keys_path().filter(|p| p.is_file()) {
            println!("keys file:    {}", keys_path.display());
        }
    }
    let auto = ctx.cfg.candidates(Some("auto")).ok();
    // Probe targets concurrently up to --concurrency while preserving provider order.
    let results =
        ops::run_unordered_in_order(targets, ctx.concurrency(), |(name, mut provider)| {
            let auto = &auto;
            let extra = &extra;
            let model_override = resolved.model;
            async move {
                provider.apply_model_override(model_override);
                let mut row = json!({
                    "name": name,
                    "model": provider.model,
                    "base_url": config::redact_url(&provider.base_url),
                    "diffusion": provider.diffusion
                });
                if let Some(src) = provider.api_key_source() {
                    row["api_key_source"] = json!(src);
                }
                let mut ok = false;
                if let Some((status, detail)) = ctx
                    .cfg
                    .provider_readiness_for(&name, explicit_target)
                    .unready_status(&provider)
                {
                    row["status"] = json!(status);
                    row["detail"] = json!(detail);
                } else {
                    provider.timeout_secs = provider.timeout_secs.or(Some(20));
                    // Validated above; providers that lack the profile probe without it.
                    let mut client = Client::for_probe(
                        name.clone(),
                        provider,
                        Ledger::new(None),
                        extra,
                        profile,
                    )
                    .with_shutdown(Some(ctx.shutdown.clone()));
                    client.verbose = ctx.g.verbose;
                    let opts = ChatOptions {
                        max_tokens: Some(8),
                        temperature: Some(0.0),
                        ..Default::default()
                    };
                    match client
                        .chat(&[Message::user("Reply with the single word: ok")], &opts)
                        .await
                    {
                        Ok(c) => {
                            ok = true;
                            row["status"] = json!("ok");
                            row["latency_ms"] = json!(c.latency_ms);
                            row["reply"] = json!(c.text.trim());
                        }
                        Err(e) => {
                            row["status"] = json!("error");
                            row["detail"] = json!(e.to_string());
                        }
                    }
                }
                row["in_auto"] = json!(auto
                    .as_ref()
                    .is_some_and(|a| a.iter().any(|(n, _)| n == &name)));
                (name, row, ok)
            }
        })
        .await;
    let mut any_ok = false;
    for (name, row, ok) in results {
        any_ok |= ok;
        if !ctx.g.json {
            println!(
                "{:<12} {:<14} {}{}",
                name,
                row["status"].as_str().unwrap_or(""),
                row.get("latency_ms")
                    .map(|l| format!("{l}ms  "))
                    .unwrap_or_default(),
                row.get("detail").and_then(Value::as_str).unwrap_or(""),
            );
        }
        rows.push(row);
    }
    if ctx.g.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "ok": any_ok,
                "config_files": config_files,
                "providers": rows
            }))?
        );
    } else if !any_ok && !ctx.g.quiet {
        print_no_provider_hints();
    }
    Ok(if any_ok { exit::OK } else { exit::ERROR })
}

fn print_no_provider_hints() {
    println!("\nNo provider answered. Quickest fixes:\n  mercury keys set zenmux        # hosted LLaDA 2.1 diffusion LLM\n  mercury keys set openrouter    # fast autoregressive fallback\n  export ZENMUX_API_KEY=...      # or set via environment variable\n  export OPENROUTER_API_KEY=...  # or set via environment variable\n  export MERCURY_LOCAL_URL=http://127.0.0.1:30000/v1  # your own server");
}

async fn run_bench(ctx: &Ctx, runs: u32) -> Result<u8> {
    let opts = BenchOptions {
        provider: ctx.g.provider.clone(),
        model: ctx.g.model.clone(),
        profile: ctx.g.profile.clone(),
        extra: parse_extra(&ctx.g.extra)?,
        temperature: ctx.g.temperature,
        max_cost: ctx.g.max_cost,
        runs,
        verbose: ctx.g.verbose,
        concurrency: ctx.concurrency(),
        shutdown: Some(ctx.shutdown.clone()),
    };
    let report = bench::run_bench(&ctx.cfg, &opts).await?;
    let (probed, passed, completed) = bench::summarize(&report.providers);
    if ctx.g.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", bench::format_table(&report));
        if probed == 0 {
            print_no_provider_hints();
        }
    }
    ctx.stats(&format!(
        "bench: {passed}/{probed} passed · {runs} run(s) · spent ${:.4}",
        report.spent_usd
    ));
    Ok(if report.ok {
        exit::OK
    } else if completed > 0 {
        exit::PARTIAL
    } else {
        exit::ERROR
    })
}

struct LogsRunArgs<'a> {
    action: Option<LogsAction>,
    limit: Option<usize>,
    since: Option<&'a str>,
    status: Option<LogStatus>,
    source: Option<LogSource>,
    query: Option<&'a str>,
    response: bool,
    extract: bool,
    stats: bool,
}

fn run_logs(ctx: &Ctx, args: LogsRunArgs<'_>) -> Result<u8> {
    let LogsRunArgs {
        action,
        limit,
        since,
        status,
        source,
        query,
        response,
        extract,
        stats,
    } = args;
    let path = ctx
        .cfg
        .resolve_log_path()?
        .context("cannot resolve request log path (set MERCURY_LOG_FILE or HOME)")?;

    match action {
        Some(LogsAction::Path) => {
            if ctx.g.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "path": path.display().to_string(),
                        "exists": path.is_file(),
                    }))?
                );
            } else {
                println!("{}", path.display());
            }
            return Ok(exit::OK);
        }
        Some(LogsAction::Clear) => {
            let cleared = if path.exists() {
                std::fs::remove_file(&path)
                    .with_context(|| format!("removing log file {}", path.display()))?;
                true
            } else {
                false
            };
            if ctx.g.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "path": path.display().to_string(),
                        "cleared": cleared,
                    }))?
                );
            } else if cleared {
                println!("cleared {}", path.display());
            } else {
                println!("no log file at {}", path.display());
            }
            return Ok(exit::OK);
        }
        None => {}
    }

    let since_ms = match since {
        Some(raw) => Some(logs::parse_since(raw, logs::now_epoch_ms())?),
        None => None,
    };
    let effective_limit = if stats {
        limit
    } else {
        Some(limit.unwrap_or(logs::DEFAULT_LIMIT))
    };
    let filter = LogFilter {
        provider: ctx.g.provider.as_deref(),
        model: ctx.g.model.as_deref(),
        status,
        source,
        query,
        since_ms,
        limit: effective_limit,
    };

    if stats {
        let res = logs::query_stats_with_diagnostics(&path, &filter)?;
        let report = res.data;
        let diag = logs::LogDiagnostics {
            path: &path,
            logging_enabled: ctx.logging_enabled(),
            exists: res.exists,
            total_entries: res.total_entries,
            matched_entries: report.total.calls.saturating_add(report.total.cache_hits) as usize,
            skipped_lines: res.skipped_lines,
        };
        if diag.total_entries > 0 && diag.skipped_lines > 0 && !ctx.g.quiet && !ctx.g.json {
            eprintln!(
                "mercury: warning: skipped {} malformed JSONL line(s) in {}",
                diag.skipped_lines,
                path.display()
            );
        }
        if ctx.g.json {
            let mut obj = serde_json::Map::new();
            obj.insert("ok".into(), json!(true));
            obj.insert("path".into(), json!(path.display().to_string()));
            obj.insert("logging_enabled".into(), json!(diag.logging_enabled));
            obj.insert("exists".into(), json!(diag.exists));
            obj.insert("total_entries".into(), json!(diag.total_entries));
            obj.insert("skipped_lines".into(), json!(diag.skipped_lines));
            if let Some(reason) = diag.empty_reason() {
                obj.insert("empty_reason".into(), json!(reason));
            }
            obj.insert("total".into(), json!(report.total));
            obj.insert("providers".into(), json!(report.providers));
            println!("{}", serde_json::to_string_pretty(&obj)?);
        } else {
            print!("{}", logs::format_stats_with_diagnostics(&report, &diag));
        }
    } else {
        let res = logs::query_entries_with_diagnostics(&path, &filter)?;
        let filtered = res.data;
        let diag = logs::LogDiagnostics {
            path: &path,
            logging_enabled: ctx.logging_enabled(),
            exists: res.exists,
            total_entries: res.total_entries,
            matched_entries: filtered.len(),
            skipped_lines: res.skipped_lines,
        };
        if diag.total_entries > 0 && diag.skipped_lines > 0 && !ctx.g.quiet && !ctx.g.json {
            eprintln!(
                "mercury: warning: skipped {} malformed JSONL line(s) in {}",
                diag.skipped_lines,
                path.display()
            );
        }
        if response || extract {
            let Some(raw) = filtered
                .iter()
                .rev()
                .find_map(|e| e.response.as_deref().filter(|r| !r.trim().is_empty()))
            else {
                let msg = if ctx.cfg.logging.content == config::LogContentMode::None {
                    "no matching log entry contains a non-empty response (hint: set `[logging] content = \"full\"` or `\"preview\"` to persist responses)"
                } else {
                    "no matching log entry contains a non-empty response"
                };
                return Err(UsageError::new(msg).into());
            };
            if extract {
                println!("{}", tasks::extract_code(raw));
            } else if raw.ends_with('\n') {
                print!("{raw}");
            } else {
                println!("{raw}");
            }
            return Ok(exit::OK);
        }
        if ctx.g.json {
            let mut obj = serde_json::Map::new();
            obj.insert("ok".into(), json!(true));
            obj.insert("path".into(), json!(path.display().to_string()));
            obj.insert("logging_enabled".into(), json!(diag.logging_enabled));
            obj.insert("exists".into(), json!(diag.exists));
            obj.insert("total_entries".into(), json!(diag.total_entries));
            obj.insert("skipped_lines".into(), json!(diag.skipped_lines));
            if let Some(reason) = diag.empty_reason() {
                obj.insert("empty_reason".into(), json!(reason));
            }
            obj.insert("entries".into(), json!(filtered));
            println!("{}", serde_json::to_string_pretty(&obj)?);
        } else {
            print!(
                "{}",
                logs::format_entries_with_diagnostics(&filtered, &diag)
            );
        }
    }
    Ok(exit::OK)
}

fn run_cache(ctx: &Ctx, action: CacheAction) -> Result<u8> {
    let dir = ctx.cfg.resolve_cache_dir()?.context(
        "cannot resolve cache directory (set MERCURY_CACHE_DIR, XDG_CACHE_HOME, or HOME)",
    )?;
    let cache = ResponseCache::new(dir.clone(), ctx.cfg.cache.ttl_secs);
    let enabled = ctx.cache_enabled();
    match action {
        CacheAction::Path => {
            if ctx.g.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "path": dir.display().to_string(),
                        "exists": dir.is_dir(),
                        "enabled": enabled,
                        "ttl_secs": cache.ttl_secs(),
                    }))?
                );
            } else {
                println!("{}", dir.display());
            }
        }
        CacheAction::Stats => {
            let stats = cache.stats(enabled)?;
            if ctx.g.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "path": stats.path,
                        "exists": stats.exists,
                        "enabled": stats.enabled,
                        "ttl_secs": stats.ttl_secs,
                        "entries": stats.entries,
                        "valid_entries": stats.valid_entries,
                        "expired_entries": stats.expired_entries,
                        "invalid_entries": stats.invalid_entries,
                        "bytes": stats.bytes,
                    }))?
                );
            } else {
                let ttl_label = if stats.ttl_secs == 0 {
                    "disabled".to_string()
                } else if stats.ttl_secs % 86_400 == 0 {
                    format!("{}s ({}d)", stats.ttl_secs, stats.ttl_secs / 86_400)
                } else {
                    format!("{}s", stats.ttl_secs)
                };
                println!("path:    {}", stats.path);
                println!("enabled: {}", stats.enabled);
                println!("ttl:     {ttl_label}");
                println!(
                    "entries: {} ({} valid, {} expired, {} invalid)",
                    stats.entries,
                    stats.valid_entries,
                    stats.expired_entries,
                    stats.invalid_entries
                );
                println!("size:    {}", cache::format_bytes(stats.bytes));
            }
        }
        CacheAction::Prune => {
            let report = cache.prune()?;
            if ctx.g.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "path": report.path,
                        "pruned": report.pruned,
                        "removed_entries": report.removed_entries,
                        "removed_expired": report.removed_expired,
                        "removed_invalid": report.removed_invalid,
                        "kept_entries": report.kept_entries,
                        "freed_bytes": report.freed_bytes,
                    }))?
                );
            } else if report.pruned {
                println!(
                    "pruned {} cached response(s) ({} expired, {} invalid; {} freed; {} kept) from {}",
                    report.removed_entries,
                    report.removed_expired,
                    report.removed_invalid,
                    cache::format_bytes(report.freed_bytes),
                    report.kept_entries,
                    report.path
                );
            } else {
                println!(
                    "nothing to prune ({} valid {} kept in {})",
                    report.kept_entries,
                    if report.kept_entries == 1 {
                        "entry"
                    } else {
                        "entries"
                    },
                    report.path
                );
            }
        }
        CacheAction::Clear => {
            let report = cache.clear()?;
            if ctx.g.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "path": report.path,
                        "cleared": report.cleared,
                        "removed_entries": report.removed_entries,
                        "freed_bytes": report.freed_bytes,
                    }))?
                );
            } else if report.cleared {
                println!(
                    "cleared {} cached response(s) ({}) from {}",
                    report.removed_entries,
                    cache::format_bytes(report.freed_bytes),
                    report.path
                );
            } else {
                println!("cache is already empty ({})", report.path);
            }
        }
    }
    Ok(exit::OK)
}

fn run_keys_path(json_out: bool) -> Result<u8> {
    let path = keys::default_keys_path()
        .context("cannot resolve key store path (set MERCURY_KEYS_FILE or HOME)")?;
    let exists = path.is_file();
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "ok": true,
                "path": path.display().to_string(),
                "exists": exists,
            }))?
        );
    } else {
        println!(
            "{}  ({})",
            path.display(),
            if exists { "exists" } else { "missing" }
        );
    }
    Ok(exit::OK)
}

async fn run_keys(ctx: &Ctx, action: KeysAction) -> Result<u8> {
    let path = keys::default_keys_path()
        .context("cannot resolve key store path (set MERCURY_KEYS_FILE or HOME)")?;
    match action {
        KeysAction::Path => unreachable!("handled before config load"),
        KeysAction::Set { name } => {
            let resolved = keys::resolve_key_name(&ctx.cfg, &name)?;
            let secret =
                keys::read_secret_from_stdin(&resolved.key, Some(ctx.shutdown.clone())).await?;
            let masked = keys::mask_secret(&secret);
            let mut stored = keys::load_keys(&path)?;
            stored.insert(resolved.key.clone(), secret);
            keys::save_keys(&path, &stored).await?;
            if ctx.g.json {
                let mut payload = json!({
                    "ok": true,
                    "key": resolved.key,
                    "path": path.display().to_string(),
                    "masked": masked,
                });
                if let Some(ref provider) = resolved.provider {
                    payload["provider"] = json!(provider);
                }
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else if let Some(ref provider) = resolved.provider {
                println!(
                    "saved {} (provider: {provider}) in {}",
                    resolved.key,
                    path.display()
                );
            } else {
                println!("saved {} in {}", resolved.key, path.display());
            }
            Ok(exit::OK)
        }
        KeysAction::List => {
            let exists = path.is_file();
            let stored = keys::load_keys(&path)?;
            let mut rows = Vec::with_capacity(stored.len());
            for (key_name, secret) in &stored {
                let masked = keys::mask_secret(secret);
                let env_set = std::env::var(key_name)
                    .ok()
                    .is_some_and(|v| !v.trim().is_empty());
                let active_source = if env_set {
                    KeySource::Env
                } else {
                    KeySource::Store
                };
                let providers: Vec<String> = ctx
                    .cfg
                    .providers
                    .iter()
                    .filter(|(_, p)| p.api_key_env.as_deref() == Some(key_name.as_str()))
                    .map(|(pname, _)| pname.clone())
                    .collect();
                rows.push(json!({
                    "key": key_name,
                    "masked": masked,
                    "providers": providers,
                    "active_source": active_source,
                    "overridden_by_env": env_set,
                }));
            }
            if ctx.g.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "path": path.display().to_string(),
                        "exists": exists,
                        "keys": rows,
                    }))?
                );
            } else if rows.is_empty() {
                println!("no stored keys ({})", path.display());
            } else {
                let name_width = rows
                    .iter()
                    .filter_map(|r| r["key"].as_str().map(str::len))
                    .max()
                    .unwrap_or(18)
                    .max(18);
                for row in &rows {
                    let key_name = row["key"].as_str().unwrap_or("");
                    let masked = row["masked"].as_str().unwrap_or("****");
                    let overridden = row["overridden_by_env"].as_bool().unwrap_or(false);
                    let status = if overridden {
                        format!("overridden by ${key_name}")
                    } else {
                        "active (store)".to_string()
                    };
                    let providers: Vec<&str> = row["providers"]
                        .as_array()
                        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
                        .unwrap_or_default();
                    let prov_str = if providers.is_empty() {
                        String::new()
                    } else {
                        format!("   providers: {}", providers.join(", "))
                    };
                    println!("{key_name:<name_width$}  {masked:<12}  {status}{prov_str}");
                }
            }
            Ok(exit::OK)
        }
        KeysAction::Remove { name } => {
            let resolved = keys::resolve_key_name(&ctx.cfg, &name)?;
            let mut stored = keys::load_keys(&path)?;
            let removed = stored.remove(&resolved.key).is_some();
            if removed {
                keys::save_keys(&path, &stored).await?;
            }
            if ctx.g.json {
                let mut payload = json!({
                    "ok": true,
                    "key": resolved.key,
                    "path": path.display().to_string(),
                    "removed": removed,
                });
                if let Some(ref provider) = resolved.provider {
                    payload["provider"] = json!(provider);
                }
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else if removed {
                println!("removed {} from {}", resolved.key, path.display());
            } else {
                println!("no stored key {} in {}", resolved.key, path.display());
            }
            Ok(exit::OK)
        }
    }
}

fn println_if(cond: bool, s: &str) {
    if cond {
        println!("{s}");
    }
}

fn has_json_flag<I, S>(args: I) -> bool
where
    I: IntoIterator<Item = S>,
    S: AsRef<OsStr>,
{
    for arg in args.into_iter().skip(1) {
        let arg = arg.as_ref();
        if arg == "--" {
            break;
        }
        if arg == "--json" {
            return true;
        }
    }
    false
}

fn is_mcp_invocation<I, S>(args: I) -> bool
where
    I: IntoIterator<Item = S>,
    S: AsRef<OsStr>,
{
    let mut iter = args.into_iter().skip(1);
    while let Some(arg) = iter.next() {
        let arg = arg.as_ref();
        if arg == "--" {
            break;
        }
        if arg == "mcp" {
            return true;
        }
        if matches!(
            arg.to_str(),
            Some(
                "-p" | "--provider"
                    | "-m"
                    | "--model"
                    | "--config"
                    | "--max-cost"
                    | "-j"
                    | "--concurrency"
                    | "-t"
                    | "--temperature"
                    | "--extra"
                    | "--profile"
                    | "--color"
            )
        ) {
            let _ = iter.next();
            continue;
        }
        if !arg.to_string_lossy().starts_with('-') {
            return false;
        }
    }
    false
}

fn should_emit_json_parse_error<I, S>(args: I) -> bool
where
    I: IntoIterator<Item = S>,
    S: AsRef<OsStr>,
{
    let collected: Vec<std::ffi::OsString> = args
        .into_iter()
        .map(|s| s.as_ref().to_os_string())
        .collect();
    has_json_flag(&collected) && !is_mcp_invocation(&collected)
}

fn parse_max_cost(s: &str) -> Result<f64, String> {
    let value: f64 = s
        .parse()
        .map_err(|_| format!("invalid value `{s}`: must be a finite number greater than 0"))?;
    config::validate_positive_usd(value, "--max-cost").map_err(|e| e.to_string())
}

fn non_empty_marker(s: &str) -> Result<String, String> {
    tasks::validate_fill_marker(s).map_err(|e| e.to_string())?;
    Ok(s.to_string())
}

fn read_prompt_file(flag: &str, path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read {flag} `{}`: {e}", path.display()))
}

fn resolve_system_arg(
    system: Option<String>,
    system_file: Option<PathBuf>,
) -> Result<Option<String>, String> {
    match (system, system_file) {
        (Some(s), None) => Ok(Some(s)),
        (None, Some(path)) => read_prompt_file("--system-file", &path).map(Some),
        (None, None) => Ok(None),
        (Some(_), Some(_)) => unreachable!("clap conflicts_with prevents both"),
    }
}

fn emit_usage_error(msg: &str, json: bool, stdout: &mut impl Write, stderr: &mut impl Write) -> u8 {
    if json {
        let payload = ErrorInfo::usage().to_error_envelope(msg);
        let body = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string());
        let _ = writeln!(stdout, "{body}");
    } else {
        let _ = writeln!(stderr, "mercury: {msg}");
    }
    exit::USAGE
}

fn check_dry_run(
    command: &Command,
    dry_run: bool,
    json: bool,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> Option<u8> {
    if !dry_run {
        return None;
    }
    let msg = if !command.capabilities().dry_run {
        "--dry-run is only supported for gen, edit, fill, batch, mcp, undo, and init"
    } else if matches!(command, Command::Gen { stream: true, .. }) {
        "--dry-run cannot be combined with --stream"
    } else {
        return None;
    };
    Some(emit_usage_error(msg, json, stdout, stderr))
}

fn is_cli_flag(matches: &clap::ArgMatches, id: &str) -> bool {
    if matches.value_source(id) == Some(clap::parser::ValueSource::CommandLine) {
        return true;
    }
    matches
        .subcommand()
        .is_some_and(|(_, sub)| is_cli_flag(sub, id))
}

fn explicit_cli_flags(matches: &clap::ArgMatches) -> Vec<&'static str> {
    GLOBAL_FLAGS
        .iter()
        .filter(|&&(id, _, _)| is_cli_flag(matches, id))
        .map(|&(id, _, _)| id)
        .collect()
}

fn has_stdin_target(files: &[PathBuf]) -> bool {
    files.iter().any(|p| p.as_os_str() == "-")
}

fn check_usage(
    command: &Command,
    stdin_is_terminal: bool,
    json: bool,
    has_config: bool,
    explicit_flags: &[&str],
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> Option<u8> {
    let cap = command.capabilities();
    if json && !cap.json {
        let (msg, emit_json) = match command {
            Command::Mcp { .. } => (
                "mcp serves JSON-RPC 2.0 on stdout; it cannot be combined with --json",
                false,
            ),
            Command::Completions { .. } => (
                "completions prints a shell script; it cannot be combined with --json",
                true,
            ),
            Command::Chat { .. } => (
                "chat is interactive; it cannot be combined with --json",
                true,
            ),
            _ => ("--json is not supported for this command", true),
        };
        return Some(emit_usage_error(msg, emit_json, stdout, stderr));
    }
    for &(id, flag, supported) in GLOBAL_FLAGS {
        if id != "json" && id != "dry_run" && explicit_flags.contains(&id) && !supported(cap) {
            let msg = format!(
                "{flag} is not supported for `{}`",
                command.subcommand_name()
            );
            return Some(emit_usage_error(&msg, json && cap.json, stdout, stderr));
        }
    }
    if command.confirm_requested() {
        let msg = if json {
            Some("--confirm cannot be combined with --json")
        } else if matches!(command, Command::Fill { watch: true, .. }) {
            Some("--confirm cannot be combined with fill --watch")
        } else if matches!(command, Command::Edit { files, .. } | Command::Fill { files, .. } if has_stdin_target(files))
        {
            Some("--confirm cannot be combined with reading target source from stdin (-)")
        } else if matches!(command, Command::Edit { instruction: Some(i), .. } if i == "-") {
            Some("--confirm cannot be combined with reading instruction from stdin (-i -)")
        } else if matches!(command, Command::Batch { file, .. } if file.as_ref().is_none_or(|p| p.as_os_str() == "-"))
        {
            Some("--confirm cannot be combined with reading batch jobs from stdin")
        } else if !stdin_is_terminal {
            Some("--confirm requires an interactive terminal on stdin")
        } else {
            None
        };
        if let Some(msg) = msg {
            return Some(emit_usage_error(msg, json, stdout, stderr));
        }
    }
    let msg = match command {
        Command::Init {
            global: true,
            mcp: None,
            ..
        } if has_config => "init cannot combine --config with --global",
        Command::Init {
            global: true,
            mcp: Some(McpHost::Vscode),
            ..
        } => {
            "init --mcp vscode does not support --global (VS Code user MCP paths vary by OS; use project-scoped .vscode/mcp.json)"
        }
        Command::Gen { tpl, .. } | Command::Edit { tpl, .. } | Command::Fill { tpl, .. }
            if tpl.template.is_none() && !tpl.vars.is_empty() =>
        {
            "--var requires --template"
        }
        Command::Gen { stream: true, .. } if json => {
            "gen --stream prints plain text; it cannot be combined with --json"
        }
        Command::Gen {
            prompt,
            prompt_file: None,
            tpl,
            ..
        } if tpl.template.is_none()
            && matches!(prompt.as_deref(), None | Some("-"))
            && stdin_is_terminal =>
        {
            "gen needs a PROMPT argument or text on stdin"
        }
        Command::Gen {
            prompt: Some(p), ..
        } if p == "-" && stdin_is_terminal => "gen needs a PROMPT argument or text on stdin",
        Command::Gen {
            prompt: Some(p),
            tpl,
            ..
        } if tpl.template.is_none() && p != "-" && p.trim().is_empty() && stdin_is_terminal => {
            "empty prompt"
        }
        Command::Edit { files, .. } if has_stdin_target(files) && files.len() > 1 => {
            "edit cannot combine stdin (`-`) with other file paths"
        }
        Command::Edit {
            files,
            instruction: Some(i),
            ..
        } if has_stdin_target(files) && i == "-" => {
            "edit cannot read both the target file (`-`) and --instruction (`-`) from stdin"
        }
        Command::Edit { files, apply, .. }
            if has_stdin_target(files) && (apply.write || apply.verify.is_some()) =>
        {
            "edit with stdin (`-`) cannot be combined with --write or --verify"
        }
        Command::Edit { files, .. } if has_stdin_target(files) && stdin_is_terminal => {
            "edit - needs target source on stdin"
        }
        Command::Edit {
            files, filename, ..
        } if !has_stdin_target(files) && filename.is_some() => {
            "--filename can only be used when reading from stdin (`-`)"
        }
        Command::Edit {
            filename: Some(p), ..
        } if p.as_os_str().is_empty() => "--filename must not be empty",
        Command::Edit {
            instruction: None,
            instruction_file: None,
            tpl,
            ..
        } if tpl.template.is_none() => "edit needs --instruction, --instruction-file, or --template",
        Command::Edit {
            instruction: Some(i),
            ..
        } if i == "-" && stdin_is_terminal => "edit -i - needs instruction text on stdin",
        Command::Edit {
            instruction: Some(i),
            ..
        } if i != "-" && i.trim().is_empty() => "empty instruction",
        Command::Edit { files, lines, .. }
            if tasks::validate_lines_target_count(lines.as_deref(), files.len()).is_err() =>
        {
            tasks::MULTI_FILE_LINES_ERR
        }
        Command::Fill { interval_ms, .. } if *interval_ms < watch::MIN_INTERVAL_MS => {
            "--interval-ms must be at least 100"
        }
        Command::Fill {
            files, watch: true, ..
        } if has_stdin_target(files) => "fill --watch cannot be combined with stdin (`-`)",
        Command::Fill { files, .. } if has_stdin_target(files) && files.len() > 1 => {
            "fill cannot combine stdin (`-`) with other file paths"
        }
        Command::Fill { files, apply, .. }
            if has_stdin_target(files) && (apply.write || apply.verify.is_some()) =>
        {
            "fill with stdin (`-`) cannot be combined with --write or --verify"
        }
        Command::Fill { files, .. } if has_stdin_target(files) && stdin_is_terminal => {
            "fill - needs target source on stdin"
        }
        Command::Fill {
            files, filename, ..
        } if !has_stdin_target(files) && filename.is_some() => {
            "--filename can only be used when reading from stdin (`-`)"
        }
        Command::Fill {
            filename: Some(p), ..
        } if p.as_os_str().is_empty() => "--filename must not be empty",
        Command::Edit { apply, .. }
        | Command::Fill { apply, .. }
        | Command::Batch { apply, .. }
            if apply.verify_retries > 0 && apply.verify.is_none() =>
        {
            "--verify-retries requires --verify"
        }
        Command::Batch { file, .. }
            if file.as_ref().is_none_or(|p| p.as_os_str() == "-") && stdin_is_terminal =>
        {
            "batch needs a JSONL file or jobs on stdin"
        }
        Command::Bench { runs: 0 } => "--runs must be at least 1",
        Command::Logs {
            action: Some(action),
            limit,
            since,
            stats,
            ..
        } if limit.is_some() || since.is_some() || *stats => match action {
            LogsAction::Path => "logs path cannot be combined with --limit, --since, or --stats",
            LogsAction::Clear => "logs clear cannot be combined with --limit, --since, or --stats",
        },
        Command::Logs {
            action: Some(action),
            status,
            source,
            query,
            response,
            extract,
            ..
        } if status.is_some() || source.is_some() || query.is_some() || *response || *extract => {
            match action {
                LogsAction::Path => {
                    "logs path cannot be combined with --status, --source, --query, --response, or --extract"
                }
                LogsAction::Clear => {
                    "logs clear cannot be combined with --status, --source, --query, --response, or --extract"
                }
            }
        }
        Command::Logs {
            response: true,
            extract: true,
            ..
        } => "--response and --extract cannot be combined",
        Command::Logs {
            response: true,
            stats: true,
            ..
        } => "--response cannot be combined with --stats",
        Command::Logs {
            extract: true,
            stats: true,
            ..
        } => "--extract cannot be combined with --stats",
        Command::Logs { response: true, .. } if json => {
            "--response cannot be combined with --json"
        }
        Command::Logs { extract: true, .. } if json => "--extract cannot be combined with --json",
        Command::Keys {
            action: KeysAction::Set { .. },
        } if json && stdin_is_terminal => {
            "keys set --json cannot prompt interactively on a terminal; pipe the API key on stdin"
        }
        _ => return None,
    };
    Some(emit_usage_error(msg, json, stdout, stderr))
}

fn handle_run_error(
    e: &anyhow::Error,
    json: bool,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> u8 {
    let msg = format!("{e:#}");
    if e.chain().any(|cause| cause.is::<UsageError>()) {
        return emit_usage_error(&msg, json, stdout, stderr);
    }
    let info = ErrorInfo::from_anyhow(e);
    if json {
        let payload = info.to_error_envelope(&msg);
        let body = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string());
        let _ = writeln!(stdout, "{body}");
    } else {
        let _ = writeln!(stderr, "mercury: error: {msg}");
    }
    if info.error_code == "output_truncated" {
        exit::PARTIAL
    } else {
        exit::ERROR
    }
}

#[cfg(unix)]
async fn wait_unix_signal(
    sigint: &mut Option<tokio::signal::unix::Signal>,
    sigterm: &mut Option<tokio::signal::unix::Signal>,
) -> Option<u8> {
    tokio::select! {
        res = async {
            match sigint.as_mut() {
                Some(s) => s.recv().await,
                None => std::future::pending().await,
            }
        } => res.map(|_| exit::SIGINT),
        res = async {
            match sigterm.as_mut() {
                Some(s) => s.recv().await,
                None => std::future::pending().await,
            }
        } => res.map(|_| exit::SIGTERM),
    }
}

fn spawn_shutdown_listener() -> ops::ShutdownRx {
    let (tx, rx) = tokio::sync::watch::channel(None);
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let sigint = signal(SignalKind::interrupt()).ok();
        let sigterm = signal(SignalKind::terminate()).ok();
        if sigint.is_some() || sigterm.is_some() {
            tokio::spawn(async move {
                let mut sigint = sigint;
                let mut sigterm = sigterm;
                if let Some(first) = wait_unix_signal(&mut sigint, &mut sigterm).await {
                    let _ = tx.send(Some(first));
                    // A second signal during cleanup exits promptly to avoid deadlock.
                    if let Some(second) = wait_unix_signal(&mut sigint, &mut sigterm).await {
                        keys::restore_terminal_echo();
                        std::process::exit(i32::from(second));
                    }
                }
            });
        }
    }
    #[cfg(not(unix))]
    {
        tokio::spawn(async move {
            if tokio::signal::ctrl_c().await.is_ok() {
                let _ = tx.send(Some(exit::SIGINT));
                if tokio::signal::ctrl_c().await.is_ok() {
                    std::process::exit(i32::from(exit::SIGINT));
                }
            }
        });
    }
    rx
}

fn main() -> ExitCode {
    // Windows gives the main thread a 1 MiB stack, which debug builds of the
    // clap command tree and the `run` future can overflow (seen in
    // `mercury completions`). Run everything on a thread with a larger stack.
    let worker = std::thread::Builder::new()
        .name("mercury-main".into())
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("failed to start the tokio runtime")
                .block_on(async_main())
        })
        .expect("failed to spawn the main thread");
    worker.join().unwrap_or_else(|_| ExitCode::from(101))
}

async fn async_main() -> ExitCode {
    let matches = match cli_command().try_get_matches() {
        Ok(matches) => matches,
        Err(err) => {
            if !err.use_stderr() {
                err.exit();
            }
            if should_emit_json_parse_error(std::env::args_os()) {
                return ExitCode::from(emit_usage_error(
                    err.to_string().trim(),
                    true,
                    &mut std::io::stdout(),
                    &mut std::io::stderr(),
                ));
            }
            err.exit();
        }
    };
    let explicit_flags = explicit_cli_flags(&matches);
    let cli = match Cli::from_arg_matches(&matches) {
        Ok(cli) => cli,
        Err(err) => {
            if !err.use_stderr() {
                err.exit();
            }
            if should_emit_json_parse_error(std::env::args_os()) {
                return ExitCode::from(emit_usage_error(
                    err.to_string().trim(),
                    true,
                    &mut std::io::stdout(),
                    &mut std::io::stderr(),
                ));
            }
            err.exit();
        }
    };
    if let Some(code) = check_dry_run(
        &cli.command,
        cli.global.dry_run,
        cli.global.json,
        &mut std::io::stdout(),
        &mut std::io::stderr(),
    ) {
        return ExitCode::from(code);
    }
    if let Some(code) = check_usage(
        &cli.command,
        std::io::stdin().is_terminal(),
        cli.global.json,
        cli.global.config.is_some(),
        &explicit_flags,
        &mut std::io::stdout(),
        &mut std::io::stderr(),
    ) {
        return ExitCode::from(code);
    }
    if let Err(e) = parse_extra(&cli.global.extra) {
        return ExitCode::from(emit_usage_error(
            &format!("{e:#}"),
            cli.global.json,
            &mut std::io::stdout(),
            &mut std::io::stderr(),
        ));
    }
    let is_fill_watch = matches!(cli.command, Command::Fill { watch: true, .. });
    let shutdown = spawn_shutdown_listener();
    let json = cli.global.json;
    let code = match run(cli, shutdown.clone()).await {
        Ok(code) => code,
        Err(e) => handle_run_error(&e, json, &mut std::io::stdout(), &mut std::io::stderr()),
    };
    if let Some(sig) = *shutdown.borrow() {
        keys::restore_terminal_echo();
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
        if is_fill_watch {
            // `run_fill_watch` may have detached an in-flight `spawn_blocking`
            // scan when `stop_rx` fired; exit directly after flushing stdio so
            // Tokio runtime teardown does not wait for that scan to finish.
            std::process::exit(i32::from(code));
        }
        // `tokio::io::stdin()` reads on a blocking thread that cannot be
        // cancelled while stdin remains open; all cleanup and rollback have
        // already completed above, so exit directly with the signal code.
        std::process::exit(i32::from(sig));
    }
    ExitCode::from(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn has_json_flag_detects_flag_before_double_dash() {
        assert!(has_json_flag(["mercury", "--json", "gen"]));
        assert!(has_json_flag(["mercury", "edit", "--json"]));
        assert!(has_json_flag(["mercury", "--json", "--", "arg"]));
        assert!(!has_json_flag(["mercury", "gen", "--", "--json"]));
        assert!(!has_json_flag(["mercury", "--bogus", "--", "--json"]));
        assert!(!has_json_flag(["--json", "gen"]));
        assert!(!has_json_flag(["mercury", "gen", "hi"]));
    }

    fn dummy_apply() -> ApplyArgs {
        ApplyArgs {
            write: false,
            confirm: false,
            verify: None,
            verify_retries: 0,
            require_clean_git: false,
            auto_commit: false,
            no_auto_commit: false,
            commit_message: None,
            no_undo: false,
            timeout: VerifyTimeoutArgs {
                verify_timeout: ops::DEFAULT_VERIFY_TIMEOUT_SECS,
            },
        }
    }

    fn check_usage_default(
        command: &Command,
        stdin_is_terminal: bool,
        json: bool,
        has_config: bool,
        stdout: &mut impl Write,
        stderr: &mut impl Write,
    ) -> Option<u8> {
        check_usage(
            command,
            stdin_is_terminal,
            json,
            has_config,
            &[],
            stdout,
            stderr,
        )
    }

    #[test]
    fn missing_gen_prompt_formats_json_when_tty_and_json_enabled() {
        for prompt in [None, Some("-".into())] {
            let cmd = Command::Gen {
                prompt,
                prompt_file: None,
                context: Vec::new(),
                include_ignored: false,
                system: None,
                system_file: None,
                no_instructions: false,
                code: false,
                schema: None,
                max_tokens: None,
                stream: false,
                output: None,
                tpl: TemplateArgs::default(),
                require_clean_git: false,
                no_undo: false,
                continue_last: false,
                cid: None,
            };
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            let code = check_usage_default(&cmd, true, true, false, &mut stdout, &mut stderr);
            assert_eq!(code, Some(exit::USAGE));
            assert!(stderr.is_empty());
            let v: Value = serde_json::from_slice(&stdout).unwrap();
            assert_eq!(v["ok"], false);
            assert_eq!(v["error"], "gen needs a PROMPT argument or text on stdin");
        }
    }

    #[test]
    fn missing_gen_prompt_formats_plain_stderr_when_json_disabled() {
        for prompt in [None, Some("-".into())] {
            let cmd = Command::Gen {
                prompt,
                prompt_file: None,
                context: Vec::new(),
                include_ignored: false,
                system: None,
                system_file: None,
                no_instructions: false,
                code: false,
                schema: None,
                max_tokens: None,
                stream: false,
                output: None,
                tpl: TemplateArgs::default(),
                require_clean_git: false,
                no_undo: false,
                continue_last: false,
                cid: None,
            };
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            let code = check_usage_default(&cmd, true, false, false, &mut stdout, &mut stderr);
            assert_eq!(code, Some(exit::USAGE));
            assert!(stdout.is_empty());
            assert_eq!(
                String::from_utf8(stderr).unwrap(),
                "mercury: gen needs a PROMPT argument or text on stdin\n"
            );
        }
    }

    #[test]
    fn missing_gen_prompt_allows_non_tty_or_explicit_prompt() {
        let no_prompt = Command::Gen {
            prompt: None,
            prompt_file: None,
            context: Vec::new(),
            include_ignored: false,
            system: None,
            system_file: None,
            no_instructions: false,
            code: false,
            schema: None,
            max_tokens: None,
            stream: false,
            output: None,
            tpl: TemplateArgs::default(),
            require_clean_git: false,
            no_undo: false,
            continue_last: false,
            cid: None,
        };
        let dash_prompt = Command::Gen {
            prompt: Some("-".into()),
            prompt_file: None,
            context: Vec::new(),
            include_ignored: false,
            system: None,
            system_file: None,
            no_instructions: false,
            code: false,
            schema: None,
            max_tokens: None,
            stream: false,
            output: None,
            tpl: TemplateArgs::default(),
            require_clean_git: false,
            no_undo: false,
            continue_last: false,
            cid: None,
        };
        let with_prompt = Command::Gen {
            prompt: Some("hi".into()),
            prompt_file: None,
            context: Vec::new(),
            include_ignored: false,
            system: None,
            system_file: None,
            no_instructions: false,
            code: false,
            schema: None,
            max_tokens: None,
            stream: false,
            output: None,
            tpl: TemplateArgs::default(),
            require_clean_git: false,
            no_undo: false,
            continue_last: false,
            cid: None,
        };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        assert_eq!(
            check_usage_default(&no_prompt, false, true, false, &mut stdout, &mut stderr),
            None
        );
        assert_eq!(
            check_usage_default(&dash_prompt, false, true, false, &mut stdout, &mut stderr),
            None
        );
        assert_eq!(
            check_usage_default(&with_prompt, true, true, false, &mut stdout, &mut stderr),
            None
        );
        assert_eq!(
            check_usage_default(
                &Command::Providers { models: false },
                true,
                true,
                false,
                &mut stdout,
                &mut stderr
            ),
            None
        );
        assert!(stdout.is_empty());
        assert!(stderr.is_empty());
    }

    #[test]
    fn empty_gen_prompt_returns_usage_in_json_and_plain_modes() {
        let cmd = Command::Gen {
            prompt: Some("   ".into()),
            prompt_file: None,
            context: Vec::new(),
            include_ignored: false,
            system: None,
            system_file: None,
            no_instructions: false,
            code: false,
            schema: None,
            max_tokens: None,
            stream: false,
            output: None,
            tpl: TemplateArgs::default(),
            require_clean_git: false,
            no_undo: false,
            continue_last: false,
            cid: None,
        };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        assert_eq!(
            check_usage_default(&cmd, true, true, false, &mut stdout, &mut stderr),
            Some(exit::USAGE)
        );
        assert!(stderr.is_empty());
        let v: Value = serde_json::from_slice(&stdout).unwrap();
        assert_eq!(v["ok"], false);
        assert_eq!(v["error"], "empty prompt");

        stdout.clear();
        assert_eq!(
            check_usage_default(&cmd, true, false, false, &mut stdout, &mut stderr),
            Some(exit::USAGE)
        );
        assert!(stdout.is_empty());
        assert_eq!(
            String::from_utf8(stderr).unwrap(),
            "mercury: empty prompt\n"
        );

        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        assert_eq!(
            check_usage_default(&cmd, false, true, false, &mut stdout, &mut stderr),
            None
        );
        assert!(stdout.is_empty());
        assert!(stderr.is_empty());
    }

    #[test]
    fn edit_stdin_tty_formats_json_and_plain() {
        let cmd = Command::Edit {
            files: vec![PathBuf::from("a.rs")],
            filename: None,
            instruction: Some("-".into()),
            instruction_file: None,
            lines: None,
            regex: None,
            symbol: None,
            context: Vec::new(),
            include_ignored: false,
            system: None,
            system_file: None,
            no_instructions: false,
            max_tokens: None,
            no_edit_guards: false,
            tpl: TemplateArgs::default(),
            apply: dummy_apply(),
        };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        assert_eq!(
            check_usage_default(&cmd, true, true, false, &mut stdout, &mut stderr),
            Some(exit::USAGE)
        );
        assert!(stderr.is_empty());
        let v: Value = serde_json::from_slice(&stdout).unwrap();
        assert_eq!(v["ok"], false);
        assert_eq!(v["error"], "edit -i - needs instruction text on stdin");

        stdout.clear();
        assert_eq!(
            check_usage_default(&cmd, true, false, false, &mut stdout, &mut stderr),
            Some(exit::USAGE)
        );
        assert!(stdout.is_empty());
        assert_eq!(
            String::from_utf8(stderr).unwrap(),
            "mercury: edit -i - needs instruction text on stdin\n"
        );

        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        assert_eq!(
            check_usage_default(&cmd, false, true, false, &mut stdout, &mut stderr),
            None
        );
        assert!(stdout.is_empty());
        assert!(stderr.is_empty());
    }

    #[test]
    fn keys_set_tty_json_returns_usage_and_allows_interactive_or_piped() {
        let cmd = Command::Keys {
            action: KeysAction::Set {
                name: "zenmux".into(),
            },
        };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        assert_eq!(
            check_usage(&cmd, true, true, false, &[], &mut stdout, &mut stderr),
            Some(exit::USAGE)
        );
        assert!(stderr.is_empty());
        let v: Value = serde_json::from_slice(&stdout).unwrap();
        assert_eq!(v["ok"], false);
        assert_eq!(v["error_code"], "usage_error");
        assert_eq!(
            v["error"],
            "keys set --json cannot prompt interactively on a terminal; pipe the API key on stdin"
        );

        // Piped stdin with --json is allowed
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        assert_eq!(
            check_usage(&cmd, false, true, false, &[], &mut stdout, &mut stderr),
            None
        );
        assert!(stdout.is_empty());
        assert!(stderr.is_empty());

        // Interactive terminal prompt without --json is allowed
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        assert_eq!(
            check_usage(&cmd, true, false, false, &[], &mut stdout, &mut stderr),
            None
        );
        assert!(stdout.is_empty());
        assert!(stderr.is_empty());

        // Other KeysAction variants remain allowed on a TTY with --json
        for action in [
            KeysAction::List,
            KeysAction::Remove {
                name: "zenmux".into(),
            },
            KeysAction::Path,
        ] {
            let other = Command::Keys { action };
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            assert_eq!(
                check_usage(&other, true, true, false, &[], &mut stdout, &mut stderr),
                None
            );
            assert!(stdout.is_empty());
            assert!(stderr.is_empty());
        }
    }

    #[test]
    fn edit_lines_multi_file_returns_usage_in_json_and_plain_modes() {
        let multi = Command::Edit {
            files: vec![PathBuf::from("a.rs"), PathBuf::from("b.rs")],
            filename: None,
            instruction: Some("rename".into()),
            instruction_file: None,
            lines: Some("1:5".into()),
            regex: None,
            symbol: None,
            context: Vec::new(),
            include_ignored: false,
            system: None,
            system_file: None,
            no_instructions: false,
            max_tokens: None,
            no_edit_guards: false,
            tpl: TemplateArgs::default(),
            apply: dummy_apply(),
        };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        assert_eq!(
            check_usage_default(&multi, false, true, false, &mut stdout, &mut stderr),
            Some(exit::USAGE)
        );
        assert!(stderr.is_empty());
        let v: Value = serde_json::from_slice(&stdout).unwrap();
        assert_eq!(v["ok"], false);
        assert_eq!(v["error"], "--lines applies to a single file");

        stdout.clear();
        assert_eq!(
            check_usage_default(&multi, false, false, false, &mut stdout, &mut stderr),
            Some(exit::USAGE)
        );
        assert!(stdout.is_empty());
        assert_eq!(
            String::from_utf8(stderr).unwrap(),
            "mercury: --lines applies to a single file\n"
        );

        let single = Command::Edit {
            files: vec![PathBuf::from("a.rs")],
            filename: None,
            instruction: Some("rename".into()),
            instruction_file: None,
            lines: Some("1:5".into()),
            regex: None,
            symbol: None,
            context: Vec::new(),
            include_ignored: false,
            system: None,
            system_file: None,
            no_instructions: false,
            max_tokens: None,
            no_edit_guards: false,
            tpl: TemplateArgs::default(),
            apply: dummy_apply(),
        };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        assert_eq!(
            check_usage_default(&single, false, true, false, &mut stdout, &mut stderr),
            None
        );
        assert!(stdout.is_empty());
        assert!(stderr.is_empty());
    }

    #[test]
    fn batch_tty_formats_json_and_plain() {
        for file in [None, Some(PathBuf::from("-"))] {
            let cmd = Command::Batch {
                file,
                no_instructions: false,
                no_edit_guards: false,
                failed_out: None,
                fail_fast: false,
                apply: dummy_apply(),
            };
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            assert_eq!(
                check_usage_default(&cmd, true, true, false, &mut stdout, &mut stderr),
                Some(exit::USAGE)
            );
            assert!(stderr.is_empty());
            let v: Value = serde_json::from_slice(&stdout).unwrap();
            assert_eq!(v["ok"], false);
            assert_eq!(v["error"], "batch needs a JSONL file or jobs on stdin");

            stdout.clear();
            assert_eq!(
                check_usage_default(&cmd, true, false, false, &mut stdout, &mut stderr),
                Some(exit::USAGE)
            );
            assert!(stdout.is_empty());
            assert_eq!(
                String::from_utf8(stderr).unwrap(),
                "mercury: batch needs a JSONL file or jobs on stdin\n"
            );

            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            assert_eq!(
                check_usage_default(&cmd, false, true, false, &mut stdout, &mut stderr),
                None
            );
            assert!(stdout.is_empty());
            assert!(stderr.is_empty());
        }

        let with_file = Command::Batch {
            file: Some(PathBuf::from("jobs.jsonl")),
            no_instructions: false,
            no_edit_guards: false,
            failed_out: None,
            fail_fast: false,
            apply: dummy_apply(),
        };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        assert_eq!(
            check_usage_default(&with_file, true, true, false, &mut stdout, &mut stderr),
            None
        );
        assert!(stdout.is_empty());
        assert!(stderr.is_empty());
    }

    fn sample_verify(passed: bool) -> VerifyReport {
        VerifyReport {
            command: "cargo test".into(),
            passed,
            exit_code: Some(if passed { 0 } else { 1 }),
            duration_ms: 42,
            output_tail: "test failed".into(),
            revert_errors: Vec::new(),
            retries_used: None,
            stop_reason: None,
            repair_errors: Vec::new(),
        }
    }

    #[test]
    fn write_verify_status_formats_pass_fail_and_none() {
        let mut buf = Vec::new();
        write_verify_status(None, false, &mut buf);
        assert!(buf.is_empty());

        write_verify_status(Some(&sample_verify(true)), false, &mut buf);
        assert_eq!(
            String::from_utf8(buf).unwrap(),
            "mercury: verify passed: cargo test\n"
        );

        let mut buf = Vec::new();
        write_verify_status(Some(&sample_verify(true)), true, &mut buf);
        assert!(buf.is_empty(), "quiet mode should suppress verify passed");

        let mut buf = Vec::new();
        write_verify_status(Some(&sample_verify(false)), true, &mut buf);
        assert_eq!(
            String::from_utf8(buf).unwrap(),
            "mercury: verify FAILED (cargo test), all changes rolled back:\ntest failed\n"
        );

        let mut partial = sample_verify(false);
        partial.revert_errors.push(ops::RevertError {
            path: "src/lib.rs".into(),
            error: "permission denied".into(),
        });
        let mut buf = Vec::new();
        write_verify_status(Some(&partial), true, &mut buf);
        assert_eq!(
            String::from_utf8(buf).unwrap(),
            "mercury: verify FAILED (cargo test), rollback FAILED for 1 file(s):\n\
             mercury: rollback failed for src/lib.rs: permission denied\n\
             test failed\n"
        );
    }

    #[test]
    fn write_verify_status_formats_retry_telemetry_and_repair_errors() {
        let mut passed = sample_verify(true);
        passed.retries_used = Some(1);
        passed.stop_reason = Some("passed".into());
        let mut buf = Vec::new();
        write_verify_status(Some(&passed), false, &mut buf);
        assert_eq!(
            String::from_utf8(buf).unwrap(),
            "mercury: verify passed: cargo test (retries_used=1, stop_reason=passed)\n"
        );

        let mut buf = Vec::new();
        write_verify_status(Some(&passed), true, &mut buf);
        assert!(buf.is_empty(), "quiet mode should suppress verify passed");

        let mut declined = sample_verify(false);
        declined.retries_used = Some(1);
        declined.stop_reason = Some("user_declined".into());
        let mut buf = Vec::new();
        write_verify_status(Some(&declined), false, &mut buf);
        assert_eq!(
            String::from_utf8(buf).unwrap(),
            "mercury: verify FAILED (cargo test), all changes rolled back (retries_used=1, stop_reason=user_declined):\n\
             test failed\n"
        );

        let mut failed = sample_verify(false);
        failed.retries_used = Some(1);
        failed.stop_reason = Some("repair_error".into());
        failed.repair_errors.push(ops::RepairError {
            path: Some("src/a.rs".into()),
            error: "symbol `foo` not found".into(),
        });
        failed.repair_errors.push(ops::RepairError {
            path: None,
            error: "spend limit exceeded".into(),
        });
        let mut buf = Vec::new();
        write_verify_status(Some(&failed), false, &mut buf);
        assert_eq!(
            String::from_utf8(buf).unwrap(),
            "mercury: verify FAILED (cargo test), all changes rolled back (retries_used=1, stop_reason=repair_error):\n\
             mercury: repair error (src/a.rs): symbol `foo` not found\n\
             mercury: repair error: spend limit exceeded\n\
             test failed\n"
        );
    }

    #[test]
    fn classify_exit_covers_all_four_outcomes_and_precedence() {
        let passed = sample_verify(true);
        let failed = sample_verify(false);
        let mut dirty_rollback = sample_verify(false);
        dirty_rollback.revert_errors.push(ops::RevertError {
            path: "src/lib.rs".into(),
            error: "permission denied".into(),
        });

        assert_eq!(classify_exit(None, true, true, false), exit::OK);
        assert_eq!(classify_exit(Some(&passed), true, true, false), exit::OK);
        assert_eq!(classify_exit(None, false, false, false), exit::ERROR);
        assert_eq!(
            classify_exit(Some(&passed), false, false, false),
            exit::ERROR
        );
        assert_eq!(classify_exit(None, false, true, false), exit::PARTIAL);
        assert_eq!(classify_exit(None, false, false, true), exit::PARTIAL);
        assert_eq!(
            classify_exit(Some(&failed), true, true, false),
            exit::VERIFY_FAILED
        );
        assert_eq!(
            classify_exit(Some(&failed), false, true, true),
            exit::VERIFY_FAILED
        );
        assert_eq!(
            classify_exit(Some(&failed), false, false, false),
            exit::VERIFY_FAILED
        );
        assert_eq!(
            classify_exit(Some(&dirty_rollback), true, true, false),
            exit::ERROR
        );
        assert_eq!(
            classify_exit(Some(&dirty_rollback), false, true, true),
            exit::ERROR
        );
    }

    #[test]
    fn truncation_helpers_detect_gen_flag_and_finish_reason_length() {
        assert!(is_length_truncation_error(Some("output_truncated"), None));
        assert!(is_length_truncation_error(
            None,
            Some("model output truncated (finish_reason=length)")
        ));
        assert!(!is_length_truncation_error(
            Some("server_error"),
            Some("network error")
        ));
        assert!(!is_length_truncation_error(None, None));

        let gen_truncated = json!({ "id": "g1", "ok": false, "truncated": true });
        let edit_truncated_code = json!({ "id": "e0", "ok": false, "error_code": "output_truncated", "error": "cut off" });
        let edit_truncated =
            json!({ "id": "e1", "ok": false, "error": "truncated: finish_reason=length" });
        let normal_err = json!({ "id": "e2", "ok": false, "error": "boom" });

        assert!(is_batch_result_truncated(&gen_truncated));
        assert!(is_batch_result_truncated(&edit_truncated_code));
        assert!(is_batch_result_truncated(&edit_truncated));
        assert!(!is_batch_result_truncated(&normal_err));

        assert_eq!(
            classify_exit(
                None,
                false,
                false,
                [gen_truncated].iter().any(is_batch_result_truncated)
            ),
            exit::PARTIAL
        );
        assert_eq!(
            classify_exit(
                None,
                false,
                false,
                [edit_truncated].iter().any(is_batch_result_truncated)
            ),
            exit::PARTIAL
        );
        assert_eq!(
            classify_exit(
                None,
                false,
                false,
                [normal_err].iter().any(is_batch_result_truncated)
            ),
            exit::ERROR
        );
    }

    #[test]
    fn bench_zero_runs_returns_usage_in_json_and_plain_modes() {
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        assert_eq!(
            check_usage_default(
                &Command::Bench { runs: 0 },
                false,
                true,
                false,
                &mut stdout,
                &mut stderr
            ),
            Some(exit::USAGE)
        );
        assert!(stderr.is_empty());
        let v: Value = serde_json::from_slice(&stdout).unwrap();
        assert_eq!(v["ok"], false);
        assert_eq!(v["error"], "--runs must be at least 1");

        stdout.clear();
        assert_eq!(
            check_usage_default(
                &Command::Bench { runs: 0 },
                false,
                false,
                false,
                &mut stdout,
                &mut stderr
            ),
            Some(exit::USAGE)
        );
        assert!(stdout.is_empty());
        assert_eq!(
            std::str::from_utf8(&stderr).unwrap(),
            "mercury: --runs must be at least 1\n"
        );
        assert_eq!(
            check_usage_default(
                &Command::Bench { runs: 1 },
                false,
                true,
                false,
                &mut stdout,
                &mut stderr
            ),
            None
        );
    }

    #[test]
    fn check_dry_run_rejects_non_model_commands_and_stream() {
        let disallowed = [
            Command::Providers { models: false },
            Command::Models { query: Vec::new() },
            Command::Config { action: None },
            Command::Config {
                action: Some(ConfigCommand::Path),
            },
            Command::Doctor,
            Command::Completions {
                shell: clap_complete::Shell::Bash,
            },
            Command::Bench { runs: 1 },
            Command::Logs {
                action: None,
                limit: None,
                since: None,
                status: None,
                source: None,
                query: None,
                response: false,
                extract: false,
                stats: false,
            },
            Command::Logs {
                action: Some(LogsAction::Clear),
                limit: None,
                since: None,
                status: None,
                source: None,
                query: None,
                response: false,
                extract: false,
                stats: false,
            },
        ];
        for cmd in &disallowed {
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            assert_eq!(
                check_dry_run(cmd, true, false, &mut stdout, &mut stderr),
                Some(exit::USAGE)
            );
            assert!(stdout.is_empty());
            assert!(std::str::from_utf8(&stderr)
                .unwrap()
                .contains("--dry-run is only supported"));

            stdout.clear();
            stderr.clear();
            assert_eq!(
                check_dry_run(cmd, true, true, &mut stdout, &mut stderr),
                Some(exit::USAGE)
            );
            assert!(stderr.is_empty());
            let v: Value = serde_json::from_slice(&stdout).unwrap();
            assert_eq!(v["ok"], false);
            assert!(v["error"]
                .as_str()
                .unwrap()
                .contains("--dry-run is only supported"));

            assert_eq!(
                check_dry_run(cmd, false, true, &mut stdout, &mut stderr),
                None
            );
        }

        let stream_gen = Command::Gen {
            prompt: Some("hi".into()),
            prompt_file: None,
            context: Vec::new(),
            include_ignored: false,
            system: None,
            system_file: None,
            no_instructions: false,
            code: false,
            max_tokens: None,
            stream: true,
            output: None,
            require_clean_git: false,
            no_undo: false,
            schema: None,
            tpl: TemplateArgs::default(),
            continue_last: false,
            cid: None,
        };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        assert_eq!(
            check_dry_run(&stream_gen, true, false, &mut stdout, &mut stderr),
            Some(exit::USAGE)
        );
        assert!(std::str::from_utf8(&stderr)
            .unwrap()
            .contains("--dry-run cannot be combined with --stream"));

        let normal_gen = Command::Gen {
            prompt: Some("hi".into()),
            prompt_file: None,
            context: Vec::new(),
            include_ignored: false,
            system: None,
            system_file: None,
            no_instructions: false,
            code: false,
            max_tokens: None,
            stream: false,
            output: None,
            require_clean_git: false,
            no_undo: false,
            schema: None,
            tpl: TemplateArgs::default(),
            continue_last: false,
            cid: None,
        };
        assert_eq!(
            check_dry_run(&normal_gen, true, true, &mut stdout, &mut stderr),
            None
        );

        let mcp_cmd = Command::Mcp {
            timeout: VerifyTimeoutArgs {
                verify_timeout: ops::DEFAULT_VERIFY_TIMEOUT_SECS,
            },
        };
        assert_eq!(
            check_dry_run(&mcp_cmd, true, true, &mut stdout, &mut stderr),
            None
        );

        let init_plain = Command::Init {
            global: false,
            force: false,
            mcp: None,
            non_interactive: false,
        };
        assert_eq!(
            check_dry_run(&init_plain, true, true, &mut stdout, &mut stderr),
            None
        );

        let init_mcp = Command::Init {
            global: false,
            force: false,
            mcp: Some(McpHost::Codex),
            non_interactive: false,
        };
        assert_eq!(
            check_dry_run(&init_mcp, true, true, &mut stdout, &mut stderr),
            None
        );
    }

    #[test]
    fn command_capabilities_table_covers_all_subcommands_and_cli_command_is_valid() {
        let cmd = cli_command();
        cmd.clone().debug_assert();
        let comp_cmd = completions_command();
        comp_cmd.clone().debug_assert();

        let mut clap_names: Vec<&str> = cmd.get_subcommands().map(|s| s.get_name()).collect();
        let mut table_names: Vec<&str> = COMMAND_CAPABILITIES.iter().map(|c| c.name).collect();
        clap_names.sort_unstable();
        table_names.sort_unstable();
        assert_eq!(
            clap_names, table_names,
            "COMMAND_CAPABILITIES must match every top-level clap subcommand 1-to-1"
        );

        let mut root_global_ids: Vec<&str> = cmd
            .get_arguments()
            .filter(|a| a.is_global_set())
            .map(|a| a.get_id().as_str())
            .collect();
        let mut spec_ids: Vec<&str> = GLOBAL_FLAGS.iter().map(|&(id, _, _)| id).collect();
        root_global_ids.sort_unstable();
        spec_ids.sort_unstable();
        assert_eq!(
            root_global_ids, spec_ids,
            "GLOBAL_FLAGS must cover every global argument on Cli 1-to-1"
        );

        fn assert_flag_visibility_recursive(
            sub: &clap::Command,
            cap: &CommandCapabilities,
            path: &str,
        ) {
            for &(id, flag, supported) in GLOBAL_FLAGS {
                let hidden = sub
                    .get_arguments()
                    .find(|a| a.get_id() == id)
                    .is_some_and(|a| a.is_hide_set());
                let expected_hidden = !supported(cap);
                assert_eq!(
                    hidden, expected_hidden,
                    "{path}: {flag} hidden={hidden}, expected {expected_hidden}"
                );
            }
            for nested in sub.get_subcommands() {
                let nested_path = format!("{path} {}", nested.get_name());
                assert_flag_visibility_recursive(nested, cap, &nested_path);
            }
        }

        fn assert_completions_presence_recursive(
            sub: &clap::Command,
            cap: &CommandCapabilities,
            path: &str,
        ) {
            for &(id, flag, supported) in GLOBAL_FLAGS {
                let present = sub.get_arguments().any(|a| a.get_id() == id);
                let expected = supported(cap);
                assert_eq!(
                    present, expected,
                    "completions {path}: {flag} present={present}, expected {expected}"
                );
            }
            for nested in sub.get_subcommands() {
                let nested_path = format!("{path} {}", nested.get_name());
                assert_completions_presence_recursive(nested, cap, &nested_path);
            }
        }

        for cap in COMMAND_CAPABILITIES {
            let sub = cmd
                .find_subcommand(cap.name)
                .unwrap_or_else(|| panic!("missing subcommand {}", cap.name));
            assert_flag_visibility_recursive(sub, cap, cap.name);

            let comp_sub = comp_cmd
                .find_subcommand(cap.name)
                .unwrap_or_else(|| panic!("missing completions subcommand {}", cap.name));
            assert_completions_presence_recursive(comp_sub, cap, cap.name);
        }
    }

    #[test]
    fn explicit_cli_flags_rejects_unsupported_and_ignores_default_values() {
        let matches = cli_command()
            .try_get_matches_from(["mercury", "completions", "bash", "--temperature", "0.2"])
            .unwrap();
        let explicit = explicit_cli_flags(&matches);
        assert!(explicit.contains(&"temperature"));
        assert!(!explicit.contains(&"color"));

        let cli = Cli::from_arg_matches(&matches).unwrap();
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        assert_eq!(
            check_usage(
                &cli.command,
                false,
                false,
                false,
                &explicit,
                &mut stdout,
                &mut stderr
            ),
            Some(exit::USAGE)
        );
        assert!(stdout.is_empty());
        assert_eq!(
            String::from_utf8(stderr).unwrap(),
            "mercury: --temperature is not supported for `completions`\n"
        );
    }

    #[test]
    fn mcp_rejects_json_on_stderr_without_touching_stdout() {
        let cmd = Command::Mcp {
            timeout: VerifyTimeoutArgs {
                verify_timeout: ops::DEFAULT_VERIFY_TIMEOUT_SECS,
            },
        };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        assert_eq!(
            check_usage_default(&cmd, false, true, false, &mut stdout, &mut stderr),
            Some(exit::USAGE)
        );
        assert!(
            stdout.is_empty(),
            "mcp --json must never write to stdout, got: {:?}",
            String::from_utf8_lossy(&stdout)
        );
        let err = std::str::from_utf8(&stderr).unwrap();
        assert!(
            err.contains("JSON-RPC") && err.contains("--json"),
            "unexpected stderr: {err}"
        );

        stdout.clear();
        stderr.clear();
        assert_eq!(
            check_usage_default(&cmd, false, false, false, &mut stdout, &mut stderr),
            None
        );
        assert!(stdout.is_empty());
        assert!(stderr.is_empty());
    }

    #[test]
    fn should_emit_json_parse_error_suppresses_mcp_stdout() {
        assert!(!should_emit_json_parse_error([
            "mercury", "mcp", "--json", "--bogus"
        ]));
        assert!(!should_emit_json_parse_error([
            "mercury", "--json", "mcp", "--bogus"
        ]));
        assert!(should_emit_json_parse_error([
            "mercury",
            "--provider",
            "mcp",
            "--json",
            "gen",
            "--bogus"
        ]));
        assert!(should_emit_json_parse_error([
            "mercury",
            "--json",
            "completions",
            "bogus"
        ]));
    }

    #[test]
    fn logs_path_and_clear_reject_filter_flags() {
        for action in [LogsAction::Path, LogsAction::Clear] {
            let ok_cmd = Command::Logs {
                action: Some(action.clone()),
                limit: None,
                since: None,
                status: None,
                source: None,
                query: None,
                response: false,
                extract: false,
                stats: false,
            };
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            assert_eq!(
                check_usage_default(&ok_cmd, false, false, false, &mut stdout, &mut stderr),
                None
            );

            let bad_cases = [
                Command::Logs {
                    action: Some(action.clone()),
                    limit: Some(5),
                    since: None,
                    status: None,
                    source: None,
                    query: None,
                    response: false,
                    extract: false,
                    stats: false,
                },
                Command::Logs {
                    action: Some(action.clone()),
                    limit: None,
                    since: Some("24h".into()),
                    status: None,
                    source: None,
                    query: None,
                    response: false,
                    extract: false,
                    stats: false,
                },
                Command::Logs {
                    action: Some(action.clone()),
                    limit: None,
                    since: None,
                    status: None,
                    source: None,
                    query: None,
                    response: false,
                    extract: false,
                    stats: true,
                },
            ];
            for bad in &bad_cases {
                stdout.clear();
                stderr.clear();
                assert_eq!(
                    check_usage_default(bad, false, false, false, &mut stdout, &mut stderr),
                    Some(exit::USAGE)
                );
                assert!(stdout.is_empty());
                assert!(std::str::from_utf8(&stderr)
                    .unwrap()
                    .contains("cannot be combined with --limit, --since, or --stats"));

                stdout.clear();
                stderr.clear();
                assert_eq!(
                    check_usage_default(bad, false, true, false, &mut stdout, &mut stderr),
                    Some(exit::USAGE)
                );
                assert!(stderr.is_empty());
                let v: Value = serde_json::from_slice(&stdout).unwrap();
                assert_eq!(v["ok"], false);
                assert!(v["error"]
                    .as_str()
                    .unwrap()
                    .contains("cannot be combined with --limit, --since, or --stats"));
            }
        }
    }

    #[test]
    fn logs_validates_new_flag_conflicts() {
        let mk =
            |action, status, source, query: Option<&str>, response, extract, stats| Command::Logs {
                action,
                limit: None,
                since: None,
                status,
                source,
                query: query.map(str::to_string),
                response,
                extract,
                stats,
            };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();

        // New flags rejected with `logs path` and `logs clear`.
        for action in [LogsAction::Path, LogsAction::Clear] {
            let cases = [
                mk(
                    Some(action.clone()),
                    Some(LogStatus::Error),
                    None,
                    None,
                    false,
                    false,
                    false,
                ),
                mk(
                    Some(action.clone()),
                    None,
                    Some(LogSource::Mcp),
                    None,
                    false,
                    false,
                    false,
                ),
                mk(
                    Some(action.clone()),
                    None,
                    None,
                    Some("boom"),
                    false,
                    false,
                    false,
                ),
                mk(Some(action.clone()), None, None, None, true, false, false),
                mk(Some(action.clone()), None, None, None, false, true, false),
            ];
            for cmd in &cases {
                stdout.clear();
                stderr.clear();
                assert_eq!(
                    check_usage_default(cmd, false, false, false, &mut stdout, &mut stderr),
                    Some(exit::USAGE)
                );
                assert!(std::str::from_utf8(&stderr).unwrap().contains(
                    "cannot be combined with --status, --source, --query, --response, or --extract"
                ));
            }
        }

        // `-r/--response` and `-x/--extract` conflict with each other, `--stats`, and `--json`.
        let conflicts = [
            (
                mk(None, None, None, None, true, true, false),
                false,
                "--response and --extract cannot be combined",
            ),
            (
                mk(None, None, None, None, true, false, true),
                false,
                "--response cannot be combined with --stats",
            ),
            (
                mk(None, None, None, None, false, true, true),
                false,
                "--extract cannot be combined with --stats",
            ),
            (
                mk(None, None, None, None, true, false, false),
                true,
                "--response cannot be combined with --json",
            ),
            (
                mk(None, None, None, None, false, true, false),
                true,
                "--extract cannot be combined with --json",
            ),
        ];
        for (cmd, json, expected) in conflicts {
            stdout.clear();
            stderr.clear();
            assert_eq!(
                check_usage_default(&cmd, false, json, false, &mut stdout, &mut stderr),
                Some(exit::USAGE)
            );
            if json {
                let v: Value = serde_json::from_slice(&stdout).unwrap();
                assert_eq!(v["ok"], false);
                assert!(v["error"].as_str().unwrap().contains(expected));
            } else {
                assert!(std::str::from_utf8(&stderr).unwrap().contains(expected));
            }
        }
    }

    #[test]
    fn completions_rejects_json_and_allows_plain_mode() {
        let cmd = Command::Completions {
            shell: clap_complete::Shell::Bash,
        };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        assert_eq!(
            check_usage_default(&cmd, true, true, false, &mut stdout, &mut stderr),
            Some(exit::USAGE)
        );
        assert!(stderr.is_empty());
        let v: Value = serde_json::from_slice(&stdout).unwrap();
        assert_eq!(v["ok"], false);
        assert_eq!(
            v["error"],
            "completions prints a shell script; it cannot be combined with --json"
        );

        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        assert_eq!(
            check_usage_default(&cmd, true, false, false, &mut stdout, &mut stderr),
            None
        );
        assert_eq!(
            check_usage_default(&cmd, false, false, false, &mut stdout, &mut stderr),
            None
        );
        assert!(stdout.is_empty());
        assert!(stderr.is_empty());
    }

    #[test]
    fn should_color_respects_choice_tty_and_no_color() {
        assert!(should_color(ColorChoice::Auto, true, false));
        assert!(!should_color(ColorChoice::Auto, false, false));
        assert!(!should_color(ColorChoice::Auto, true, true));
        assert!(!should_color(ColorChoice::Auto, false, true));

        assert!(should_color(ColorChoice::Always, true, false));
        assert!(should_color(ColorChoice::Always, false, false));
        assert!(should_color(ColorChoice::Always, true, true));
        assert!(should_color(ColorChoice::Always, false, true));

        assert!(!should_color(ColorChoice::Never, true, false));
        assert!(!should_color(ColorChoice::Never, false, false));
        assert!(!should_color(ColorChoice::Never, true, true));
        assert!(!should_color(ColorChoice::Never, false, true));
    }

    #[test]
    fn cli_parses_color_flag_globally() {
        let default_cli = Cli::try_parse_from(["mercury", "providers"]).unwrap();
        assert_eq!(default_cli.global.color, ColorChoice::Auto);

        let always = Cli::try_parse_from(["mercury", "--color", "always", "providers"]).unwrap();
        assert_eq!(always.global.color, ColorChoice::Always);

        let never = Cli::try_parse_from(["mercury", "edit", "a.rs", "-i", "x", "--color", "never"])
            .unwrap();
        assert_eq!(never.global.color, ColorChoice::Never);

        assert!(Cli::try_parse_from(["mercury", "--color", "bogus", "providers"]).is_err());
    }

    #[test]
    fn cli_parses_verbose_flag_and_rejects_quiet_conflict() {
        let default_cli = Cli::try_parse_from(["mercury", "providers"]).unwrap();
        assert!(!default_cli.global.verbose);

        let short = Cli::try_parse_from(["mercury", "-v", "providers"]).unwrap();
        assert!(short.global.verbose);

        let long_after = Cli::try_parse_from(["mercury", "gen", "hi", "--verbose"]).unwrap();
        assert!(long_after.global.verbose);

        assert!(Cli::try_parse_from(["mercury", "-v", "-q", "providers"]).is_err());
        assert!(Cli::try_parse_from(["mercury", "--verbose", "--quiet", "providers"]).is_err());
    }

    #[test]
    fn cli_fill_rejects_empty_or_whitespace_marker() {
        assert!(Cli::try_parse_from(["mercury", "fill", "a.rs", "--marker", ""]).is_err());
        assert!(Cli::try_parse_from(["mercury", "fill", "a.rs", "--marker", "   \t "]).is_err());

        let parsed =
            Cli::try_parse_from(["mercury", "fill", "a.rs", "--marker", "CUSTOM:HOLE"]).unwrap();
        match parsed.command {
            Command::Fill { marker, .. } => assert_eq!(marker, "CUSTOM:HOLE"),
            _ => panic!("expected Command::Fill"),
        }
    }

    #[test]
    fn parse_extra_returns_usage_error_when_missing_equals() {
        let err = parse_extra(&["bad".to_string()]).unwrap_err();
        assert!(
            err.chain().any(|c| c.is::<UsageError>()),
            "expected UsageError in chain, got: {err:#}"
        );
        assert!(err.to_string().contains("KEY=VALUE"));
    }

    #[test]
    fn parse_extra_returns_usage_error_when_key_is_empty() {
        for bad in ["=1", " =1", "\t =true"] {
            let err = parse_extra(&[bad.to_string()]).unwrap_err();
            assert!(
                err.chain().any(|c| c.is::<UsageError>()),
                "expected UsageError in chain for {bad:?}, got: {err:#}"
            );
            let msg = err.to_string();
            assert!(msg.contains("--extra"), "got: {msg}");
            assert!(msg.contains("KEY"), "got: {msg}");
        }
    }

    #[test]
    fn cli_validates_max_cost_flag() {
        for bad in ["0", "-1", "nan", "inf", "-inf"] {
            let err_gen = Cli::try_parse_from(["mercury", "--max-cost", bad, "gen", "hi"])
                .err()
                .unwrap_or_else(|| panic!("expected --max-cost {bad} to fail on gen"))
                .to_string();
            assert!(
                err_gen.contains("finite number greater than 0"),
                "for {bad}, got: {err_gen}"
            );

            let err_bench = Cli::try_parse_from(["mercury", "bench", "--max-cost", bad])
                .err()
                .unwrap_or_else(|| panic!("expected --max-cost {bad} to fail on bench"))
                .to_string();
            assert!(
                err_bench.contains("finite number greater than 0"),
                "for {bad}, got: {err_bench}"
            );
        }

        let ok = Cli::try_parse_from(["mercury", "--max-cost", "0.25", "gen", "hi"]).unwrap();
        assert_eq!(ok.global.max_cost, Some(0.25));
    }

    #[test]
    fn handle_run_error_routes_usage_error_to_code_2_and_runtime_to_code_1() {
        let direct: anyhow::Error = UsageError::new("bad flag").into();
        let wrapped = Err::<(), anyhow::Error>(UsageError::new("bad line").into())
            .context("outer")
            .unwrap_err();
        let runtime = anyhow::anyhow!("connection refused");

        for err in [&direct, &wrapped] {
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            assert_eq!(
                handle_run_error(err, true, &mut stdout, &mut stderr),
                exit::USAGE
            );
            assert!(stderr.is_empty());
            let raw = std::str::from_utf8(&stdout).unwrap();
            assert!(
                raw.contains("\n  \"ok\": false"),
                "JSON usage error should be pretty-printed, got: {raw}"
            );
            let v: Value = serde_json::from_slice(&stdout).unwrap();
            assert_eq!(v["ok"], false);
            assert!(v["error"].as_str().unwrap().contains("bad "));

            stdout.clear();
            assert_eq!(
                handle_run_error(err, false, &mut stdout, &mut stderr),
                exit::USAGE
            );
            assert!(stdout.is_empty());
            assert!(String::from_utf8(stderr).unwrap().starts_with("mercury: "));
        }

        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        assert_eq!(
            handle_run_error(&runtime, true, &mut stdout, &mut stderr),
            exit::ERROR
        );
        assert!(stderr.is_empty());
        let raw = std::str::from_utf8(&stdout).unwrap();
        assert!(
            raw.contains("\n  \"ok\": false"),
            "JSON runtime error should be pretty-printed, got: {raw}"
        );
        let v: Value = serde_json::from_slice(&stdout).unwrap();
        assert_eq!(v["ok"], false);
        assert_eq!(v["error"], "connection refused");

        stdout.clear();
        assert_eq!(
            handle_run_error(&runtime, false, &mut stdout, &mut stderr),
            exit::ERROR
        );
        assert!(stdout.is_empty());
        assert_eq!(
            String::from_utf8(stderr).unwrap(),
            "mercury: error: connection refused\n"
        );
    }

    #[test]
    fn empty_edit_instruction_returns_usage_in_json_and_plain_modes() {
        for instruction in ["", "   \t\n  "] {
            let cmd = Command::Edit {
                files: vec![PathBuf::from("a.rs")],
                filename: None,
                instruction: Some(instruction.into()),
                instruction_file: None,
                lines: None,
                regex: None,
                symbol: None,
                context: Vec::new(),
                include_ignored: false,
                system: None,
                system_file: None,
                no_instructions: false,
                max_tokens: None,
                no_edit_guards: false,
                tpl: TemplateArgs::default(),
                apply: dummy_apply(),
            };
            for is_tty in [true, false] {
                let mut stdout = Vec::new();
                let mut stderr = Vec::new();
                assert_eq!(
                    check_usage_default(&cmd, is_tty, true, false, &mut stdout, &mut stderr),
                    Some(exit::USAGE)
                );
                assert!(stderr.is_empty());
                let v: Value = serde_json::from_slice(&stdout).unwrap();
                assert_eq!(v["ok"], false);
                assert_eq!(v["error"], "empty instruction");

                stdout.clear();
                assert_eq!(
                    check_usage_default(&cmd, is_tty, false, false, &mut stdout, &mut stderr),
                    Some(exit::USAGE)
                );
                assert!(stdout.is_empty());
                assert_eq!(
                    String::from_utf8(stderr).unwrap(),
                    "mercury: empty instruction\n"
                );
            }
        }
    }

    #[test]
    fn gen_json_output_includes_top_level_ok_alongside_existing_fields() {
        let meta = tasks::Meta {
            provider: "stub".into(),
            model: "test-model".into(),
            diffusion: false,
            latency_ms: 12,
            tokens_per_sec: None,
            usage: mercury::provider::Usage::default(),
            fell_back_from: Vec::new(),
            cached: false,
        };
        let complete = tasks::GenResult {
            output: "hello".into(),
            truncated: false,
            meta: meta.clone(),
        };
        let v = serde_json::to_value(GenJsonOutput::new(
            &complete,
            Some("out.txt".into()),
            Some(true),
            Some("a1b2c3d4".into()),
        ))
        .unwrap();
        assert_eq!(v["ok"], true);
        assert_eq!(v["output"], "hello");
        assert_eq!(v["truncated"], false);
        assert_eq!(v["output_path"], "out.txt");
        assert_eq!(v["written"], true);
        assert_eq!(v["conversation_id"], "a1b2c3d4");
        assert_eq!(v["meta"]["provider"], "stub");
        assert!(v.get("error").is_none());
        assert!(v.get("error_code").is_none());
        assert!(v.get("retryable").is_none());

        let truncated = tasks::GenResult {
            output: "cut".into(),
            truncated: true,
            meta,
        };
        let v = serde_json::to_value(GenJsonOutput::new(&truncated, None, None, None)).unwrap();
        assert_eq!(v["ok"], false);
        assert_eq!(v["truncated"], true);
        assert_eq!(v["error"], mercury::OUTPUT_TRUNCATED_MSG);
        assert_eq!(v["error_code"], "output_truncated");
        assert_eq!(v["retryable"], false);
        assert!(v.get("output_path").is_none());
        assert!(v.get("written").is_none());
        assert!(v.get("conversation_id").is_none());
    }

    #[test]
    fn init_rejects_config_combined_with_global() {
        let cmd = Command::Init {
            global: true,
            force: false,
            mcp: None,
            non_interactive: false,
        };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        assert_eq!(
            check_usage_default(&cmd, false, true, true, &mut stdout, &mut stderr),
            Some(exit::USAGE)
        );
        assert!(stderr.is_empty());
        let v: Value = serde_json::from_slice(&stdout).unwrap();
        assert_eq!(v["ok"], false);
        assert_eq!(v["error"], "init cannot combine --config with --global");

        stdout.clear();
        assert_eq!(
            check_usage_default(&cmd, false, false, true, &mut stdout, &mut stderr),
            Some(exit::USAGE)
        );
        assert!(stdout.is_empty());
        assert_eq!(
            String::from_utf8(stderr).unwrap(),
            "mercury: init cannot combine --config with --global\n"
        );

        let local_init = Command::Init {
            global: false,
            force: false,
            mcp: None,
            non_interactive: false,
        };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        assert_eq!(
            check_usage_default(&local_init, false, false, true, &mut stdout, &mut stderr),
            None
        );
        assert_eq!(
            check_usage_default(&cmd, false, false, false, &mut stdout, &mut stderr),
            None
        );

        let mcp_init = Command::Init {
            global: false,
            force: false,
            mcp: Some(McpHost::Claude),
            non_interactive: false,
        };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        assert_eq!(
            check_usage_default(&mcp_init, false, false, true, &mut stdout, &mut stderr),
            None
        );
        assert!(stdout.is_empty());
        assert!(stderr.is_empty());

        let mcp_global_init = Command::Init {
            global: true,
            force: false,
            mcp: Some(McpHost::Claude),
            non_interactive: false,
        };
        assert_eq!(
            check_usage_default(
                &mcp_global_init,
                false,
                false,
                true,
                &mut stdout,
                &mut stderr
            ),
            None
        );
        assert!(stdout.is_empty());
        assert!(stderr.is_empty());
    }

    #[test]
    fn parse_confirm_reply_handles_all_actions_and_defaults() {
        assert_eq!(parse_confirm_reply(""), Some(ConfirmAction::No));
        assert_eq!(parse_confirm_reply("   \n"), Some(ConfirmAction::No));
        assert_eq!(parse_confirm_reply("n\n"), Some(ConfirmAction::No));
        assert_eq!(parse_confirm_reply("NO\r\n"), Some(ConfirmAction::No));
        assert_eq!(parse_confirm_reply("y\n"), Some(ConfirmAction::Yes));
        assert_eq!(parse_confirm_reply("YES"), Some(ConfirmAction::Yes));
        assert_eq!(parse_confirm_reply("a"), Some(ConfirmAction::All));
        assert_eq!(parse_confirm_reply("All\n"), Some(ConfirmAction::All));
        assert_eq!(parse_confirm_reply("q"), Some(ConfirmAction::Quit));
        assert_eq!(parse_confirm_reply("QUIT\n"), Some(ConfirmAction::Quit));
        assert_eq!(parse_confirm_reply("maybe"), None);
    }

    #[tokio::test]
    async fn confirm_file_changes_handles_yes_no_enter_all_quit_eof_retry_and_skips() {
        let diff = "--- a.rs\n+++ a.rs\n@@ -1 +1 @@\n-old\n+new\n";
        let entries = [
            ConfirmCandidate {
                path: "a.rs",
                ok: true,
                changed: true,
                diff,
            },
            ConfirmCandidate {
                path: "unchanged.rs",
                ok: true,
                changed: false,
                diff: "",
            },
            ConfirmCandidate {
                path: "failed.rs",
                ok: false,
                changed: true,
                diff,
            },
            ConfirmCandidate {
                path: "b.rs",
                ok: true,
                changed: true,
                diff,
            },
            ConfirmCandidate {
                path: "c.rs",
                ok: true,
                changed: true,
                diff,
            },
            ConfirmCandidate {
                path: "d.rs",
                ok: true,
                changed: true,
                diff,
            },
        ];

        // Invalid input retries, Enter skips b.rs, `a` approves c.rs and d.rs without prompting d.rs.
        let mut input = std::io::Cursor::new(b"x\ny\n\na\n".as_slice());
        let mut err = Vec::new();
        let selected = confirm_candidates(&entries, false, &mut input, &mut err, &mut None).await;
        assert_eq!(selected, vec![true, false, false, false, true, true]);
        let prompt_out = String::from_utf8(err).unwrap();
        assert!(prompt_out.contains("Apply changes to a.rs (+1/-1)? [y/N/a/q] "));
        assert!(prompt_out.contains("please answer y, n, a, or q"));
        assert!(prompt_out.contains("Apply changes to b.rs (+1/-1)? [y/N/a/q] "));
        assert!(prompt_out.contains("Apply changes to c.rs (+1/-1)? [y/N/a/q] "));
        assert!(!prompt_out.contains("Apply changes to d.rs"));
        assert!(!prompt_out.contains("unchanged.rs"));
        assert!(!prompt_out.contains("failed.rs"));

        // `q` stops prompting remaining files.
        let mut input = std::io::Cursor::new(b"y\nq\n".as_slice());
        let mut err = Vec::new();
        let selected = confirm_candidates(&entries, true, &mut input, &mut err, &mut None).await;
        assert_eq!(selected, vec![true, false, false, false, false, false]);
        let colored_out = String::from_utf8(err).unwrap();
        assert!(colored_out.contains("\x1b["));
        assert!(!colored_out.contains("Apply changes to c.rs"));

        // EOF immediately leaves remaining files unselected.
        let mut input = std::io::Cursor::new(b"".as_slice());
        let mut err = Vec::new();
        let selected = confirm_candidates(&entries, false, &mut input, &mut err, &mut None).await;
        assert_eq!(selected, vec![false; 6]);
    }

    #[tokio::test]
    async fn confirm_candidates_returns_all_false_on_shutdown() {
        use tokio::io::AsyncWriteExt;

        let diff = "--- a.rs\n+++ a.rs\n@@ -1 +1 @@\n-old\n+new\n";
        let entries = [
            ConfirmCandidate {
                path: "a.rs",
                ok: true,
                changed: true,
                diff,
            },
            ConfirmCandidate {
                path: "b.rs",
                ok: true,
                changed: true,
                diff,
            },
        ];

        // Approve file 1, then fire SIGINT while blocked on file 2: all selections must be false.
        let (mut writer_end, reader_end) = tokio::io::duplex(64);
        writer_end.write_all(b"y\n").await.unwrap();
        let mut input = tokio::io::BufReader::new(reader_end);
        let mut err = Vec::new();
        let (tx, rx) = tokio::sync::watch::channel(None);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            let _ = tx.send(Some(exit::SIGINT));
        });
        let started = std::time::Instant::now();
        let selected =
            confirm_candidates(&entries, false, &mut input, &mut err, &mut Some(rx)).await;
        assert_eq!(selected, vec![false, false]);
        assert!(started.elapsed() < Duration::from_secs(1));
        let prompt_out = String::from_utf8(err).unwrap();
        assert!(prompt_out.contains("Apply changes to a.rs"));
        assert!(prompt_out.contains("Apply changes to b.rs"));

        // Pre-signaled shutdown returns all false immediately without prompting.
        let (_writer2, reader2) = tokio::io::duplex(64);
        let mut input2 = tokio::io::BufReader::new(reader2);
        let mut err2 = Vec::new();
        let (_tx2, rx2) = tokio::sync::watch::channel(Some(exit::SIGTERM));
        let selected2 =
            confirm_candidates(&entries, false, &mut input2, &mut err2, &mut Some(rx2)).await;
        assert_eq!(selected2, vec![false, false]);
        assert!(err2.is_empty());
    }

    #[test]
    fn check_usage_validates_confirm_preconditions() {
        let mut confirm_apply = dummy_apply();
        confirm_apply.confirm = true;

        let edit_cmd = Command::Edit {
            files: vec![PathBuf::from("a.rs")],
            filename: None,
            instruction: Some("update".into()),
            instruction_file: None,
            lines: None,
            regex: None,
            symbol: None,
            context: Vec::new(),
            include_ignored: false,
            system: None,
            system_file: None,
            no_instructions: false,
            max_tokens: None,
            no_edit_guards: false,
            tpl: TemplateArgs::default(),
            apply: confirm_apply.clone(),
        };
        let fill_cmd = Command::Fill {
            files: vec![PathBuf::from("a.rs")],
            filename: None,
            hint: None,
            instruction_file: None,
            marker: tasks::DEFAULT_FILL_MARKER.into(),
            context: Vec::new(),
            include_ignored: false,
            system: None,
            system_file: None,
            no_instructions: false,
            max_tokens: None,
            tpl: TemplateArgs::default(),
            watch: false,
            interval_ms: watch::DEFAULT_INTERVAL_MS,
            apply: confirm_apply.clone(),
        };
        let batch_file_cmd = Command::Batch {
            file: Some(PathBuf::from("jobs.jsonl")),
            no_instructions: false,
            no_edit_guards: false,
            failed_out: None,
            fail_fast: false,
            apply: confirm_apply.clone(),
        };

        // 1. --confirm + --json fails with exit 2 (even on TTY).
        for cmd in [&edit_cmd, &fill_cmd, &batch_file_cmd] {
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            assert_eq!(
                check_usage(cmd, true, true, false, &[], &mut stdout, &mut stderr),
                Some(exit::USAGE)
            );
            let v: Value = serde_json::from_slice(&stdout).unwrap();
            assert_eq!(v["error"], "--confirm cannot be combined with --json");
        }

        // 2. Non-TTY stdin fails with exit 2.
        for cmd in [&edit_cmd, &fill_cmd, &batch_file_cmd] {
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            assert_eq!(
                check_usage(cmd, false, false, false, &[], &mut stdout, &mut stderr),
                Some(exit::USAGE)
            );
            assert!(String::from_utf8(stderr)
                .unwrap()
                .contains("interactive terminal"));
        }

        // 3. TTY stdin without --json is allowed.
        for cmd in [&edit_cmd, &fill_cmd, &batch_file_cmd] {
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            assert_eq!(
                check_usage(cmd, true, false, false, &[], &mut stdout, &mut stderr),
                None
            );
        }

        // 4. edit -i - --confirm fails on both TTY and non-TTY.
        let edit_stdin_instr = Command::Edit {
            files: vec![PathBuf::from("a.rs")],
            filename: None,
            instruction: Some("-".into()),
            instruction_file: None,
            lines: None,
            regex: None,
            symbol: None,
            context: Vec::new(),
            include_ignored: false,
            system: None,
            system_file: None,
            no_instructions: false,
            max_tokens: None,
            no_edit_guards: false,
            tpl: TemplateArgs::default(),
            apply: confirm_apply.clone(),
        };
        for tty in [false, true] {
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            assert_eq!(
                check_usage(
                    &edit_stdin_instr,
                    tty,
                    false,
                    false,
                    &[],
                    &mut stdout,
                    &mut stderr
                ),
                Some(exit::USAGE)
            );
            assert!(String::from_utf8(stderr).unwrap().contains("-i -"));
        }

        // 4b. edit - --confirm and fill - --confirm fail on both TTY and non-TTY.
        let edit_stdin_target = Command::Edit {
            files: vec![PathBuf::from("-")],
            filename: None,
            instruction: Some("update".into()),
            instruction_file: None,
            lines: None,
            regex: None,
            symbol: None,
            context: Vec::new(),
            include_ignored: false,
            system: None,
            system_file: None,
            no_instructions: false,
            max_tokens: None,
            no_edit_guards: false,
            tpl: TemplateArgs::default(),
            apply: confirm_apply.clone(),
        };
        let fill_stdin_target = Command::Fill {
            files: vec![PathBuf::from("-")],
            filename: None,
            hint: None,
            instruction_file: None,
            marker: tasks::DEFAULT_FILL_MARKER.into(),
            context: Vec::new(),
            include_ignored: false,
            system: None,
            system_file: None,
            no_instructions: false,
            max_tokens: None,
            tpl: TemplateArgs::default(),
            watch: false,
            interval_ms: watch::DEFAULT_INTERVAL_MS,
            apply: confirm_apply.clone(),
        };
        for cmd in [&edit_stdin_target, &fill_stdin_target] {
            for tty in [false, true] {
                let mut stdout = Vec::new();
                let mut stderr = Vec::new();
                assert_eq!(
                    check_usage(cmd, tty, false, false, &[], &mut stdout, &mut stderr),
                    Some(exit::USAGE)
                );
                assert!(String::from_utf8(stderr).unwrap().contains("stdin (-)"));
            }
        }

        // 5. batch reading from stdin (None or "-") with --confirm fails.
        for file in [None, Some(PathBuf::from("-"))] {
            let batch_stdin = Command::Batch {
                file,
                no_instructions: false,
                no_edit_guards: false,
                failed_out: None,
                fail_fast: false,
                apply: confirm_apply.clone(),
            };
            for tty in [false, true] {
                let mut stdout = Vec::new();
                let mut stderr = Vec::new();
                assert_eq!(
                    check_usage(
                        &batch_stdin,
                        tty,
                        false,
                        false,
                        &[],
                        &mut stdout,
                        &mut stderr
                    ),
                    Some(exit::USAGE)
                );
                assert!(String::from_utf8(stderr).unwrap().contains("stdin"));
            }
        }

        // 5b. fill --watch --confirm fails on both TTY and non-TTY.
        let fill_watch_confirm = Command::Fill {
            files: vec![PathBuf::from(".")],
            filename: None,
            hint: None,
            instruction_file: None,
            marker: tasks::DEFAULT_FILL_MARKER.into(),
            context: Vec::new(),
            include_ignored: false,
            system: None,
            system_file: None,
            no_instructions: false,
            max_tokens: None,
            watch: true,
            interval_ms: watch::DEFAULT_INTERVAL_MS,
            tpl: TemplateArgs::default(),
            apply: confirm_apply.clone(),
        };
        for tty in [false, true] {
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            assert_eq!(
                check_usage(
                    &fill_watch_confirm,
                    tty,
                    false,
                    false,
                    &[],
                    &mut stdout,
                    &mut stderr
                ),
                Some(exit::USAGE)
            );
            assert!(String::from_utf8(stderr).unwrap().contains("fill --watch"));
        }

        // 6. clap rejects --confirm combined with --write.
        for args in [
            vec!["mercury", "edit", "a.rs", "-i", "x", "--confirm", "--write"],
            vec!["mercury", "fill", "a.rs", "--confirm", "--write"],
            vec!["mercury", "batch", "jobs.jsonl", "--confirm", "--write"],
        ] {
            assert!(
                cli_command().try_get_matches_from(args).is_err(),
                "expected --confirm --write conflict"
            );
        }
    }

    #[test]
    fn progress_suppression_requires_tty_and_no_conflicting_flags() {
        assert!(should_show_progress(true, false, false, false, false));
        assert!(!should_show_progress(false, false, false, false, false));
        assert!(!should_show_progress(true, true, false, false, false));
        assert!(!should_show_progress(true, false, true, false, false));
        assert!(!should_show_progress(true, false, false, true, false));
        assert!(!should_show_progress(true, false, false, false, true));
    }

    #[test]
    fn progress_label_truncates_long_paths_ids_and_newlines_safely() {
        assert_eq!(truncate_progress_label("src/main.rs", 40), "src/main.rs");
        assert_eq!(
            truncate_progress_label("line1\nline2\rline3", 40),
            "line1 line2 line3"
        );
        let long_path = "a/very/deeply/nested/directory/structure/with/file.rs";
        let truncated_path = truncate_progress_label(long_path, 20);
        assert_eq!(truncated_path.chars().count(), 20);
        assert!(truncated_path.starts_with("..."));
        assert!(truncated_path.ends_with("with/file.rs"));

        let long_id = "job-identifier-with-unicode-🦀-suffix-that-is-very-long";
        let truncated_id = truncate_progress_label(long_id, 20);
        assert_eq!(truncated_id.chars().count(), 20);
        assert!(truncated_id.ends_with("..."));
    }

    #[test]
    fn progress_line_formats_counts_percent_failures_elapsed_and_label() {
        let ev = ProgressEvent {
            completed: 3,
            total: 10,
            failed: 1,
            label: "src/ops.rs".to_string(),
        };
        let line = format_progress_line(&ev, Duration::from_millis(1250));
        assert_eq!(line, "mercury: 3/10 (30%) · 1 failed · 1.2s · src/ops.rs");
    }

    #[test]
    fn tty_progress_renders_and_clears_on_finish_without_duplicate_drop_clear() {
        let mut buf: Vec<u8> = Vec::new();
        {
            let mut p = TtyProgress::with_writer(true, std::time::Instant::now(), &mut buf);
            p.update(&ProgressEvent {
                completed: 1,
                total: 2,
                failed: 0,
                label: "a.rs".to_string(),
            });
            p.finish();
        }
        let out = String::from_utf8(buf).unwrap();
        assert!(out.starts_with("\r\x1b[2Kmercury: 1/2 (50%) · 0 failed · "));
        assert!(out.contains(" · a.rs"));
        assert!(out.ends_with("\r\x1b[2K"));
        assert_eq!(out.matches("\r\x1b[2K").count(), 2);
    }

    #[test]
    fn tty_progress_clears_on_drop_and_skips_when_disabled_or_empty() {
        let mut dropped_buf: Vec<u8> = Vec::new();
        {
            let mut p = TtyProgress::with_writer(true, std::time::Instant::now(), &mut dropped_buf);
            p.update(&ProgressEvent {
                completed: 1,
                total: 1,
                failed: 1,
                label: "err.rs".to_string(),
            });
            // Drop without explicit finish() must still clear the stderr line.
        }
        let dropped_out = String::from_utf8(dropped_buf).unwrap();
        assert!(dropped_out.ends_with("\r\x1b[2K"));
        assert_eq!(dropped_out.matches("\r\x1b[2K").count(), 2);

        let mut disabled_buf: Vec<u8> = Vec::new();
        {
            let mut p =
                TtyProgress::with_writer(false, std::time::Instant::now(), &mut disabled_buf);
            p.update(&ProgressEvent {
                completed: 1,
                total: 2,
                failed: 0,
                label: "a.rs".to_string(),
            });
            p.finish();
        }
        assert!(disabled_buf.is_empty());

        let mut empty_buf: Vec<u8> = Vec::new();
        {
            let mut p = TtyProgress::with_writer(true, std::time::Instant::now(), &mut empty_buf);
            p.update(&ProgressEvent {
                completed: 0,
                total: 0,
                failed: 0,
                label: String::new(),
            });
            p.finish();
        }
        assert!(empty_buf.is_empty());
    }

    #[test]
    fn edit_and_fill_stdin_usage_validation() {
        let make_edit = |files: Vec<&str>,
                         filename: Option<&str>,
                         instruction: &str,
                         write: bool,
                         verify: Option<&str>| Command::Edit {
            files: files.into_iter().map(PathBuf::from).collect(),
            filename: filename.map(PathBuf::from),
            instruction: Some(instruction.into()),
            instruction_file: None,
            lines: None,
            regex: None,
            symbol: None,
            context: Vec::new(),
            include_ignored: false,
            system: None,
            system_file: None,
            no_instructions: false,
            max_tokens: None,
            no_edit_guards: false,
            tpl: TemplateArgs::default(),
            apply: ApplyArgs {
                write,
                confirm: false,
                verify: verify.map(str::to_string),
                verify_retries: 0,
                require_clean_git: false,
                auto_commit: false,
                no_auto_commit: false,
                commit_message: None,
                no_undo: false,
                timeout: VerifyTimeoutArgs {
                    verify_timeout: ops::DEFAULT_VERIFY_TIMEOUT_SECS,
                },
            },
        };
        let make_fill = |files: Vec<&str>,
                         filename: Option<&str>,
                         write: bool,
                         verify: Option<&str>| Command::Fill {
            files: files.into_iter().map(PathBuf::from).collect(),
            filename: filename.map(PathBuf::from),
            hint: None,
            instruction_file: None,
            marker: tasks::DEFAULT_FILL_MARKER.into(),
            context: Vec::new(),
            include_ignored: false,
            system: None,
            system_file: None,
            no_instructions: false,
            max_tokens: None,
            tpl: TemplateArgs::default(),
            watch: false,
            interval_ms: watch::DEFAULT_INTERVAL_MS,
            apply: ApplyArgs {
                write,
                confirm: false,
                verify: verify.map(str::to_string),
                verify_retries: 0,
                require_clean_git: false,
                auto_commit: false,
                no_auto_commit: false,
                commit_message: None,
                no_undo: false,
                timeout: VerifyTimeoutArgs {
                    verify_timeout: ops::DEFAULT_VERIFY_TIMEOUT_SECS,
                },
            },
        };

        let invalid_cases: Vec<(Command, bool, &str)> = vec![
            (
                make_edit(vec!["-"], None, "add comment", false, None),
                true,
                "edit - needs target source on stdin",
            ),
            (
                make_edit(vec!["-"], None, "-", false, None),
                false,
                "edit cannot read both the target file (`-`) and --instruction (`-`) from stdin",
            ),
            (
                make_edit(vec!["-", "a.rs"], None, "add comment", false, None),
                false,
                "edit cannot combine stdin (`-`) with other file paths",
            ),
            (
                make_edit(vec!["-"], None, "add comment", true, None),
                false,
                "edit with stdin (`-`) cannot be combined with --write or --verify",
            ),
            (
                make_edit(vec!["-"], None, "add comment", false, Some("true")),
                false,
                "edit with stdin (`-`) cannot be combined with --write or --verify",
            ),
            (
                make_edit(vec!["a.rs"], Some("b.rs"), "add comment", false, None),
                false,
                "--filename can only be used when reading from stdin (`-`)",
            ),
            (
                make_edit(vec!["-"], Some(""), "add comment", false, None),
                false,
                "--filename must not be empty",
            ),
            (
                make_fill(vec!["-"], None, false, None),
                true,
                "fill - needs target source on stdin",
            ),
            (
                make_fill(vec!["-", "a.rs"], None, false, None),
                false,
                "fill cannot combine stdin (`-`) with other file paths",
            ),
            (
                make_fill(vec!["-"], None, true, None),
                false,
                "fill with stdin (`-`) cannot be combined with --write or --verify",
            ),
            (
                make_fill(vec!["-"], None, false, Some("true")),
                false,
                "fill with stdin (`-`) cannot be combined with --write or --verify",
            ),
            (
                make_fill(vec!["a.rs"], Some("b.rs"), false, None),
                false,
                "--filename can only be used when reading from stdin (`-`)",
            ),
        ];

        for (cmd, is_tty, expected) in invalid_cases {
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            assert_eq!(
                check_usage(&cmd, is_tty, true, false, &[], &mut stdout, &mut stderr),
                Some(exit::USAGE)
            );
            assert!(stderr.is_empty());
            let v: Value = serde_json::from_slice(&stdout).unwrap();
            assert_eq!(v["ok"], false);
            assert_eq!(v["error"], expected);

            stdout.clear();
            assert_eq!(
                check_usage(&cmd, is_tty, false, false, &[], &mut stdout, &mut stderr),
                Some(exit::USAGE)
            );
            assert!(stdout.is_empty());
            assert_eq!(
                String::from_utf8(stderr).unwrap(),
                format!("mercury: {expected}\n")
            );
        }

        // Valid piped stdin invocations pass usage checks.
        for valid in [
            make_edit(vec!["-"], Some("src/lib.rs"), "add comment", false, None),
            make_edit(vec!["-"], None, "add comment", false, None),
            make_fill(vec!["-"], Some("src/lib.rs"), false, None),
            make_fill(vec!["-"], None, false, None),
        ] {
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            assert_eq!(
                check_usage(&valid, false, false, false, &[], &mut stdout, &mut stderr),
                None
            );
        }
    }

    #[test]
    fn init_parses_non_interactive_aliases() {
        for args in [
            ["mercury", "init", "--non-interactive"],
            ["mercury", "init", "--yes"],
            ["mercury", "init", "-y"],
        ] {
            let parsed = Cli::try_parse_from(args).unwrap();
            assert!(matches!(
                parsed.command,
                Command::Init {
                    non_interactive: true,
                    ..
                }
            ));
        }
    }

    #[test]
    fn models_and_providers_cli_flags_parse_cleanly() {
        let m = cli_command()
            .try_get_matches_from(["mercury", "models", "-q", "llama", "--query", "8b"])
            .unwrap();
        let parsed = Cli::from_arg_matches(&m).unwrap();
        assert!(!parsed.global.quiet);
        assert!(matches!(
            parsed.command,
            Command::Models { ref query } if query == &vec!["llama".to_string(), "8b".to_string()]
        ));

        let m_quiet_before = cli_command()
            .try_get_matches_from(["mercury", "-q", "models", "-q", "foo"])
            .unwrap();
        let parsed_qb = Cli::from_arg_matches(&m_quiet_before).unwrap();
        assert!(parsed_qb.global.quiet);
        assert!(matches!(
            parsed_qb.command,
            Command::Models { ref query } if query == &vec!["foo".to_string()]
        ));

        let m_quiet_after = cli_command()
            .try_get_matches_from(["mercury", "models", "--quiet"])
            .unwrap();
        let parsed_qa = Cli::from_arg_matches(&m_quiet_after).unwrap();
        assert!(parsed_qa.global.quiet);

        let m_prov = cli_command()
            .try_get_matches_from(["mercury", "providers", "--models"])
            .unwrap();
        let parsed_prov = Cli::from_arg_matches(&m_prov).unwrap();
        assert!(matches!(
            parsed_prov.command,
            Command::Providers { models: true }
        ));
    }

    #[test]
    fn matches_model_queries_is_case_insensitive_and_requires_all_terms() {
        assert!(matches_model_queries("meta-llama/Llama-3.1-8B", &[]));
        assert!(matches_model_queries(
            "meta-llama/Llama-3.1-8B",
            &["LLAMA".into(), "8b".into()]
        ));
        assert!(!matches_model_queries(
            "meta-llama/Llama-3.1-8B",
            &["llama".into(), "70b".into()]
        ));
    }

    #[test]
    fn format_live_models_summary_warns_only_when_configured_model_is_absent() {
        assert_eq!(
            format_live_models_summary(&[], "missing-model"),
            "(none)  [configured `missing-model` not listed]"
        );

        let short: Vec<String> = vec!["alpha".into(), "beta".into()];
        assert_eq!(format_live_models_summary(&short, "beta"), "alpha, beta*");
        assert_eq!(
            format_live_models_summary(&short, "gamma"),
            "alpha, beta  [configured `gamma` not listed]"
        );

        let long: Vec<String> = vec![
            "m1".into(),
            "m2".into(),
            "m3".into(),
            "m4".into(),
            "m5".into(),
            "m6".into(),
            "z-configured".into(),
        ];
        assert_eq!(
            format_live_models_summary(&long, "z-configured"),
            "m1, m2, m3, m4, m5 (+2 more; 7 total)"
        );
        assert_eq!(
            format_live_models_summary(&long, "absent-model"),
            "m1, m2, m3, m4, m5 (+2 more; 7 total)  [configured `absent-model` not listed]"
        );
    }

    #[test]
    fn file_flags_clap_parsing_and_conflicts() {
        // Valid combinations
        let parsed = Cli::try_parse_from([
            "mercury",
            "gen",
            "--prompt-file",
            "prompt.txt",
            "--system-file",
            "system.txt",
        ])
        .unwrap();
        assert!(matches!(
            parsed.command,
            Command::Gen {
                prompt: None,
                prompt_file: Some(ref p),
                system: None,
                system_file: Some(ref s),
                ..
            } if p == Path::new("prompt.txt") && s == Path::new("system.txt")
        ));

        let parsed = Cli::try_parse_from([
            "mercury",
            "edit",
            "a.rs",
            "--instruction-file",
            "inst.txt",
            "--system-file",
            "sys.txt",
        ])
        .unwrap();
        assert!(matches!(
            parsed.command,
            Command::Edit {
                instruction: None,
                instruction_file: Some(ref i),
                system: None,
                system_file: Some(ref s),
                ..
            } if i == Path::new("inst.txt") && s == Path::new("sys.txt")
        ));

        let parsed = Cli::try_parse_from([
            "mercury",
            "fill",
            "a.rs",
            "--instruction-file",
            "hint.txt",
            "--system-file",
            "sys.txt",
        ])
        .unwrap();
        assert!(matches!(
            parsed.command,
            Command::Fill {
                hint: None,
                instruction_file: Some(ref i),
                system: None,
                system_file: Some(ref s),
                ..
            } if i == Path::new("hint.txt") && s == Path::new("sys.txt")
        ));

        // Conflict and missing-required rejections
        for bad_args in [
            vec!["mercury", "gen", "inline", "--prompt-file", "p.txt"],
            vec![
                "mercury",
                "gen",
                "inline",
                "--system",
                "s",
                "--system-file",
                "s.txt",
            ],
            vec!["mercury", "edit", "a.rs"],
            vec![
                "mercury",
                "edit",
                "a.rs",
                "-i",
                "inline",
                "--instruction-file",
                "i.txt",
            ],
            vec![
                "mercury",
                "edit",
                "a.rs",
                "-i",
                "inline",
                "--system",
                "s",
                "--system-file",
                "s.txt",
            ],
            vec![
                "mercury",
                "fill",
                "a.rs",
                "--hint",
                "inline",
                "--instruction-file",
                "h.txt",
            ],
            vec![
                "mercury",
                "fill",
                "a.rs",
                "--system",
                "s",
                "--system-file",
                "s.txt",
            ],
        ] {
            assert!(
                Cli::try_parse_from(&bad_args).is_err(),
                "expected clap to reject {bad_args:?}"
            );
        }
    }

    #[test]
    fn check_usage_allows_prompt_file_and_instruction_file_with_confirm_and_stdin_target() {
        let gen_prompt_file = Command::Gen {
            prompt: None,
            prompt_file: Some(PathBuf::from("prompt.txt")),
            context: Vec::new(),
            include_ignored: false,
            system: None,
            system_file: None,
            no_instructions: false,
            code: false,
            schema: None,
            max_tokens: None,
            stream: false,
            output: None,
            tpl: TemplateArgs::default(),
            continue_last: false,
            cid: None,
            require_clean_git: false,
            no_undo: false,
        };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        assert_eq!(
            check_usage(
                &gen_prompt_file,
                true,
                false,
                false,
                &[],
                &mut stdout,
                &mut stderr
            ),
            None
        );

        let mut confirm_apply = dummy_apply();
        confirm_apply.confirm = true;
        let edit_inst_file_confirm = Command::Edit {
            files: vec![PathBuf::from("a.rs")],
            filename: None,
            instruction: None,
            instruction_file: Some(PathBuf::from("inst.txt")),
            lines: None,
            regex: None,
            symbol: None,
            context: Vec::new(),
            include_ignored: false,
            system: None,
            system_file: None,
            no_instructions: false,
            max_tokens: None,
            no_edit_guards: false,
            tpl: TemplateArgs::default(),
            apply: confirm_apply,
        };
        assert_eq!(
            check_usage(
                &edit_inst_file_confirm,
                true,
                false,
                false,
                &[],
                &mut stdout,
                &mut stderr
            ),
            None
        );

        let edit_stdin_target_inst_file = Command::Edit {
            files: vec![PathBuf::from("-")],
            filename: Some(PathBuf::from("src/lib.rs")),
            instruction: None,
            instruction_file: Some(PathBuf::from("inst.txt")),
            lines: None,
            regex: None,
            symbol: None,
            context: Vec::new(),
            include_ignored: false,
            system: None,
            system_file: None,
            no_instructions: false,
            max_tokens: None,
            no_edit_guards: false,
            tpl: TemplateArgs::default(),
            apply: dummy_apply(),
        };
        assert_eq!(
            check_usage(
                &edit_stdin_target_inst_file,
                false,
                false,
                false,
                &[],
                &mut stdout,
                &mut stderr
            ),
            None
        );
        assert!(stdout.is_empty());
        assert!(stderr.is_empty());
    }

    #[test]
    fn read_prompt_file_validates_missing_and_invalid_utf8() {
        let dir = tempfile::tempdir().unwrap();
        let valid = dir.path().join("ok.txt");
        std::fs::write(&valid, "line 1\nline 2\n").unwrap();
        assert_eq!(
            read_prompt_file("--prompt-file", &valid).unwrap(),
            "line 1\nline 2\n"
        );

        let missing = dir.path().join("does-not-exist.txt");
        let err = read_prompt_file("--prompt-file", &missing).unwrap_err();
        assert!(err.contains("--prompt-file"));
        assert!(err.contains("does-not-exist.txt"));

        let bad_utf8 = dir.path().join("bad.bin");
        std::fs::write(&bad_utf8, [0xff, 0xfe, 0x00]).unwrap();
        let err = read_prompt_file("--system-file", &bad_utf8).unwrap_err();
        assert!(err.contains("--system-file"));
        assert!(err.contains("bad.bin"));
    }
}
