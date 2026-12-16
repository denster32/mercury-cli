use std::ffi::OsStr;
use std::io::{IsTerminal, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use serde_json::{json, Value};

use mercury::batch;
use mercury::config::{self, Config};
use mercury::contract;
use mercury::mcp;
use mercury::ops::{self, FileJob, FileTask, RunOptions, RunReport};
use mercury::provider::{ChatOptions, Client, Ledger, Message};
use mercury::tasks::{self, GenRequest};

/// Exit codes are part of the agent-facing contract.
mod exit {
    pub const OK: u8 = 0;
    pub const ERROR: u8 = 1;
    pub const USAGE: u8 = 2;
    pub const VERIFY_FAILED: u8 = 3;
    pub const PARTIAL: u8 = 4;
}

#[derive(Parser)]
#[command(
    name = "mercury",
    version,
    about = "Fast, cheap code-generation worker for AI agents (diffusion LLMs first, any OpenAI-compatible API as fallback)",
    after_help = "Exit codes: 0 ok · 1 error · 2 usage · 3 verify failed (changes rolled back) · 4 some jobs failed\n\
Docs: https://github.com/denster32/mercury-cli#readme"
)]
struct Cli {
    #[command(flatten)]
    global: Global,
    #[command(subcommand)]
    command: Command,
}

#[derive(Args, Clone)]
struct Global {
    /// Provider name (local, zenmux, openrouter, or one from config). Default: config, else auto.
    #[arg(short, long, global = true, env = "MERCURY_PROVIDER")]
    provider: Option<String>,
    /// Override the provider's model id.
    #[arg(short, long, global = true, env = "MERCURY_MODEL")]
    model: Option<String>,
    /// Use this config file instead of the global + project config.
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    /// Emit machine-readable JSON on stdout.
    #[arg(long, global = true)]
    json: bool,
    /// Suppress the stats line on stderr.
    #[arg(short, long, global = true)]
    quiet: bool,
    /// Stop issuing requests once this invocation has spent this many USD.
    #[arg(long, global = true)]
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
}

#[derive(Subcommand)]
enum Command {
    /// Generate text or code from a prompt (reads stdin when PROMPT is omitted or `-`).
    Gen {
        prompt: Option<String>,
        /// Context file to include (repeatable).
        #[arg(short, long = "context")]
        context: Vec<PathBuf>,
        /// System prompt.
        #[arg(long)]
        system: Option<String>,
        /// Return only the code from the first fenced block.
        #[arg(long)]
        code: bool,
        #[arg(long)]
        max_tokens: Option<u32>,
    },
    /// Apply one instruction to one or more files (in parallel). Prints diffs unless --write.
    Edit {
        #[arg(required = true)]
        files: Vec<PathBuf>,
        /// The change to make (`-` reads it from stdin).
        #[arg(short, long)]
        instruction: String,
        /// Only rewrite this 1-based inclusive line range, START:END.
        #[arg(short, long)]
        lines: Option<String>,
        /// Read-only reference file to include (repeatable).
        #[arg(short, long = "context")]
        context: Vec<PathBuf>,
        #[arg(long)]
        max_tokens: Option<u32>,
        #[command(flatten)]
        apply: ApplyArgs,
    },
    /// Fill the line containing the marker (default MERCURY:FILL) with generated code.
    Fill {
        file: PathBuf,
        /// What belongs in the hole (else: text after the marker on its line).
        #[arg(long)]
        hint: Option<String>,
        #[arg(long, default_value = tasks::DEFAULT_FILL_MARKER)]
        marker: String,
        /// Read-only reference file to include (repeatable).
        #[arg(short, long = "context")]
        context: Vec<PathBuf>,
        #[arg(long)]
        max_tokens: Option<u32>,
        #[command(flatten)]
        apply: ApplyArgs,
    },
    /// Run many edit/fill/gen jobs from a JSONL file (`-` or omitted: stdin). Emits JSONL.
    Batch {
        file: Option<PathBuf>,
        #[command(flatten)]
        apply: ApplyArgs,
    },
    /// Print generated JSON Schemas for batch jobs and MCP tools.
    Schema {
        /// Which schema to print (default: all).
        #[arg(value_enum, default_value = "all")]
        target: SchemaTarget,
    },
    /// Serve as an MCP tool server on stdio (for Claude Code, Codex, Cursor, ...).
    Mcp,
    /// Check configuration and ping each provider.
    Doctor,
    /// List configured providers.
    Providers,
    /// Write a starter config (./.mercury.toml, or the global config with --global).
    Init {
        #[arg(long)]
        global: bool,
        #[arg(long)]
        force: bool,
    },
}

#[derive(ValueEnum, Clone, Copy, Debug)]
enum SchemaTarget {
    All,
    BatchJob,
    Mcp,
    Edit,
    Fill,
    Gen,
    Batch,
}

#[derive(Args, Clone)]
struct ApplyArgs {
    /// Write changes to disk (default: print a unified diff).
    #[arg(short, long)]
    write: bool,
    /// After writing, run this shell command; if it fails, every change is rolled back. Implies --write.
    #[arg(long)]
    verify: Option<String>,
    /// Seconds before the verify command is killed.
    #[arg(long, default_value_t = 600)]
    verify_timeout: u64,
}

fn parse_extra(items: &[String]) -> Result<serde_json::Map<String, Value>> {
    let mut map = serde_json::Map::new();
    for item in items {
        let (k, v) = item
            .split_once('=')
            .with_context(|| format!("--extra expects KEY=VALUE, got `{item}`"))?;
        let value = serde_json::from_str(v).unwrap_or_else(|_| Value::String(v.to_string()));
        map.insert(k.trim().to_string(), value);
    }
    Ok(map)
}

fn read_stdin() -> Result<String> {
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s)?;
    Ok(s)
}

struct Ctx {
    cfg: Config,
    g: Global,
}

impl Ctx {
    fn client(&self) -> Result<Client> {
        let mut candidates = self.cfg.candidates(self.g.provider.as_deref())?;
        let extra = parse_extra(&self.g.extra)?;
        for (_, p) in candidates.iter_mut() {
            if let Some(m) = &self.g.model {
                p.model = m.clone();
                p.diffusion = config::looks_like_diffusion(m);
            }
        }
        let ledger = Ledger::new(self.g.max_cost.or(self.cfg.max_cost_usd));
        let mut client = Client::new(candidates, ledger);
        client.extra = extra;
        Ok(client)
    }

    fn concurrency(&self) -> usize {
        self.g.concurrency.unwrap_or(self.cfg.concurrency).max(1)
    }

    fn stats(&self, line: &str) {
        if !self.g.quiet {
            eprintln!("mercury: {line}");
        }
    }
}

fn fmt_cost(c: Option<f64>) -> String {
    c.map(|c| format!("${c:.4}"))
        .unwrap_or_else(|| "cost n/a".into())
}

fn print_report(ctx: &Ctx, report: &RunReport, write: bool) -> u8 {
    if ctx.g.json {
        println!(
            "{}",
            serde_json::to_string_pretty(report).unwrap_or_default()
        );
    } else {
        for f in &report.files {
            if let Some(e) = &f.error {
                eprintln!("mercury: error: {e}");
            } else if !write {
                if f.changed {
                    print!("{}", f.diff);
                } else {
                    eprintln!("mercury: no change to {}", f.path);
                }
            } else if f.reverted {
                eprintln!("mercury: reverted {}", f.path);
            } else if f.written {
                eprintln!("mercury: wrote {}", f.path);
            } else if !f.changed {
                eprintln!("mercury: no change to {}", f.path);
            }
        }
        if let Some(v) = &report.verify {
            if v.passed {
                eprintln!("mercury: verify passed: {}", v.command);
            } else {
                eprintln!(
                    "mercury: verify FAILED ({}), all changes rolled back:\n{}",
                    v.command, v.output_tail
                );
            }
        }
    }
    let first = report.files.iter().find_map(|f| f.meta.as_ref());
    if let Some(m) = first {
        ctx.stats(&format!(
            "{} file(s) · {}/{}{} · {} in + {} out tok · {:.1}s · {}",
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
    if report.verify.as_ref().is_some_and(|v| !v.passed) {
        exit::VERIFY_FAILED
    } else if !report.ok {
        let any_ok = report.files.iter().any(|f| f.ok);
        let any_truncated = report.files.iter().any(|f| {
            f.truncated
                || f.error
                    .as_deref()
                    .is_some_and(|e| e.contains("finish_reason=length"))
        });
        if any_ok || any_truncated {
            exit::PARTIAL
        } else {
            exit::ERROR
        }
    } else {
        exit::OK
    }
}

async fn run(cli: Cli) -> Result<u8> {
    if let Command::Schema { target } = cli.command {
        let schema = match target {
            SchemaTarget::All => contract::all_schemas(),
            SchemaTarget::BatchJob => contract::schema_for_type::<contract::BatchJobParams>(),
            SchemaTarget::Mcp => contract::all_schemas()["mcp_tools"].clone(),
            SchemaTarget::Edit => contract::mcp_input_schema::<contract::EditParams>(),
            SchemaTarget::Fill => contract::mcp_input_schema::<contract::FillParams>(),
            SchemaTarget::Gen => contract::mcp_input_schema::<contract::GenParams>(),
            SchemaTarget::Batch => contract::mcp_input_schema::<contract::BatchParams>(),
        };
        println!("{}", serde_json::to_string_pretty(&schema)?);
        return Ok(exit::OK);
    }

    let cfg = Config::load(cli.global.config.as_deref())?;
    let ctx = Ctx { cfg, g: cli.global };

    match cli.command {
        Command::Gen {
            prompt,
            context,
            system,
            code,
            max_tokens,
        } => {
            let prompt = match prompt.as_deref() {
                None | Some("-") => read_stdin()?,
                Some(p) => p.to_string(),
            };
            if prompt.trim().is_empty() {
                bail!("empty prompt");
            }
            let client = ctx.client()?;
            let r = tasks::generate(
                &client,
                &GenRequest {
                    prompt,
                    system,
                    context: ops::read_context(&context)?,
                    code_only: code,
                    max_tokens,
                    temperature: ctx.g.temperature,
                },
            )
            .await?;
            if ctx.g.json {
                println!("{}", serde_json::to_string_pretty(&r)?);
            } else {
                println!("{}", r.output);
            }
            ctx.stats(&format!(
                "{}/{}{} · {} out tok · {:.1}s{} · {}",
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
            ));
            if r.truncated {
                ctx.stats("warning: output hit max_tokens and was cut off");
                return Ok(exit::PARTIAL);
            }
            Ok(exit::OK)
        }
        Command::Edit {
            files,
            instruction,
            lines,
            context,
            max_tokens,
            apply,
        } => {
            let instruction = if instruction == "-" {
                if std::io::stdin().is_terminal() {
                    eprintln!("mercury: edit -i - needs instruction text on stdin");
                    return Ok(exit::USAGE);
                }
                read_stdin()?
            } else {
                instruction
            };
            if lines.is_some() && files.len() > 1 {
                bail!("--lines applies to a single file");
            }
            let jobs: Vec<FileJob> = files
                .into_iter()
                .map(|path| FileJob {
                    path,
                    task: FileTask::Edit {
                        instruction: instruction.clone(),
                        lines: lines.clone(),
                    },
                })
                .collect();
            run_file_jobs(&ctx, jobs, apply, ops::read_context(&context)?, max_tokens).await
        }
        Command::Fill {
            file,
            hint,
            marker,
            context,
            max_tokens,
            apply,
        } => {
            let jobs = vec![FileJob {
                path: file,
                task: FileTask::Fill {
                    marker: Some(marker),
                    hint,
                },
            }];
            run_file_jobs(&ctx, jobs, apply, ops::read_context(&context)?, max_tokens).await
        }
        Command::Batch { file, apply } => {
            let input = match file {
                Some(p) if p.as_os_str() != "-" => std::fs::read_to_string(&p)
                    .with_context(|| format!("reading {}", p.display()))?,
                _ => {
                    if std::io::stdin().is_terminal() {
                        eprintln!("mercury: batch needs a JSONL file or jobs on stdin");
                        return Ok(exit::USAGE);
                    }
                    read_stdin()?
                }
            };
            let jobs = batch::parse(&input)?;
            let n = jobs.len();
            let client = ctx.client()?;
            let write = apply.write || apply.verify.is_some();
            let opts = RunOptions {
                write,
                verify: apply.verify,
                verify_timeout: Duration::from_secs(apply.verify_timeout),
                concurrency: ctx.concurrency(),
                temperature: ctx.g.temperature,
                ..Default::default()
            };
            let started = std::time::Instant::now();
            let report = batch::run_with_report(&client, jobs, &opts).await;
            let mut failed = 0usize;
            for r in &report.results {
                if !r["ok"].as_bool().unwrap_or(false) {
                    failed += 1;
                }
                println!("{r}");
            }
            if let Some(v) = &report.verify {
                if v.passed {
                    eprintln!("mercury: verify passed: {}", v.command);
                } else {
                    eprintln!(
                        "mercury: verify FAILED ({}), all changes rolled back:\n{}",
                        v.command, v.output_tail
                    );
                }
            }
            ctx.stats(&format!(
                "batch: {n} job(s), {failed} failed · {:.1}s · spent ${:.4}",
                started.elapsed().as_secs_f64(),
                client.ledger.spent()
            ));
            let any_ok = report
                .results
                .iter()
                .any(|r| r["ok"].as_bool().unwrap_or(false));
            let any_truncated = report.results.iter().any(|r| {
                r["truncated"].as_bool().unwrap_or(false)
                    || r["error"]
                        .as_str()
                        .is_some_and(|e| e.contains("finish_reason=length"))
            });
            let code = if report.verify.as_ref().is_some_and(|v| !v.passed) {
                exit::VERIFY_FAILED
            } else if failed == 0 {
                exit::OK
            } else if any_ok || any_truncated {
                exit::PARTIAL
            } else {
                exit::ERROR
            };
            Ok(code)
        }
        Command::Schema { .. } => unreachable!("handled before config load"),
        Command::Mcp => {
            let client = ctx.client()?;
            let mut base = mcp::default_options(ctx.concurrency());
            base.temperature = ctx.g.temperature;
            mcp::serve(client, base).await?;
            Ok(exit::OK)
        }
        Command::Providers => {
            let rows: Vec<Value> = ctx
                .cfg
                .providers
                .iter()
                .map(|(name, p)| {
                    json!({
                        "name": name,
                        "base_url": p.base_url,
                        "model": p.model,
                        "diffusion": p.diffusion,
                        "api_key_env": p.api_key_env,
                        "ready": ctx.cfg.is_provider_ready(name),
                    })
                })
                .collect();
            if ctx.g.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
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
                for r in rows {
                    let name = r["name"].as_str().unwrap_or("");
                    let status = if r["ready"].as_bool() == Some(true) {
                        "ready"
                    } else if name == "local" && !ctx.cfg.is_local_configured() {
                        "not configured"
                    } else {
                        "no key"
                    };
                    println!(
                        "{:<12} {:<14} {:<10} {}  ({})",
                        name,
                        status,
                        if r["diffusion"].as_bool() == Some(true) {
                            "diffusion"
                        } else {
                            "autoreg"
                        },
                        r["model"].as_str().unwrap_or(""),
                        r["base_url"].as_str().unwrap_or(""),
                    );
                }
            }
            Ok(exit::OK)
        }
        Command::Doctor => doctor(&ctx).await,
        Command::Init { global, force } => {
            let path = if global {
                config::global_config_path().context("cannot locate a home directory")?
            } else {
                PathBuf::from(config::PROJECT_CONFIG_NAME)
            };
            if path.exists() && !force {
                bail!(
                    "{} already exists (use --force to overwrite)",
                    path.display()
                );
            }
            if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&path, config::STARTER_CONFIG)?;
            if ctx.g.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "path": path.display().to_string(),
                    }))?
                );
            } else {
                println!("wrote {}", path.display());
            }
            Ok(exit::OK)
        }
    }
}

async fn run_file_jobs(
    ctx: &Ctx,
    jobs: Vec<FileJob>,
    apply: ApplyArgs,
    context: Vec<(String, String)>,
    max_tokens: Option<u32>,
) -> Result<u8> {
    let write = apply.write || apply.verify.is_some();
    let client = ctx.client()?;
    let opts = RunOptions {
        write,
        verify: apply.verify,
        verify_timeout: Duration::from_secs(apply.verify_timeout),
        concurrency: ctx.concurrency(),
        context,
        temperature: ctx.g.temperature,
        max_tokens,
    };
    let report = ops::run_jobs(&client, &jobs, &opts).await;
    Ok(print_report(ctx, &report, write))
}

async fn doctor(ctx: &Ctx) -> Result<u8> {
    let targets: Vec<(&String, &config::Provider)> = match ctx.g.provider.as_deref() {
        Some(name) if name != "auto" => {
            let (k, p) =
                ctx.cfg.providers.get_key_value(name).with_context(|| {
                    format!("unknown provider `{name}` (see `mercury providers`)")
                })?;
            vec![(k, p)]
        }
        _ => ctx.cfg.providers.iter().collect(),
    };

    let config_files: Vec<String> = ctx
        .cfg
        .sources
        .iter()
        .map(|p| p.display().to_string())
        .collect();
    let mut rows = Vec::new();
    println_if(
        !ctx.g.json,
        &format!(
            "config files: {}",
            if config_files.is_empty() {
                "(none, using built-in presets)".to_string()
            } else {
                config_files.join(", ")
            }
        ),
    );
    let auto = ctx.cfg.candidates(Some("auto")).ok();
    // Probe every target concurrently: wall time is the slowest probe, not the sum.
    let probes = targets.into_iter().map(|(name, p)| {
        let auto = &auto;
        async move {
            let mut provider = p.clone();
            if let Some(m) = &ctx.g.model {
                provider.model = m.clone();
                provider.diffusion = config::looks_like_diffusion(m);
            }
            let mut row = json!({
                "name": name,
                "model": provider.model,
                "base_url": provider.base_url,
                "diffusion": provider.diffusion
            });
            let mut ok = false;
            if !ctx.cfg.is_provider_ready(name) {
                if name == "local" && !ctx.cfg.is_local_configured() {
                    row["status"] = json!("not_configured");
                    row["detail"] =
                        json!("set MERCURY_LOCAL_URL or add [providers.local] in config");
                } else {
                    row["status"] = json!("missing_key");
                    row["detail"] = json!(format!(
                        "set ${}",
                        provider.api_key_env.as_deref().unwrap_or("")
                    ));
                }
            } else {
                provider.timeout_secs = Some(20);
                let mut client = Client::new(vec![(name.clone(), provider)], Ledger::new(None));
                client.max_retries = 0;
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
                .is_some_and(|a| a.iter().any(|(n, _)| n == name)));
            (name, row, ok)
        }
    });
    let mut any_ok = false;
    for (name, row, ok) in futures::future::join_all(probes).await {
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
                "config_files": config_files,
                "providers": rows
            }))?
        );
    } else if !any_ok {
        println!("\nNo provider answered. Quickest fixes:\n  export ZENMUX_API_KEY=...      # hosted LLaDA 2.1 diffusion LLM\n  export OPENROUTER_API_KEY=...  # fast autoregressive fallback\n  export MERCURY_LOCAL_URL=http://127.0.0.1:30000/v1  # your own server");
    }
    Ok(if any_ok { exit::OK } else { exit::ERROR })
}

fn println_if(cond: bool, s: &str) {
    if cond {
        println!("{s}");
    }
}

fn tty_stdin_error(cmd: &Command) -> Option<&'static str> {
    match cmd {
        Command::Gen { prompt, .. } if matches!(prompt.as_deref(), None | Some("-")) => {
            Some("gen needs a PROMPT argument or text on stdin")
        }
        Command::Edit { instruction, .. } if instruction == "-" => {
            Some("edit -i - needs instruction text on stdin")
        }
        Command::Batch { file, .. } if file.as_deref().is_none_or(|p| p.as_os_str() == "-") => {
            Some("batch needs a JSONL file argument or jobs on stdin")
        }
        _ => None,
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

fn handle_missing_gen_prompt(
    command: &Command,
    stdin_is_terminal: bool,
    json: bool,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> Option<u8> {
    if stdin_is_terminal {
        if let Some(msg) = tty_stdin_error(command) {
            if json {
                let _ = writeln!(stdout, "{}", json!({ "ok": false, "error": msg }));
            } else {
                let _ = writeln!(stderr, "mercury: {msg}");
            }
            return Some(exit::USAGE);
        }
    }
    None
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(err) => {
            if !err.use_stderr() {
                err.exit();
            }
            if has_json_flag(std::env::args_os()) {
                println!(
                    "{}",
                    json!({ "ok": false, "error": err.to_string().trim() })
                );
                return ExitCode::from(exit::USAGE);
            }
            err.exit();
        }
    };
    if let Some(code) = handle_missing_gen_prompt(
        &cli.command,
        std::io::stdin().is_terminal(),
        cli.global.json,
        &mut std::io::stdout(),
        &mut std::io::stderr(),
    ) {
        return ExitCode::from(code);
    }
    let json = cli.global.json;
    match run(cli).await {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            if json {
                println!("{}", json!({ "ok": false, "error": format!("{e:#}") }));
            } else {
                eprintln!("mercury: error: {e:#}");
            }
            ExitCode::from(exit::ERROR)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;
    use std::collections::BTreeSet;

    #[test]
    fn tty_stdin_guard_covers_all_stdin_paths() {
        let gen_none = Cli::try_parse_from(["mercury", "gen"]).unwrap();
        assert!(tty_stdin_error(&gen_none.command).is_some());

        let gen_dash = Cli::try_parse_from(["mercury", "gen", "-"]).unwrap();
        assert!(tty_stdin_error(&gen_dash.command).is_some());

        let gen_prompt = Cli::try_parse_from(["mercury", "gen", "hello"]).unwrap();
        assert!(tty_stdin_error(&gen_prompt.command).is_none());

        let edit_dash = Cli::try_parse_from(["mercury", "edit", "a.rs", "-i", "-"]).unwrap();
        assert!(tty_stdin_error(&edit_dash.command).is_some());

        let edit_inline = Cli::try_parse_from(["mercury", "edit", "a.rs", "-i", "fix"]).unwrap();
        assert!(tty_stdin_error(&edit_inline.command).is_none());

        let batch_none = Cli::try_parse_from(["mercury", "batch"]).unwrap();
        assert!(tty_stdin_error(&batch_none.command).is_some());

        let batch_dash = Cli::try_parse_from(["mercury", "batch", "-"]).unwrap();
        assert!(tty_stdin_error(&batch_dash.command).is_some());

        let batch_file = Cli::try_parse_from(["mercury", "batch", "jobs.jsonl"]).unwrap();
        assert!(tty_stdin_error(&batch_file.command).is_none());
    }

    #[test]
    fn clap_subcommand_flags_match_contract_schemas() {
        let cmd = Cli::command();
        let all = contract::all_schemas();
        let mcp = all["mcp_tools"].as_object().unwrap();

        let mappings: &[(&str, &str)] = &[
            ("edit", "mercury_edit"),
            ("fill", "mercury_fill"),
            ("gen", "mercury_generate"),
            ("batch", "mercury_batch"),
        ];

        let global_only: BTreeSet<&str> = [
            "provider",
            "model",
            "config",
            "json",
            "quiet",
            "max-cost",
            "concurrency",
            "extra",
            "help",
            "version",
        ]
        .into_iter()
        .collect();

        for (sub_name, tool_name) in mappings {
            let sub = cmd
                .find_subcommand(sub_name)
                .unwrap_or_else(|| panic!("missing subcommand {sub_name}"));
            let props = mcp[*tool_name]["properties"]
                .as_object()
                .unwrap_or_else(|| panic!("missing properties for {tool_name}"));

            for arg in sub.get_arguments() {
                if arg.is_positional() {
                    continue;
                }
                let Some(long) = arg.get_long() else { continue };
                if global_only.contains(long) {
                    continue;
                }
                let contract_key = match (*sub_name, long) {
                    (_, "context") => "context_files".to_string(),
                    ("gen", "code") => "code_only".to_string(),
                    _ => long.replace('-', "_"),
                };
                assert!(
                    props.contains_key(&contract_key),
                    "CLI flag `--{long}` on `mercury {sub_name}` is missing `{contract_key}` in `{tool_name}` schema"
                );
            }
        }
    }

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

    #[test]
    fn missing_gen_prompt_formats_json_when_tty_and_json_enabled() {
        let cmd = Command::Gen {
            prompt: None,
            context: Vec::new(),
            system: None,
            code: false,
            max_tokens: None,
        };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = handle_missing_gen_prompt(&cmd, true, true, &mut stdout, &mut stderr);
        assert_eq!(code, Some(exit::USAGE));
        assert!(stderr.is_empty());
        let v: Value = serde_json::from_slice(&stdout).unwrap();
        assert_eq!(v["ok"], false);
        assert_eq!(v["error"], "gen needs a PROMPT argument or text on stdin");
    }

    #[test]
    fn missing_gen_prompt_formats_plain_stderr_when_json_disabled() {
        let cmd = Command::Gen {
            prompt: None,
            context: Vec::new(),
            system: None,
            code: false,
            max_tokens: None,
        };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = handle_missing_gen_prompt(&cmd, true, false, &mut stdout, &mut stderr);
        assert_eq!(code, Some(exit::USAGE));
        assert!(stdout.is_empty());
        assert_eq!(
            String::from_utf8(stderr).unwrap(),
            "mercury: gen needs a PROMPT argument or text on stdin\n"
        );
    }

    #[test]
    fn missing_gen_prompt_allows_non_tty_or_explicit_prompt() {
        let no_prompt = Command::Gen {
            prompt: None,
            context: Vec::new(),
            system: None,
            code: false,
            max_tokens: None,
        };
        let with_prompt = Command::Gen {
            prompt: Some("hi".into()),
            context: Vec::new(),
            system: None,
            code: false,
            max_tokens: None,
        };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        assert_eq!(
            handle_missing_gen_prompt(&no_prompt, false, true, &mut stdout, &mut stderr),
            None
        );
        assert_eq!(
            handle_missing_gen_prompt(&with_prompt, true, true, &mut stdout, &mut stderr),
            None
        );
        assert_eq!(
            handle_missing_gen_prompt(&Command::Providers, true, true, &mut stdout, &mut stderr),
            None
        );
        assert!(stdout.is_empty());
        assert!(stderr.is_empty());
    }
}
