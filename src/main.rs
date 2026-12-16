use std::ffi::OsStr;
use std::io::{IsTerminal, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use futures::future::join_all;
use serde_json::{json, Value};

use mercury::batch;
use mercury::config::{self, Config, InitBackend, Provider, ProviderStatus};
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
        /// Backend preset to configure (local, zenmux, openrouter, or minimal).
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
        /// Never prompt on stdin; defaults to minimal config when --backend is omitted.
        #[arg(long)]
        non_interactive: bool,
    },
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum BackendArg {
    Local,
    Zenmux,
    Openrouter,
    Minimal,
}

impl From<BackendArg> for InitBackend {
    fn from(b: BackendArg) -> Self {
        match b {
            BackendArg::Local => InitBackend::Local,
            BackendArg::Zenmux => InitBackend::Zenmux,
            BackendArg::Openrouter => InitBackend::Openrouter,
            BackendArg::Minimal => InitBackend::Minimal,
        }
    }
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
    fn apply_model_override(&self, provider: &mut Provider) {
        if let Some(m) = &self.g.model {
            provider.model = m.clone();
            provider.diffusion = config::looks_like_diffusion(m);
        }
    }

    /// Resolve providers for inspection commands (`providers`, `doctor`) with
    /// global `--provider` and `--model` overrides applied (and `--extra` validated).
    fn select_providers(&self) -> Result<Vec<(String, Provider)>> {
        let _ = parse_extra(&self.g.extra)?;
        let mut selected: Vec<(String, Provider)> = match self.g.provider.as_deref() {
            Some(name) if name != "auto" => {
                let p = self.cfg.providers.get(name).with_context(|| {
                    format!("unknown provider `{name}` (see `mercury providers`)")
                })?;
                vec![(name.to_string(), p.clone())]
            }
            _ => self
                .cfg
                .providers
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        };
        for (_, p) in &mut selected {
            self.apply_model_override(p);
        }
        Ok(selected)
    }

    fn client(&self) -> Result<Client> {
        let mut candidates = self.cfg.candidates(self.g.provider.as_deref())?;
        let extra = parse_extra(&self.g.extra)?;
        for (_, p) in candidates.iter_mut() {
            self.apply_model_override(p);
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
            f.error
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
    if let Command::Init {
        global,
        force,
        backend,
        non_interactive,
    } = cli.command
    {
        return run_init(global, force, backend, non_interactive, cli.global.json);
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
            run_file_jobs(&ctx, jobs, apply, ops::read_context(&context)?, None).await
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
            let mut failed = 0;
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
        Command::Mcp => {
            let client = ctx.client()?;
            let mut base = mcp::default_options(ctx.concurrency());
            base.temperature = ctx.g.temperature;
            mcp::serve(client, base).await?;
            Ok(exit::OK)
        }
        Command::Providers => {
            let selected = ctx.select_providers()?;
            let config_files: Vec<String> = ctx
                .cfg
                .sources
                .iter()
                .map(|p| p.display().to_string())
                .collect();
            let effective_provider = ctx.g.provider.as_deref().unwrap_or(&ctx.cfg.default);
            let rows: Vec<Value> = selected
                .iter()
                .map(|(name, p)| {
                    let status = p.status();
                    json!({
                        "name": name,
                        "base_url": p.base_url,
                        "model": p.model,
                        "diffusion": p.diffusion,
                        "api_key_env": p.api_key_env,
                        "enabled": p.enabled,
                        "status": status.as_str(),
                        "ready": status == ProviderStatus::Ready,
                    })
                })
                .collect();
            if ctx.g.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "config_files": config_files,
                        "default": ctx.cfg.default,
                        "effective_provider": effective_provider,
                        "fallback": ctx.cfg.fallback,
                        "providers": rows
                    }))?
                );
            } else {
                println!(
                    "default: {}   fallback: {}",
                    effective_provider,
                    ctx.cfg.fallback.join(" → ")
                );
                for r in rows {
                    println!(
                        "{:<12} {:<12} {:<10} {}  ({})",
                        r["name"].as_str().unwrap_or(""),
                        r["status"].as_str().unwrap_or(""),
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
        Command::Init { .. } => unreachable!("handled before config load"),
    }
}

fn env_is_set(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .is_some_and(|v| !v.trim().is_empty())
}

fn prompt_init_backend() -> Result<InitBackend> {
    let has_local = env_is_set("MERCURY_LOCAL_URL");
    let has_zenmux = env_is_set("ZENMUX_API_KEY");
    let has_openrouter = env_is_set("OPENROUTER_API_KEY");

    let recommended = if has_local {
        InitBackend::Local
    } else if has_zenmux {
        InitBackend::Zenmux
    } else if has_openrouter {
        InitBackend::Openrouter
    } else {
        InitBackend::Minimal
    };

    println!("Mercury setup — detected environment:");
    println!(
        "  1. local       (MERCURY_LOCAL_URL {})",
        if has_local { "set" } else { "not set" }
    );
    println!(
        "  2. zenmux      (ZENMUX_API_KEY {})",
        if has_zenmux { "set" } else { "not set" }
    );
    println!(
        "  3. openrouter  (OPENROUTER_API_KEY {})",
        if has_openrouter { "set" } else { "not set" }
    );
    println!("  4. minimal     (auto fallback, local disabled)");

    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    loop {
        print!(
            "Choose backend [local/zenmux/openrouter/minimal] (default: {}): ",
            recommended.as_str()
        );
        stdout.flush()?;
        let mut line = String::new();
        let n = stdin.read_line(&mut line)?;
        if n == 0 {
            return Ok(recommended);
        }
        match line.trim().to_ascii_lowercase().as_str() {
            "" => return Ok(recommended),
            "1" | "local" => return Ok(InitBackend::Local),
            "2" | "zenmux" => return Ok(InitBackend::Zenmux),
            "3" | "openrouter" => return Ok(InitBackend::Openrouter),
            "4" | "minimal" => return Ok(InitBackend::Minimal),
            other => {
                println!(
                    "Unrecognized choice `{other}`. Enter local, zenmux, openrouter, or minimal."
                );
            }
        }
    }
}

fn run_init(
    global: bool,
    force: bool,
    backend: Option<BackendArg>,
    non_interactive: bool,
    json_out: bool,
) -> Result<u8> {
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

    let selected = if let Some(b) = backend {
        b.into()
    } else if non_interactive || !std::io::stdin().is_terminal() {
        InitBackend::Minimal
    } else {
        prompt_init_backend()?
    };

    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&path, config::render_init_config(selected))?;

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "ok": true,
                "path": path.display().to_string(),
                "backend": selected.as_str(),
            }))?
        );
    } else {
        println!("wrote {} (backend: {})", path.display(), selected.as_str());
    }
    Ok(exit::OK)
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
    let selected = ctx.select_providers()?;
    let extra = parse_extra(&ctx.g.extra)?;
    let config_files: Vec<String> = ctx
        .cfg
        .sources
        .iter()
        .map(|p| p.display().to_string())
        .collect();
    let effective_provider = ctx.g.provider.as_deref().unwrap_or(&ctx.cfg.default);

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

    let probe_futures = selected.into_iter().map(|(name, mut provider)| {
        let in_auto = auto
            .as_ref()
            .is_some_and(|a| a.iter().any(|(n, _)| n == &name));
        let extra = extra.clone();
        async move {
            let config_status = provider.status();
            let mut row = json!({
                "name": name,
                "model": provider.model,
                "base_url": provider.base_url,
                "diffusion": provider.diffusion,
                "enabled": provider.enabled,
                "ready": config_status == ProviderStatus::Ready,
                "in_auto": in_auto,
            });
            let ok = match config_status {
                ProviderStatus::Disabled => {
                    row["status"] = json!("disabled");
                    row["detail"] = json!("disabled in config");
                    false
                }
                ProviderStatus::MissingKey => {
                    row["status"] = json!("missing_key");
                    row["detail"] = json!(format!(
                        "set ${}",
                        provider.api_key_env.as_deref().unwrap_or("")
                    ));
                    false
                }
                ProviderStatus::Ready => {
                    provider.timeout_secs = Some(20);
                    let mut client = Client::new(vec![(name.clone(), provider)], Ledger::new(None));
                    client.max_retries = 0;
                    client.extra = extra;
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
                            row["status"] = json!("ok");
                            row["latency_ms"] = json!(c.latency_ms);
                            row["reply"] = json!(c.text.trim());
                            true
                        }
                        Err(e) => {
                            row["status"] = json!("error");
                            row["detail"] = json!(e.to_string());
                            false
                        }
                    }
                }
            };
            (row, ok)
        }
    });

    let results = join_all(probe_futures).await;
    let mut rows = Vec::with_capacity(results.len());
    let mut any_ok = false;
    for (row, ok) in results {
        any_ok |= ok;
        if !ctx.g.json {
            println!(
                "{:<12} {:<12} {}{}",
                row["name"].as_str().unwrap_or(""),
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
        let mut payload = json!({
            "config_files": config_files,
            "default": ctx.cfg.default,
            "effective_provider": effective_provider,
            "fallback": ctx.cfg.fallback,
            "providers": rows,
        });
        if let Some(m) = &ctx.g.model {
            payload["model_override"] = json!(m);
        }
        if !extra.is_empty() {
            payload["extra_overrides"] = Value::Object(extra);
        }
        println!("{}", serde_json::to_string_pretty(&payload)?);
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
    if matches!(command, Command::Gen { prompt: None, .. }) && stdin_is_terminal {
        let msg = "gen needs a PROMPT argument or text on stdin";
        if json {
            let _ = writeln!(stdout, "{}", json!({ "ok": false, "error": msg }));
        } else {
            let _ = writeln!(stderr, "mercury: {msg}");
        }
        return Some(exit::USAGE);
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
