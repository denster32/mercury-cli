//! `mercury batch`: fan many small jobs out concurrently from a JSONL file.
//!
//! Each input line is one job:
//! ```json
//! {"id": "a", "op": "edit", "file": "src/a.rs", "instruction": "rename foo to bar"}
//! {"id": "b", "op": "fill", "file": "src/b.rs", "hint": "parse the header"}
//! {"id": "c", "op": "gen",  "prompt": "Write a haiku about Rust lifetimes"}
//! ```
//! Each output line is the result for one job, in input order.

use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Context as _, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::Semaphore;

use crate::ops::{
    self, DryRunPreview, ExecOverrides, FileJob, FileReport, FileTask, ProgressEvent, RunOptions,
    VerifyReport,
};
use crate::provider::Client;
use crate::tasks::{self, CompiledSchema, GenRequest, SchemaInput};
use crate::UsageError;

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "op", rename_all = "lowercase")]
enum RawJob {
    Edit {
        #[serde(default)]
        id: Option<Value>,
        file: PathBuf,
        instruction: String,
        #[serde(default)]
        lines: Option<String>,
        #[serde(default)]
        regex: Option<String>,
        #[serde(default)]
        symbol: Option<String>,
        #[serde(default, alias = "context_files")]
        context: Vec<PathBuf>,
        #[serde(default)]
        include_ignored: bool,
        system: Option<String>,
        #[serde(default)]
        no_instructions: bool,
        #[serde(flatten)]
        overrides: ExecOverrides,
        #[serde(default)]
        skip_safety_guards: bool,
    },
    Fill {
        #[serde(default)]
        id: Option<Value>,
        file: PathBuf,
        #[serde(default)]
        marker: Option<String>,
        #[serde(default)]
        hint: Option<String>,
        #[serde(default, alias = "context_files")]
        context: Vec<PathBuf>,
        #[serde(default)]
        include_ignored: bool,
        system: Option<String>,
        #[serde(default)]
        no_instructions: bool,
        #[serde(flatten)]
        overrides: ExecOverrides,
    },
    Gen {
        #[serde(default)]
        id: Option<Value>,
        prompt: String,
        #[serde(default)]
        system: Option<String>,
        #[serde(default)]
        no_instructions: bool,
        #[serde(default, alias = "code_only")]
        code: bool,
        #[serde(default)]
        schema: Option<SchemaInput>,
        #[serde(default, alias = "context_files")]
        context: Vec<PathBuf>,
        #[serde(default)]
        include_ignored: bool,
        #[serde(flatten)]
        overrides: ExecOverrides,
    },
}

pub(crate) const EDIT_JOB_KEYS: &[&str] = &[
    "op",
    "id",
    "file",
    "instruction",
    "lines",
    "regex",
    "symbol",
    "context",
    "context_files",
    "include_ignored",
    "system",
    "no_instructions",
    "skip_safety_guards",
];

pub(crate) const FILL_JOB_KEYS: &[&str] = &[
    "op",
    "id",
    "file",
    "marker",
    "hint",
    "context",
    "context_files",
    "include_ignored",
    "system",
    "no_instructions",
];

pub(crate) const GEN_JOB_KEYS: &[&str] = &[
    "op",
    "id",
    "prompt",
    "system",
    "no_instructions",
    "code",
    "code_only",
    "schema",
    "context",
    "context_files",
    "include_ignored",
];

fn validate_raw_job_keys(label: &str, value: &Value) -> Result<()> {
    let Some(obj) = value.as_object() else {
        return Ok(());
    };
    let allowed = match obj.get("op").and_then(Value::as_str) {
        Some("edit") => EDIT_JOB_KEYS,
        Some("fill") => FILL_JOB_KEYS,
        Some("gen") => GEN_JOB_KEYS,
        _ => return Ok(()),
    };
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) && !ExecOverrides::KEYS.contains(&key.as_str()) {
            return Err(UsageError::new(format!("{label}: unknown field `{key}`")).into());
        }
    }
    if obj.contains_key("context") && obj.contains_key("context_files") {
        return Err(UsageError::new(format!(
            "{label}: pass either `context` or `context_files`, not both"
        ))
        .into());
    }
    if obj.contains_key("code") && obj.contains_key("code_only") {
        return Err(UsageError::new(format!(
            "{label}: pass either `code` or `code_only`, not both"
        ))
        .into());
    }
    Ok(())
}

pub enum Job {
    File {
        id: Value,
        job: FileJob,
        context: Vec<PathBuf>,
        include_ignored: bool,
        allow_urls: bool,
        max_tokens: Option<u32>,
        temperature: Option<f32>,
        profile: Option<String>,
        provider: Option<String>,
        model: Option<String>,
        max_cost: Option<f64>,
        raw_line: String,
    },
    Gen {
        id: Value,
        req: GenRequest,
        context: Vec<PathBuf>,
        include_ignored: bool,
        allow_urls: bool,
        no_instructions: bool,
        profile: Option<String>,
        provider: Option<String>,
        model: Option<String>,
        max_cost: Option<f64>,
        raw_line: String,
    },
}

impl Job {
    pub fn id(&self) -> &Value {
        match self {
            Self::File { id, .. } | Self::Gen { id, .. } => id,
        }
    }

    pub fn raw_line(&self) -> &str {
        match self {
            Self::File { raw_line, .. } | Self::Gen { raw_line, .. } => raw_line,
        }
    }
}

/// Format the original trimmed JSONL lines for every job that failed (`ok != true`)
/// or was reverted by a failed `--verify`, preserving input order.
/// Returns an empty string when every job succeeded and none were reverted.
pub fn failed_jsonl(raw_lines: &[String], results: &[Value]) -> String {
    let mut out = String::new();
    for (line, result) in raw_lines.iter().zip(results.iter()) {
        let failed = !result["ok"].as_bool().unwrap_or(false);
        let reverted = result["reverted"].as_bool().unwrap_or(false);
        if failed || reverted {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

pub struct BatchReport {
    pub results: Vec<Value>,
    pub verify: Option<VerifyReport>,
    pub undo_saved: bool,
    pub commit: Option<crate::undo::CommitReport>,
    pub error: Option<String>,
}

impl BatchReport {
    pub fn to_json_envelope(&self, dry_run: bool) -> Result<(Value, bool)> {
        let verify_ok = self.verify.as_ref().is_none_or(|v| v.passed);
        let ok = verify_ok
            && self.error.is_none()
            && self
                .results
                .iter()
                .all(|r| r["ok"].as_bool().unwrap_or(false));
        let mut body = json!({ "ok": ok, "results": self.results });
        if dry_run {
            body["dry_run"] = json!(true);
        }
        if let Some(v) = &self.verify {
            body["verify"] = serde_json::to_value(v)?;
        }
        if let Some(c) = &self.commit {
            body["commit"] = serde_json::to_value(c)?;
        }
        if let Some(err) = &self.error {
            body["error"] = json!(err);
        }
        Ok((body, ok))
    }
}

#[derive(Hash, PartialEq, Eq)]
enum SchemaCacheKey {
    String(String),
    Object(String),
}

async fn resolve_cached_schema(
    input: SchemaInput,
    cache: &mut HashMap<SchemaCacheKey, CompiledSchema>,
) -> Result<CompiledSchema> {
    let key = match &input {
        SchemaInput::String(s) => SchemaCacheKey::String(s.clone()),
        SchemaInput::Object(map) => SchemaCacheKey::Object(serde_json::to_string(map)?),
    };
    if let Some(compiled) = cache.get(&key) {
        return Ok(compiled.clone());
    }
    let compiled = input.resolve_compiled_async().await?;
    cache.insert(key, compiled.clone());
    Ok(compiled)
}

async fn parse_job_value(
    label: &str,
    value: Value,
    default_index: usize,
    raw_line: String,
    schema_cache: &mut HashMap<SchemaCacheKey, CompiledSchema>,
    allow_urls: bool,
) -> Result<Job> {
    validate_raw_job_keys(label, &value)?;
    let raw: RawJob =
        serde_json::from_value(value).map_err(|e| UsageError::new(format!("{label}: {e}")))?;
    let validate_job_overrides = |overrides: &ExecOverrides| -> Result<()> {
        if let Some(limit) = overrides.max_cost {
            Client::validate_max_cost(limit, None)
                .map_err(|e| UsageError::new(format!("{label}: {e:#}")))?;
        }
        if let Some(model) = overrides.model.as_deref() {
            if model.trim().is_empty() {
                return Err(UsageError::new(format!("{label}: `model` must not be empty")).into());
            }
        }
        Ok(())
    };
    let default_id = || json!(default_index);
    let job = match raw {
        RawJob::Edit {
            id,
            file,
            instruction,
            lines,
            regex,
            symbol,
            context,
            include_ignored,
            system,
            no_instructions,
            overrides,
            skip_safety_guards,
        } => {
            validate_job_overrides(&overrides)?;
            if instruction.trim().is_empty() {
                return Err(UsageError::new(format!("{label}: empty instruction")).into());
            }
            tasks::validate_edit_selectors(lines.as_deref(), regex.as_deref(), symbol.as_deref())
                .map_err(|e| UsageError::new(format!("{label}: {e}")))?;
            ops::validate_context_globs(
                &context,
                ops::ContextOptions {
                    include_ignored,
                    allow_urls,
                },
            )
            .map_err(|e| UsageError::new(format!("{label}: {e:#}")))?;
            Job::File {
                id: id.unwrap_or_else(default_id),
                job: FileJob {
                    path: file,
                    task: FileTask::Edit {
                        instruction,
                        lines,
                        regex,
                        symbol,
                        system,
                        no_instructions,
                        skip_safety_guards,
                    },
                },
                context,
                include_ignored,
                allow_urls,
                max_tokens: overrides.max_tokens,
                temperature: overrides.temperature,
                profile: overrides.profile,
                provider: overrides.provider,
                model: overrides.model,
                max_cost: overrides.max_cost,
                raw_line,
            }
        }
        RawJob::Fill {
            id,
            file,
            marker,
            hint,
            context,
            include_ignored,
            system,
            no_instructions,
            overrides,
        } => {
            validate_job_overrides(&overrides)?;
            if let Some(m) = marker.as_deref() {
                tasks::validate_fill_marker(m)
                    .map_err(|e| UsageError::new(format!("{label}: {e}")))?;
            }
            ops::validate_context_globs(
                &context,
                ops::ContextOptions {
                    include_ignored,
                    allow_urls,
                },
            )
            .map_err(|e| UsageError::new(format!("{label}: {e:#}")))?;
            Job::File {
                id: id.unwrap_or_else(default_id),
                job: FileJob {
                    path: file,
                    task: FileTask::Fill {
                        marker,
                        hint,
                        system,
                        no_instructions,
                    },
                },
                context,
                include_ignored,
                allow_urls,
                max_tokens: overrides.max_tokens,
                temperature: overrides.temperature,
                profile: overrides.profile,
                provider: overrides.provider,
                model: overrides.model,
                max_cost: overrides.max_cost,
                raw_line,
            }
        }
        RawJob::Gen {
            id,
            prompt,
            system,
            no_instructions,
            code,
            schema,
            context,
            include_ignored,
            overrides,
        } => {
            validate_job_overrides(&overrides)?;
            if prompt.trim().is_empty() {
                return Err(UsageError::new(format!("{label}: empty prompt")).into());
            }
            if code && schema.is_some() {
                return Err(UsageError::new(format!(
                    "{label}: `schema` cannot be combined with `code`"
                ))
                .into());
            }
            let schema = match schema {
                Some(s) => Some(
                    resolve_cached_schema(s, schema_cache)
                        .await
                        .map_err(|e| UsageError::new(format!("{label}: {e:#}")))?,
                ),
                None => None,
            };
            ops::validate_context_globs(
                &context,
                ops::ContextOptions {
                    include_ignored,
                    allow_urls,
                },
            )
            .map_err(|e| UsageError::new(format!("{label}: {e:#}")))?;
            Job::Gen {
                id: id.unwrap_or_else(default_id),
                req: GenRequest {
                    prompt,
                    system,
                    instructions: None,
                    context: Vec::new(),
                    history: Vec::new(),
                    code_only: code,
                    schema,
                    max_tokens: overrides.max_tokens,
                    temperature: overrides.temperature,
                },
                context,
                include_ignored,
                allow_urls,
                no_instructions,
                profile: overrides.profile,
                provider: overrides.provider,
                model: overrides.model,
                max_cost: overrides.max_cost,
                raw_line,
            }
        }
    };
    Ok(job)
}

pub async fn parse(input: &str) -> Result<Vec<Job>> {
    let mut jobs = Vec::new();
    let mut schema_cache: HashMap<SchemaCacheKey, CompiledSchema> = HashMap::new();
    for (n, line) in input.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }
        let label = format!("batch line {}", n + 1);
        let value: Value =
            serde_json::from_str(line).map_err(|e| UsageError::new(format!("{label}: {e}")))?;
        let job = parse_job_value(
            &label,
            value,
            jobs.len(),
            line.to_string(),
            &mut schema_cache,
            true,
        )
        .await?;
        jobs.push(job);
    }
    Ok(jobs)
}

pub(crate) async fn parse_values(values: Vec<Value>) -> Result<Vec<Job>> {
    let mut jobs = Vec::with_capacity(values.len());
    let mut schema_cache: HashMap<SchemaCacheKey, CompiledSchema> = HashMap::new();
    for (idx, value) in values.into_iter().enumerate() {
        let label = format!("jobs[{idx}]");
        let job =
            parse_job_value(&label, value, idx, String::new(), &mut schema_cache, false).await?;
        jobs.push(job);
    }
    Ok(jobs)
}

/// One append-only JSONL record persisted to a `--checkpoint` file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointRecord {
    pub index: usize,
    pub id: Value,
    pub raw_line: String,
    pub result: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub new_content: Option<String>,
}

/// Mutex-guarded append-only JSONL writer for incremental batch checkpoints.
pub struct CheckpointWriter {
    path: PathBuf,
    writer: Mutex<BufWriter<std::fs::File>>,
    quiet: bool,
    warned: AtomicBool,
}

impl CheckpointWriter {
    pub fn open(path: &Path, append: bool, quiet: bool) -> Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .with_context(|| format!("creating directory {}", parent.display()))?;
            }
        }
        let mut opts = OpenOptions::new();
        opts.create(true).write(true);
        if append {
            opts.append(true);
        } else {
            opts.truncate(true);
        }
        let file = opts
            .open(path)
            .with_context(|| format!("opening --checkpoint {}", path.display()))?;
        Ok(Self {
            path: path.to_path_buf(),
            writer: Mutex::new(BufWriter::new(file)),
            quiet,
            warned: AtomicBool::new(false),
        })
    }

    pub fn append(&self, record: &CheckpointRecord) {
        let line = match serde_json::to_string(record) {
            Ok(s) => s,
            Err(e) => {
                self.warn(&anyhow::Error::from(e));
                return;
            }
        };
        let mut w = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        let res = w
            .write_all(line.as_bytes())
            .and_then(|()| w.write_all(b"\n"))
            .and_then(|()| w.flush());
        if let Err(e) = res {
            self.warn(&anyhow::Error::from(e));
        }
    }

    pub fn flush(&self) -> Result<()> {
        let mut w = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        w.flush()
            .with_context(|| format!("flushing --checkpoint {}", self.path.display()))
    }

    fn warn(&self, err: &anyhow::Error) {
        if !self.quiet && !self.warned.swap(true, Ordering::Relaxed) {
            eprintln!(
                "mercury: warning: failed to write checkpoint {}: {err:#}",
                self.path.display()
            );
        }
    }
}

/// Load and validate a JSONL checkpoint file against `jobs`.
/// Returns only the latest `ok: true` record for each job index so failed or
/// interrupted jobs are re-executed on `--resume`.
pub fn load_checkpoint(path: &Path, jobs: &[Job]) -> Result<HashMap<usize, CheckpointRecord>> {
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("reading --checkpoint {}", path.display()))?;
    let mut latest: HashMap<usize, CheckpointRecord> = HashMap::new();
    for (line_no, raw) in content.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let label = format!("checkpoint line {}", line_no + 1);
        let record: CheckpointRecord =
            serde_json::from_str(line).map_err(|e| UsageError::new(format!("{label}: {e}")))?;
        let Some(job) = jobs.get(record.index) else {
            return Err(UsageError::new(format!(
                "{label}: job index {} out of range for {} input job(s)",
                record.index,
                jobs.len()
            ))
            .into());
        };
        if record.raw_line != job.raw_line() {
            return Err(UsageError::new(format!(
                "{label}: input mismatch at job index {} (input file differs from checkpoint)",
                record.index
            ))
            .into());
        }
        if record.id != *job.id() {
            return Err(UsageError::new(format!(
                "{label}: job id mismatch at index {}",
                record.index
            ))
            .into());
        }
        if record.result["ok"].as_bool().unwrap_or(false) && matches!(job, Job::File { .. }) {
            let report: FileReport =
                serde_json::from_value(record.result.clone()).map_err(|e| {
                    UsageError::new(format!(
                        "{label}: invalid file job result in checkpoint: {e}"
                    ))
                })?;
            if report.changed && record.new_content.is_none() {
                return Err(UsageError::new(format!(
                    "{label}: missing pending new_content for changed file job at index {}",
                    record.index
                ))
                .into());
            }
        }
        latest.insert(record.index, record);
    }
    latest.retain(|_, rec| rec.result["ok"].as_bool().unwrap_or(false));
    Ok(latest)
}

/// Optional execution controls for checkpointing, resuming, and cooperative SIGINT drain.
#[derive(Default)]
pub struct BatchControl {
    pub stop: Option<Arc<AtomicBool>>,
    pub interrupted: Option<Arc<AtomicBool>>,
    /// Immediate cancellation channel (e.g. `SIGTERM`) that aborts in-flight jobs
    /// without waiting for them to drain. When `interrupted` is set and
    /// `hard_shutdown` is `None`, in-flight jobs drain cooperatively on `SIGINT`.
    pub hard_shutdown: Option<ops::ShutdownRx>,
    pub checkpoint: Option<Arc<CheckpointWriter>>,
    pub replayed: HashMap<usize, CheckpointRecord>,
}

type ContextCache = HashMap<
    (PathBuf, ops::ContextOptions),
    Result<Arc<[(String, String)]>, (String, crate::ErrorInfo)>,
>;

async fn load_context_cache<F, Fut>(
    jobs: &[Job],
    dups: &[Option<ops::DuplicateTargetError>],
    mut read_entry: F,
) -> ContextCache
where
    F: FnMut(PathBuf, ops::ContextOptions) -> Fut,
    Fut: std::future::Future<Output = Result<Vec<(String, String)>>>,
{
    let mut cache: ContextCache = HashMap::new();
    for (job, dup) in jobs.iter().zip(dups) {
        let (paths, ctx_opts) = match job {
            Job::File {
                context,
                include_ignored,
                allow_urls,
                ..
            } if dup.is_none() => (
                context,
                ops::ContextOptions {
                    include_ignored: *include_ignored,
                    allow_urls: *allow_urls,
                },
            ),
            Job::File { .. } => continue,
            Job::Gen {
                context,
                include_ignored,
                allow_urls,
                ..
            } => (
                context,
                ops::ContextOptions {
                    include_ignored: *include_ignored,
                    allow_urls: *allow_urls,
                },
            ),
        };
        for path in paths {
            let key = (path.clone(), ctx_opts);
            if cache.contains_key(&key) {
                continue;
            }
            let entry = read_entry(path.clone(), ctx_opts)
                .await
                .map(Arc::<[(String, String)]>::from)
                .map_err(|e| (format!("{e:#}"), crate::ErrorInfo::from_anyhow(&e)));
            cache.insert(key, entry);
        }
    }
    cache
}

fn push_cached_context<'a>(
    out: &mut Vec<(&'a str, &'a str)>,
    paths: &[PathBuf],
    ctx_opts: ops::ContextOptions,
    cache: &'a ContextCache,
) -> Result<(), (String, crate::ErrorInfo)> {
    for path in paths {
        match cache.get(&(path.clone(), ctx_opts)) {
            Some(Ok(entries)) => {
                out.extend(entries.iter().map(|(p, b)| (p.as_str(), b.as_str())));
            }
            Some(Err(err)) => return Err(err.clone()),
            None => {
                return Err((
                    format!(
                        "reading context file {}: missing from batch context cache",
                        Path::new(path).display()
                    ),
                    crate::ErrorInfo::io(),
                ));
            }
        }
    }
    Ok(())
}

fn collect_cached_context_arcs(
    paths: &[PathBuf],
    ctx_opts: ops::ContextOptions,
    cache: &ContextCache,
) -> Vec<Arc<[(String, String)]>> {
    paths
        .iter()
        .filter_map(|path| match cache.get(&(path.clone(), ctx_opts)) {
            Some(Ok(entries)) => Some(Arc::clone(entries)),
            _ => None,
        })
        .collect()
}

/// Run all jobs and optionally verify + roll back all written files if `opts.verify` is set.
pub async fn run_with_report(client: &Client, jobs: Vec<Job>, opts: &RunOptions) -> BatchReport {
    run_with_report_and_control(client, jobs, opts, BatchControl::default()).await
}

/// Run all jobs with optional checkpointing, resume replay, and cooperative stop/SIGINT drain.
pub async fn run_with_report_and_control(
    client: &Client,
    jobs: Vec<Job>,
    opts: &RunOptions,
    control: BatchControl,
) -> BatchReport {
    run_with_report_inner(
        client,
        jobs,
        opts,
        None,
        "skipped due to --fail-fast",
        None,
        control,
        None::<fn(ProgressEvent)>,
    )
    .await
}

/// Run all jobs with writes deferred, invoke `confirm` on the resulting file
/// reports (skipped in `--dry-run`), write only the approved files atomically,
/// and optionally verify + roll back written files if `opts.verify` is set.
pub async fn run_with_confirm<F>(
    client: &Client,
    jobs: Vec<Job>,
    opts: &RunOptions,
    mut confirm: F,
) -> BatchReport
where
    F: FnMut(&[(&Path, &FileReport)]) -> Vec<bool>,
{
    run_with_confirm_with_progress(
        client,
        jobs,
        opts,
        |entries| {
            let selected = confirm(entries);
            Box::pin(async move { selected })
        },
        None::<fn(ProgressEvent)>,
    )
    .await
}

/// Like [`run_with_confirm`], invoking `on_progress` as each job resolves
/// before invoking `confirm`.
pub async fn run_with_confirm_with_progress<F, P>(
    client: &Client,
    jobs: Vec<Job>,
    opts: &RunOptions,
    confirm: F,
    on_progress: Option<P>,
) -> BatchReport
where
    F: for<'a> FnMut(&'a [(&'a Path, &'a FileReport)]) -> futures::future::BoxFuture<'a, Vec<bool>>,
    P: FnMut(ProgressEvent),
{
    run_with_confirm_and_control_with_progress(
        client,
        jobs,
        opts,
        BatchControl::default(),
        confirm,
        on_progress,
    )
    .await
}

/// Like [`run_with_confirm_with_progress`], with checkpoint/resume and
/// graceful-stop controls.
pub async fn run_with_confirm_and_control_with_progress<F, P>(
    client: &Client,
    jobs: Vec<Job>,
    opts: &RunOptions,
    control: BatchControl,
    mut confirm: F,
    on_progress: Option<P>,
) -> BatchReport
where
    F: for<'a> FnMut(&'a [(&'a Path, &'a FileReport)]) -> futures::future::BoxFuture<'a, Vec<bool>>,
    P: FnMut(ProgressEvent),
{
    let was_interrupted = control.interrupted.clone();
    let concurrency = if opts.dry_run { 1 } else { opts.concurrency };
    let sem = Arc::new(Semaphore::new(concurrency.max(1)));
    let gen_opts = RunOptions {
        write: false,
        check_duplicates: true,
        verify: None,
        ..opts.clone()
    };
    let mut outcomes = execute_outcomes(
        client,
        jobs,
        &gen_opts,
        None,
        "skipped due to --fail-fast",
        Some(Arc::clone(&sem)),
        control,
        on_progress,
    )
    .await;

    let post = if opts.dry_run
        || was_interrupted
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Acquire))
        || ops::shutdown_signal(opts.shutdown.as_ref()).is_some()
    {
        ops::PostWriteOutcome::default()
    } else {
        let selected = {
            let readonly: Vec<(&Path, &FileReport)> = outcomes
                .iter()
                .filter_map(|outcome| match outcome {
                    JobOutcome::File(file) => Some((file.path.as_path(), &file.report)),
                    JobOutcome::Json(_) => None,
                })
                .collect();
            confirm(&readonly).await
        };
        let mut commit_opts = opts.clone();
        commit_opts.write = true;
        let needs_repair_context =
            !commit_opts.dry_run && commit_opts.verify.is_some() && commit_opts.verify_retries > 0;
        let mut targets: Vec<ops::RepairTarget<'_>> = outcomes
            .iter_mut()
            .filter_map(|outcome| match outcome {
                JobOutcome::File(file) => {
                    let mut context = Vec::new();
                    if needs_repair_context {
                        context.extend(
                            commit_opts
                                .context
                                .iter()
                                .map(|(p, b)| (p.as_str(), b.as_str())),
                        );
                        for entries in &file.extra_context {
                            context.extend(entries.iter().map(|(p, b)| (p.as_str(), b.as_str())));
                        }
                    }
                    Some(ops::RepairTarget {
                        path: file.path.as_path(),
                        report: &mut file.report,
                        task: &file.task,
                        client: &file.client,
                        opts: &commit_opts,
                        context,
                        temperature: file.temperature,
                        max_tokens: file.max_tokens,
                    })
                }
                JobOutcome::Json(_) => None,
            })
            .collect();
        ops::commit_and_verify_with_retries(
            &mut targets,
            &commit_opts,
            &sem,
            None,
            Some(&selected),
            Some(&mut confirm),
            |path, content| Box::pin(ops::write_atomic(path, content)),
        )
        .await
    };

    BatchReport {
        results: serialize_outcomes(outcomes),
        verify: post.verify,
        undo_saved: post.undo_saved,
        commit: post.commit,
        error: post.commit_error,
    }
}

/// Like [`run_with_report`], invoking `on_progress` as each job resolves
/// (including jobs skipped due to `--fail-fast`).
pub async fn run_with_report_with_progress<P>(
    client: &Client,
    jobs: Vec<Job>,
    opts: &RunOptions,
    on_progress: P,
) -> BatchReport
where
    P: FnMut(ProgressEvent),
{
    run_with_report_and_control_with_progress(
        client,
        jobs,
        opts,
        BatchControl::default(),
        on_progress,
    )
    .await
}

/// Like [`run_with_report_and_control`], also invoking `on_progress` as each job resolves.
pub async fn run_with_report_and_control_with_progress<P>(
    client: &Client,
    jobs: Vec<Job>,
    opts: &RunOptions,
    control: BatchControl,
    on_progress: P,
) -> BatchReport
where
    P: FnMut(ProgressEvent),
{
    run_with_report_inner(
        client,
        jobs,
        opts,
        None,
        "skipped due to --fail-fast",
        None,
        control,
        Some(on_progress),
    )
    .await
}

fn job_progress_label(job: &Job) -> String {
    match job {
        Job::File { id, job, .. } => match id {
            Value::String(s) if !s.is_empty() => s.clone(),
            _ => job.path.display().to_string(),
        },
        Job::Gen { id, .. } => match id {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        },
    }
}

struct FileOutcome {
    id: Value,
    path: PathBuf,
    task: FileTask,
    client: Client,
    extra_context: Vec<Arc<[(String, String)]>>,
    temperature: Option<f32>,
    max_tokens: Option<u32>,
    report: FileReport,
}

enum JobOutcome {
    File(Box<FileOutcome>),
    Json(Value),
}

impl JobOutcome {
    fn is_ok(&self) -> bool {
        match self {
            JobOutcome::File(file) => file.report.ok,
            JobOutcome::Json(v) => v["ok"].as_bool().unwrap_or(false),
        }
    }

    fn to_checkpoint_record(&self, index: usize, raw_line: String) -> CheckpointRecord {
        match self {
            JobOutcome::File(file) => {
                let mut result = serde_json::to_value(&file.report).unwrap_or_default();
                result["id"] = file.id.clone();
                let new_content = if file.report.ok {
                    file.report.new_content.clone()
                } else {
                    None
                };
                CheckpointRecord {
                    index,
                    id: file.id.clone(),
                    raw_line,
                    result,
                    new_content,
                }
            }
            JobOutcome::Json(v) => CheckpointRecord {
                index,
                id: v["id"].clone(),
                raw_line,
                result: v.clone(),
                new_content: None,
            },
        }
    }
}

fn serialize_outcomes(outcomes: Vec<JobOutcome>) -> Vec<Value> {
    outcomes
        .into_iter()
        .map(|outcome| match outcome {
            JobOutcome::File(file) => {
                let mut v = serde_json::to_value(&file.report).unwrap_or_default();
                v["id"] = file.id;
                v
            }
            JobOutcome::Json(v) => v,
        })
        .collect()
}

pub(crate) async fn run_with_report_and_normalized(
    client: &Client,
    jobs: Vec<Job>,
    opts: &RunOptions,
    normalized_file_paths: Option<&[PathBuf]>,
    fail_fast_reason: &str,
    permits: Option<Arc<Semaphore>>,
) -> BatchReport {
    run_with_report_inner(
        client,
        jobs,
        opts,
        normalized_file_paths,
        fail_fast_reason,
        permits,
        BatchControl::default(),
        None::<fn(ProgressEvent)>,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn run_with_report_inner<P>(
    client: &Client,
    jobs: Vec<Job>,
    opts: &RunOptions,
    normalized_file_paths: Option<&[PathBuf]>,
    fail_fast_reason: &str,
    permits: Option<Arc<Semaphore>>,
    control: BatchControl,
    on_progress: Option<P>,
) -> BatchReport
where
    P: FnMut(ProgressEvent),
{
    let was_interrupted = control.interrupted.clone();

    let concurrency = if opts.dry_run { 1 } else { opts.concurrency };
    let sem = permits.unwrap_or_else(|| Arc::new(Semaphore::new(concurrency.max(1))));
    let mut outcomes = execute_outcomes(
        client,
        jobs,
        opts,
        normalized_file_paths,
        fail_fast_reason,
        Some(Arc::clone(&sem)),
        control,
        on_progress,
    )
    .await;

    let post = if was_interrupted
        .as_ref()
        .is_some_and(|f| f.load(Ordering::Acquire))
    {
        ops::PostWriteOutcome::default()
    } else {
        let needs_repair_context =
            opts.write && !opts.dry_run && opts.verify.is_some() && opts.verify_retries > 0;
        let mut targets: Vec<ops::RepairTarget<'_>> = outcomes
            .iter_mut()
            .filter_map(|outcome| match outcome {
                JobOutcome::File(file) => {
                    let mut context = Vec::new();
                    if needs_repair_context {
                        context.extend(opts.context.iter().map(|(p, b)| (p.as_str(), b.as_str())));
                        for entries in &file.extra_context {
                            context.extend(entries.iter().map(|(p, b)| (p.as_str(), b.as_str())));
                        }
                    }
                    Some(ops::RepairTarget {
                        path: file.path.as_path(),
                        report: &mut file.report,
                        task: &file.task,
                        client: &file.client,
                        opts,
                        context,
                        temperature: file.temperature,
                        max_tokens: file.max_tokens,
                    })
                }
                JobOutcome::Json(_) => None,
            })
            .collect();
        ops::commit_and_verify_with_retries(
            &mut targets,
            opts,
            &sem,
            None,
            None,
            None::<ops::ConfirmRepairFn>,
            |path, content| Box::pin(ops::write_atomic(path, content)),
        )
        .await
    };

    BatchReport {
        results: serialize_outcomes(outcomes),
        verify: post.verify,
        undo_saved: post.undo_saved,
        commit: post.commit,
        error: post.commit_error,
    }
}

#[allow(clippy::too_many_arguments)]
async fn execute_outcomes<P>(
    client: &Client,
    jobs: Vec<Job>,
    opts: &RunOptions,
    normalized_file_paths: Option<&[PathBuf]>,
    fail_fast_reason: &str,
    permits: Option<Arc<Semaphore>>,
    control: BatchControl,
    mut on_progress: Option<P>,
) -> Vec<JobOutcome>
where
    P: FnMut(ProgressEvent),
{
    let graceful_drain = control.interrupted.is_some();
    let loop_shutdown = if graceful_drain {
        control.hard_shutdown
    } else {
        control.hard_shutdown.or_else(|| opts.shutdown.clone())
    };
    let needs_repair_context =
        opts.write && !opts.dry_run && opts.verify.is_some() && opts.verify_retries > 0;
    // Two jobs writing the same file would race; refuse the later duplicates.
    let mut dup_iter = if opts.write || opts.check_duplicates {
        let file_paths: Vec<PathBuf> = jobs
            .iter()
            .filter_map(|j| match j {
                Job::File { job, .. } => Some(job.path.clone()),
                Job::Gen { .. } => None,
            })
            .collect();
        match normalized_file_paths {
            Some(normalized) if normalized.len() == file_paths.len() => {
                ops::duplicate_targets_from_normalized(&file_paths, normalized)
            }
            _ => ops::duplicate_targets(file_paths.iter().map(PathBuf::as_path)).await,
        }
    } else {
        Vec::new()
    }
    .into_iter();
    let dups: Vec<Option<ops::DuplicateTargetError>> = jobs
        .iter()
        .map(|j| match j {
            Job::File { .. } => dup_iter.next().flatten(),
            Job::Gen { .. } => None,
        })
        .collect();
    let n = jobs.len();
    let context_cache = load_context_cache(&jobs, &dups, |path, ctx_opts| async move {
        ops::read_context_with_options(&[path], ctx_opts).await
    })
    .await;
    let context_cache = &context_cache;
    let concurrency = if opts.dry_run { 1 } else { opts.concurrency };
    let sem = permits.unwrap_or_else(|| Arc::new(Semaphore::new(concurrency.max(1))));
    let stop = control
        .stop
        .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
    let interrupted = control
        .interrupted
        .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
    let checkpoint = control.checkpoint;
    let mut replayed = control.replayed;
    let fail_fast = opts.fail_fast;
    let labels: Vec<String> = jobs.iter().map(job_progress_label).collect();
    let total = labels.len();
    let mut completed = 0usize;
    let mut failed_count = 0usize;
    let job_ids: Vec<Value> = jobs.iter().map(|j| j.id().clone()).collect();
    let mut outcomes: Vec<Option<JobOutcome>> = (0..n).map(|_| None).collect();
    let mut pending = Vec::with_capacity(n);
    for (idx, (job, dup)) in jobs.into_iter().zip(dups).enumerate() {
        if let Some(record) = replayed.remove(&idx) {
            let outcome = match job {
                Job::Gen { .. } => JobOutcome::Json(record.result),
                Job::File {
                    id,
                    job,
                    context,
                    include_ignored,
                    allow_urls,
                    max_tokens,
                    temperature,
                    profile,
                    provider,
                    model,
                    max_cost,
                    ..
                } => {
                    let mut report: FileReport = serde_json::from_value(record.result)
                        .expect("validated file checkpoint record");
                    report.written = false;
                    report.reverted = false;
                    report.new_content = record.new_content;
                    if (opts.write || opts.check_duplicates)
                        && !opts.dry_run
                        && report.ok
                        && report.changed
                    {
                        match tokio::fs::read_to_string(&job.path).await {
                            Ok(orig) => report.set_original(Some(orig)),
                            Err(e) => {
                                report.ok = false;
                                report.error = Some(format!(
                                    "reading {} for checkpoint apply: {e}",
                                    job.path.display()
                                ));
                                report.error_info = Some(crate::ErrorInfo::io());
                            }
                        }
                    }
                    let job_overrides = ExecOverrides {
                        max_tokens,
                        temperature,
                        profile,
                        provider,
                        model,
                        max_cost,
                    };
                    let job_client = client
                        .with_job_overrides(&job_overrides)
                        .unwrap_or_else(|_| client.clone());
                    let eff_temperature = temperature.or(opts.temperature);
                    let eff_max_tokens = max_tokens.or(opts.max_tokens);
                    let ctx_opts = ops::ContextOptions {
                        include_ignored,
                        allow_urls,
                    };
                    let extra_context = if needs_repair_context {
                        collect_cached_context_arcs(&context, ctx_opts, context_cache)
                    } else {
                        Vec::new()
                    };
                    JobOutcome::File(Box::new(FileOutcome {
                        id,
                        path: job.path,
                        task: job.task,
                        client: job_client,
                        extra_context,
                        temperature: eff_temperature,
                        max_tokens: eff_max_tokens,
                        report,
                    }))
                }
            };
            completed += 1;
            if !outcome.is_ok() {
                failed_count += 1;
            }
            if let Some(cb) = on_progress.as_mut() {
                cb(ProgressEvent {
                    completed,
                    total,
                    failed: failed_count,
                    label: labels.get(idx).cloned().unwrap_or_default(),
                });
            }
            outcomes[idx] = Some(outcome);
        } else {
            pending.push((idx, job, dup));
        }
    }

    let pending_outcomes: Vec<(usize, JobOutcome)> =
        ops::run_unordered_in_order_with_stop_and_progress(
            pending,
            concurrency,
            &stop,
            loop_shutdown,
            |(idx, job, dup)| {
                let stop = Arc::clone(&stop);
                let sem = Arc::clone(&sem);
                let checkpoint = checkpoint.clone();
                async move {
                    let raw_line = job.raw_line().to_string();
                    let outcome = match job {
                        Job::File { id, .. } if dup.is_some() => JobOutcome::Json(job_error_json(
                            &id,
                            dup.map(|e| e.to_string()).unwrap_or_default(),
                            &crate::ErrorInfo::usage(),
                        )),
                        Job::File {
                            id,
                            job,
                            context,
                            include_ignored,
                            allow_urls,
                            max_tokens,
                            temperature,
                            profile,
                            provider,
                            model,
                            max_cost,
                            ..
                        } => {
                            let job_overrides = ExecOverrides {
                                max_tokens,
                                temperature,
                                profile,
                                provider,
                                model,
                                max_cost,
                            };
                            match client.with_job_overrides(&job_overrides) {
                                Err(e) => JobOutcome::Json(job_error_json(
                                    &id,
                                    format!("{e:#}"),
                                    &crate::ErrorInfo::from_anyhow(&e),
                                )),
                                Ok(job_client) => {
                                    let ctx_opts = ops::ContextOptions {
                                        include_ignored,
                                        allow_urls,
                                    };
                                    let mut ctx =
                                        Vec::with_capacity(opts.context.len() + context.len());
                                    ctx.extend(
                                        opts.context.iter().map(|(p, b)| (p.as_str(), b.as_str())),
                                    );
                                    match push_cached_context(
                                        &mut ctx,
                                        &context,
                                        ctx_opts,
                                        context_cache,
                                    ) {
                                        Err((err, info)) => {
                                            JobOutcome::Json(job_error_json(&id, err, &info))
                                        }
                                        Ok(()) => {
                                            let path = job.path.clone();
                                            let eff_temperature = temperature.or(opts.temperature);
                                            let eff_max_tokens = max_tokens.or(opts.max_tokens);
                                            let file = ops::run_one_with_context(
                                                &job_client,
                                                &job,
                                                &ctx,
                                                opts,
                                                eff_temperature,
                                                eff_max_tokens,
                                                &sem,
                                            )
                                            .await;
                                            let extra_context = if needs_repair_context {
                                                collect_cached_context_arcs(
                                                    &context,
                                                    ctx_opts,
                                                    context_cache,
                                                )
                                            } else {
                                                Vec::new()
                                            };
                                            JobOutcome::File(Box::new(FileOutcome {
                                                id,
                                                path,
                                                task: job.task,
                                                client: job_client,
                                                extra_context,
                                                temperature: eff_temperature,
                                                max_tokens: eff_max_tokens,
                                                report: file,
                                            }))
                                        }
                                    }
                                }
                            }
                        }
                        Job::Gen {
                            id,
                            mut req,
                            context,
                            include_ignored,
                            allow_urls,
                            no_instructions,
                            profile,
                            provider,
                            model,
                            max_cost,
                            ..
                        } => {
                            let job_overrides = ExecOverrides {
                                max_tokens: req.max_tokens,
                                temperature: req.temperature,
                                profile,
                                provider,
                                model,
                                max_cost,
                            };
                            match client.with_job_overrides(&job_overrides) {
                                Err(e) => JobOutcome::Json(job_error_json(
                                    &id,
                                    format!("{e:#}"),
                                    &crate::ErrorInfo::from_anyhow(&e),
                                )),
                                Ok(job_client) => {
                                    let ctx_opts = ops::ContextOptions {
                                        include_ignored,
                                        allow_urls,
                                    };
                                    let mut ctx = Vec::with_capacity(
                                        req.context.len() + context.len() + opts.context.len(),
                                    );
                                    ctx.extend(
                                        req.context.iter().map(|(p, b)| (p.as_str(), b.as_str())),
                                    );
                                    match push_cached_context(
                                        &mut ctx,
                                        &context,
                                        ctx_opts,
                                        context_cache,
                                    ) {
                                        Err((err, info)) => {
                                            JobOutcome::Json(job_error_json(&id, err, &info))
                                        }
                                        Ok(()) => {
                                            ctx.extend(
                                                opts.context
                                                    .iter()
                                                    .map(|(p, b)| (p.as_str(), b.as_str())),
                                            );
                                            if !no_instructions && req.instructions.is_none() {
                                                req.instructions = opts.instructions.clone();
                                            }
                                            if req.temperature.is_none() {
                                                req.temperature = opts.temperature;
                                            }
                                            if req.max_tokens.is_none() {
                                                req.max_tokens = opts.max_tokens;
                                            }
                                            let v = if opts.dry_run {
                                                match DryRunPreview::for_gen_with_context(
                                                    &job_client,
                                                    &req,
                                                    &ctx,
                                                ) {
                                                    Ok(preview) => json!({
                                                        "id": id,
                                                        "ok": true,
                                                        "dry_run": preview,
                                                    }),
                                                    Err(e) => job_error_json(
                                                        &id,
                                                        format!("{e:#}"),
                                                        &crate::ErrorInfo::from_anyhow(&e),
                                                    ),
                                                }
                                            } else {
                                                let _permit =
                                                    sem.acquire().await.expect("semaphore open");
                                                let res = tasks::generate_with_context(
                                                    &job_client,
                                                    &req,
                                                    &ctx,
                                                )
                                                .await;
                                                drop(_permit);
                                                match res {
                                                    Ok(r) => {
                                                        let mut obj = serde_json::Map::new();
                                                        obj.insert("id".into(), json!(id));
                                                        obj.insert(
                                                            "ok".into(),
                                                            json!(!r.truncated),
                                                        );
                                                        obj.insert(
                                                            "output".into(),
                                                            json!(r.output),
                                                        );
                                                        obj.insert(
                                                            "truncated".into(),
                                                            json!(r.truncated),
                                                        );
                                                        obj.insert("meta".into(), json!(r.meta));
                                                        if r.truncated {
                                                            obj.insert(
                                                                "error".into(),
                                                                json!(crate::OUTPUT_TRUNCATED_MSG),
                                                            );
                                                            crate::ErrorInfo::output_truncated()
                                                                .insert_into(&mut obj);
                                                        }
                                                        serde_json::Value::Object(obj)
                                                    }
                                                    Err(e) => job_error_json(
                                                        &id,
                                                        format!("{e:#}"),
                                                        &crate::ErrorInfo::from_anyhow(&e),
                                                    ),
                                                }
                                            };
                                            JobOutcome::Json(v)
                                        }
                                    }
                                }
                            }
                        }
                    };
                    if let Some(ckpt) = &checkpoint {
                        let rec = outcome.to_checkpoint_record(idx, raw_line);
                        ckpt.append(&rec);
                    }
                    if fail_fast && !outcome.is_ok() {
                        stop.store(true, Ordering::Release);
                    }
                    (idx, outcome)
                }
            },
            |(idx, job, _dup)| {
                let reason = if interrupted.load(Ordering::Acquire) {
                    "interrupted by SIGINT"
                } else {
                    fail_fast_reason
                };
                (
                    idx,
                    JobOutcome::Json(job_error_json(
                        job.id(),
                        reason,
                        &crate::ErrorInfo::cancelled(),
                    )),
                )
            },
            on_progress.as_mut().map(|cb| {
                move |_pending_idx: usize, (orig_idx, outcome): &(usize, JobOutcome)| {
                    completed += 1;
                    if !outcome.is_ok() {
                        failed_count += 1;
                    }
                    cb(ProgressEvent {
                        completed,
                        total,
                        failed: failed_count,
                        label: labels.get(*orig_idx).cloned().unwrap_or_default(),
                    });
                }
            }),
        )
        .await;

    for (idx, outcome) in pending_outcomes {
        outcomes[idx] = Some(outcome);
    }
    let outcomes: Vec<JobOutcome> = outcomes
        .into_iter()
        .enumerate()
        .map(|(idx, o)| {
            o.unwrap_or_else(|| {
                JobOutcome::Json(job_error_json(
                    &job_ids[idx],
                    "interrupted",
                    &crate::ErrorInfo::cancelled(),
                ))
            })
        })
        .collect();

    if let Some(ckpt) = &checkpoint {
        if let Err(e) = ckpt.flush() {
            ckpt.warn(&e);
        }
    }

    outcomes
}

fn job_error_json(id: &Value, msg: impl Into<String>, info: &crate::ErrorInfo) -> Value {
    let mut v = info.to_error_envelope(&msg.into());
    v["id"] = id.clone();
    v
}

/// Run all jobs; returns one JSON value per job in input order.
/// File jobs never write here unless `opts.write` is set. If `opts.verify` is set,
/// verification runs once after all jobs finish and rolls back written files on failure.
pub async fn run(client: &Client, jobs: Vec<Job>, opts: &RunOptions) -> Vec<Value> {
    run_with_report(client, jobs, opts).await.results
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn parses_mixed_jobs() {
        let jobs = parse(
            "# comment\n{\"op\":\"edit\",\"file\":\"a\",\"instruction\":\"x\"}\n\n\
             {\"id\":\"g\",\"op\":\"gen\",\"prompt\":\"p\"}\n{\"op\":\"fill\",\"file\":\"b\"}",
        )
        .await
        .unwrap();
        assert_eq!(jobs.len(), 3);
        assert!(matches!(&jobs[1], Job::Gen { id, .. } if id == "g"));
    }

    #[tokio::test]
    async fn rejects_missing_fields() {
        assert!(parse("{\"op\":\"edit\",\"file\":\"a\"}").await.is_err());
        assert!(parse("{\"op\":\"nope\"}").await.is_err());
    }

    #[tokio::test]
    async fn parses_gen_options_and_context() {
        let missing_first = PathBuf::from("/nonexistent/batch-parse-test/first.txt");
        let missing_second = PathBuf::from("/nonexistent/batch-parse-test/second.txt");
        let line = json!({
            "id": "g1",
            "op": "gen",
            "prompt": "do it",
            "context": [&missing_first, &missing_second],
            "max_tokens": 512,
            "temperature": 0.25
        })
        .to_string();
        // parse must not read context files from disk; nonexistent paths succeed here.
        let jobs = parse(&line).await.unwrap();
        assert_eq!(jobs.len(), 1);
        match &jobs[0] {
            Job::Gen {
                id,
                req,
                context,
                profile,
                ..
            } => {
                assert_eq!(id, "g1");
                assert!(req.context.is_empty());
                assert_eq!(context, &vec![missing_first, missing_second]);
                assert_eq!(req.max_tokens, Some(512));
                assert_eq!(req.temperature, Some(0.25));
                assert_eq!(profile.as_deref(), None);
            }
            _ => panic!("expected Job::Gen"),
        }
    }

    fn user_message(req: &Value) -> &str {
        req["messages"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["role"] == "user")
            .unwrap()["content"]
            .as_str()
            .unwrap()
    }

    #[tokio::test]
    async fn defers_missing_gen_context_until_run() {
        let missing = "/nonexistent/path/ctx.txt";
        let line = json!({
            "id": "g1",
            "op": "gen",
            "prompt": "p",
            "context": [missing]
        })
        .to_string();
        let jobs = parse(&line).await.unwrap();
        let (client, recorded) = crate::test_support::mock_client("ok");
        let results = run(&client, jobs, &RunOptions::default()).await;
        assert_eq!(results.len(), 1);
        assert_eq!(results[0]["id"], "g1");
        assert_eq!(results[0]["ok"], false);
        let err = results[0]["error"].as_str().unwrap();
        assert!(err.contains("reading context file"), "got: {err}");
        assert!(err.contains(missing), "got: {err}");
        assert!(recorded.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn rejects_unknown_keys_with_line_number() {
        let cases = [
            (
                "\n{\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"x\",\"line\":\"1:5\"}",
                "batch line 2",
                "line",
            ),
            (
                "{\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"x\",\"write\":true}",
                "batch line 1",
                "write",
            ),
            (
                "{\"op\":\"fill\",\"file\":\"a.rs\",\"unknown_key\":1}",
                "batch line 1",
                "unknown_key",
            ),
        ];
        for (input, expected_line, expected_key) in cases {
            let err = parse(input).await.err().unwrap();
            let msg = format!("{err:#}");
            assert!(msg.contains(expected_line), "got: {msg}");
            assert!(msg.contains(expected_key), "got: {msg}");
        }
    }

    #[tokio::test]
    async fn rejects_op_mismatched_keys_with_line_number() {
        let cases = [
            (
                "{\"op\":\"gen\",\"prompt\":\"p\",\"lines\":\"1:5\"}",
                "batch line 1",
                "lines",
            ),
            (
                "# comment\n{\"op\":\"fill\",\"file\":\"a.rs\",\"lines\":\"1:5\"}",
                "batch line 2",
                "lines",
            ),
            (
                "{\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"x\",\"prompt\":\"p\"}",
                "batch line 1",
                "prompt",
            ),
            (
                "{\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"x\",\"code_only\":true}",
                "batch line 1",
                "code_only",
            ),
        ];
        for (input, expected_line, expected_key) in cases {
            let err = parse(input).await.err().unwrap();
            let msg = format!("{err:#}");
            assert!(msg.contains(expected_line), "got: {msg}");
            assert!(msg.contains(expected_key), "got: {msg}");
        }
    }

    #[tokio::test]
    async fn rejects_mistyped_values_with_line_number() {
        let cases = [
            "{\"op\":\"gen\",\"prompt\":\"p\",\"code\":\"true\"}",
            "{\"op\":\"gen\",\"prompt\":\"p\",\"max_tokens\":\"512\"}",
            "{\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"x\",\"lines\":[1,2]}",
            "{\"op\":\"fill\",\"file\":\"a.rs\",\"context\":\"ref.rs\"}",
        ];
        for input in cases {
            let err = parse(input).await.err().unwrap();
            let msg = format!("{err:#}");
            assert!(msg.contains("batch line 1"), "got: {msg}");
        }
    }

    #[tokio::test]
    async fn accepts_code_only_and_context_files_aliases() {
        let dir = tempfile::tempdir().unwrap();
        let ctx_path = dir.path().join("ctx.txt");
        std::fs::write(&ctx_path, "ctx").unwrap();
        let input = [
            json!({"op": "edit", "file": "a.rs", "instruction": "x", "context_files": [&ctx_path]}),
            json!({"op": "fill", "file": "b.rs", "context_files": [&ctx_path]}),
            json!({"op": "gen", "prompt": "p", "code_only": true, "context_files": [&ctx_path]}),
        ]
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");
        let jobs = parse(&input).await.unwrap();
        assert_eq!(jobs.len(), 3);
        assert!(
            matches!(&jobs[0], Job::File { context, .. } if context == std::slice::from_ref(&ctx_path))
        );
        assert!(
            matches!(&jobs[1], Job::File { context, .. } if context == std::slice::from_ref(&ctx_path))
        );
        assert!(matches!(
            &jobs[2],
            Job::Gen { req, context, .. }
                if req.code_only && req.context.is_empty() && context == std::slice::from_ref(&ctx_path)
        ));
    }

    #[tokio::test]
    async fn run_merges_opts_fallbacks_for_gen_jobs() {
        let (client, recorded) = crate::test_support::mock_client("ok");

        let jobs = parse(
            "{\"id\":\"fallback\",\"op\":\"gen\",\"prompt\":\"p1\"}\n\
             {\"id\":\"override\",\"op\":\"gen\",\"prompt\":\"p2\",\"temperature\":0.9,\"max_tokens\":128}",
        )
        .await
        .unwrap();
        let opts = RunOptions {
            concurrency: 1,
            temperature: Some(0.2),
            max_tokens: Some(256),
            ..Default::default()
        };

        let results = run(&client, jobs, &opts).await;
        assert_eq!(results.len(), 2);
        assert_eq!(results[0]["ok"], true);
        assert_eq!(results[1]["ok"], true);

        let reqs = recorded.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        assert!((reqs[0]["temperature"].as_f64().unwrap() - 0.2).abs() < 1e-5);
        assert_eq!(reqs[0]["max_tokens"], 256);
        assert!((reqs[1]["temperature"].as_f64().unwrap() - 0.9).abs() < 1e-5);
        assert_eq!(reqs[1]["max_tokens"], 128);
    }

    #[tokio::test]
    async fn deduplicates_shared_context_reads_and_preserves_prompt_order() {
        let dir = tempfile::tempdir().unwrap();
        let ctx_a = dir.path().join("ctx_a.txt");
        let ctx_b = dir.path().join("ctx_b.txt");
        let dup_only_ctx = dir.path().join("dup_only.txt");
        let edit_file = dir.path().join("edit.txt");
        let fill_file = dir.path().join("fill.txt");
        std::fs::write(&ctx_a, "BODY_A").unwrap();
        std::fs::write(&ctx_b, "BODY_B").unwrap();
        std::fs::write(&dup_only_ctx, "DUP_ONLY").unwrap();
        std::fs::write(&edit_file, "old\n").unwrap();
        std::fs::write(&fill_file, "before\n// MERCURY:FILL\nafter\n").unwrap();

        let input = [
            json!({
                "id": "e1",
                "op": "edit",
                "file": &edit_file,
                "instruction": "change",
                "context": [&ctx_a, &ctx_b]
            }),
            json!({
                "id": "e_dup",
                "op": "edit",
                "file": &edit_file,
                "instruction": "dup",
                "context": [&dup_only_ctx]
            }),
            json!({
                "id": "f1",
                "op": "fill",
                "file": &fill_file,
                "context": [&ctx_a, &ctx_b]
            }),
            json!({
                "id": "g1",
                "op": "gen",
                "prompt": "make something",
                "context": [&ctx_a, &ctx_b]
            }),
        ]
        .into_iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("\n");

        // Verify load_context_cache reads each unique non-duplicate path exactly once.
        let jobs_for_cache = parse(&input).await.unwrap();
        let dups = vec![
            None,
            Some(ops::DuplicateTargetError {
                canonical: edit_file.clone(),
                first: edit_file.clone(),
                second: edit_file.clone(),
            }),
            None,
            None,
        ];
        let mut read_counts: HashMap<(PathBuf, ops::ContextOptions), usize> = HashMap::new();
        let cache = load_context_cache(&jobs_for_cache, &dups, |path, ctx_opts| {
            *read_counts.entry((path.clone(), ctx_opts)).or_insert(0) += 1;
            async move { ops::read_context_with_options(&[path], ctx_opts).await }
        })
        .await;
        let expected_opts = ops::ContextOptions::with_urls(false);
        assert_eq!(read_counts.get(&(ctx_a.clone(), expected_opts)), Some(&1));
        assert_eq!(read_counts.get(&(ctx_b.clone(), expected_opts)), Some(&1));
        assert_eq!(
            read_counts.get(&(dup_only_ctx.clone(), expected_opts)),
            None
        );
        assert_eq!(cache.len(), 2);

        // Verify end-to-end prompts preserve exact context ordering for edit, fill, and gen.
        let jobs = parse(&input).await.unwrap();
        let (client, recorded) = crate::test_support::mock_client("```\nnew\n```");
        let opts = RunOptions {
            write: true,
            concurrency: 1,
            context: vec![("shared_opt.txt".into(), "OPT_BODY".into())],
            ..Default::default()
        };
        let results = run(&client, jobs, &opts).await;
        assert_eq!(results.len(), 4);
        assert_eq!(results[0]["ok"], true);
        assert_eq!(results[1]["ok"], false); // duplicate target rejected
        assert_eq!(results[2]["ok"], true);
        assert_eq!(results[3]["ok"], true);

        let reqs = recorded.lock().unwrap();
        assert_eq!(reqs.len(), 3);

        // Edit: opts.context followed by per-job context paths.
        let edit_prompt = user_message(&reqs[0]);
        let opt_pos = edit_prompt.find("OPT_BODY").unwrap();
        let a_pos = edit_prompt.find("BODY_A").unwrap();
        let b_pos = edit_prompt.find("BODY_B").unwrap();
        assert!(
            opt_pos < a_pos && a_pos < b_pos,
            "edit prompt: {edit_prompt}"
        );

        // Fill: opts.context followed by per-job context paths.
        let fill_prompt = user_message(&reqs[1]);
        let opt_pos = fill_prompt.find("OPT_BODY").unwrap();
        let a_pos = fill_prompt.find("BODY_A").unwrap();
        let b_pos = fill_prompt.find("BODY_B").unwrap();
        assert!(
            opt_pos < a_pos && a_pos < b_pos,
            "fill prompt: {fill_prompt}"
        );

        // Gen: per-job context paths followed by opts.context.
        let gen_prompt = user_message(&reqs[2]);
        let a_pos = gen_prompt.find("BODY_A").unwrap();
        let b_pos = gen_prompt.find("BODY_B").unwrap();
        let opt_pos = gen_prompt.find("OPT_BODY").unwrap();
        assert!(a_pos < b_pos && b_pos < opt_pos, "gen prompt: {gen_prompt}");
    }

    #[tokio::test]
    async fn missing_context_fails_only_affected_jobs() {
        let dir = tempfile::tempdir().unwrap();
        let valid_ctx = dir.path().join("valid.txt");
        let missing_ctx = dir.path().join("does_not_exist.txt");
        let edit_file = dir.path().join("edit.txt");
        let fill_file = dir.path().join("fill.txt");
        std::fs::write(&valid_ctx, "VALID_CTX").unwrap();
        std::fs::write(&edit_file, "old\n").unwrap();
        std::fs::write(&fill_file, "before\n// MERCURY:FILL\nafter\n").unwrap();

        let input = [
            json!({
                "id": "bad_gen",
                "op": "gen",
                "prompt": "p",
                "context": [&missing_ctx]
            }),
            json!({
                "id": "bad_edit",
                "op": "edit",
                "file": &edit_file,
                "instruction": "x",
                "context": [&missing_ctx]
            }),
            json!({
                "id": "bad_fill",
                "op": "fill",
                "file": &fill_file,
                "context": [&missing_ctx]
            }),
            json!({
                "id": "good_gen",
                "op": "gen",
                "prompt": "p",
                "context": [&valid_ctx]
            }),
            json!({
                "id": "good_edit",
                "op": "edit",
                "file": &edit_file,
                "instruction": "x",
                "context": [&valid_ctx]
            }),
        ]
        .into_iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("\n");

        let jobs = parse(&input).await.unwrap();
        let (client, recorded) = crate::test_support::mock_client("```\nnew\n```");
        let opts = RunOptions {
            concurrency: 4,
            ..Default::default()
        };
        let results = run(&client, jobs, &opts).await;
        assert_eq!(results.len(), 5);

        for (idx, res) in results.iter().enumerate().take(3) {
            assert_eq!(res["ok"], false, "job {idx} should fail");
            let err = res["error"].as_str().unwrap();
            assert!(err.contains("reading context file"), "got: {err}");
        }
        assert_eq!(results[3]["id"], "good_gen");
        assert_eq!(results[3]["ok"], true);
        assert_eq!(results[4]["id"], "good_edit");
        assert_eq!(results[4]["ok"], true);
        assert_eq!(recorded.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn run_with_report_reverts_all_written_files_concurrently_on_failed_verify() {
        use std::time::Duration;

        use crate::provider::Ledger;
        use crate::test_support::{stub_provider, MockServer};

        let server = MockServer::start_ok("updated\n");
        let mut provider = stub_provider(&server.url);
        provider.timeout_secs = Some(30);
        let client = Client::new(vec![("stub".into(), provider)], Ledger::new(None));

        let dir = tempfile::tempdir().unwrap();
        let mut paths = Vec::new();
        let mut jobs = Vec::new();
        for i in 0..12 {
            let p = dir.path().join(format!("batch-{i:02}.txt"));
            std::fs::write(&p, format!("original-{i}\n")).unwrap();
            paths.push(p.clone());
            jobs.push(Job::File {
                id: json!(format!("job-{i}")),
                job: FileJob {
                    path: p,
                    task: FileTask::Edit {
                        instruction: "update".into(),
                        lines: None,
                        regex: None,
                        symbol: None,
                        system: None,
                        no_instructions: false,
                        skip_safety_guards: false,
                    },
                },
                context: Vec::new(),
                include_ignored: false,
                allow_urls: false,
                max_tokens: None,
                temperature: None,
                profile: None,
                provider: None,
                model: None,
                max_cost: None,
                raw_line: String::new(),
            });
        }

        let opts = RunOptions {
            write: true,
            verify: Some("exit 1".into()),
            verify_timeout: Duration::from_secs(10),
            concurrency: 4,
            ..Default::default()
        };

        let report = run_with_report(&client, jobs, &opts).await;
        assert!(!report.verify.as_ref().unwrap().passed);
        assert_eq!(report.results.len(), 12);
        for (i, (p, val)) in paths.iter().zip(report.results.iter()).enumerate() {
            assert_eq!(val["id"], format!("job-{i}"));
            assert_eq!(val["ok"], true);
            assert_eq!(val["written"], false);
            assert_eq!(val["reverted"], true);
            assert_eq!(
                std::fs::read_to_string(p).unwrap(),
                format!("original-{i}\n")
            );
        }
    }

    #[tokio::test]
    async fn parses_profile_for_all_ops() {
        let jobs = parse(
            "{\"id\":\"e\",\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"x\",\"profile\":\"fast\"}\n\
             {\"id\":\"f\",\"op\":\"fill\",\"file\":\"b.rs\",\"profile\":\"careful\"}\n\
             {\"id\":\"g\",\"op\":\"gen\",\"prompt\":\"p\",\"profile\":\"fast\"}",
        )
        .await
        .unwrap();
        assert_eq!(jobs.len(), 3);
        assert!(matches!(&jobs[0], Job::File { profile: Some(p), .. } if p == "fast"));
        assert!(matches!(&jobs[1], Job::File { profile: Some(p), .. } if p == "careful"));
        assert!(matches!(&jobs[2], Job::Gen { profile: Some(p), .. } if p == "fast"));
    }

    #[tokio::test]
    async fn run_resolves_per_job_profiles_and_isolates_unknown_profile() {
        use std::collections::BTreeMap;

        use crate::provider::Ledger;
        use crate::test_support::{stub_provider, MockServer};

        let server = MockServer::start_ok("ok");
        let recorded = server.recorded;

        let mut extra = BTreeMap::new();
        extra.insert("steps".into(), toml::Value::Integer(32));
        extra.insert("threshold".into(), toml::Value::Float(0.9));
        let mut fast = BTreeMap::new();
        fast.insert("steps".into(), toml::Value::Integer(8));
        fast.insert("block_length".into(), toml::Value::Integer(4));
        let mut careful = BTreeMap::new();
        careful.insert("steps".into(), toml::Value::Integer(64));
        let mut profiles = BTreeMap::new();
        profiles.insert("fast".into(), fast);
        profiles.insert("careful".into(), careful);

        let mut provider = stub_provider(&server.url);
        provider.extra = extra;
        provider.profiles = profiles;
        let client = Client::new(vec![("stub".into(), provider)], Ledger::new(None))
            .with_profile("fast")
            .unwrap();

        let jobs = parse(
            "{\"id\":\"inherited\",\"op\":\"gen\",\"prompt\":\"p1\"}\n\
             {\"id\":\"careful\",\"op\":\"gen\",\"prompt\":\"p2\",\"profile\":\"careful\"}\n\
             {\"id\":\"bad\",\"op\":\"gen\",\"prompt\":\"p3\",\"profile\":\"turbo\"}\n\
             {\"id\":\"empty\",\"op\":\"gen\",\"prompt\":\"p4\",\"profile\":\"\"}",
        )
        .await
        .unwrap();
        let opts = RunOptions {
            concurrency: 1,
            ..Default::default()
        };

        let results = run(&client, jobs, &opts).await;
        assert_eq!(results.len(), 4);
        assert_eq!(results[0]["ok"], true);
        assert_eq!(results[1]["ok"], true);
        assert_eq!(results[2]["ok"], false);
        assert!(results[2]["error"]
            .as_str()
            .unwrap()
            .contains("unknown profile `turbo`"));
        assert_eq!(results[3]["ok"], true);

        let reqs = recorded.lock().unwrap();
        assert_eq!(reqs.len(), 3);
        // Job 0 inherits startup `fast`.
        assert_eq!(reqs[0]["steps"], 8);
        assert_eq!(reqs[0]["block_length"], 4);
        assert_eq!(reqs[0]["threshold"], 0.9);
        // Job 1 switches to `careful` without leaking `block_length` from `fast`.
        assert_eq!(reqs[1]["steps"], 64);
        assert!(reqs[1].get("block_length").is_none());
        assert_eq!(reqs[1]["threshold"], 0.9);
        // Job 3 has empty profile -> falls back to startup `fast`.
        assert_eq!(reqs[2]["steps"], 8);
        assert_eq!(reqs[2]["block_length"], 4);
    }

    #[tokio::test]
    async fn parses_regex_and_symbol_and_rejects_conflicting_selectors() {
        let jobs = parse(
            "{\"id\":\"r\",\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"x\",\"regex\":\"foo\"}\n\
             {\"id\":\"s\",\"op\":\"edit\",\"file\":\"b.rs\",\"instruction\":\"y\",\"symbol\":\"bar\"}",
        )
        .await
        .unwrap();
        assert_eq!(jobs.len(), 2);
        assert!(matches!(
            &jobs[0],
            Job::File {
                job: FileJob {
                    task: FileTask::Edit {
                        lines: None,
                        regex: Some(r),
                        symbol: None,
                        ..
                    },
                    ..
                },
                ..
            } if r == "foo"
        ));
        assert!(matches!(
            &jobs[1],
            Job::File {
                job: FileJob {
                    task: FileTask::Edit {
                        lines: None,
                        regex: None,
                        symbol: Some(s),
                        ..
                    },
                    ..
                },
                ..
            } if s == "bar"
        ));
        let err = parse(
            "{\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"x\",\"lines\":\"1:2\",\"regex\":\"foo\"}",
        )
        .await
        .err()
        .unwrap()
        .to_string();
        assert!(
            err.contains("batch line 1") && err.contains("at most one"),
            "got: {err}"
        );
    }

    #[tokio::test]
    async fn parses_gen_schema_object_and_file_and_rejects_conflicts() {
        let dir = tempfile::tempdir().unwrap();
        let schema_path = dir.path().join("user.schema.json");
        std::fs::write(
            &schema_path,
            r#"{"type":"object","properties":{"name":{"type":"string"}}}"#,
        )
        .unwrap();

        let input = format!(
            "{}\n{}",
            json!({"id": "obj", "op": "gen", "prompt": "p", "schema": {"type": "object"}}),
            json!({"id": "file", "op": "gen", "prompt": "p", "schema": schema_path}),
        );
        let jobs = parse(&input).await.unwrap();
        assert_eq!(jobs.len(), 2);
        match &jobs[0] {
            Job::Gen { req, .. } => assert_eq!(
                req.schema.as_ref().map(CompiledSchema::value),
                Some(&json!({"type": "object"}))
            ),
            _ => panic!("expected Job::Gen"),
        }
        match &jobs[1] {
            Job::Gen { req, .. } => {
                assert_eq!(
                    req.schema.as_ref().unwrap().value()["properties"]["name"]["type"],
                    "string"
                );
            }
            _ => panic!("expected Job::Gen"),
        }

        let conflict = parse(
            &json!({"op": "gen", "prompt": "p", "code": true, "schema": {"type": "object"}})
                .to_string(),
        )
        .await
        .err()
        .unwrap()
        .to_string();
        assert!(
            conflict.contains("batch line 1") && conflict.contains("schema"),
            "got: {conflict}"
        );

        let bad_type = parse(&json!({"op": "gen", "prompt": "p", "schema": [1, 2]}).to_string())
            .await
            .err()
            .unwrap()
            .to_string();
        assert!(
            bad_type.contains("batch line 1") && bad_type.contains("JSON object"),
            "got: {bad_type}"
        );
    }

    #[tokio::test]
    async fn parses_skip_safety_guards_on_edit_and_rejects_on_other_ops() {
        let jobs = parse(
            "{\"id\":\"a\",\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"x\"}\n\
             {\"id\":\"b\",\"op\":\"edit\",\"file\":\"b.rs\",\"instruction\":\"y\",\"skip_safety_guards\":true}",
        )
        .await
        .unwrap();
        assert!(matches!(
            &jobs[0],
            Job::File {
                job: FileJob {
                    task: FileTask::Edit {
                        skip_safety_guards: false,
                        ..
                    },
                    ..
                },
                ..
            }
        ));
        assert!(matches!(
            &jobs[1],
            Job::File {
                job: FileJob {
                    task: FileTask::Edit {
                        skip_safety_guards: true,
                        ..
                    },
                    ..
                },
                ..
            }
        ));
        assert!(
            parse("{\"op\":\"fill\",\"file\":\"a.rs\",\"skip_safety_guards\":true}")
                .await
                .is_err()
        );
        assert!(
            parse("{\"op\":\"gen\",\"prompt\":\"p\",\"skip_safety_guards\":true}")
                .await
                .is_err()
        );
    }

    #[test]
    fn raw_job_fields_match_allowed_key_lists() {
        let overrides = ExecOverrides {
            max_tokens: Some(64),
            temperature: Some(0.3),
            profile: Some("fast".into()),
            provider: Some("openrouter".into()),
            model: Some("qwen/qwen3-coder".into()),
            max_cost: Some(0.05),
        };
        let samples: [(&str, RawJob, &[&str]); 3] = [
            (
                "edit",
                RawJob::Edit {
                    id: Some(json!("e1")),
                    file: PathBuf::from("a.rs"),
                    instruction: "noop".into(),
                    lines: Some("1:2".into()),
                    regex: Some("fn".into()),
                    symbol: Some("main".into()),
                    context: vec![PathBuf::from("ctx.rs")],
                    include_ignored: false,
                    system: Some("sys".into()),
                    no_instructions: false,
                    overrides: overrides.clone(),
                    skip_safety_guards: true,
                },
                EDIT_JOB_KEYS,
            ),
            (
                "fill",
                RawJob::Fill {
                    id: Some(json!("f1")),
                    file: PathBuf::from("b.rs"),
                    marker: Some("MERCURY:FILL".into()),
                    hint: Some("hint".into()),
                    context: vec![PathBuf::from("ctx.rs")],
                    include_ignored: false,
                    system: Some("sys".into()),
                    no_instructions: false,
                    overrides: overrides.clone(),
                },
                FILL_JOB_KEYS,
            ),
            (
                "gen",
                RawJob::Gen {
                    id: Some(json!("g1")),
                    prompt: "hi".into(),
                    system: Some("sys".into()),
                    no_instructions: false,
                    code: false,
                    schema: Some(SchemaInput::Object(serde_json::Map::new())),
                    context: vec![PathBuf::from("ctx.rs")],
                    include_ignored: false,
                    overrides,
                },
                GEN_JOB_KEYS,
            ),
        ];

        for (op, sample, allowed) in samples {
            let obj = serde_json::to_value(&sample)
                .unwrap()
                .as_object()
                .unwrap()
                .clone();
            for key in obj.keys() {
                assert!(
                    allowed.contains(&key.as_str()) || ExecOverrides::KEYS.contains(&key.as_str()),
                    "op `{op}` field `{key}` missing from allowed keys"
                );
            }
            for &key in ExecOverrides::KEYS {
                assert!(
                    obj.contains_key(key),
                    "op `{op}` missing flattened ExecOverrides key `{key}`"
                );
            }
        }
    }

    #[tokio::test]
    async fn parse_returns_usage_error_for_malformed_input_and_runtime_error_for_missing_context() {
        let usage_cases = [
            "not json at all",
            "{\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"\"}",
            "{\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"   \"}",
            "{\"op\":\"gen\",\"prompt\":\"\"}",
            "{\"op\":\"gen\",\"prompt\":\" \\t \"}",
            "{\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"x\",\"lines\":\"1:2\",\"regex\":\"foo\"}",
            "{\"op\":\"gen\",\"prompt\":\"p\",\"code\":true,\"schema\":{\"type\":\"object\"}}",
            "{\"op\":\"gen\",\"prompt\":\"p\",\"schema\":[1,2]}",
            "{\"op\":\"gen\",\"prompt\":\"p\",\"schema\":\"/nonexistent/schema.json\"}",
        ];
        for input in usage_cases {
            let err = parse(input).await.err().unwrap();
            assert!(
                err.chain().any(|c| c.is::<UsageError>()),
                "expected UsageError for `{input}`, got: {err:#}"
            );
        }

        // Missing context file is deferred to run time (runtime failure, not UsageError).
        let jobs = parse(
            "{\"op\":\"gen\",\"prompt\":\"p\",\"context\":[\"/nonexistent/mercury_ctx_file.txt\"]}",
        )
        .await
        .expect("gen context loading is deferred until run");
        assert_eq!(jobs.len(), 1);
    }

    #[tokio::test]
    async fn run_with_report_marks_unreverted_batch_entry_failed_with_error() {
        use std::time::Duration;

        use crate::provider::Ledger;
        use crate::test_support::{ok_completion_body, stub_provider, MockServer};

        let dir = tempfile::tempdir().unwrap();
        let good = dir.path().join("good.txt");
        let subdir = dir.path().join("sub");
        std::fs::create_dir(&subdir).unwrap();
        let bad = subdir.join("bad.txt");
        std::fs::write(&good, "orig-good\n").unwrap();
        std::fs::write(&bad, "orig-bad\n").unwrap();

        let server = MockServer::start_with_handler(|_, _| (200, ok_completion_body("modified\n")));
        let mut provider = stub_provider(&server.url);
        provider.timeout_secs = Some(30);
        let client = Client::new(vec![("stub".into(), provider)], Ledger::new(None));

        let subdir_str = subdir.display().to_string();
        let verify_cmd = if cfg!(windows) {
            format!("rmdir /S /Q \"{subdir_str}\" && type nul > \"{subdir_str}\" && exit /B 1")
        } else {
            format!("rm -rf \"{subdir_str}\" && printf x > \"{subdir_str}\" && exit 1")
        };
        let opts = RunOptions {
            write: true,
            verify: Some(verify_cmd),
            verify_timeout: Duration::from_secs(10),
            ..Default::default()
        };
        let jsonl = format!(
            "{}\n{}",
            json!({"id": "bad", "op": "edit", "file": bad, "instruction": "modify"}),
            json!({"id": "good", "op": "edit", "file": good, "instruction": "modify"}),
        );
        let jobs = parse(&jsonl).await.unwrap();

        let report = run_with_report(&client, jobs, &opts).await;
        assert_eq!(report.results.len(), 2);

        let bad_res = &report.results[0];
        assert_eq!(bad_res["id"], "bad");
        assert_eq!(bad_res["ok"], false);
        assert_eq!(bad_res["written"], true);
        assert!(bad_res.get("reverted").is_none());
        let err = bad_res["error"]
            .as_str()
            .expect("un-reverted batch entry should include error");
        assert!(
            err.starts_with("rollback failed: "),
            "unexpected error: {err}"
        );

        let good_res = &report.results[1];
        assert_eq!(good_res["id"], "good");
        assert_eq!(good_res["ok"], true);
        assert_eq!(good_res["written"], false);
        assert_eq!(good_res["reverted"], true);
        assert!(good_res.get("error").is_none());
        assert_eq!(std::fs::read_to_string(&good).unwrap(), "orig-good\n");

        let verify = report.verify.as_ref().expect("verify should run");
        assert!(!verify.passed);
        assert_eq!(verify.revert_errors.len(), 1);
        assert_eq!(verify.revert_errors[0].path, bad.display().to_string());
        assert!(!verify.revert_errors[0].error.is_empty());
    }

    #[tokio::test]
    async fn parse_preserves_exact_trimmed_raw_lines() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = dir.path().join("ctx.txt");
        std::fs::write(&ctx, "ref").unwrap();

        let line1 = format!(
            "  {{\"prompt\": \"hi\", \"code_only\": true, \"id\": \"g1\", \"op\": \"gen\", \"context_files\": [\"{}\"]}}  ",
            ctx.display().to_string().replace('\\', "\\\\")
        );
        let line2 =
            "\t{\"file\": \"a.rs\", \"op\": \"edit\", \"instruction\": \"fix\", \"id\": 2}\t";
        let line3 = "  {\"op\":\"fill\",\"file\":\"b.rs\",\"hint\":\"x\"}";
        let input = format!("# header comment\n\n{line1}\n// another comment\n{line2}\n{line3}\n");

        let jobs = parse(&input).await.unwrap();
        assert_eq!(jobs.len(), 3);
        assert_eq!(jobs[0].raw_line(), line1.trim());
        assert_eq!(jobs[1].raw_line(), line2.trim());
        assert_eq!(jobs[2].raw_line(), line3.trim());
    }

    #[test]
    fn failed_jsonl_includes_failed_and_reverted_in_order_and_empty_when_clean() {
        let raw = vec![
            "{\"id\":\"a\",\"op\":\"gen\",\"prompt\":\"1\"}".to_string(),
            "{\"id\":\"b\",\"op\":\"gen\",\"prompt\":\"2\"}".to_string(),
            "{\"id\":\"c\",\"op\":\"edit\",\"file\":\"x.rs\",\"instruction\":\"z\"}".to_string(),
        ];
        let clean = vec![
            json!({"id": "a", "ok": true}),
            json!({"id": "b", "ok": true}),
            json!({"id": "c", "ok": true, "written": true}),
        ];
        assert_eq!(failed_jsonl(&raw, &clean), "");

        let mixed = vec![
            json!({"id": "a", "ok": true}),
            json!({"id": "b", "ok": false, "error": "boom"}),
            json!({"id": "c", "ok": true, "written": false, "reverted": true}),
        ];
        assert_eq!(
            failed_jsonl(&raw, &mixed),
            format!("{}\n{}\n", raw[1], raw[2])
        );
    }

    #[tokio::test]
    async fn fail_fast_stops_after_truncation_and_duplicate_target() {
        use crate::provider::Ledger;
        use crate::test_support::{stub_provider, MockServer};

        // 1. Truncation on job 1 (index 0) stops jobs 2 and 3.
        let trunc_server = MockServer::start(|_| {
            (
                200,
                json!({
                    "choices": [{
                        "message": { "role": "assistant", "content": "cut" },
                        "finish_reason": "length"
                    }],
                    "usage": { "prompt_tokens": 2, "completion_tokens": 2 }
                }),
            )
        });
        let recorded = trunc_server.recorded;
        let client = Client::new(
            vec![("stub".into(), stub_provider(&trunc_server.url))],
            Ledger::new(None),
        );
        let jobs = parse(
            "{\"id\":\"t1\",\"op\":\"gen\",\"prompt\":\"p1\"}\n\
             {\"id\":\"t2\",\"op\":\"gen\",\"prompt\":\"p2\"}\n\
             {\"id\":\"t3\",\"op\":\"gen\",\"prompt\":\"p3\"}",
        )
        .await
        .unwrap();
        let opts = RunOptions {
            concurrency: 1,
            fail_fast: true,
            ..Default::default()
        };
        let report = run_with_report(&client, jobs, &opts).await;
        assert_eq!(recorded.lock().unwrap().len(), 1);
        assert_eq!(report.results.len(), 3);
        assert_eq!(report.results[0]["ok"], false);
        assert_eq!(report.results[0]["truncated"], true);
        for (i, expected_id) in [(1, "t2"), (2, "t3")] {
            assert_eq!(report.results[i]["id"], expected_id);
            assert_eq!(report.results[i]["ok"], false);
            assert_eq!(report.results[i]["error"], "skipped due to --fail-fast");
        }

        // 2. Duplicate target error on job 2 stops job 3 without hitting provider for job 3.
        let dir = tempfile::tempdir().unwrap();
        let file_a = dir.path().join("a.txt");
        std::fs::write(&file_a, "hello\n").unwrap();
        let ok_server = MockServer::start_ok("updated\n");
        let ok_recorded = ok_server.recorded;
        let ok_client = Client::new(
            vec![("stub".into(), stub_provider(&ok_server.url))],
            Ledger::new(None),
        );
        let dup_input = format!(
            "{}\n{}\n{}",
            json!({"id": "e1", "op": "edit", "file": &file_a, "instruction": "first"}),
            json!({"id": "e2", "op": "edit", "file": &file_a, "instruction": "dup"}),
            json!({"id": "g3", "op": "gen", "prompt": "should skip"}),
        );
        let dup_jobs = parse(&dup_input).await.unwrap();
        let dup_opts = RunOptions {
            write: true,
            concurrency: 1,
            fail_fast: true,
            ..Default::default()
        };
        let dup_report = run_with_report(&ok_client, dup_jobs, &dup_opts).await;
        assert_eq!(ok_recorded.lock().unwrap().len(), 1);
        assert_eq!(dup_report.results[0]["ok"], true);
        assert_eq!(dup_report.results[1]["ok"], false);
        assert!(dup_report.results[1]["error"]
            .as_str()
            .unwrap()
            .contains("duplicate target"));
        assert_eq!(dup_report.results[2]["id"], "g3");
        assert_eq!(dup_report.results[2]["ok"], false);
        assert_eq!(dup_report.results[2]["error"], "skipped due to --fail-fast");
    }

    #[tokio::test]
    async fn parse_deduplicates_shared_schema_files_and_inline_objects() {
        use std::sync::Arc;

        let dir = tempfile::tempdir().unwrap();
        let schema_file = dir.path().join("shared.schema.json");
        std::fs::write(
            &schema_file,
            r#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}"#,
        )
        .unwrap();
        let schema_path = schema_file.to_string_lossy();

        let input = [
            json!({"id": "file-1", "op": "gen", "prompt": "p1", "schema": schema_path}).to_string(),
            json!({"id": "file-2", "op": "gen", "prompt": "p2", "schema": schema_path}).to_string(),
            r#"{"id":"inline-1","op":"gen","prompt":"p3","schema":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}}"#.to_string(),
            r#"{"id":"inline-2","op":"gen","prompt":"p4","schema":{"required":["a"],"properties":{"a":{"type":"integer"}},"type":"object"}}"#.to_string(),
            r#"{"id":"other","op":"gen","prompt":"p5","schema":{"type":"object","properties":{"b":{"type":"string"}}}}"#.to_string(),
        ]
        .join("\n");

        tasks::reset_schema_compile_count();
        let jobs = parse(&input).await.unwrap();
        assert_eq!(jobs.len(), 5);
        assert_eq!(
            tasks::schema_compile_count(),
            3,
            "expected 1 compile per unique schema (file, shared inline, distinct inline)"
        );

        let schemas: Vec<&CompiledSchema> = jobs
            .iter()
            .map(|j| match j {
                Job::Gen { req, .. } => req.schema.as_ref().unwrap(),
                Job::File { .. } => panic!("expected gen job"),
            })
            .collect();

        assert!(Arc::ptr_eq(
            schemas[0].validator_arc(),
            schemas[1].validator_arc()
        ));
        assert!(Arc::ptr_eq(
            schemas[0].pretty_arc(),
            schemas[1].pretty_arc()
        ));
        assert!(Arc::ptr_eq(
            schemas[2].validator_arc(),
            schemas[3].validator_arc()
        ));
        assert!(Arc::ptr_eq(
            schemas[2].pretty_arc(),
            schemas[3].pretty_arc()
        ));
        assert!(!Arc::ptr_eq(
            schemas[0].validator_arc(),
            schemas[2].validator_arc()
        ));
        assert!(!Arc::ptr_eq(
            schemas[2].validator_arc(),
            schemas[4].validator_arc()
        ));
    }

    #[tokio::test]
    #[ignore = "manual release benchmark"]
    async fn bench_shared_schema_batch_and_large_json_validation() {
        use std::time::Instant;

        fn build_schema(prop_count: usize) -> Value {
            let mut props = serde_json::Map::new();
            let mut required = Vec::with_capacity(prop_count);
            for i in 0..prop_count {
                let key = format!("field_{i:03}");
                props.insert(
                    key.clone(),
                    json!({
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 256
                    }),
                );
                required.push(Value::String(key));
            }
            json!({
                "type": "object",
                "properties": props,
                "required": required,
                "additionalProperties": false
            })
        }

        let dir = tempfile::tempdir().unwrap();
        for (label, prop_count) in [("medium_50", 50), ("complex_200", 200)] {
            let schema_val = build_schema(prop_count);
            let schema_file = dir.path().join(format!("{label}.schema.json"));
            std::fs::write(&schema_file, serde_json::to_string(&schema_val).unwrap()).unwrap();
            let schema_path = schema_file.to_string_lossy().into_owned();

            let mut lines = Vec::with_capacity(100);
            for i in 0..100 {
                lines.push(
                    json!({
                        "id": format!("job-{i}"),
                        "op": "gen",
                        "prompt": format!("Generate record {i}"),
                        "schema": schema_path,
                    })
                    .to_string(),
                );
            }
            let input = lines.join("\n");

            // Baseline (simulating old behavior: 100 file loads + 100 recompiles + 100 pretty-prints).
            let t0 = Instant::now();
            for _ in 0..100 {
                let loaded = tasks::load_schema(&schema_path).unwrap();
                let _validator = tasks::compile_schema(&loaded).unwrap();
                let _pretty = serde_json::to_string_pretty(&loaded).unwrap();
            }
            let before = t0.elapsed();

            // New behavior: batch::parse + 100 prepare_gen calls reusing CompiledSchema.
            tasks::reset_schema_compile_count();
            let t1 = Instant::now();
            let jobs = parse(&input).await.unwrap();
            let parse_elapsed = t1.elapsed();
            for job in &jobs {
                if let Job::Gen { req, .. } = job {
                    let _ = tasks::prepare_gen(req);
                }
            }
            let after = t1.elapsed();
            let compiles = tasks::schema_compile_count();
            eprintln!(
                "BENCH {label}: before={:.2}ms parse={:.2}ms total_with_prepare_gen={:.2}ms speedup={:.1}x compiles={compiles}",
                before.as_secs_f64() * 1000.0,
                parse_elapsed.as_secs_f64() * 1000.0,
                after.as_secs_f64() * 1000.0,
                before.as_secs_f64() / after.as_secs_f64(),
            );
            assert_eq!(compiles, 1);
            assert!(
                after.as_millis() < 50,
                "expected shared-schema batch setup well under 50ms, got {after:?}"
            );
        }

        // 100 x ~60KB JSON payload validation benchmark.
        let payload_schema = json!({
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": { "type": "integer" },
                            "text": { "type": "string" }
                        },
                        "required": ["id", "text"]
                    }
                }
            },
            "required": ["items"]
        });
        let compiled = CompiledSchema::from_value(payload_schema).unwrap();
        let mut items = Vec::with_capacity(600);
        for i in 0..600 {
            items.push(json!({
                "id": i,
                "text": "abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
            }));
        }
        let raw = serde_json::to_string(&json!({ "items": items })).unwrap();
        assert!(raw.len() > 55_000, "payload len = {}", raw.len());

        let t0 = Instant::now();
        for _ in 0..100 {
            let extracted = tasks::extract_json(&raw).unwrap();
            let parsed: Value = serde_json::from_str(&extracted).unwrap();
            compiled.validator().validate(&parsed).unwrap();
        }
        let before_val = t0.elapsed();

        let t1 = Instant::now();
        for _ in 0..100 {
            let _ = tasks::extract_and_validate_json(&raw, compiled.validator()).unwrap();
        }
        let after_val = t1.elapsed();
        eprintln!(
            "BENCH validate_60kb_x100 (len={}B): before_double_parse={:.2}ms after_single_parse={:.2}ms saved={:.2}ms",
            raw.len(),
            before_val.as_secs_f64() * 1000.0,
            after_val.as_secs_f64() * 1000.0,
            (before_val.as_secs_f64() - after_val.as_secs_f64()) * 1000.0,
        );
    }

    #[test]
    fn batch_report_to_json_envelope_handles_dry_run_failures_and_verify() {
        let passing = BatchReport {
            results: vec![
                json!({ "id": 0, "ok": true }),
                json!({ "id": 1, "ok": true }),
            ],
            verify: None,
            undo_saved: false,
            commit: None,
            error: None,
        };
        let (body, ok) = passing.to_json_envelope(false).unwrap();
        assert!(ok);
        assert_eq!(body["ok"], json!(true));
        assert_eq!(body["results"].as_array().unwrap().len(), 2);
        assert!(body.get("dry_run").is_none());
        assert!(body.get("verify").is_none());

        let (dry_body, dry_ok) = passing.to_json_envelope(true).unwrap();
        assert!(dry_ok);
        assert_eq!(dry_body["ok"], json!(true));
        assert_eq!(dry_body["dry_run"], json!(true));
        assert!(dry_body.get("verify").is_none());

        let with_failure = BatchReport {
            results: vec![
                json!({ "id": 0, "ok": true }),
                json!({ "id": 1, "ok": false, "error": "boom" }),
            ],
            verify: None,
            undo_saved: false,
            commit: None,
            error: None,
        };
        let (fail_body, fail_ok) = with_failure.to_json_envelope(false).unwrap();
        assert!(!fail_ok);
        assert_eq!(fail_body["ok"], json!(false));
        assert!(fail_body.get("dry_run").is_none());
        assert!(fail_body.get("verify").is_none());

        let verify_pass = BatchReport {
            results: vec![json!({ "id": 0, "ok": true })],
            verify: Some(VerifyReport {
                command: "cargo check".into(),
                passed: true,
                exit_code: Some(0),
                duration_ms: 12,
                output_tail: String::new(),
                revert_errors: vec![],
                retries_used: None,
                stop_reason: None,
                repair_errors: vec![],
            }),
            undo_saved: false,
            commit: None,
            error: None,
        };
        let (vp_body, vp_ok) = verify_pass.to_json_envelope(false).unwrap();
        assert!(vp_ok);
        assert_eq!(vp_body["ok"], json!(true));
        assert_eq!(vp_body["verify"]["command"], json!("cargo check"));
        assert_eq!(vp_body["verify"]["passed"], json!(true));
        assert!(vp_body.get("dry_run").is_none());

        let verify_fail = BatchReport {
            results: vec![json!({ "id": 0, "ok": true })],
            verify: Some(VerifyReport {
                command: "cargo test".into(),
                passed: false,
                exit_code: Some(1),
                duration_ms: 34,
                output_tail: "failed".into(),
                revert_errors: vec![],
                retries_used: None,
                stop_reason: None,
                repair_errors: vec![],
            }),
            undo_saved: false,
            commit: None,
            error: None,
        };
        let (vf_body, vf_ok) = verify_fail.to_json_envelope(false).unwrap();
        assert!(!vf_ok);
        assert_eq!(vf_body["ok"], json!(false));
        assert_eq!(vf_body["verify"]["command"], json!("cargo test"));
        assert_eq!(vf_body["verify"]["passed"], json!(false));
        assert_eq!(vf_body["verify"]["exit_code"], json!(1));
    }

    #[tokio::test]
    async fn parse_rejects_empty_and_whitespace_fill_markers() {
        for marker in ["", "   ", "\t\n"] {
            let input = format!(
                "{}\n{}\n",
                json!({"id": "g1", "op": "gen", "prompt": "ok"}),
                json!({"id": "f1", "op": "fill", "file": "a.rs", "marker": marker})
            );
            let err = parse(&input)
                .await
                .err()
                .expect("invalid fill marker must fail");
            assert!(
                err.chain().any(|c| c.is::<UsageError>()),
                "expected UsageError, got: {err:#}"
            );
            let msg = err.to_string();
            assert!(msg.contains("batch line 2"), "got: {msg}");
            assert!(msg.contains("marker"), "got: {msg}");
        }

        // Omitted marker and non-empty marker parse cleanly.
        let valid = format!(
            "{}\n{}\n",
            json!({"id": "f1", "op": "fill", "file": "a.rs"}),
            json!({"id": "f2", "op": "fill", "file": "b.rs", "marker": "CUSTOM:HOLE"})
        );
        let jobs = parse(&valid).await.unwrap();
        assert_eq!(jobs.len(), 2);
    }

    #[tokio::test]
    async fn single_file_multi_marker_batch_fill_runs_markers_in_parallel() {
        use std::sync::atomic::AtomicUsize;
        use std::time::Duration;

        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("multi.rs");
        let mut src = String::from("fn run() {\n");
        let mut expected = String::from("fn run() {\n");
        for m in 0..8usize {
            src.push_str(&format!("    // MERCURY:FILL marker_{m}\n"));
            expected.push_str(&format!("    let m_{m} = {m};\n"));
        }
        src.push_str("}\n");
        expected.push_str("}\n");
        std::fs::write(&file, &src).unwrap();

        let in_flight = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let in_flight_bg = Arc::clone(&in_flight);
        let peak_bg = Arc::clone(&peak);

        let server =
            crate::test_support::MockServer::start_concurrent_with_handler(move |_n, body| {
                let cur = in_flight_bg.fetch_add(1, Ordering::SeqCst) + 1;
                peak_bg.fetch_max(cur, Ordering::SeqCst);

                let idx: usize = body
                    .split("What belongs in the hole: marker_")
                    .nth(1)
                    .and_then(|rest| rest.split(|c: char| !c.is_ascii_digit()).next())
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                // Stagger delays in reverse order to verify deterministic marker application.
                std::thread::sleep(Duration::from_millis(35 + (7 - idx as u64) * 5));

                in_flight_bg.fetch_sub(1, Ordering::SeqCst);
                (
                    200,
                    crate::test_support::ok_completion_body(&format!(
                        "```rust\nlet m_{idx} = {idx};\n```"
                    )),
                )
            });

        let client = Client::new(
            vec![(
                "stub".into(),
                crate::test_support::stub_provider(&server.url),
            )],
            crate::provider::Ledger::new(None),
        );
        let jobs = parse(&format!(
            "{}\n",
            json!({ "id": "fill-8", "op": "fill", "file": file })
        ))
        .await
        .unwrap();
        let opts = RunOptions {
            write: true,
            concurrency: 8,
            ..Default::default()
        };
        let report = run_with_report(&client, jobs, &opts).await;

        assert_eq!(report.results.len(), 1);
        assert_eq!(
            report.results[0]["ok"], true,
            "result: {:?}",
            report.results
        );
        assert_eq!(server.count(), 8);
        let observed_peak = peak.load(Ordering::SeqCst);
        assert!(
            observed_peak > 1,
            "single-file 8-marker batch fill must not serialize markers (peak={observed_peak})"
        );
        assert!(
            observed_peak <= 8,
            "peak in-flight {observed_peak} exceeded concurrency 8"
        );
        assert_eq!(std::fs::read_to_string(&file).unwrap(), expected);
    }

    #[tokio::test]
    async fn mixed_batch_jobs_share_concurrency_cap() {
        use std::sync::atomic::AtomicUsize;
        use std::time::Duration;

        let cap = 4usize;
        let dir = tempfile::tempdir().unwrap();

        let edit1 = dir.path().join("edit1.rs");
        let edit2 = dir.path().join("edit2.rs");
        let fill1 = dir.path().join("fill1.rs");
        let fill2 = dir.path().join("fill2.rs");
        std::fs::write(&edit1, "fn a() {}\n").unwrap();
        std::fs::write(&edit2, "fn b() {}\n").unwrap();
        for f in [&fill1, &fill2] {
            let mut src = String::from("fn run() {\n");
            for m in 0..4 {
                src.push_str(&format!("    // MERCURY:FILL hole_{m}\n"));
            }
            src.push_str("}\n");
            std::fs::write(f, src).unwrap();
        }

        let in_flight = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let rate_limited = Arc::new(AtomicUsize::new(0));
        let in_flight_bg = Arc::clone(&in_flight);
        let peak_bg = Arc::clone(&peak);
        let rate_limited_bg = Arc::clone(&rate_limited);

        let server =
            crate::test_support::MockServer::start_concurrent_with_handler(move |_n, _body| {
                let cur = in_flight_bg.fetch_add(1, Ordering::SeqCst) + 1;
                peak_bg.fetch_max(cur, Ordering::SeqCst);
                if cur > cap {
                    rate_limited_bg.fetch_add(1, Ordering::SeqCst);
                    in_flight_bg.fetch_sub(1, Ordering::SeqCst);
                    return (
                        429,
                        json!({ "error": { "message": "concurrency limit exceeded" } }),
                    );
                }
                std::thread::sleep(Duration::from_millis(35));
                in_flight_bg.fetch_sub(1, Ordering::SeqCst);
                (
                    200,
                    crate::test_support::ok_completion_body("```rust\nlet ok = true;\n```"),
                )
            });

        let client = Client::new(
            vec![(
                "stub".into(),
                crate::test_support::stub_provider(&server.url),
            )],
            crate::provider::Ledger::new(None),
        );
        let input = [
            json!({ "id": "e1", "op": "edit", "file": edit1, "instruction": "update" }),
            json!({ "id": "f1", "op": "fill", "file": fill1 }),
            json!({ "id": "g1", "op": "gen", "prompt": "one" }),
            json!({ "id": "e2", "op": "edit", "file": edit2, "instruction": "update" }),
            json!({ "id": "f2", "op": "fill", "file": fill2 }),
            json!({ "id": "g2", "op": "gen", "prompt": "two" }),
        ]
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");

        let jobs = parse(&input).await.unwrap();
        let opts = RunOptions {
            concurrency: cap,
            ..Default::default()
        };
        let report = run_with_report(&client, jobs, &opts).await;

        assert_eq!(report.results.len(), 6);
        for res in &report.results {
            assert_eq!(res["ok"], true, "batch job failed: {res}");
        }
        assert_eq!(
            rate_limited.load(Ordering::SeqCst),
            0,
            "mixed batch exceeded concurrency cap {cap}"
        );
        let observed_peak = peak.load(Ordering::SeqCst);
        assert!(
            observed_peak <= cap,
            "peak in-flight {observed_peak} exceeded cap {cap}"
        );
        assert!(
            observed_peak >= 2,
            "expected concurrent execution, got peak={observed_peak}"
        );
        assert_eq!(server.count(), 12);
    }

    #[tokio::test]
    async fn load_checkpoint_validates_alignment_and_skips_failed_records() {
        let dir = tempfile::tempdir().unwrap();
        let ckpt = dir.path().join("run.ckpt.jsonl");
        let input = "{\"id\":\"a\",\"op\":\"gen\",\"prompt\":\"p1\"}\n\
                     {\"id\":\"b\",\"op\":\"gen\",\"prompt\":\"p2\"}\n\
                     {\"id\":\"c\",\"op\":\"gen\",\"prompt\":\"p3\"}\n";
        let jobs = parse(input).await.unwrap();

        let writer = CheckpointWriter::open(&ckpt, false, true).unwrap();
        // Job 0 succeeded.
        writer.append(&CheckpointRecord {
            index: 0,
            id: json!("a"),
            raw_line: jobs[0].raw_line().to_string(),
            result: json!({"id": "a", "ok": true, "output": "res-a"}),
            new_content: None,
        });
        // Job 1 failed first, then succeeded in a later append.
        writer.append(&CheckpointRecord {
            index: 1,
            id: json!("b"),
            raw_line: jobs[1].raw_line().to_string(),
            result: json!({"id": "b", "ok": false, "error": "boom"}),
            new_content: None,
        });
        writer.append(&CheckpointRecord {
            index: 1,
            id: json!("b"),
            raw_line: jobs[1].raw_line().to_string(),
            result: json!({"id": "b", "ok": true, "output": "res-b"}),
            new_content: None,
        });
        // Job 2 only failed -> should NOT be replayed.
        writer.append(&CheckpointRecord {
            index: 2,
            id: json!("c"),
            raw_line: jobs[2].raw_line().to_string(),
            result: json!({"id": "c", "ok": false, "error": "interrupted by SIGINT"}),
            new_content: None,
        });
        writer.flush().unwrap();

        let replayed = load_checkpoint(&ckpt, &jobs).unwrap();
        assert_eq!(replayed.len(), 2);
        assert_eq!(replayed[&0].result["output"], "res-a");
        assert_eq!(replayed[&1].result["output"], "res-b");
        assert!(!replayed.contains_key(&2));

        // Mismatched input triggers UsageError.
        let modified = "{\"id\":\"a\",\"op\":\"gen\",\"prompt\":\"CHANGED\"}\n\
                        {\"id\":\"b\",\"op\":\"gen\",\"prompt\":\"p2\"}\n\
                        {\"id\":\"c\",\"op\":\"gen\",\"prompt\":\"p3\"}\n";
        let modified_jobs = parse(modified).await.unwrap();
        let err = load_checkpoint(&ckpt, &modified_jobs).unwrap_err();
        assert!(
            err.chain().any(|c| c.is::<UsageError>()),
            "expected UsageError on input mismatch, got: {err:#}"
        );
    }

    #[tokio::test]
    async fn run_with_confirm_selectively_writes_checks_duplicates_and_rolls_back() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.rs");
        let b = dir.path().join("b.rs");
        std::fs::write(&a, "fn a() {}\n").unwrap();
        std::fs::write(&b, "fn b() {}\n").unwrap();

        let server = crate::test_support::MockServer::start_with_handler(|_, body| {
            let reply = if body.contains("fn a()") {
                "```rust\nfn a() { let x = 1; }\n```"
            } else if body.contains("fn b()") {
                "```rust\nfn b() { let y = 2; }\n```"
            } else {
                "generated"
            };
            (200, crate::test_support::ok_completion_body(reply))
        });
        let client = Client::new(
            vec![(
                "stub".into(),
                crate::test_support::stub_provider(&server.url),
            )],
            crate::provider::Ledger::new(None),
        );

        let alias_a = dir.path().join(".").join("a.rs");
        let input = [
            json!({ "id": "e1", "op": "edit", "file": a, "instruction": "update a" }),
            json!({ "id": "g1", "op": "gen", "prompt": "say hi" }),
            json!({ "id": "e2", "op": "edit", "file": b, "instruction": "update b" }),
            json!({ "id": "dup", "op": "edit", "file": alias_a, "instruction": "dup a" }),
        ]
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");

        // 1. Approve only a.rs (skip b.rs); duplicate alias_a fails before hitting model.
        let jobs = parse(&input).await.unwrap();
        let opts = RunOptions {
            concurrency: 2,
            ..Default::default()
        };
        let report = run_with_confirm(&client, jobs, &opts, |entries| {
            assert_eq!(entries.len(), 2);
            assert!(entries[0].1.ok && entries[0].1.changed);
            assert!(entries[1].1.ok && entries[1].1.changed);
            vec![true, false]
        })
        .await;
        assert_eq!(server.count(), 3, "duplicate job must not hit model");
        assert_eq!(report.results[0]["written"], true);
        assert_eq!(report.results[1]["ok"], true);
        assert_eq!(report.results[2]["written"], false);
        assert_eq!(report.results[3]["ok"], false);
        assert!(report.results[3]["error"]
            .as_str()
            .unwrap_or("")
            .contains("duplicate target"));
        assert_eq!(
            std::fs::read_to_string(&a).unwrap(),
            "fn a() { let x = 1; }\n"
        );
        assert_eq!(std::fs::read_to_string(&b).unwrap(), "fn b() {}\n");

        // 2. Reset a.rs and run with failing verify: approved file rolls back and reports reverted=true.
        std::fs::write(&a, "fn a() {}\n").unwrap();
        let input2 = [
            json!({ "id": "e1", "op": "edit", "file": a, "instruction": "update a" }),
            json!({ "id": "e2", "op": "edit", "file": b, "instruction": "update b" }),
        ]
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");
        let jobs2 = parse(&input2).await.unwrap();
        let opts_verify = RunOptions {
            concurrency: 2,
            verify: Some("exit 1".into()),
            verify_timeout: std::time::Duration::from_secs(10),
            ..Default::default()
        };
        let report2 = run_with_confirm(&client, jobs2, &opts_verify, |_| vec![true, false]).await;
        assert!(!report2.verify.as_ref().unwrap().passed);
        assert_eq!(report2.results[0]["written"], false);
        assert_eq!(report2.results[0]["reverted"], true);
        assert_eq!(report2.results[1]["written"], false);
        assert!(report2.results[1].get("reverted").is_none());
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "fn a() {}\n");
        assert_eq!(std::fs::read_to_string(&b).unwrap(), "fn b() {}\n");
    }

    #[tokio::test]
    async fn run_with_report_with_progress_emits_once_per_job_including_fail_fast_skips() {
        let dir = tempfile::tempdir().unwrap();
        let ok_file = dir.path().join("ok.rs");
        std::fs::write(&ok_file, "fn main() {}\n").unwrap();
        let missing_file = dir.path().join("missing.rs");

        let server = crate::test_support::MockServer::start_concurrent_with_handler(|_n, _body| {
            (
                200,
                crate::test_support::ok_completion_body("fn main() { println!(\"ok\"); }\n"),
            )
        });

        let client = Client::new(
            vec![(
                "stub".into(),
                crate::test_support::stub_provider(&server.url),
            )],
            crate::provider::Ledger::new(None),
        );
        let input = [
            json!({ "id": "ok-edit", "op": "edit", "file": ok_file, "instruction": "update" }),
            json!({ "id": "bad-edit", "op": "edit", "file": missing_file, "instruction": "update" }),
            json!({ "id": "skipped-gen", "op": "gen", "prompt": "never runs" }),
        ]
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");

        let jobs = parse(&input).await.unwrap();
        let opts = RunOptions {
            concurrency: 1,
            fail_fast: true,
            ..Default::default()
        };
        let mut events = Vec::new();
        let report = run_with_report_with_progress(&client, jobs, &opts, |ev| {
            events.push(ev);
        })
        .await;

        assert_eq!(report.results.len(), 3);
        assert_eq!(events.len(), 3);
        assert_eq!(
            events,
            vec![
                ProgressEvent {
                    completed: 1,
                    total: 3,
                    failed: 0,
                    label: "ok-edit".to_string(),
                },
                ProgressEvent {
                    completed: 2,
                    total: 3,
                    failed: 1,
                    label: "bad-edit".to_string(),
                },
                ProgressEvent {
                    completed: 3,
                    total: 3,
                    failed: 2,
                    label: "skipped-gen".to_string(),
                },
            ]
        );
    }

    #[tokio::test]
    async fn run_with_confirm_honors_verify_retries_and_prompts_for_repair_diff() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.rs");
        let b = dir.path().join("b.rs");
        std::fs::write(&a, "fn a() -> i32 { 0 }\n").unwrap();
        std::fs::write(&b, "fn b() -> i32 { 0 }\n").unwrap();

        let server = crate::test_support::MockServer::start_with_handler(|n, body| {
            let prompt = body.to_string();
            if prompt.contains("fn b()") {
                (
                    200,
                    crate::test_support::ok_completion_body("```rust\nfn b() -> i32 { 99 }\n```"),
                )
            } else if n == 1 || n == 2 {
                (
                    200,
                    crate::test_support::ok_completion_body("```rust\nfn a() -> i32 { 1 }\n```"),
                )
            } else {
                (
                    200,
                    crate::test_support::ok_completion_body("```rust\nfn a() -> i32 { 42 }\n```"),
                )
            }
        });
        let client = Client::new(
            vec![(
                "stub".into(),
                crate::test_support::stub_provider(&server.url),
            )],
            crate::provider::Ledger::new(None),
        );
        let input = [
            json!({ "id": "e1", "op": "edit", "file": a, "instruction": "return 42" }),
            json!({ "id": "e2", "op": "edit", "file": b, "instruction": "return 99" }),
        ]
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");

        #[cfg(windows)]
        let verify_cmd = format!("findstr /C:\"42\" \"{}\" >nul", a.display());
        #[cfg(not(windows))]
        let verify_cmd = format!("grep -q '42' '{}'", a.display());
        let opts = RunOptions {
            concurrency: 1,
            verify: Some(verify_cmd),
            verify_timeout: std::time::Duration::from_secs(10),
            verify_retries: 1,
            ..Default::default()
        };

        // 1. Approve a.rs initially (decline b.rs), then approve repair diff for a.rs -> pass.
        let jobs1 = parse(&input).await.unwrap();
        let mut confirm_calls = 0usize;
        let report1 = run_with_confirm(&client, jobs1, &opts, |entries| {
            confirm_calls += 1;
            if confirm_calls == 1 {
                assert_eq!(entries.len(), 2);
                vec![true, false]
            } else {
                assert_eq!(entries.len(), 1);
                assert_eq!(entries[0].0, a.as_path());
                vec![true]
            }
        })
        .await;
        assert_eq!(confirm_calls, 2);
        let v1 = report1.verify.as_ref().unwrap();
        assert!(v1.passed);
        assert_eq!(v1.retries_used, Some(1));
        assert_eq!(v1.stop_reason.as_deref(), Some("passed"));
        assert_eq!(
            std::fs::read_to_string(&a).unwrap(),
            "fn a() -> i32 { 42 }\n"
        );
        assert_eq!(
            std::fs::read_to_string(&b).unwrap(),
            "fn b() -> i32 { 0 }\n"
        );

        // 2. Reset a.rs, approve initially, decline repair diff -> rollback with user_declined.
        std::fs::write(&a, "fn a() -> i32 { 0 }\n").unwrap();
        let server2 = crate::test_support::MockServer::start_with_handler(|n, body| {
            if body.to_string().contains("fn b()") {
                (
                    200,
                    crate::test_support::ok_completion_body("```rust\nfn b() -> i32 { 99 }\n```"),
                )
            } else if n <= 2 {
                (
                    200,
                    crate::test_support::ok_completion_body("```rust\nfn a() -> i32 { 1 }\n```"),
                )
            } else {
                (
                    200,
                    crate::test_support::ok_completion_body("```rust\nfn a() -> i32 { 42 }\n```"),
                )
            }
        });
        let client2 = Client::new(
            vec![(
                "stub".into(),
                crate::test_support::stub_provider(&server2.url),
            )],
            crate::provider::Ledger::new(None),
        );
        let jobs2 = parse(&input).await.unwrap();
        let mut confirm_calls2 = 0usize;
        let report2 = run_with_confirm(&client2, jobs2, &opts, |entries| {
            confirm_calls2 += 1;
            if confirm_calls2 == 1 {
                vec![true, false]
            } else {
                assert_eq!(entries.len(), 1);
                vec![false]
            }
        })
        .await;
        assert_eq!(confirm_calls2, 2);
        let v2 = report2.verify.as_ref().unwrap();
        assert!(!v2.passed);
        assert_eq!(v2.retries_used, Some(1));
        assert_eq!(v2.stop_reason.as_deref(), Some("user_declined"));
        assert_eq!(report2.results[0]["reverted"], true);
        assert_eq!(
            std::fs::read_to_string(&a).unwrap(),
            "fn a() -> i32 { 0 }\n"
        );
        assert_eq!(
            std::fs::read_to_string(&b).unwrap(),
            "fn b() -> i32 { 0 }\n"
        );
    }
}
