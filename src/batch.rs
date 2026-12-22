//! `mercury batch`: fan many small jobs out concurrently from a JSONL file.
//!
//! Each input line is one job:
//! ```json
//! {"id": "a", "op": "edit", "file": "src/a.rs", "instruction": "rename foo to bar"}
//! {"id": "b", "op": "fill", "file": "src/b.rs", "hint": "parse the header"}
//! {"id": "c", "op": "gen",  "prompt": "Write a haiku about Rust lifetimes"}
//! ```
//! Each output line is the result for one job, in input order.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::Semaphore;

use crate::ops::{
    self, DryRunPreview, ExecOverrides, FileJob, FileReport, FileTask, ProgressEvent,
    RollbackEntry, RunOptions, VerifyReport,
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
        output: Option<PathBuf>,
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
    "output",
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
        max_tokens: Option<u32>,
        temperature: Option<f32>,
        profile: Option<String>,
        raw_line: String,
    },
    Gen {
        id: Value,
        req: GenRequest,
        output: Option<PathBuf>,
        no_instructions: bool,
        profile: Option<String>,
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

    pub(crate) fn target_path(&self) -> Option<&Path> {
        match self {
            Self::File { job, .. } => Some(job.path.as_path()),
            Self::Gen { output, .. } => output.as_deref(),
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
}

impl BatchReport {
    pub fn to_json_envelope(&self, dry_run: bool) -> Result<(Value, bool)> {
        let verify_ok = self.verify.as_ref().is_none_or(|v| v.passed);
        let ok = verify_ok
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
) -> Result<Job> {
    validate_raw_job_keys(label, &value)?;
    let raw: RawJob =
        serde_json::from_value(value).map_err(|e| UsageError::new(format!("{label}: {e}")))?;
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
            if instruction.trim().is_empty() {
                return Err(UsageError::new(format!("{label}: empty instruction")).into());
            }
            tasks::validate_edit_selectors(lines.as_deref(), regex.as_deref(), symbol.as_deref())
                .map_err(|e| UsageError::new(format!("{label}: {e}")))?;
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
                max_tokens: overrides.max_tokens,
                temperature: overrides.temperature,
                profile: overrides.profile,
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
            if let Some(m) = marker.as_deref() {
                tasks::validate_fill_marker(m)
                    .map_err(|e| UsageError::new(format!("{label}: {e}")))?;
            }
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
                max_tokens: overrides.max_tokens,
                temperature: overrides.temperature,
                profile: overrides.profile,
                raw_line,
            }
        }
        RawJob::Gen {
            id,
            prompt,
            output,
            system,
            no_instructions,
            code,
            schema,
            context,
            include_ignored,
            overrides,
        } => {
            if prompt.trim().is_empty() {
                return Err(UsageError::new(format!("{label}: empty prompt")).into());
            }
            if code && schema.is_some() {
                return Err(UsageError::new(format!(
                    "{label}: `schema` cannot be combined with `code`"
                ))
                .into());
            }
            if let Some(output_path) = &output {
                ops::validate_output_path(output_path).with_context(|| label.to_string())?;
            }
            let schema = match schema {
                Some(s) => Some(
                    resolve_cached_schema(s, schema_cache)
                        .await
                        .map_err(|e| UsageError::new(format!("{label}: {e:#}")))?,
                ),
                None => None,
            };
            Job::Gen {
                id: id.unwrap_or_else(default_id),
                req: GenRequest {
                    prompt,
                    system,
                    instructions: None,
                    context: ops::read_context_with_options(
                        &context,
                        ops::ContextOptions { include_ignored },
                    )
                    .await
                    .with_context(|| label.to_string())?,
                    history: Vec::new(),
                    code_only: code,
                    schema,
                    max_tokens: overrides.max_tokens,
                    temperature: overrides.temperature,
                },
                output,
                no_instructions,
                profile: overrides.profile,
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
        let job = parse_job_value(&label, value, idx, String::new(), &mut schema_cache).await?;
        jobs.push(job);
    }
    Ok(jobs)
}

/// Run all jobs and optionally verify + roll back all written files if `opts.verify` is set.
pub async fn run_with_report(client: &Client, jobs: Vec<Job>, opts: &RunOptions) -> BatchReport {
    run_with_report_and_normalized(client, jobs, opts, None, "skipped due to --fail-fast", None)
        .await
}

struct GenWriteOutcome {
    id: Value,
    output_path: PathBuf,
    ok: bool,
    written: bool,
    reverted: bool,
    truncated: bool,
    output: String,
    meta: tasks::Meta,
    error: Option<String>,
    prior_content: Option<Vec<u8>>,
}

/// Run all jobs with writes deferred, invoke `confirm` on the resulting file
/// reports (skipped in `--dry-run`), write only the approved files atomically,
/// and optionally verify + roll back written files if `opts.verify` is set.
pub async fn run_with_confirm<F>(
    client: &Client,
    jobs: Vec<Job>,
    opts: &RunOptions,
    confirm: F,
) -> BatchReport
where
    F: FnMut(&[(&Path, &FileReport)]) -> Vec<bool>,
{
    run_with_confirm_with_progress(client, jobs, opts, confirm, None::<fn(ProgressEvent)>).await
}

/// Like [`run_with_confirm`], invoking `on_progress` as each job resolves
/// before invoking `confirm`.
pub async fn run_with_confirm_with_progress<F, P>(
    client: &Client,
    jobs: Vec<Job>,
    opts: &RunOptions,
    mut confirm: F,
    on_progress: Option<P>,
) -> BatchReport
where
    F: FnMut(&[(&Path, &FileReport)]) -> Vec<bool>,
    P: FnMut(ProgressEvent),
{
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
        None,
        on_progress,
    )
    .await;

    let verify = if opts.dry_run || ops::shutdown_signal(opts.shutdown.as_ref()).is_some() {
        None
    } else {
        let selected = {
            let readonly: Vec<(&Path, &FileReport)> = outcomes
                .iter()
                .filter_map(|outcome| match outcome {
                    JobOutcome::File(file) => Some((file.path.as_path(), &file.report)),
                    JobOutcome::Gen(_) | JobOutcome::Json(_) => None,
                })
                .collect();
            confirm(&readonly)
        };
        let mut entries: Vec<(&Path, &mut FileReport)> = outcomes
            .iter_mut()
            .filter_map(|outcome| match outcome {
                JobOutcome::File(file) => Some((file.path.as_path(), &mut file.report)),
                JobOutcome::Gen(_) | JobOutcome::Json(_) => None,
            })
            .collect();
        ops::commit_selected_writes(&mut entries, &selected, opts).await
    };

    BatchReport {
        results: serialize_outcomes(outcomes),
        verify,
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
    run_with_report_and_normalized_with_progress(
        client,
        jobs,
        opts,
        None,
        "skipped due to --fail-fast",
        None,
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
    opts: RunOptions,
    report: FileReport,
}

enum JobOutcome {
    File(Box<FileOutcome>),
    Gen(Box<GenWriteOutcome>),
    Json(Value),
}

impl JobOutcome {
    fn is_ok(&self) -> bool {
        match self {
            JobOutcome::File(file) => file.report.ok,
            JobOutcome::Gen(g) => g.ok,
            JobOutcome::Json(v) => v["ok"].as_bool().unwrap_or(false),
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
            JobOutcome::Gen(g) => {
                let mut v = json!({
                    "id": g.id,
                    "ok": g.ok,
                    "output_path": g.output_path.display().to_string(),
                    "written": g.written,
                    "truncated": g.truncated,
                    "meta": g.meta,
                });
                if g.reverted {
                    v["reverted"] = json!(true);
                }
                if !g.written && !g.reverted {
                    v["output"] = json!(g.output);
                }
                if let Some(err) = g.error {
                    v["error"] = json!(err);
                }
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
    run_with_report_and_normalized_with_progress(
        client,
        jobs,
        opts,
        normalized_file_paths,
        fail_fast_reason,
        permits,
        None::<fn(ProgressEvent)>,
    )
    .await
}

async fn run_with_report_and_normalized_with_progress<P>(
    client: &Client,
    jobs: Vec<Job>,
    opts: &RunOptions,
    normalized_file_paths: Option<&[PathBuf]>,
    fail_fast_reason: &str,
    permits: Option<Arc<Semaphore>>,
    on_progress: Option<P>,
) -> BatchReport
where
    P: FnMut(ProgressEvent),
{
    let concurrency = if opts.dry_run { 1 } else { opts.concurrency };
    let sem = permits.unwrap_or_else(|| Arc::new(Semaphore::new(concurrency.max(1))));
    let mut outcomes = execute_outcomes(
        client,
        jobs,
        opts,
        normalized_file_paths,
        fail_fast_reason,
        Some(Arc::clone(&sem)),
        on_progress,
    )
    .await;

    let has_gen_writes = outcomes
        .iter()
        .any(|outcome| matches!(outcome, JobOutcome::Gen(_)));
    let verify = if !has_gen_writes {
        let mut targets: Vec<ops::RepairTarget<'_>> = outcomes
            .iter_mut()
            .filter_map(|outcome| match outcome {
                JobOutcome::File(file) => Some(ops::RepairTarget {
                    path: file.path.as_path(),
                    report: &mut file.report,
                    task: &file.task,
                    client: &file.client,
                    opts: &file.opts,
                }),
                JobOutcome::Gen(_) | JobOutcome::Json(_) => None,
            })
            .collect();
        ops::commit_and_verify_with_retries(&mut targets, opts, &sem, None, |path, content| {
            Box::pin(ops::write_atomic(path, content))
        })
        .await
    } else {
        let mut verify = None;
        if opts.write && !opts.dry_run {
            if opts.verify.is_some() || opts.undo_command.is_some() {
                for outcome in &mut outcomes {
                    if let JobOutcome::Gen(g) = outcome {
                        if g.ok {
                            match ops::snapshot_prior_content(&g.output_path).await {
                                Ok(prior) => g.prior_content = prior,
                                Err(e) => {
                                    g.ok = false;
                                    g.error = Some(format!("{e:#}"));
                                }
                            }
                        }
                    }
                }
            }
            let to_write: Vec<usize> = outcomes
                .iter()
                .enumerate()
                .filter_map(|(i, outcome)| match outcome {
                    JobOutcome::File(file) if file.report.ok && file.report.changed => Some(i),
                    JobOutcome::Gen(g) if g.ok => Some(i),
                    _ => None,
                })
                .collect();
            if let Some(sig) = ops::shutdown_signal(opts.shutdown.as_ref()) {
                let msg = format!("interrupted by {}", ops::signal_label(sig));
                for i in to_write {
                    match &mut outcomes[i] {
                        JobOutcome::File(file) => {
                            file.report.ok = false;
                            file.report.error = Some(msg.clone());
                        }
                        JobOutcome::Gen(g) => {
                            g.ok = false;
                            g.error = Some(msg.clone());
                        }
                        JobOutcome::Json(_) => {}
                    }
                }
            } else {
                let write_results = {
                    let items: Vec<(&Path, &str)> = to_write
                        .iter()
                        .map(|&i| match &outcomes[i] {
                            JobOutcome::File(file) => (
                                file.path.as_path(),
                                file.report.new_content.as_deref().unwrap_or_default(),
                            ),
                            JobOutcome::Gen(g) => (g.output_path.as_path(), g.output.as_str()),
                            JobOutcome::Json(_) => {
                                unreachable!("to_write only indexes writable outcomes")
                            }
                        })
                        .collect();
                    ops::write_atomic_many(&items, opts.concurrency).await
                };
                for (i, res) in to_write.into_iter().zip(write_results) {
                    match &mut outcomes[i] {
                        JobOutcome::File(file) => match res {
                            Ok(()) => file.report.written = true,
                            Err(e) => {
                                file.report.ok = false;
                                file.report.error = Some(format!("{e:#}"));
                                file.report.error_info = Some(crate::ErrorInfo::from_anyhow(&e));
                            }
                        },
                        JobOutcome::Gen(g) => match res {
                            Ok(()) => g.written = true,
                            Err(e) => {
                                g.ok = false;
                                g.error = Some(format!("{e:#}"));
                            }
                        },
                        JobOutcome::Json(_) => {}
                    }
                }

                let verify_outcome = {
                    let mut seen_paths: HashSet<&Path> = HashSet::new();
                    let written: Vec<RollbackEntry<'_>> = outcomes
                        .iter()
                        .filter_map(|outcome| match outcome {
                            JobOutcome::File(file) if file.report.written => {
                                let orig = file.report.original()?;
                                if seen_paths.insert(file.path.as_path()) {
                                    Some(RollbackEntry::Restore(
                                        file.path.as_path(),
                                        orig.as_bytes(),
                                    ))
                                } else {
                                    None
                                }
                            }
                            JobOutcome::Gen(g) if g.written => {
                                if seen_paths.insert(g.output_path.as_path()) {
                                    Some(match g.prior_content.as_deref() {
                                        Some(prior) => {
                                            RollbackEntry::Restore(g.output_path.as_path(), prior)
                                        }
                                        None => RollbackEntry::Delete(g.output_path.as_path()),
                                    })
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        })
                        .collect();
                    ops::verify_and_rollback(opts, &written).await
                };
                if let Some(verify_outcome) = verify_outcome {
                    for outcome in &mut outcomes {
                        match outcome {
                            JobOutcome::File(file) if file.report.written => {
                                if verify_outcome.reverted.contains(&file.path) {
                                    file.report.written = false;
                                    file.report.reverted = true;
                                } else if let Some(err) = verify_outcome.failed.get(&file.path) {
                                    file.report.ok = false;
                                    file.report.error = Some(format!("rollback failed: {err}"));
                                    file.report.error_info = Some(crate::ErrorInfo::io());
                                }
                            }
                            JobOutcome::Gen(g) if g.written => {
                                if verify_outcome.reverted.contains(&g.output_path) {
                                    g.written = false;
                                    g.reverted = true;
                                } else if let Some(err) = verify_outcome.failed.get(&g.output_path)
                                {
                                    g.ok = false;
                                    g.error = Some(format!("rollback failed: {err}"));
                                }
                            }
                            _ => {}
                        }
                    }
                    verify = Some(verify_outcome.report);
                }

                if let Some(command) = opts.undo_command.as_deref() {
                    let verify_passed = verify.as_ref().is_none_or(|v| v.passed);
                    if verify_passed {
                        let mut seen_paths: HashSet<PathBuf> = HashSet::new();
                        let mut snapshot_entries: Vec<crate::undo::UndoFileEntry> = Vec::new();
                        for outcome in &outcomes {
                            match outcome {
                                JobOutcome::File(file) if file.report.written => {
                                    let Some(original) = file.report.original() else {
                                        continue;
                                    };
                                    let canonical = ops::normalize_target_path(&file.path);
                                    if !seen_paths.insert(canonical.clone()) {
                                        continue;
                                    }
                                    let new_content =
                                        file.report.new_content.as_deref().unwrap_or_default();
                                    snapshot_entries.push(crate::undo::UndoFileEntry {
                                        path: canonical,
                                        original: original.to_string(),
                                        post_write_hash: crate::undo::content_hash(
                                            new_content.as_bytes(),
                                        ),
                                    });
                                }
                                JobOutcome::Gen(g) if g.written => {
                                    let Some(prior) = g.prior_content.as_deref() else {
                                        continue;
                                    };
                                    let Ok(original) = std::str::from_utf8(prior) else {
                                        continue;
                                    };
                                    let canonical = ops::normalize_target_path(&g.output_path);
                                    if !seen_paths.insert(canonical.clone()) {
                                        continue;
                                    }
                                    snapshot_entries.push(crate::undo::UndoFileEntry {
                                        path: canonical,
                                        original: original.to_string(),
                                        post_write_hash: crate::undo::content_hash(
                                            g.output.as_bytes(),
                                        ),
                                    });
                                }
                                _ => {}
                            }
                        }
                        if !snapshot_entries.is_empty() {
                            if let (Some(undo_dir), Ok(cwd)) =
                                (crate::config::default_undo_dir(), std::env::current_dir())
                            {
                                let workspace_root = crate::undo::resolve_workspace_root(&cwd);
                                if let Err(err) = crate::undo::save_snapshot(
                                    &undo_dir,
                                    &workspace_root,
                                    command,
                                    snapshot_entries,
                                )
                                .await
                                {
                                    eprintln!(
                                        "mercury: warning: failed to save undo snapshot: {err:#}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        verify
    };

    BatchReport {
        results: serialize_outcomes(outcomes),
        verify,
    }
}

async fn execute_outcomes<P>(
    client: &Client,
    jobs: Vec<Job>,
    opts: &RunOptions,
    normalized_file_paths: Option<&[PathBuf]>,
    fail_fast_reason: &str,
    permits: Option<Arc<Semaphore>>,
    mut on_progress: Option<P>,
) -> Vec<JobOutcome>
where
    P: FnMut(ProgressEvent),
{
    let base_per_job = RunOptions {
        write: false,
        check_duplicates: false,
        verify: None,
        verify_retries: 0,
        concurrency: opts.concurrency,
        ..opts.clone()
    };
    // Two jobs writing the same file would race; refuse the later duplicates.
    let mut dup_iter = if opts.write || opts.check_duplicates {
        let target_paths: Vec<PathBuf> = jobs
            .iter()
            .filter_map(|j| j.target_path().map(Path::to_path_buf))
            .collect();
        match normalized_file_paths {
            Some(normalized) if normalized.len() == target_paths.len() => {
                ops::duplicate_targets_from_normalized(&target_paths, normalized)
            }
            _ => ops::duplicate_targets(target_paths.iter().map(PathBuf::as_path)).await,
        }
    } else {
        Vec::new()
    }
    .into_iter();
    let dups: Vec<Option<ops::DuplicateTargetError>> = jobs
        .iter()
        .map(|j| {
            if j.target_path().is_some() {
                dup_iter.next().flatten()
            } else {
                None
            }
        })
        .collect();
    let concurrency = if opts.dry_run { 1 } else { opts.concurrency };
    let sem = permits.unwrap_or_else(|| Arc::new(Semaphore::new(concurrency.max(1))));
    let stop = AtomicBool::new(false);
    let fail_fast = opts.fail_fast;
    let labels: Vec<String> = jobs.iter().map(job_progress_label).collect();
    let total = labels.len();
    let mut completed = 0usize;
    let mut failed_count = 0usize;
    let outcomes: Vec<JobOutcome> = ops::run_unordered_in_order_with_stop_and_progress(
        jobs.into_iter().zip(dups),
        concurrency,
        &stop,
        opts.shutdown.clone(),
        |(job, dup)| {
            let mut per_job = base_per_job.clone();
            let stop = &stop;
            let sem = Arc::clone(&sem);
            async move {
                let outcome = match job {
                    Job::File { id, .. } | Job::Gen { id, .. } if dup.is_some() => {
                        JobOutcome::Json(job_error_json(
                            &id,
                            dup.map(|e| e.to_string()).unwrap_or_default(),
                            &crate::ErrorInfo::usage(),
                        ))
                    }
                    Job::File {
                        id,
                        job,
                        context,
                        include_ignored,
                        max_tokens,
                        temperature,
                        profile,
                        ..
                    } => {
                        let job_client = match client.with_optional_profile(profile.as_deref()) {
                            Ok(c) => c,
                            Err(e) => {
                                if fail_fast {
                                    stop.store(true, Ordering::Release);
                                }
                                return JobOutcome::Json(job_error_json(
                                    &id,
                                    format!("{e:#}"),
                                    &crate::ErrorInfo::from_anyhow(&e),
                                ));
                            }
                        };
                        if !context.is_empty() {
                            match ops::read_context_with_options(
                                &context,
                                ops::ContextOptions { include_ignored },
                            )
                            .await
                            {
                                Ok(ctx) => per_job.context.extend(ctx),
                                Err(e) => {
                                    if fail_fast {
                                        stop.store(true, Ordering::Release);
                                    }
                                    return JobOutcome::Json(job_error_json(
                                        &id,
                                        format!("{e:#}"),
                                        &crate::ErrorInfo::from_anyhow(&e),
                                    ));
                                }
                            }
                        }
                        let overrides = ExecOverrides {
                            max_tokens,
                            temperature,
                            profile: None,
                        };
                        per_job = per_job.with_overrides(&overrides, None);
                        let path = job.path.clone();
                        let task = job.task.clone();
                        let report = ops::run_jobs_with_normalized(
                            &job_client,
                            &[job],
                            &per_job,
                            None,
                            Some(Arc::clone(&sem)),
                        )
                        .await;
                        match report.files.into_iter().next() {
                            Some(file) => JobOutcome::File(Box::new(FileOutcome {
                                id,
                                path,
                                task,
                                client: job_client,
                                opts: per_job,
                                report: file,
                            })),
                            None => JobOutcome::Json(job_error_json(
                                &id,
                                "interrupted",
                                &crate::ErrorInfo::cancelled(),
                            )),
                        }
                    }
                    Job::Gen {
                        id,
                        mut req,
                        output,
                        no_instructions,
                        profile,
                        ..
                    } => {
                        let job_client = match client.with_optional_profile(profile.as_deref()) {
                            Ok(c) => c,
                            Err(e) => {
                                if fail_fast {
                                    stop.store(true, Ordering::Release);
                                }
                                return JobOutcome::Json(job_error_json(
                                    &id,
                                    format!("{e:#}"),
                                    &crate::ErrorInfo::from_anyhow(&e),
                                ));
                            }
                        };
                        if !no_instructions && req.instructions.is_none() {
                            req.instructions = opts.instructions.clone();
                        }
                        if !opts.context.is_empty() {
                            req.context.extend(opts.context.iter().cloned());
                        }
                        let merged = opts.with_overrides(
                            &ExecOverrides {
                                max_tokens: req.max_tokens,
                                temperature: req.temperature,
                                profile: None,
                            },
                            None,
                        );
                        req.temperature = merged.temperature;
                        req.max_tokens = merged.max_tokens;
                        if opts.dry_run {
                            let v = match DryRunPreview::for_gen(&job_client, &req) {
                                Ok(preview) => {
                                    let mut v = json!({
                                        "id": id,
                                        "ok": true,
                                        "dry_run": preview,
                                    });
                                    if let Some(output_path) = output {
                                        v["output_path"] = json!(output_path.display().to_string());
                                        v["written"] = json!(false);
                                    }
                                    v
                                }
                                Err(e) => job_error_json(
                                    &id,
                                    format!("{e:#}"),
                                    &crate::ErrorInfo::from_anyhow(&e),
                                ),
                            };
                            JobOutcome::Json(v)
                        } else {
                            let _permit = sem.acquire().await.expect("semaphore open");
                            let res = tasks::generate(&job_client, &req).await;
                            drop(_permit);
                            match res {
                                Ok(r) => match output {
                                    Some(output_path) if opts.write => {
                                        let display = output_path.display().to_string();
                                        if r.truncated {
                                            let mut obj = serde_json::Map::new();
                                            obj.insert("id".into(), json!(id));
                                            obj.insert("ok".into(), json!(false));
                                            obj.insert("output".into(), json!(r.output));
                                            obj.insert("output_path".into(), json!(display));
                                            obj.insert("written".into(), json!(false));
                                            obj.insert("truncated".into(), json!(true));
                                            obj.insert("meta".into(), json!(r.meta));
                                            obj.insert(
                                                "error".into(),
                                                json!(crate::OUTPUT_TRUNCATED_MSG),
                                            );
                                            crate::ErrorInfo::output_truncated()
                                                .insert_into(&mut obj);
                                            JobOutcome::Json(serde_json::Value::Object(obj))
                                        } else if r.output.trim().is_empty() {
                                            JobOutcome::Json(json!({
                                                "id": id,
                                                "ok": false,
                                                "output_path": display,
                                                "written": false,
                                                "truncated": false,
                                                "error": format!("{display}: model returned empty output; refusing to write"),
                                                "meta": r.meta,
                                            }))
                                        } else {
                                            JobOutcome::Gen(Box::new(GenWriteOutcome {
                                                id,
                                                output_path,
                                                ok: true,
                                                written: false,
                                                reverted: false,
                                                truncated: false,
                                                output: r.output,
                                                meta: r.meta,
                                                error: None,
                                                prior_content: None,
                                            }))
                                        }
                                    }
                                    Some(output_path) => {
                                        let mut obj = serde_json::Map::new();
                                        obj.insert("id".into(), json!(id));
                                        obj.insert("ok".into(), json!(!r.truncated));
                                        obj.insert("output".into(), json!(r.output));
                                        obj.insert(
                                            "output_path".into(),
                                            json!(output_path.display().to_string()),
                                        );
                                        obj.insert("written".into(), json!(false));
                                        obj.insert("truncated".into(), json!(r.truncated));
                                        obj.insert("meta".into(), json!(r.meta));
                                        if r.truncated {
                                            obj.insert(
                                                "error".into(),
                                                json!(crate::OUTPUT_TRUNCATED_MSG),
                                            );
                                            crate::ErrorInfo::output_truncated()
                                                .insert_into(&mut obj);
                                        }
                                        JobOutcome::Json(serde_json::Value::Object(obj))
                                    }
                                    None => {
                                        let mut obj = serde_json::Map::new();
                                        obj.insert("id".into(), json!(id));
                                        obj.insert("ok".into(), json!(!r.truncated));
                                        obj.insert("output".into(), json!(r.output));
                                        obj.insert("truncated".into(), json!(r.truncated));
                                        obj.insert("meta".into(), json!(r.meta));
                                        if r.truncated {
                                            obj.insert(
                                                "error".into(),
                                                json!(crate::OUTPUT_TRUNCATED_MSG),
                                            );
                                            crate::ErrorInfo::output_truncated()
                                                .insert_into(&mut obj);
                                        }
                                        JobOutcome::Json(serde_json::Value::Object(obj))
                                    }
                                },
                                Err(e) => JobOutcome::Json(job_error_json(
                                    &id,
                                    format!("{e:#}"),
                                    &crate::ErrorInfo::from_anyhow(&e),
                                )),
                            }
                        }
                    }
                };
                if fail_fast && !outcome.is_ok() {
                    stop.store(true, Ordering::Release);
                }
                outcome
            }
        },
        |(job, _dup)| {
            JobOutcome::Json(job_error_json(
                job.id(),
                fail_fast_reason,
                &crate::ErrorInfo::cancelled(),
            ))
        },
        on_progress.as_mut().map(|cb| {
            move |idx: usize, outcome: &JobOutcome| {
                completed += 1;
                if !outcome.is_ok() {
                    failed_count += 1;
                }
                cb(ProgressEvent {
                    completed,
                    total,
                    failed: failed_count,
                    label: labels.get(idx).cloned().unwrap_or_default(),
                });
            }
        }),
    )
    .await;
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
        let dir = tempfile::tempdir().unwrap();
        let ctx_path = dir.path().join("ctx.txt");
        std::fs::write(&ctx_path, "context body").unwrap();
        let line = json!({
            "id": "g1",
            "op": "gen",
            "prompt": "do it",
            "context": [ctx_path],
            "max_tokens": 512,
            "temperature": 0.25
        })
        .to_string();
        let jobs = parse(&line).await.unwrap();
        assert_eq!(jobs.len(), 1);
        match &jobs[0] {
            Job::Gen {
                id, req, profile, ..
            } => {
                assert_eq!(id, "g1");
                assert_eq!(req.context.len(), 1);
                assert_eq!(req.context[0].1, "context body");
                assert_eq!(req.max_tokens, Some(512));
                assert_eq!(req.temperature, Some(0.25));
                assert_eq!(profile.as_deref(), None);
            }
            _ => panic!("expected Job::Gen"),
        }
    }

    #[tokio::test]
    async fn rejects_missing_gen_context_with_line_number() {
        let line = "\n{\"id\":\"g1\",\"op\":\"gen\",\"prompt\":\"p\",\"context\":[\"/nonexistent/path/ctx.txt\"]}";
        let err = parse(line).await.err().unwrap();
        let msg = format!("{err:#}");
        assert!(msg.contains("batch line 2"), "got: {msg}");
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
            Job::Gen { req, .. } if req.code_only && req.context.len() == 1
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
                max_tokens: None,
                temperature: None,
                profile: None,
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
                    output: Some(PathBuf::from("out.rs")),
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

        // Missing context file is a runtime I/O error (exit code 1), not UsageError.
        let io_err = parse(
            "{\"op\":\"gen\",\"prompt\":\"p\",\"context\":[\"/nonexistent/mercury_ctx_file.txt\"]}",
        )
        .await
        .err()
        .unwrap();
        assert!(
            !io_err.chain().any(|c| c.is::<UsageError>()),
            "missing context file should not be a UsageError, got: {io_err:#}"
        );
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

    #[tokio::test]
    async fn parses_gen_output_and_rejects_invalid_output_path_with_line_number() {
        let dir = tempfile::tempdir().unwrap();
        let out_file = dir.path().join("nested").join("gen.rs");
        let ok_line = json!({
            "id": "g1",
            "op": "gen",
            "prompt": "write code",
            "output": out_file,
        })
        .to_string();
        let jobs = parse(&ok_line).await.unwrap();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].target_path(), Some(out_file.as_path()));

        // Existing directory must fail pre-flight with UsageError and line number.
        let bad_dir = dir.path().join("existing_dir");
        std::fs::create_dir(&bad_dir).unwrap();
        let bad_line = format!(
            "\n{}",
            json!({
                "id": "g2",
                "op": "gen",
                "prompt": "write code",
                "output": bad_dir,
            })
        );
        let err = parse(&bad_line).await.err().unwrap();
        assert!(
            err.chain().any(|c| c.is::<UsageError>()),
            "expected UsageError for directory output path, got: {err:#}"
        );
        let msg = format!("{err:#}");
        assert!(msg.contains("batch line 2"), "got: {msg}");
    }

    #[tokio::test]
    async fn rejects_duplicate_targets_across_edit_and_gen_output() {
        let dir = tempfile::tempdir().unwrap();
        let shared = dir.path().join("shared.rs");
        std::fs::write(&shared, "fn old() {}\n").unwrap();
        let (client, _) = crate::test_support::mock_client("fn new() {}\n");

        let input = format!(
            "{}\n{}\n",
            json!({"id": "e1", "op": "edit", "file": shared, "instruction": "update"}),
            json!({"id": "g1", "op": "gen", "prompt": "generate", "output": shared}),
        );
        let jobs = parse(&input).await.unwrap();
        let opts = RunOptions {
            write: true,
            concurrency: 2,
            ..Default::default()
        };
        let report = run_with_report(&client, jobs, &opts).await;
        assert_eq!(report.results.len(), 2);
        assert_eq!(report.results[0]["id"], "e1");
        assert_eq!(report.results[0]["ok"], true);
        assert_eq!(report.results[1]["id"], "g1");
        assert_eq!(report.results[1]["ok"], false);
        assert!(
            report.results[1]["error"]
                .as_str()
                .unwrap_or("")
                .contains("duplicate target path"),
            "expected duplicate target error, got: {}",
            report.results[1]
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
            }),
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
            }),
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
}
