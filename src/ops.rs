//! File-level operations shared by the CLI, `batch` and the MCP server:
//! run edit/fill jobs concurrently, optionally write them, optionally verify
//! with a shell command, and roll every write back if verification fails.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use futures::future::{BoxFuture, Either};
use futures::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{watch, Semaphore};

use crate::provider::{Client, Message, RequestEstimate, Usage};
use crate::salvage;
use crate::tasks::{self, EditRequest, FillRequest, GenRequest, Meta};
use crate::UsageError;

#[derive(Debug, Clone, thiserror::Error)]
#[error(
    "duplicate target path `{canonical}` (from `{first}` and `{second}`)",
    canonical = canonical.display(),
    first = first.display(),
    second = second.display()
)]
pub struct DuplicateTargetError {
    pub canonical: PathBuf,
    pub first: PathBuf,
    pub second: PathBuf,
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(comp.as_os_str());
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

pub fn normalize_target_path(path: &Path) -> PathBuf {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return canon;
    }
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    };
    let normalized = normalize_lexical(&abs);

    // Canonicalize the deepest existing ancestor so symlinks in parent directories
    // are resolved even when the leaf file does not exist yet.
    let mut tail = Vec::new();
    let mut cursor = normalized.as_path();
    while let Some(parent) = cursor.parent() {
        if let Some(name) = cursor.file_name() {
            tail.push(name.to_os_string());
        }
        if let Ok(canon_parent) = std::fs::canonicalize(parent) {
            let mut resolved = canon_parent;
            for part in tail.into_iter().rev() {
                resolved.push(part);
            }
            return resolved;
        }
        cursor = parent;
    }
    normalized
}

pub(crate) async fn normalize_target_paths(paths: Vec<PathBuf>) -> Vec<PathBuf> {
    normalize_target_paths_with(paths, normalize_target_path).await
}

pub(crate) async fn normalize_target_paths_with<F>(
    paths: Vec<PathBuf>,
    normalize: F,
) -> Vec<PathBuf>
where
    F: Fn(&Path) -> PathBuf + Send + 'static,
{
    if paths.is_empty() {
        return Vec::new();
    }
    let paths = Arc::new(paths);
    let blocking_paths = Arc::clone(&paths);
    match tokio::task::spawn_blocking(move || blocking_paths.iter().map(|p| normalize(p)).collect())
        .await
    {
        Ok(normalized) => normalized,
        Err(err) if err.is_panic() => std::panic::resume_unwind(err.into_panic()),
        Err(_) => paths.iter().map(|p| normalize_lexical(p)).collect(),
    }
}

pub(crate) fn duplicate_targets_from_normalized(
    paths: &[PathBuf],
    normalized: &[PathBuf],
) -> Vec<Option<DuplicateTargetError>> {
    debug_assert_eq!(paths.len(), normalized.len());
    if paths.len() < 2 {
        return vec![None; paths.len()];
    }
    let mut seen: HashMap<&Path, &Path> = HashMap::with_capacity(paths.len());
    paths
        .iter()
        .zip(normalized.iter())
        .map(|(path, canonical)| {
            if let Some(first) = seen.get(canonical.as_path()) {
                Some(DuplicateTargetError {
                    canonical: canonical.clone(),
                    first: (*first).to_path_buf(),
                    second: path.clone(),
                })
            } else {
                seen.insert(canonical.as_path(), path.as_path());
                None
            }
        })
        .collect()
}

fn duplicate_targets_sync(paths: Vec<PathBuf>) -> Vec<Option<DuplicateTargetError>> {
    let normalized: Vec<PathBuf> = paths.iter().map(|p| normalize_target_path(p)).collect();
    duplicate_targets_from_normalized(&paths, &normalized)
}

/// For each path, the duplicate-target error if an earlier path in the list
/// resolves to the same file (relative aliases, `..`, symlinks). Two jobs
/// writing one file would race and the later write would silently win.
pub async fn duplicate_targets<'a>(
    paths: impl IntoIterator<Item = &'a Path>,
) -> Vec<Option<DuplicateTargetError>> {
    let owned: Vec<PathBuf> = paths.into_iter().map(Path::to_path_buf).collect();
    if owned.len() < 2 {
        return vec![None; owned.len()];
    }
    let len = owned.len();
    match tokio::task::spawn_blocking(move || duplicate_targets_sync(owned)).await {
        Ok(dups) => dups,
        Err(err) if err.is_panic() => std::panic::resume_unwind(err.into_panic()),
        Err(_) => vec![None; len],
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "op", rename_all = "lowercase")]
pub enum FileTask {
    Edit {
        instruction: String,
        #[serde(default)]
        lines: Option<String>,
        #[serde(default)]
        regex: Option<String>,
        #[serde(default)]
        symbol: Option<String>,
        #[serde(default)]
        system: Option<String>,
        #[serde(default)]
        no_instructions: bool,
        #[serde(default)]
        skip_safety_guards: bool,
        /// See [`EditRequest::patch`].
        patch: bool,
    },
    Fill {
        #[serde(default)]
        marker: Option<String>,
        #[serde(default)]
        hint: Option<String>,
        #[serde(default)]
        system: Option<String>,
        #[serde(default)]
        no_instructions: bool,
    },
    /// Write a whole file from a prompt. The file does not have to exist.
    Gen {
        prompt: String,
        /// Keep only the first code block of the answer.
        #[serde(default)]
        code: bool,
        #[serde(skip)]
        schema: Option<tasks::CompiledSchema>,
        #[serde(default)]
        system: Option<String>,
        #[serde(default)]
        no_instructions: bool,
    },
}

#[derive(Debug, Clone)]
pub struct FileJob {
    pub path: PathBuf,
    pub task: FileTask,
}

/// Default timeout in seconds for `--verify` / MCP `verify` commands.
pub const DEFAULT_VERIFY_TIMEOUT_SECS: u64 = 600;
/// Completion cap for a generated file, unless the caller sets one.
const MAX_NEW_FILE_TOKENS: u32 = 8_192;
/// Hard upper bound for CLI `--verify-retries`.
pub const MAX_VERIFY_RETRIES: u32 = 5;

/// Per-call sampling, routing, budget, token, and profile overrides shared across batch and MCP.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ExecOverrides {
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub profile: Option<String>,
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub max_cost: Option<f64>,
}

impl ExecOverrides {
    pub const KEYS: &'static [&'static str] = &[
        "max_tokens",
        "temperature",
        "profile",
        "provider",
        "model",
        "max_cost",
    ];
}

/// Per-call write and verification settings shared across CLI and MCP.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct VerifyOptions {
    #[serde(default)]
    pub write: bool,
    #[serde(default)]
    pub verify: Option<String>,
    #[serde(default)]
    pub verify_timeout: Option<u64>,
    #[serde(default)]
    pub verify_retries: u32,
    #[serde(default)]
    pub keep_passing: bool,
}

impl VerifyOptions {
    pub const KEYS: &'static [&'static str] = &[
        "write",
        "verify",
        "verify_timeout",
        "verify_retries",
        "keep_passing",
    ];

    /// Reject combinations the CLI refuses at parse time.
    pub fn validate(&self) -> Result<()> {
        if self.verify_retries > MAX_VERIFY_RETRIES {
            return Err(crate::UsageError::new(format!(
                "`verify_retries` must be between 0 and {MAX_VERIFY_RETRIES}"
            ))
            .into());
        }
        if self.verify.is_none() {
            for (set, name) in [
                (self.verify_retries > 0, "verify_retries"),
                (self.keep_passing, "keep_passing"),
            ] {
                if set {
                    return Err(
                        crate::UsageError::new(format!("`{name}` requires `verify`")).into(),
                    );
                }
            }
        }
        Ok(())
    }

    pub fn effective_write(&self) -> bool {
        self.write || self.verify.is_some()
    }
}

/// Shared shutdown channel carrying the POSIX signal exit code (`130` for
/// `SIGINT`, `143` for `SIGTERM`) once a termination signal is received.
pub type ShutdownRx = watch::Receiver<Option<u8>>;

pub fn signal_label(code: u8) -> &'static str {
    match code {
        130 => "SIGINT",
        143 => "SIGTERM",
        _ => "signal",
    }
}

pub(crate) fn shutdown_signal(rx: Option<&ShutdownRx>) -> Option<u8> {
    rx.and_then(|r| *r.borrow())
}

pub async fn wait_for_shutdown(rx: &mut Option<ShutdownRx>) -> u8 {
    match rx.as_mut() {
        Some(rx) => {
            if let Some(code) = *rx.borrow() {
                return code;
            }
            loop {
                if rx.changed().await.is_err() {
                    std::future::pending::<()>().await;
                }
                if let Some(code) = *rx.borrow_and_update() {
                    return code;
                }
            }
        }
        None => std::future::pending().await,
    }
}

#[derive(Debug, Clone, Default)]
pub struct RunOptions {
    pub write: bool,
    pub check_duplicates: bool,
    pub dry_run: bool,
    pub verify: Option<String>,
    pub verify_timeout: Duration,
    pub verify_retries: u32,
    /// When `verify` fails, revert only the files that make it fail.
    pub keep_passing: bool,
    pub concurrency: usize,
    pub context: Vec<(String, String)>,
    pub instructions: Option<String>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    pub skip_safety_guards: bool,
    pub fail_fast: bool,
    pub require_clean_git: bool,
    pub auto_commit: bool,
    pub commit_message: Option<String>,
    pub commit_command: Option<String>,
    pub commit_detail: Option<String>,
    pub undo: bool,
    pub undo_command: Option<String>,
    pub shutdown: Option<ShutdownRx>,
    /// Taken after the model has answered, for writing and checking only.
    pub commit_gate: Option<CommitGate>,
}

/// Orders the write phase of concurrent runs in one process (`mercury mcp`).
#[derive(Debug, Clone)]
pub struct CommitGate {
    pub lock: Arc<tokio::sync::RwLock<()>>,
    /// Nobody else may write while this run writes and verifies.
    pub exclusive: bool,
}

enum GateGuard {
    Exclusive(#[allow(dead_code)] tokio::sync::OwnedRwLockWriteGuard<()>),
    Shared(#[allow(dead_code)] tokio::sync::OwnedRwLockReadGuard<()>),
}

impl CommitGate {
    async fn enter(&self) -> GateGuard {
        let lock = Arc::clone(&self.lock);
        if self.exclusive {
            GateGuard::Exclusive(lock.write_owned().await)
        } else {
            GateGuard::Shared(lock.read_owned().await)
        }
    }
}

impl RunOptions {
    /// Merge call-level overrides and optional write/verify settings onto a base `RunOptions`.
    pub fn with_overrides(
        &self,
        overrides: &ExecOverrides,
        verify: Option<&VerifyOptions>,
    ) -> Self {
        let mut out = self.clone();
        if let Some(max_tokens) = overrides.max_tokens {
            out.max_tokens = Some(max_tokens);
        }
        if let Some(temperature) = overrides.temperature {
            out.temperature = Some(temperature);
        }
        if let Some(v) = verify {
            out.write = v.effective_write();
            out.verify = v.verify.clone();
            if let Some(timeout) = v.verify_timeout {
                out.verify_timeout = Duration::from_secs(timeout);
            }
            out.verify_retries = v.verify_retries;
            out.keep_passing = v.keep_passing;
        }
        out
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct DryRunPreview {
    #[serde(flatten)]
    pub estimate: RequestEstimate,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lines: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line: Option<usize>,
    pub messages: Vec<Message>,
}

impl DryRunPreview {
    pub fn for_gen(client: &Client, req: &GenRequest) -> Result<Self> {
        let context: Vec<(&str, &str)> = req
            .context
            .iter()
            .map(|(p, b)| (p.as_str(), b.as_str()))
            .collect();
        Self::for_gen_with_context(client, req, &context)
    }

    pub(crate) fn for_gen_with_context(
        client: &Client,
        req: &GenRequest,
        context: &[(&str, &str)],
    ) -> Result<Self> {
        let (messages, chat_opts) = tasks::prepare_gen_with_context(req, context);
        let estimate = client.dry_run_charge(&messages, &chat_opts)?;
        Ok(Self {
            estimate,
            lines: None,
            line: None,
            messages,
        })
    }

    pub fn to_json_envelope(&self) -> Result<Value> {
        let mut val = serde_json::to_value(self)?;
        if let Some(obj) = val.as_object_mut() {
            obj.insert("ok".into(), json!(true));
            obj.insert("dry_run".into(), json!(true));
        }
        Ok(val)
    }
}

/// The content a file has, or should have. `None` means there is no file.
type OnDisk<'a> = Option<&'a str>;

/// Bring one file to a known state.
async fn put_on_disk(path: &Path, content: OnDisk<'_>) -> Result<()> {
    match content {
        Some(text) => write_atomic(path, text).await,
        None => match tokio::fs::remove_file(path).await {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                Err(e).with_context(|| format!("removing {}", path.display()))
            }
            _ => Ok(()),
        },
    }
}

async fn put_all_on_disk(items: &[(&Path, OnDisk<'_>)], concurrency: usize) -> Vec<Result<()>> {
    run_unordered_in_order(0..items.len(), concurrency, |i| {
        put_on_disk(items[i].0, items[i].1)
    })
    .await
}

#[derive(Debug, Clone, Serialize)]
pub struct FileReport {
    pub path: String,
    pub ok: bool,
    pub changed: bool,
    pub written: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub reverted: bool,
    /// The file did not exist before this run.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub created: bool,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub diff: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(flatten)]
    pub error_info: Option<crate::ErrorInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub meta: Option<Meta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dry_run: Option<DryRunPreview>,
    #[serde(skip)]
    pub new_content: Option<String>,
    #[serde(skip)]
    pub(crate) original: Option<String>,
}

impl FileReport {
    pub fn failed(
        path: &Path,
        err: impl std::fmt::Display,
        info: Option<crate::ErrorInfo>,
    ) -> Self {
        failed(path, err, info)
    }

    pub(crate) fn original(&self) -> Option<&str> {
        self.original.as_deref()
    }

    /// What a rollback puts back, if this run knows what was there.
    fn before(&self) -> Option<OnDisk<'_>> {
        let original = self.original.as_deref()?;
        Some((!self.created).then_some(original))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RevertError {
    pub path: String,
    pub error: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RepairError {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    pub error: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct VerifyReport {
    pub command: String,
    pub passed: bool,
    pub exit_code: Option<i32>,
    pub duration_ms: u64,
    /// Last lines of combined stdout/stderr.
    pub output_tail: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub revert_errors: Vec<RevertError>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retries_used: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub repair_errors: Vec<RepairError>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kept_passing: Option<KeptPassing>,
}

/// What `--keep-passing` saved from a failed `--verify`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct KeptPassing {
    pub kept: usize,
    pub reverted: usize,
    /// Extra runs of the verify command it took to find out.
    pub verify_runs: u32,
    /// Last lines of the run that failed with every edit applied.
    pub failure_tail: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct RunReport {
    pub ok: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub dry_run: bool,
    pub files: Vec<FileReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verify: Option<VerifyReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub commit: Option<crate::undo::CommitReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub usage: Usage,
    pub wall_ms: u64,
    #[serde(skip)]
    pub undo_saved: bool,
}

/// Placeholder confirm callback type for calls that pass no repair confirm.
pub(crate) type ConfirmRepairFn =
    for<'r> fn(&'r [(&'r Path, &'r FileReport)]) -> BoxFuture<'r, Vec<bool>>;

/// Outcome of post-generation atomic writes, verification, undo snapshot, and optional auto-commit.
#[derive(Debug, Clone, Default)]
pub struct PostWriteOutcome {
    pub verify: Option<VerifyReport>,
    pub commit: Option<crate::undo::CommitReport>,
    pub commit_error: Option<String>,
    pub undo_saved: bool,
}

impl RunReport {
    pub fn any_changed(&self) -> bool {
        self.files.iter().any(|f| f.changed)
    }
}

fn failed(path: &Path, err: impl std::fmt::Display, info: Option<crate::ErrorInfo>) -> FileReport {
    failed_with_meta(path, err, info, None)
}

fn failed_with_meta(
    path: &Path,
    err: impl std::fmt::Display,
    info: Option<crate::ErrorInfo>,
    meta: Option<Meta>,
) -> FileReport {
    FileReport {
        path: path.display().to_string(),
        ok: false,
        changed: false,
        written: false,
        reverted: false,
        created: false,
        diff: String::new(),
        error: Some(err.to_string()),
        error_info: info,
        meta,
        dry_run: None,
        new_content: None,
        original: None,
    }
}

enum FileRequest<'a> {
    Edit(EditRequest<'a>),
    Fill(FillRequest<'a>),
    Gen(Box<GenRequest>),
}

#[cfg(test)]
fn build_file_request<'a>(
    job: &'a FileJob,
    original: &'a str,
    opts: &'a RunOptions,
) -> Result<FileRequest<'a>> {
    build_file_request_with_overrides(job, original, opts, opts.temperature, opts.max_tokens)
}

fn build_file_request_with_overrides<'a>(
    job: &'a FileJob,
    original: &'a str,
    opts: &'a RunOptions,
    temperature: Option<f32>,
    max_tokens: Option<u32>,
) -> Result<FileRequest<'a>> {
    match &job.task {
        FileTask::Edit {
            instruction,
            lines,
            regex,
            symbol,
            system,
            no_instructions,
            skip_safety_guards,
            patch,
        } => {
            let range = tasks::resolve_edit_range_for_path(
                Some(&job.path),
                original,
                lines.as_deref(),
                regex.as_deref(),
                symbol.as_deref(),
            )?;
            let instructions = (!*no_instructions)
                .then_some(opts.instructions.as_deref())
                .flatten();
            Ok(FileRequest::Edit(EditRequest {
                path: &job.path,
                original,
                instruction,
                range,
                context: &opts.context,
                instructions,
                system: system.as_deref(),
                temperature,
                max_tokens,
                skip_safety_guards: *skip_safety_guards || opts.skip_safety_guards,
                patch: *patch,
            }))
        }
        FileTask::Fill {
            marker,
            hint,
            system,
            no_instructions,
        } => {
            let instructions = (!*no_instructions)
                .then_some(opts.instructions.as_deref())
                .flatten();
            Ok(FileRequest::Fill(FillRequest {
                path: &job.path,
                original,
                marker: marker.as_deref().unwrap_or(tasks::DEFAULT_FILL_MARKER),
                hint: hint.as_deref(),
                context: &opts.context,
                instructions,
                system: system.as_deref(),
                temperature,
                max_tokens,
            }))
        }
        FileTask::Gen {
            prompt,
            code,
            schema,
            system,
            no_instructions,
        } => Ok(FileRequest::Gen(Box::new(GenRequest {
            prompt: prompt.clone(),
            system: system.clone(),
            instructions: (!*no_instructions)
                .then(|| opts.instructions.clone())
                .flatten(),
            context: Vec::new(),
            history: Vec::new(),
            // A fence or an introduction has no place in a source file.
            code_only: schema.is_none() && (*code || !tasks::may_contain_fences(&job.path, "")),
            schema: schema.clone(),
            max_tokens: max_tokens.or(Some(MAX_NEW_FILE_TOKENS)),
            temperature,
        }))),
    }
}

fn dry_run_one(
    client: &Client,
    request: &FileRequest<'_>,
    context: &[(&str, &str)],
) -> Result<DryRunPreview> {
    match request {
        FileRequest::Edit(req) => {
            let prepared = tasks::prepare_edit_with_context(req, context)?;
            let estimate = client.dry_run_charge(&prepared.messages, &prepared.opts)?;
            Ok(DryRunPreview {
                estimate,
                lines: prepared.range.map(|r| format!("{}:{}", r.start, r.end)),
                line: None,
                messages: prepared.messages,
            })
        }
        FileRequest::Fill(req) => {
            let prepared = tasks::prepare_fill_with_context(req, context)?;
            let mut total_estimate: Option<RequestEstimate> = None;
            let mut messages = Vec::new();
            let hole_lines: Vec<usize> = prepared.holes.iter().map(|h| h.line).collect();
            for hole in prepared.holes {
                let est = client.dry_run_charge(&hole.messages, &hole.opts)?;
                match &mut total_estimate {
                    None => total_estimate = Some(est),
                    Some(acc) => {
                        acc.prompt_tokens = acc.prompt_tokens.saturating_add(est.prompt_tokens);
                        acc.max_completion_tokens = acc
                            .max_completion_tokens
                            .saturating_add(est.max_completion_tokens);
                        acc.cost_usd = match (acc.cost_usd, est.cost_usd) {
                            (Some(a), Some(b)) => Some(a + b),
                            _ => None,
                        };
                    }
                }
                messages.extend(hole.messages);
            }
            let estimate = total_estimate.expect("prepare_fill returns at least one hole");
            let (lines, line) = if hole_lines.len() == 1 {
                (None, Some(hole_lines[0]))
            } else {
                (
                    Some(
                        hole_lines
                            .iter()
                            .map(usize::to_string)
                            .collect::<Vec<_>>()
                            .join(", "),
                    ),
                    None,
                )
            };
            Ok(DryRunPreview {
                estimate,
                lines,
                line,
                messages,
            })
        }
        FileRequest::Gen(req) => DryRunPreview::for_gen_with_context(client, req, context),
    }
}

async fn run_one(
    client: &Client,
    job: &FileJob,
    opts: &RunOptions,
    permits: &Arc<Semaphore>,
) -> FileReport {
    let context: Vec<(&str, &str)> = opts
        .context
        .iter()
        .map(|(p, b)| (p.as_str(), b.as_str()))
        .collect();
    run_one_with_context(
        client,
        job,
        &context,
        opts,
        opts.temperature,
        opts.max_tokens,
        permits,
    )
    .await
}

pub(crate) async fn run_one_with_context(
    client: &Client,
    job: &FileJob,
    context: &[(&str, &str)],
    opts: &RunOptions,
    temperature: Option<f32>,
    max_tokens: Option<u32>,
    permits: &Arc<Semaphore>,
) -> FileReport {
    let mut created = false;
    let original = match tokio::fs::read_to_string(&job.path).await {
        Ok(s) => s,
        Err(e)
            if e.kind() == std::io::ErrorKind::NotFound
                && matches!(job.task, FileTask::Gen { .. }) =>
        {
            created = true;
            String::new()
        }
        Err(e) => {
            return failed(
                &job.path,
                format!("{}: {e}", job.path.display()),
                Some(crate::ErrorInfo::io()),
            )
        }
    };
    let mut report = run_one_with_content_and_context(
        client,
        job,
        original,
        context,
        opts,
        temperature,
        max_tokens,
        permits,
    )
    .await;
    report.created = created && report.changed;
    report
}

async fn run_one_with_content(
    client: &Client,
    job: &FileJob,
    original: String,
    opts: &RunOptions,
    permits: &Arc<Semaphore>,
) -> FileReport {
    let context: Vec<(&str, &str)> = opts
        .context
        .iter()
        .map(|(p, b)| (p.as_str(), b.as_str()))
        .collect();
    run_one_with_content_and_context(
        client,
        job,
        original,
        &context,
        opts,
        opts.temperature,
        opts.max_tokens,
        permits,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn run_one_with_content_and_context(
    client: &Client,
    job: &FileJob,
    original: String,
    context: &[(&str, &str)],
    opts: &RunOptions,
    temperature: Option<f32>,
    max_tokens: Option<u32>,
    permits: &Arc<Semaphore>,
) -> FileReport {
    let request =
        match build_file_request_with_overrides(job, &original, opts, temperature, max_tokens) {
            Ok(req) => req,
            Err(e) => {
                return failed(
                    &job.path,
                    format!("{e:#}"),
                    Some(crate::ErrorInfo::from_anyhow(&e)),
                )
            }
        };
    if opts.dry_run {
        return match dry_run_one(client, &request, context) {
            Ok(preview) => FileReport {
                ok: true,
                error: None,
                error_info: None,
                dry_run: Some(preview),
                ..failed(&job.path, "", None)
            },
            Err(e) => failed(
                &job.path,
                format!("{e:#}"),
                Some(crate::ErrorInfo::from_anyhow(&e)),
            ),
        };
    }
    let result = match request {
        FileRequest::Edit(req) => {
            let _permit = permits.acquire().await.expect("semaphore open");
            tasks::edit_with_context(client, &req, context)
                .await
                .map(|o| (o.new_content, o.meta))
        }
        FileRequest::Fill(req) => tasks::fill_with_context(
            client,
            &req,
            context,
            opts.concurrency,
            Some(Arc::clone(permits)),
        )
        .await
        .map(|o| (o.new_content, o.meta)),
        FileRequest::Gen(req) => {
            let _permit = permits.acquire().await.expect("semaphore open");
            tasks::generate_file_with_context(client, &req, context)
                .await
                .map(|o| (o.new_content, o.meta))
        }
    };
    match result {
        Err(e) => failed_with_meta(
            &job.path,
            format!("{e:#}"),
            Some(crate::ErrorInfo::from_anyhow(&e)),
            tasks::error_meta(&e).cloned(),
        ),
        Ok((new_content, meta)) => {
            let display = job.path.display().to_string();
            let changed = new_content != original;
            FileReport {
                diff: if changed {
                    tasks::unified_diff(&display, &original, &new_content)
                } else {
                    String::new()
                },
                path: display,
                ok: true,
                changed,
                written: false,
                reverted: false,
                created: false,
                error: None,
                error_info: None,
                meta: Some(meta),
                dry_run: None,
                new_content: Some(new_content),
                original: Some(original),
            }
        }
    }
}

struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn path(&self) -> &Path {
        self.path.as_deref().expect("temp file guard still armed")
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = std::fs::remove_file(&path);
        }
    }
}

async fn create_unique_temp(
    dir: &Path,
    name: &str,
    private: bool,
) -> Result<(PathBuf, tokio::fs::File)> {
    let pid = std::process::id();
    for _ in 0..64 {
        let suffix: u64 = rand::random();
        let tmp = dir.join(format!(".{name}.mercury-tmp.{pid}.{suffix:016x}"));
        let mut opts = tokio::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        if private {
            opts.mode(0o600);
        }
        #[cfg(not(unix))]
        let _ = private;
        match opts.open(&tmp).await {
            Ok(file) => return Ok((tmp, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(e).with_context(|| format!("creating temp file in {}", dir.display()));
            }
        }
    }
    bail!(
        "failed to allocate unique temporary filename in {}",
        dir.display()
    )
}

/// Validate that `path` can be used as a file write target without modifying
/// the filesystem. Rejects empty paths, paths without a file name, existing
/// directory targets (including symlinks to directories), and paths whose
/// nearest existing ancestor is not a directory.
pub fn validate_output_path(path: &Path) -> Result<()> {
    if path.as_os_str().is_empty() {
        return Err(UsageError::new("output path is empty").into());
    }
    let raw = path.as_os_str().as_encoded_bytes();
    if raw.ends_with(b"/") || (cfg!(windows) && raw.ends_with(b"\\")) {
        return Err(
            UsageError::new(format!("{}: output path is a directory", path.display())).into(),
        );
    }
    if path.file_name().is_none() {
        return Err(
            UsageError::new(format!("{}: output path has no file name", path.display())).into(),
        );
    }
    match std::fs::metadata(path) {
        Ok(meta) => {
            if meta.is_dir() {
                return Err(UsageError::new(format!(
                    "{}: output path is a directory",
                    path.display()
                ))
                .into());
            }
            return Ok(());
        }
        Err(e)
            if matches!(
                e.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
            ) => {}
        Err(e) => {
            return Err(e).with_context(|| format!("inspecting output path {}", path.display()));
        }
    }
    for ancestor in path.ancestors().skip(1) {
        if ancestor.as_os_str().is_empty() {
            break;
        }
        match std::fs::metadata(ancestor) {
            Ok(meta) => {
                if !meta.is_dir() {
                    return Err(UsageError::new(format!(
                        "{}: parent path {} is not a directory",
                        path.display(),
                        ancestor.display()
                    ))
                    .into());
                }
                return Ok(());
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if std::fs::symlink_metadata(ancestor).is_ok() {
                    return Err(UsageError::new(format!(
                        "{}: parent path {} is not a directory",
                        path.display(),
                        ancestor.display()
                    ))
                    .into());
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotADirectory => continue,
            Err(e) => {
                return Err(e).with_context(|| {
                    format!(
                        "inspecting parent path {} for {}",
                        ancestor.display(),
                        path.display()
                    )
                });
            }
        }
    }
    Ok(())
}

/// Write atomically: resolve symlinks, create missing parent directories,
/// write to a unique exclusive temp file in the resolved target directory,
/// sync, preserve permissions, then rename.
pub async fn write_atomic(path: &Path, content: &str) -> Result<()> {
    write_atomic_inner(path, content, false, true).await
}

/// Like [`write_atomic`], but on Unix enforces mode `0o600` (both when creating
/// new files and when replacing existing files) before writing any bytes so
/// secret-bearing configs are never world-readable.
pub async fn write_atomic_private(path: &Path, content: &str) -> Result<()> {
    write_atomic_inner(path, content, true, true).await
}

/// Like [`write_atomic_private`], but assumes the parent directory already
/// exists instead of calling `create_dir_all` with default permissions.
/// Callers that enforce `0o700` directory permissions can handle `NotFound`
/// explicitly to recreate the parent directory privately.
pub async fn write_atomic_private_in_existing_dir(path: &Path, content: &str) -> Result<()> {
    write_atomic_inner(path, content, true, false).await
}

async fn write_atomic_inner(
    path: &Path,
    content: &str,
    private: bool,
    create_parent: bool,
) -> Result<()> {
    let target = match tokio::fs::canonicalize(path).await {
        Ok(resolved) => resolved,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => path.to_path_buf(),
        Err(e) => return Err(e).with_context(|| format!("resolving {}", path.display())),
    };
    if let Ok(meta) = tokio::fs::metadata(&target).await {
        if meta.is_dir() {
            bail!("{}: target is a directory", target.display());
        }
    }
    let dir = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = target
        .file_name()
        .context("path has no file name")?
        .to_string_lossy();

    if create_parent {
        tokio::fs::create_dir_all(dir)
            .await
            .with_context(|| format!("creating parent directory {}", dir.display()))?;
    }

    let (tmp_path, file) = create_unique_temp(dir, &name, private).await?;
    let mut guard = TempFileGuard::new(tmp_path);

    let write_result = async {
        let mut file = file;
        file.write_all(content.as_bytes()).await?;
        file.flush().await?;
        file.sync_all().await?;
        Ok::<(), std::io::Error>(())
    }
    .await;
    write_result.with_context(|| format!("writing temp file for {}", target.display()))?;

    if !private {
        if let Ok(meta) = tokio::fs::metadata(&target).await {
            if meta.is_file() {
                tokio::fs::set_permissions(guard.path(), meta.permissions())
                    .await
                    .with_context(|| {
                        format!("setting permissions on temp file for {}", target.display())
                    })?;
            }
        }
    }

    tokio::fs::rename(guard.path(), &target)
        .await
        .with_context(|| format!("writing {}", target.display()))?;
    guard.disarm();
    Ok(())
}

#[cfg(unix)]
const VERIFY_TERM_GRACE: Duration = Duration::from_secs(2);

#[cfg(unix)]
fn valid_pgid(pid: Option<u32>) -> Option<libc::pid_t> {
    let pid = pid?;
    if pid == 0 {
        return None;
    }
    let pgid = libc::pid_t::try_from(pid).ok()?;
    if pgid <= 0 {
        return None;
    }
    Some(pgid)
}

#[cfg(unix)]
fn send_signal_to_group(pgid: libc::pid_t, sig: libc::c_int) -> std::io::Result<()> {
    // SAFETY: `pgid` is validated to be > 0 and refers to the dedicated
    // process group created for the verify child via `process_group(0)`.
    let rc = unsafe { libc::killpg(pgid, sig) };
    if rc == 0 {
        Ok(())
    } else {
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ESRCH) {
            Ok(())
        } else {
            Err(err)
        }
    }
}

#[cfg(unix)]
fn process_group_alive(pgid: libc::pid_t) -> bool {
    // SAFETY: `pgid` is validated to be > 0; signal 0 only checks existence.
    let rc = unsafe { libc::killpg(pgid, 0) };
    if rc == 0 {
        true
    } else {
        std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
    }
}

#[cfg(unix)]
async fn terminate_process_group(child: &mut Child) {
    let Some(pgid) = valid_pgid(child.id()) else {
        let _ = child.kill().await;
        let _ = child.wait().await;
        return;
    };

    let _ = send_signal_to_group(pgid, libc::SIGTERM);

    let deadline = tokio::time::Instant::now() + VERIFY_TERM_GRACE;
    let mut child_reaped = tokio::time::timeout_at(deadline, child.wait())
        .await
        .is_ok();

    if child_reaped {
        while process_group_alive(pgid) && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }

    if !child_reaped || process_group_alive(pgid) {
        let _ = send_signal_to_group(pgid, libc::SIGKILL);
        if !child_reaped {
            let _ = child.wait().await;
            child_reaped = true;
        }
        let kill_deadline = tokio::time::Instant::now() + Duration::from_millis(500);
        while process_group_alive(pgid) && tokio::time::Instant::now() < kill_deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    if !child_reaped {
        let _ = child.wait().await;
    }
}

#[cfg(windows)]
async fn terminate_process_group(child: &mut Child) {
    if let Some(pid) = child.id() {
        if pid > 0 {
            let _ = Command::new("taskkill")
                .args(["/PID", &pid.to_string(), "/T", "/F"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await;
        }
    }
    let _ = child.kill().await;
    let _ = child.wait().await;
}

const VERIFY_TAIL_LINES: usize = 40;
const MAX_VERIFY_LINE_BYTES: usize = 8 * 1024;
const VERIFY_DRAIN_GRACE: Duration = Duration::from_millis(250);

fn merge_tail_lines(
    mut stdout_lines: VecDeque<String>,
    stderr_lines: VecDeque<String>,
    max_lines: usize,
) -> String {
    if max_lines == 0 {
        return String::new();
    }
    while stdout_lines.len() > max_lines {
        stdout_lines.pop_front();
    }
    for line in stderr_lines {
        if stdout_lines.len() == max_lines {
            stdout_lines.pop_front();
        }
        stdout_lines.push_back(line);
    }
    stdout_lines.make_contiguous().join("\n")
}

async fn drain_tail_task(
    mut task: tokio::task::JoinHandle<VecDeque<String>>,
    deadline: tokio::time::Instant,
) -> VecDeque<String> {
    match tokio::time::timeout_at(deadline, &mut task).await {
        Ok(Ok(lines)) => lines,
        Ok(Err(_)) => VecDeque::new(),
        Err(_) => {
            task.abort();
            VecDeque::new()
        }
    }
}

fn push_tail_line(lines: &mut VecDeque<String>, raw: &[u8], max_lines: usize) {
    if max_lines == 0 {
        return;
    }
    if lines.len() == max_lines {
        lines.pop_front();
    }
    lines.push_back(String::from_utf8_lossy(raw).into_owned());
}

async fn read_tail_lines<R: AsyncRead + Unpin>(
    reader: R,
    max_lines: usize,
    max_line_bytes: usize,
) -> std::io::Result<VecDeque<String>> {
    let mut reader = BufReader::new(reader);
    let mut lines = VecDeque::with_capacity(max_lines);
    let mut current = Vec::new();
    let mut has_data = false;
    let mut truncated = false;

    loop {
        let buf = reader.fill_buf().await?;
        if buf.is_empty() {
            break;
        }
        if let Some(nl_pos) = buf.iter().position(|&b| b == b'\n') {
            let chunk = &buf[..nl_pos];
            if !truncated {
                let remaining = max_line_bytes.saturating_sub(current.len());
                let take = chunk.len().min(remaining);
                current.extend_from_slice(&chunk[..take]);
                if chunk.len() > remaining {
                    truncated = true;
                }
            }
            if !truncated && current.last() == Some(&b'\r') {
                current.pop();
            }
            push_tail_line(&mut lines, &current, max_lines);
            current.clear();
            has_data = false;
            truncated = false;
            reader.consume(nl_pos + 1);
        } else {
            if !truncated {
                let remaining = max_line_bytes.saturating_sub(current.len());
                let take = buf.len().min(remaining);
                current.extend_from_slice(&buf[..take]);
                if buf.len() > remaining {
                    truncated = true;
                }
            }
            has_data = true;
            let len = buf.len();
            reader.consume(len);
        }
    }

    if has_data {
        push_tail_line(&mut lines, &current, max_lines);
    }

    Ok(lines)
}

pub async fn run_verify(command: &str, timeout: Duration) -> VerifyReport {
    run_verify_with_shutdown(command, timeout, None).await
}

pub async fn run_verify_with_shutdown(
    command: &str,
    timeout: Duration,
    mut shutdown: Option<ShutdownRx>,
) -> VerifyReport {
    let started = Instant::now();
    if let Some(sig) = shutdown_signal(shutdown.as_ref()) {
        return VerifyReport {
            command: command.into(),
            passed: false,
            exit_code: None,
            duration_ms: 0,
            output_tail: format!("interrupted by {}", signal_label(sig)),
            revert_errors: Vec::new(),
            retries_used: None,
            stop_reason: None,
            repair_errors: Vec::new(),
            kept_passing: None,
        };
    }
    #[cfg(windows)]
    let mut cmd = {
        // `arg` would escape inner quotes as `\"`, which cmd.exe doesn't understand,
        // so any verify command with a quoted path broke. Pass the line verbatim:
        // `/S /C "<command>"` strips exactly the outer quotes we add.
        let mut c = Command::new("cmd");
        c.arg("/S").arg("/C").raw_arg(format!("\"{command}\""));
        c
    };
    #[cfg(not(windows))]
    let mut cmd = {
        let mut c = Command::new("sh");
        c.arg("-c").arg(command);
        c
    };
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.as_std_mut().process_group(0);
    }

    let mut child = match cmd.spawn() {
        Err(e) => {
            return VerifyReport {
                command: command.into(),
                passed: false,
                exit_code: None,
                duration_ms: 0,
                output_tail: format!("failed to start: {e}"),
                revert_errors: Vec::new(),
                retries_used: None,
                stop_reason: None,
                repair_errors: Vec::new(),
                kept_passing: None,
            }
        }
        Ok(child) => child,
    };

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    // Stream both pipes into bounded ring buffers so a chatty build cannot
    // balloon memory; only the tail is ever reported.
    let stdout_task = tokio::spawn(async move {
        match stdout {
            Some(out) => read_tail_lines(out, VERIFY_TAIL_LINES, MAX_VERIFY_LINE_BYTES)
                .await
                .unwrap_or_default(),
            None => VecDeque::new(),
        }
    });
    let stderr_task = tokio::spawn(async move {
        match stderr {
            Some(err) => read_tail_lines(err, VERIFY_TAIL_LINES, MAX_VERIFY_LINE_BYTES)
                .await
                .unwrap_or_default(),
            None => VecDeque::new(),
        }
    });

    enum WaitOutcome {
        TimedOut,
        Shutdown(u8),
        Finished(std::io::Result<std::process::ExitStatus>),
    }

    let outcome = tokio::select! {
        biased;
        sig = wait_for_shutdown(&mut shutdown) => WaitOutcome::Shutdown(sig),
        res = tokio::time::timeout(timeout, child.wait()) => match res {
            Ok(status) => WaitOutcome::Finished(status),
            Err(_) => WaitOutcome::TimedOut,
        },
    };

    match outcome {
        WaitOutcome::TimedOut => {
            terminate_process_group(&mut child).await;
            let drain_deadline = tokio::time::Instant::now() + VERIFY_DRAIN_GRACE;
            let (stdout_lines, stderr_lines) = tokio::join!(
                drain_tail_task(stdout_task, drain_deadline),
                drain_tail_task(stderr_task, drain_deadline),
            );
            let tail = merge_tail_lines(stdout_lines, stderr_lines, VERIFY_TAIL_LINES);
            let timeout_msg = format!("timed out after {}s", timeout.as_secs());
            let output_tail = if tail.is_empty() {
                timeout_msg
            } else {
                format!("{timeout_msg}\n{tail}")
            };
            VerifyReport {
                command: command.into(),
                passed: false,
                exit_code: None,
                duration_ms: started.elapsed().as_millis() as u64,
                output_tail,
                revert_errors: Vec::new(),
                retries_used: None,
                stop_reason: None,
                repair_errors: Vec::new(),
                kept_passing: None,
            }
        }
        WaitOutcome::Shutdown(sig) => {
            terminate_process_group(&mut child).await;
            stdout_task.abort();
            stderr_task.abort();
            VerifyReport {
                command: command.into(),
                passed: false,
                exit_code: None,
                duration_ms: started.elapsed().as_millis() as u64,
                output_tail: format!("interrupted by {}", signal_label(sig)),
                revert_errors: Vec::new(),
                retries_used: None,
                stop_reason: None,
                repair_errors: Vec::new(),
                kept_passing: None,
            }
        }
        WaitOutcome::Finished(Err(e)) => {
            stdout_task.abort();
            stderr_task.abort();
            VerifyReport {
                command: command.into(),
                passed: false,
                exit_code: None,
                duration_ms: started.elapsed().as_millis() as u64,
                output_tail: e.to_string(),
                revert_errors: Vec::new(),
                retries_used: None,
                stop_reason: None,
                repair_errors: Vec::new(),
                kept_passing: None,
            }
        }
        WaitOutcome::Finished(Ok(status)) => {
            let stdout_lines = stdout_task.await.unwrap_or_default();
            let stderr_lines = stderr_task.await.unwrap_or_default();
            let duration_ms = started.elapsed().as_millis() as u64;
            let tail = merge_tail_lines(stdout_lines, stderr_lines, VERIFY_TAIL_LINES);
            VerifyReport {
                command: command.into(),
                passed: status.success(),
                exit_code: status.code(),
                duration_ms,
                output_tail: tail,
                revert_errors: Vec::new(),
                retries_used: None,
                stop_reason: None,
                repair_errors: Vec::new(),
                kept_passing: None,
            }
        }
    }
}

/// Incremental progress update emitted as each concurrent job resolves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgressEvent {
    pub completed: usize,
    pub total: usize,
    pub failed: usize,
    pub label: String,
}

/// Poll futures with `buffer_unordered` up to `concurrency.max(1)` in-flight
/// slots and restore results to their exact input order before returning.
/// Unlike `buffered`, a slow early job doesn't stop later slots from refilling.
pub async fn run_unordered_in_order<I, T, Fut, F>(items: I, concurrency: usize, f: F) -> Vec<T>
where
    I: IntoIterator,
    F: FnMut(I::Item) -> Fut,
    Fut: std::future::Future<Output = T>,
{
    run_unordered_in_order_with_progress(items, concurrency, None, f, None::<fn(usize, &T)>).await
}

/// Like [`run_unordered_in_order`], invoking `on_complete(index, &value)` as
/// each future resolves in completion order before restoring input order.
/// When `shutdown` fires, queued items are not dispatched and in-flight
/// futures are dropped immediately.
pub(crate) async fn run_unordered_in_order_with_progress<I, T, Fut, F, P>(
    items: I,
    concurrency: usize,
    mut shutdown: Option<ShutdownRx>,
    mut f: F,
    mut on_complete: Option<P>,
) -> Vec<T>
where
    I: IntoIterator,
    F: FnMut(I::Item) -> Fut,
    Fut: std::future::Future<Output = T>,
    P: FnMut(usize, &T),
{
    let mut s = stream::iter(items.into_iter().enumerate())
        .map(move |(idx, item)| {
            let fut = f(item);
            async move { (idx, fut.await) }
        })
        .buffer_unordered(concurrency.max(1));
    let mut indexed: Vec<(usize, T)> = Vec::new();
    loop {
        let next = tokio::select! {
            biased;
            _ = wait_for_shutdown(&mut shutdown) => break,
            item = s.next() => item,
        };
        let Some((idx, value)) = next else {
            break;
        };
        if let Some(cb) = on_complete.as_mut() {
            cb(idx, &value);
        }
        indexed.push((idx, value));
    }
    drop(s);
    indexed.sort_unstable_by_key(|(idx, _)| *idx);
    indexed.into_iter().map(|(_, value)| value).collect()
}

/// Like [`run_unordered_in_order`], but checks `stop` before dispatching each
/// newly pulled item. Once `stop` is `true`, already in-flight futures run to
/// completion while unstarted items are converted synchronously with `on_skip`.
#[cfg(test)]
pub(crate) async fn run_unordered_in_order_with_stop<I, T, Fut, F, S>(
    items: I,
    concurrency: usize,
    stop: &AtomicBool,
    f: F,
    on_skip: S,
) -> Vec<T>
where
    I: IntoIterator,
    F: FnMut(I::Item) -> Fut,
    Fut: std::future::Future<Output = T>,
    S: FnMut(I::Item) -> T,
{
    run_unordered_in_order_with_stop_and_progress(
        items,
        concurrency,
        stop,
        None,
        f,
        on_skip,
        None::<fn(usize, &T)>,
    )
    .await
}

/// Like [`run_unordered_in_order_with_stop`], invoking `on_complete(index, &value)`
/// as each item resolves in completion order, including skipped items.
/// When `shutdown` fires, queued items are not dispatched and in-flight
/// futures are dropped immediately.
pub(crate) async fn run_unordered_in_order_with_stop_and_progress<I, T, Fut, F, S, P>(
    items: I,
    concurrency: usize,
    stop: &AtomicBool,
    shutdown: Option<ShutdownRx>,
    mut f: F,
    mut on_skip: S,
    on_complete: Option<P>,
) -> Vec<T>
where
    I: IntoIterator,
    F: FnMut(I::Item) -> Fut,
    Fut: std::future::Future<Output = T>,
    S: FnMut(I::Item) -> T,
    P: FnMut(usize, &T),
{
    run_unordered_in_order_with_progress(
        items,
        concurrency,
        shutdown,
        move |item| {
            if stop.load(Ordering::Acquire) {
                Either::Left(std::future::ready(on_skip(item)))
            } else {
                Either::Right(f(item))
            }
        },
        on_complete,
    )
    .await
}

/// Write multiple `(path, content)` pairs atomically with bounded concurrency,
/// returning results in exact input order.
pub(crate) async fn write_atomic_many(
    items: &[(&Path, &str)],
    concurrency: usize,
) -> Vec<Result<()>> {
    write_atomic_many_with(items, concurrency, write_atomic).await
}

async fn write_atomic_many_with<'a, F, Fut>(
    items: &[(&'a Path, &'a str)],
    concurrency: usize,
    mut writer: F,
) -> Vec<Result<()>>
where
    F: FnMut(&'a Path, &'a str) -> Fut,
    Fut: std::future::Future<Output = Result<()>>,
{
    run_unordered_in_order(0..items.len(), concurrency, |i| {
        writer(items[i].0, items[i].1)
    })
    .await
}

struct VerifyRollbackOutcome {
    report: VerifyReport,
    reverted: HashSet<PathBuf>,
    failed: HashMap<PathBuf, String>,
}

async fn rollback_written_files(
    written: &[(&Path, OnDisk<'_>)],
    concurrency: usize,
    report: &mut VerifyReport,
) -> (HashSet<PathBuf>, HashMap<PathBuf, String>) {
    let mut reverted = HashSet::new();
    let mut failed = HashMap::new();
    let results = put_all_on_disk(written, concurrency).await;
    for ((path, _), res) in written.iter().zip(results) {
        match res {
            Ok(()) => {
                reverted.insert(path.to_path_buf());
            }
            Err(e) => {
                let err = format!("{e:#}");
                report.revert_errors.push(RevertError {
                    path: path.display().to_string(),
                    error: err.clone(),
                });
                failed.insert(path.to_path_buf(), err);
            }
        }
    }
    (reverted, failed)
}

fn apply_rollback_outcome<'a>(
    entries: impl IntoIterator<Item = (&'a Path, &'a mut FileReport)>,
    reverted: &HashSet<PathBuf>,
    failed: &HashMap<PathBuf, String>,
) {
    for (path, report) in entries {
        if report.written {
            if reverted.contains(path) {
                report.written = false;
                report.reverted = true;
            } else if let Some(err) = failed.get(path) {
                report.ok = false;
                report.error = Some(format!("rollback failed: {err}"));
                report.error_info = Some(crate::ErrorInfo::io());
            }
        }
    }
}

/// Run post-write verification when `opts.write` and `opts.verify` are enabled
/// and at least one file was written. On verification failure, restore every
/// written file atomically (bounded by `opts.concurrency`), record any failed
/// restores on `report.revert_errors`, and return the outcome.
async fn verify_and_rollback(
    opts: &RunOptions,
    written: &[(&Path, OnDisk<'_>)],
) -> Option<VerifyRollbackOutcome> {
    if !opts.write || written.is_empty() {
        return None;
    }
    let cmd = opts.verify.as_deref()?;
    let mut report =
        run_verify_with_shutdown(cmd, opts.verify_timeout, opts.shutdown.clone()).await;
    let (reverted, failed) = if !report.passed {
        rollback_written_files(written, opts.concurrency, &mut report).await
    } else {
        (HashSet::new(), HashMap::new())
    };
    Some(VerifyRollbackOutcome {
        report,
        reverted,
        failed,
    })
}

async fn commit_initial_staged_writes<F>(
    entries: &mut [(&Path, &mut FileReport)],
    opts: &RunOptions,
    selected: Option<&[bool]>,
    writer: F,
) -> Option<Vec<usize>>
where
    F: for<'a> FnMut(&'a Path, &'a str) -> BoxFuture<'a, Result<()>>,
{
    let to_write: Vec<usize> = entries
        .iter()
        .enumerate()
        .filter(|(i, (_, report))| {
            report.ok
                && report.changed
                && selected.is_none_or(|mask| mask.get(*i).copied().unwrap_or(false))
        })
        .map(|(i, _)| i)
        .collect();
    if let Some(sig) = shutdown_signal(opts.shutdown.as_ref()) {
        let msg = format!("interrupted by {}", signal_label(sig));
        for i in to_write {
            let (_, report) = &mut entries[i];
            report.ok = false;
            report.error = Some(msg.clone());
        }
        return None;
    }
    let write_results = {
        let items: Vec<(&Path, &str)> = to_write
            .iter()
            .map(|&i| {
                let (path, report) = &entries[i];
                (*path, report.new_content.as_deref().unwrap_or_default())
            })
            .collect();
        write_atomic_many_with(&items, opts.concurrency, writer).await
    };
    for (i, res) in to_write.into_iter().zip(write_results) {
        let (_, report) = &mut entries[i];
        match res {
            Ok(()) => report.written = true,
            Err(e) => {
                report.ok = false;
                report.error = Some(format!("{e:#}"));
                report.error_info = Some(crate::ErrorInfo::from_anyhow(&e));
            }
        }
    }

    let mut seen_paths: HashSet<&Path> = HashSet::new();
    let touched: Vec<usize> = entries
        .iter()
        .enumerate()
        .filter_map(|(i, (path, report))| {
            if !report.written || report.before().is_none() {
                return None;
            }
            if seen_paths.insert(*path) {
                Some(i)
            } else {
                None
            }
        })
        .collect();
    Some(touched)
}

#[cfg(test)]
async fn commit_staged_writes(
    entries: &mut [(&Path, &mut FileReport)],
    opts: &RunOptions,
) -> PostWriteOutcome {
    commit_staged_writes_with(entries, opts, None, |path, content| {
        Box::pin(write_atomic(path, content))
    })
    .await
}

async fn save_undo_snapshot_entries(
    command: &str,
    snapshot_entries: Vec<crate::undo::UndoFileEntry>,
) -> bool {
    if snapshot_entries.is_empty() {
        return false;
    }
    if let (Some(undo_dir), Ok(cwd)) = (crate::config::default_undo_dir(), std::env::current_dir())
    {
        let workspace_root = crate::undo::resolve_workspace_root(&cwd);
        match crate::undo::save_snapshot(&undo_dir, &workspace_root, command, snapshot_entries)
            .await
        {
            Ok(_) => return true,
            Err(err) => {
                eprintln!("mercury: warning: failed to save undo snapshot: {err:#}");
            }
        }
    }
    false
}

/// Record a single-file undo snapshot (e.g. for `mercury gen --output`).
pub async fn save_single_file_undo_snapshot(
    command: &str,
    path: &Path,
    original: Option<String>,
    new_content: &str,
) -> bool {
    let entry = crate::undo::UndoFileEntry {
        path: normalize_target_path(path),
        original,
        post_write_hash: crate::undo::content_hash(new_content.as_bytes()),
    };
    save_undo_snapshot_entries(command, vec![entry]).await
}

async fn save_undo_snapshot_if_enabled<'a>(
    entries: impl IntoIterator<Item = (&'a Path, &'a FileReport)>,
    opts: &RunOptions,
    verify_report: Option<&VerifyReport>,
) -> bool {
    let Some(command) = opts.undo_command.as_deref() else {
        return false;
    };
    let verify_passed = verify_report.is_none_or(|v| v.passed);
    if !verify_passed {
        return false;
    }
    let mut seen_paths: HashSet<PathBuf> = HashSet::new();
    let mut snapshot_entries: Vec<crate::undo::UndoFileEntry> = Vec::new();
    for (path, report) in entries {
        if !report.written {
            continue;
        }
        let Some(before) = report.before() else {
            continue;
        };
        let canonical = normalize_target_path(path);
        if !seen_paths.insert(canonical.clone()) {
            continue;
        }
        let new_content = report.new_content.as_deref().unwrap_or_default();
        snapshot_entries.push(crate::undo::UndoFileEntry {
            path: canonical,
            original: before.map(str::to_string),
            post_write_hash: crate::undo::content_hash(new_content.as_bytes()),
        });
    }
    save_undo_snapshot_entries(command, snapshot_entries).await
}

async fn auto_commit_if_enabled(
    entries: &[(&Path, &FileReport)],
    opts: &RunOptions,
    verify_report: Option<&VerifyReport>,
) -> Result<Option<crate::undo::CommitReport>> {
    if !opts.auto_commit
        || !opts.write
        || opts.dry_run
        || shutdown_signal(opts.shutdown.as_ref()).is_some()
    {
        return Ok(None);
    }
    if verify_report.is_some_and(|v| !v.passed) {
        return Ok(None);
    }
    if entries.iter().any(|(_, r)| !r.ok) {
        return Ok(None);
    }
    let mut seen_paths: HashSet<PathBuf> = HashSet::new();
    let mut written_paths: Vec<PathBuf> = Vec::new();
    for (path, report) in entries {
        if !report.written {
            continue;
        }
        let canonical = normalize_target_path(path);
        if seen_paths.insert(canonical) {
            written_paths.push(path.to_path_buf());
        }
    }
    if written_paths.is_empty() {
        return Ok(None);
    }
    let message = match opts.commit_message.as_deref() {
        Some(msg) => msg.to_string(),
        None => {
            let command = opts.commit_command.as_deref().unwrap_or("edit");
            crate::undo::build_commit_message(
                command,
                opts.commit_detail.as_deref(),
                written_paths.len(),
            )
        }
    };
    let report = crate::undo::auto_commit_files(&written_paths, &message).await?;
    Ok(Some(report))
}

/// Target file and task metadata needed to re-run a repair pass after a failed `--verify`.
pub(crate) struct RepairTarget<'a> {
    pub path: &'a Path,
    pub report: &'a mut FileReport,
    pub task: &'a FileTask,
    pub client: &'a Client,
    pub opts: &'a RunOptions,
    pub context: Vec<(&'a str, &'a str)>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
}

fn build_repair_instruction(task: &FileTask, verify: &VerifyReport) -> String {
    let original_goal = match task {
        FileTask::Edit { instruction, .. } => format!("Original instruction:\n{instruction}"),
        FileTask::Fill { hint, .. } => {
            match hint.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                Some(h) => format!("Original fill goal:\n{h}"),
                None => "Original task: fill in the missing code hole.".to_string(),
            }
        }
        FileTask::Gen { prompt, .. } => format!("The file was written for this request:\n{prompt}"),
    };
    let status = match verify.exit_code {
        Some(code) => format!("exit code {code}"),
        None => "failed".to_string(),
    };
    let tail = verify.output_tail.trim();
    if tail.is_empty() {
        format!(
            "The previous edit failed verification command `{}` ({status}).\n\n\
             {original_goal}\n\n\
             Fix the file so the verification command passes while preserving the original goal and untouched code.",
            verify.command
        )
    } else {
        let fence = tasks::fence_around([tail]);
        format!(
            "The previous edit failed verification command `{}` ({status}).\n\n\
             Verification output:\n{fence}\n{tail}\n{fence}\n\n\
             {original_goal}\n\n\
             Fix the error above so the verification command passes while preserving the original goal and untouched code.",
            verify.command
        )
    }
}

fn merge_meta(existing: &mut Option<Meta>, next: Meta) {
    match existing {
        Some(acc) => {
            acc.usage.add(&next.usage);
            acc.latency_ms = acc.latency_ms.saturating_add(next.latency_ms);
            acc.provider = next.provider;
            acc.model = next.model;
            acc.diffusion = next.diffusion;
            for p in next.fell_back_from {
                if !acc.fell_back_from.contains(&p) {
                    acc.fell_back_from.push(p);
                }
            }
            acc.tokens_per_sec = if acc.usage.completion_tokens > 0 && acc.latency_ms > 0 {
                let tps = acc.usage.completion_tokens as f64 / (acc.latency_ms as f64 / 1000.0);
                Some((tps * 10.0).round() / 10.0)
            } else {
                None
            };
        }
        None => *existing = Some(next),
    }
}

/// Write only the selected staged file changes atomically, run post-write
/// verification (with bounded repair retries when `opts.verify_retries > 0`,
/// prompting via `confirm_repair` before applying each repair diff), roll back
/// every written file on verification failure, and update each `FileReport`.
pub async fn commit_selected_jobs_with_retries<C>(
    client: &Client,
    jobs: &[FileJob],
    files: &mut [FileReport],
    selected: &[bool],
    opts: &RunOptions,
    total_usage: &mut Usage,
    confirm_repair: C,
) -> PostWriteOutcome
where
    C: for<'r> FnMut(&'r [(&'r Path, &'r FileReport)]) -> BoxFuture<'r, Vec<bool>>,
{
    let mut commit_opts = opts.clone();
    commit_opts.write = true;
    let sem = Arc::new(Semaphore::new(commit_opts.concurrency.max(1)));
    let needs_repair_context =
        !commit_opts.dry_run && commit_opts.verify.is_some() && commit_opts.verify_retries > 0;
    let opts_context: Vec<(&str, &str)> = if needs_repair_context {
        commit_opts
            .context
            .iter()
            .map(|(p, b)| (p.as_str(), b.as_str()))
            .collect()
    } else {
        Vec::new()
    };
    let mut targets: Vec<RepairTarget<'_>> = jobs
        .iter()
        .zip(files.iter_mut())
        .map(|(job, report)| RepairTarget {
            path: job.path.as_path(),
            report,
            task: &job.task,
            client,
            opts: &commit_opts,
            context: opts_context.clone(),
            temperature: commit_opts.temperature,
            max_tokens: commit_opts.max_tokens,
        })
        .collect();
    commit_and_verify_with_retries(
        &mut targets,
        &commit_opts,
        &sem,
        Some(total_usage),
        Some(selected),
        Some(confirm_repair),
        |path, content| Box::pin(write_atomic(path, content)),
    )
    .await
}

/// Write staged file changes atomically, run post-write verification, and when
/// `opts.verify_retries > 0`, perform bounded model repair attempts before
/// final rollback or undo snapshot saving.
pub(crate) async fn commit_and_verify_with_retries<F, C>(
    targets: &mut [RepairTarget<'_>],
    opts: &RunOptions,
    permits: &Arc<Semaphore>,
    mut total_usage: Option<&mut Usage>,
    selected: Option<&[bool]>,
    mut confirm_repair: Option<C>,
    mut writer: F,
) -> PostWriteOutcome
where
    F: for<'a> FnMut(&'a Path, &'a str) -> BoxFuture<'a, Result<()>>,
    C: for<'r> FnMut(&'r [(&'r Path, &'r FileReport)]) -> BoxFuture<'r, Vec<bool>>,
{
    if !opts.write || opts.dry_run {
        return PostWriteOutcome::default();
    }
    let _gate = match &opts.commit_gate {
        Some(gate) => Some(gate.enter().await),
        None => None,
    };
    for t in targets.iter_mut() {
        refuse_stale_write(t.path, t.report).await;
    }

    if (opts.verify_retries == 0 && !opts.keep_passing) || opts.verify.is_none() {
        let mut entries: Vec<(&Path, &mut FileReport)> = targets
            .iter_mut()
            .map(|t| (t.path, &mut *t.report))
            .collect();
        return commit_staged_writes_with(&mut entries, opts, selected, writer).await;
    }

    let Some(cmd) = opts.verify.as_deref() else {
        return PostWriteOutcome::default();
    };

    let touched = {
        let mut entries: Vec<(&Path, &mut FileReport)> = targets
            .iter_mut()
            .map(|t| (t.path, &mut *t.report))
            .collect();
        match commit_initial_staged_writes(&mut entries, opts, selected, &mut writer).await {
            Some(touched) if !touched.is_empty() => touched,
            _ => return PostWriteOutcome::default(),
        }
    };

    let mut verify_report =
        run_verify_with_shutdown(cmd, opts.verify_timeout, opts.shutdown.clone()).await;
    let mut retries_used: u32 = 0;
    let mut stop_reason: Option<String> = None;
    let mut repair_errors: Vec<RepairError> = Vec::new();

    for _attempt in 1..=opts.verify_retries {
        if verify_report.passed {
            break;
        }
        if let Some(sig) = shutdown_signal(opts.shutdown.as_ref()) {
            repair_errors.push(RepairError {
                path: None,
                error: format!("interrupted by {}", signal_label(sig)),
            });
            stop_reason = Some("interrupted".to_string());
            break;
        }
        let mut budget_err = None;
        for &idx in &touched {
            if let Err(e) = targets[idx].client.ledger.check() {
                budget_err = Some(format!("{e:#}"));
                break;
            }
        }
        if let Some(err) = budget_err {
            repair_errors.push(RepairError {
                path: None,
                error: err,
            });
            stop_reason = Some("budget_exceeded".to_string());
            break;
        }

        retries_used += 1;
        // Re-prompt only the files the output names. Asking for all of them
        // again costs a full rewrite each and risks breaking good ones.
        let repairing: Vec<usize> = {
            let paths: Vec<&Path> = touched.iter().map(|&i| targets[i].path).collect();
            let blamed = salvage::blamed_files(&verify_report.output_tail, &paths);
            if blamed.is_empty() {
                touched.clone()
            } else {
                blamed.into_iter().map(|b| touched[b]).collect()
            }
        };
        let repair_results: Vec<Result<tasks::EditOutcome>> =
            run_unordered_in_order(0..repairing.len(), opts.concurrency, |pos| {
                let idx = repairing[pos];
                let target = &targets[idx];
                let instruction = build_repair_instruction(target.task, &verify_report);
                let candidate = target.report.new_content.as_deref().unwrap_or_default();
                let (scope, system, no_instructions, task_skip_guards, patch) = match target.task {
                    FileTask::Edit {
                        lines,
                        regex,
                        symbol,
                        system,
                        no_instructions,
                        skip_safety_guards,
                        patch,
                        ..
                    } => (
                        Some((lines.as_deref(), regex.as_deref(), symbol.as_deref())),
                        system.as_deref(),
                        *no_instructions,
                        *skip_safety_guards,
                        *patch,
                    ),
                    FileTask::Fill {
                        system,
                        no_instructions,
                        ..
                    } => (None, system.as_deref(), *no_instructions, false, false),
                    FileTask::Gen {
                        system,
                        no_instructions,
                        ..
                    } => (None, system.as_deref(), *no_instructions, true, false),
                };
                let instructions = (!no_instructions)
                    .then_some(target.opts.instructions.as_deref())
                    .flatten();
                let sem = Arc::clone(permits);
                let shutdown = opts.shutdown.clone();
                async move {
                    if let Some(sig) = shutdown_signal(shutdown.as_ref()) {
                        anyhow::bail!("interrupted by {}", signal_label(sig));
                    }
                    let range = match scope {
                        Some((lines, regex, symbol)) => tasks::resolve_edit_range_for_path(
                            Some(target.path),
                            candidate,
                            lines,
                            regex,
                            symbol,
                        )?,
                        None => None,
                    };
                    let req = EditRequest {
                        path: target.path,
                        original: candidate,
                        instruction: &instruction,
                        range,
                        context: &[],
                        instructions,
                        system,
                        temperature: target.temperature,
                        max_tokens: target.max_tokens,
                        skip_safety_guards: task_skip_guards || target.opts.skip_safety_guards,
                        patch,
                    };
                    let _permit = sem.acquire().await.expect("semaphore open");
                    if let Some(sig) = shutdown_signal(shutdown.as_ref()) {
                        anyhow::bail!("interrupted by {}", signal_label(sig));
                    }
                    tasks::edit_with_context(target.client, &req, &target.context).await
                }
            })
            .await;

        let mut repaired: Vec<(usize, String)> = Vec::with_capacity(repairing.len());
        let mut any_repair_failed = false;
        let mut any_budget_error = false;
        for (&idx, res) in repairing.iter().zip(repair_results) {
            match res {
                Ok(outcome) => {
                    if let Some(usage) = total_usage.as_deref_mut() {
                        usage.add(&outcome.meta.usage);
                    }
                    merge_meta(&mut targets[idx].report.meta, outcome.meta);
                    repaired.push((idx, outcome.new_content));
                }
                Err(e) => {
                    if let Some(meta) = tasks::error_meta(&e) {
                        if let Some(usage) = total_usage.as_deref_mut() {
                            usage.add(&meta.usage);
                        }
                        merge_meta(&mut targets[idx].report.meta, meta.clone());
                    }
                    let info = crate::ErrorInfo::from_anyhow(&e);
                    if matches!(
                        info.error_code.as_str(),
                        "budget_exceeded" | "budget_unpriced"
                    ) {
                        any_budget_error = true;
                    }
                    repair_errors.push(RepairError {
                        path: Some(targets[idx].path.display().to_string()),
                        error: format!("{e:#}"),
                    });
                    any_repair_failed = true;
                }
            }
        }

        if any_repair_failed {
            stop_reason = Some(
                if shutdown_signal(opts.shutdown.as_ref()).is_some() {
                    "interrupted"
                } else if any_budget_error {
                    "budget_exceeded"
                } else {
                    "repair_error"
                }
                .to_string(),
            );
            break;
        }
        if let Some(sig) = shutdown_signal(opts.shutdown.as_ref()) {
            repair_errors.push(RepairError {
                path: None,
                error: format!("interrupted by {}", signal_label(sig)),
            });
            stop_reason = Some("interrupted".to_string());
            break;
        }

        let to_rewrite: Vec<(usize, String)> = repaired
            .into_iter()
            .filter(|(idx, new_content)| {
                targets[*idx].report.new_content.as_deref() != Some(new_content.as_str())
            })
            .collect();

        if !to_rewrite.is_empty() {
            if let Some(confirm_cb) = confirm_repair.as_mut() {
                let previews: Vec<FileReport> = to_rewrite
                    .iter()
                    .map(|(idx, new_content)| {
                        let report = &targets[*idx].report;
                        let candidate = report.new_content.as_deref().unwrap_or_default();
                        let diff = tasks::unified_diff(&report.path, candidate, new_content);
                        FileReport {
                            path: report.path.clone(),
                            ok: true,
                            changed: true,
                            written: false,
                            reverted: false,
                            created: false,
                            diff,
                            error: None,
                            error_info: None,
                            meta: None,
                            dry_run: None,
                            new_content: None,
                            original: None,
                        }
                    })
                    .collect();
                let readonly: Vec<(&Path, &FileReport)> = to_rewrite
                    .iter()
                    .zip(previews.iter())
                    .map(|((idx, _), preview)| (targets[*idx].path, preview))
                    .collect();
                let approved = confirm_cb(&readonly).await;
                let all_approved = approved.len() >= to_rewrite.len()
                    && approved.iter().take(to_rewrite.len()).all(|&ok| ok);
                if !all_approved {
                    stop_reason = Some("user_declined".to_string());
                    break;
                }
            }

            let rewrite_results = {
                let items: Vec<(&Path, &str)> = to_rewrite
                    .iter()
                    .map(|(idx, content)| (targets[*idx].path, content.as_str()))
                    .collect();
                write_atomic_many_with(&items, opts.concurrency, &mut writer).await
            };
            let mut write_failed = false;
            for ((idx, new_content), res) in to_rewrite.into_iter().zip(rewrite_results) {
                match res {
                    Ok(()) => {
                        let report = &mut targets[idx].report;
                        let display = report.path.clone();
                        let (changed, diff) = {
                            let pre_run = report.original().unwrap_or_default();
                            let changed = new_content != pre_run;
                            let diff = if changed {
                                tasks::unified_diff(&display, pre_run, &new_content)
                            } else {
                                String::new()
                            };
                            (changed, diff)
                        };
                        report.changed = changed;
                        report.diff = diff;
                        report.new_content = Some(new_content);
                    }
                    Err(e) => {
                        let err = format!("{e:#}");
                        targets[idx].report.ok = false;
                        targets[idx].report.error = Some(err.clone());
                        targets[idx].report.error_info = Some(crate::ErrorInfo::from_anyhow(&e));
                        repair_errors.push(RepairError {
                            path: Some(targets[idx].path.display().to_string()),
                            error: err,
                        });
                        write_failed = true;
                    }
                }
            }
            if write_failed {
                stop_reason = Some("write_error".to_string());
                break;
            }
        }

        verify_report =
            run_verify_with_shutdown(cmd, opts.verify_timeout, opts.shutdown.clone()).await;
    }

    let mut commit = None;
    let mut commit_error = None;
    if verify_report.passed {
        stop_reason = Some("passed".to_string());
    } else if stop_reason.is_none() {
        if let Some(sig) = shutdown_signal(opts.shutdown.as_ref()) {
            repair_errors.push(RepairError {
                path: None,
                error: format!("interrupted by {}", signal_label(sig)),
            });
            stop_reason = Some("interrupted".to_string());
        } else {
            stop_reason = Some("retries_exhausted".to_string());
        }
    }
    if !verify_report.passed
        && opts.keep_passing
        && shutdown_signal(opts.shutdown.as_ref()).is_none()
    {
        if let Some(kept) =
            keep_passing_edits(targets, &touched, opts, cmd, &verify_report.output_tail).await
        {
            verify_report = kept;
            stop_reason = Some("kept_passing".to_string());
        }
    }
    if opts.verify_retries > 0 {
        verify_report.retries_used = Some(retries_used);
        verify_report.stop_reason = stop_reason;
    }
    verify_report.repair_errors = repair_errors;

    let undo_saved = if !verify_report.passed {
        let rollback_items: Vec<(&Path, OnDisk<'_>)> = touched
            .iter()
            .filter_map(|&idx| Some((targets[idx].path, targets[idx].report.before()?)))
            .collect();
        let (reverted, failed) =
            rollback_written_files(&rollback_items, opts.concurrency, &mut verify_report).await;
        apply_rollback_outcome(
            targets.iter_mut().map(|t| (t.path, &mut *t.report)),
            &reverted,
            &failed,
        );
        false
    } else {
        let snapshot_entries: Vec<(&Path, &FileReport)> =
            targets.iter().map(|t| (t.path, &*t.report)).collect();
        let saved = save_undo_snapshot_if_enabled(
            snapshot_entries.iter().copied(),
            opts,
            Some(&verify_report),
        )
        .await;
        match auto_commit_if_enabled(&snapshot_entries, opts, Some(&verify_report)).await {
            Ok(c) => commit = c,
            Err(e) => commit_error = Some(format!("{e:#}")),
        }
        saved
    };

    PostWriteOutcome {
        verify: Some(verify_report),
        commit,
        commit_error,
        undo_saved,
    }
}

/// The edit was made from `report.original()`. If the file has changed since,
/// writing would throw somebody's work away, so mark the report failed instead.
async fn refuse_stale_write(path: &Path, report: &mut FileReport) {
    if !report.ok || !report.changed {
        return;
    }
    let Some(before) = report.before() else {
        return;
    };
    let same = match tokio::fs::read(path).await {
        Ok(now) => before.is_some_and(|text| now == text.as_bytes()),
        Err(e) => before.is_none() || e.kind() != std::io::ErrorKind::NotFound,
    };
    if !same {
        report.ok = false;
        report.error = Some(format!(
            "{}: changed on disk while the model was working; left as it is, run again",
            report.path
        ));
        report.error_info = Some(crate::ErrorInfo::new("file_changed", true));
    }
}

/// After a failed verify, revert only the edits that make it fail. Returns the
/// passing report for what is left on disk, or `None` when nothing can be kept
/// (the caller then rolls every file back).
async fn keep_passing_edits(
    targets: &mut [RepairTarget<'_>],
    touched: &[usize],
    opts: &RunOptions,
    cmd: &str,
    failure_tail: &str,
) -> Option<VerifyReport> {
    struct Edit {
        path: PathBuf,
        original: Option<String>,
        edited: String,
    }
    impl Edit {
        fn state(&self, edited: bool) -> OnDisk<'_> {
            if edited {
                Some(&self.edited)
            } else {
                self.original.as_deref()
            }
        }
    }
    let edits: Arc<Vec<Edit>> = Arc::new(
        touched
            .iter()
            .map(|&i| {
                let t = &targets[i];
                Edit {
                    path: t.path.to_path_buf(),
                    original: t.report.before().flatten().map(str::to_string),
                    edited: t.report.new_content.clone().unwrap_or_default(),
                }
            })
            .collect(),
    );
    let on_disk = Arc::new(std::sync::Mutex::new(vec![true; edits.len()]));
    let (cmd, timeout, shutdown) = (cmd.to_string(), opts.verify_timeout, opts.shutdown.clone());
    let concurrency = opts.concurrency;
    let mut trial = {
        let edits = Arc::clone(&edits);
        move |want: Vec<bool>| -> BoxFuture<'static, Option<salvage::Trial<VerifyReport>>> {
            let (edits, on_disk) = (Arc::clone(&edits), Arc::clone(&on_disk));
            let (cmd, shutdown) = (cmd.clone(), shutdown.clone());
            Box::pin(async move {
                let have = on_disk.lock().unwrap_or_else(|e| e.into_inner()).clone();
                let writes: Vec<(&Path, OnDisk<'_>)> = (0..edits.len())
                    .filter(|&i| have[i] != want[i])
                    .map(|i| (edits[i].path.as_path(), edits[i].state(want[i])))
                    .collect();
                let results = put_all_on_disk(&writes, concurrency).await;
                if results.iter().any(Result::is_err) {
                    return None;
                }
                *on_disk.lock().unwrap_or_else(|e| e.into_inner()) = want;
                let report = run_verify_with_shutdown(&cmd, timeout, shutdown.clone()).await;
                if shutdown_signal(shutdown.as_ref()).is_some() {
                    return None;
                }
                Some(salvage::Trial {
                    passed: report.passed,
                    output: report.output_tail.clone(),
                    report,
                })
            })
        }
    };
    let paths: Vec<&Path> = edits.iter().map(|e| e.path.as_path()).collect();
    let found = salvage::find_passing_subset(
        &paths,
        failure_tail,
        salvage::MAX_KEEP_PASSING_RUNS,
        &mut trial,
    )
    .await?;
    // A bisection can end on a failed trial; put the winning set back.
    let writes: Vec<(&Path, OnDisk<'_>)> = edits
        .iter()
        .zip(&found.keep)
        .map(|(e, &keep)| (e.path.as_path(), e.state(keep)))
        .collect();
    let stale = {
        let mut stale = Vec::new();
        for &(path, content) in &writes {
            let now = tokio::fs::read(path).await.ok();
            if now.as_deref() != content.map(str::as_bytes) {
                stale.push((path, content));
            }
        }
        stale
    };
    if put_all_on_disk(&stale, concurrency)
        .await
        .iter()
        .any(Result::is_err)
    {
        return None;
    }
    let mut reverted = 0;
    for (&i, &keep) in touched.iter().zip(&found.keep) {
        if keep {
            continue;
        }
        reverted += 1;
        let report = &mut *targets[i].report;
        report.written = false;
        report.reverted = true;
        report.ok = false;
        report.error = Some(format!(
            "{}: reverted, `{}` fails with this edit",
            report.path, found.report.command
        ));
        report.error_info = Some(crate::ErrorInfo::new("verify_failed", false));
    }
    let mut passing = found.report;
    passing.kept_passing = Some(KeptPassing {
        kept: edits.len() - reverted,
        reverted,
        verify_runs: found.runs,
        failure_tail: failure_tail.to_string(),
    });
    Some(passing)
}

#[cfg_attr(not(test), allow(dead_code))]
async fn commit_staged_writes_with<F>(
    entries: &mut [(&Path, &mut FileReport)],
    opts: &RunOptions,
    selected: Option<&[bool]>,
    writer: F,
) -> PostWriteOutcome
where
    F: for<'a> FnMut(&'a Path, &'a str) -> BoxFuture<'a, Result<()>>,
{
    if !opts.write || opts.dry_run {
        return PostWriteOutcome::default();
    }

    let touched = match commit_initial_staged_writes(entries, opts, selected, writer).await {
        Some(touched) if !touched.is_empty() => touched,
        _ => return PostWriteOutcome::default(),
    };

    let verify_outcome = {
        let written: Vec<(&Path, OnDisk<'_>)> = touched
            .iter()
            .filter_map(|&i| {
                let (path, report) = &entries[i];
                Some((*path, report.before()?))
            })
            .collect();
        verify_and_rollback(opts, &written).await
    };

    let verify_report = if let Some(outcome) = verify_outcome {
        apply_rollback_outcome(
            entries
                .iter_mut()
                .map(|(path, report)| (*path, &mut **report)),
            &outcome.reverted,
            &outcome.failed,
        );
        Some(outcome.report)
    } else {
        None
    };

    let snapshot_entries: Vec<(&Path, &FileReport)> =
        entries.iter().map(|(p, r)| (*p, &**r)).collect();
    let undo_saved = save_undo_snapshot_if_enabled(
        snapshot_entries.iter().copied(),
        opts,
        verify_report.as_ref(),
    )
    .await;
    let (commit, commit_error) =
        match auto_commit_if_enabled(&snapshot_entries, opts, verify_report.as_ref()).await {
            Ok(c) => (c, None),
            Err(e) => (None, Some(format!("{e:#}"))),
        };

    PostWriteOutcome {
        verify: verify_report,
        commit,
        commit_error,
        undo_saved,
    }
}

/// Run a single job against in-memory content (e.g. stdin filter mode) without
/// reading from or writing to disk.
pub async fn run_in_memory_job(
    client: &Client,
    job: &FileJob,
    original: String,
    opts: &RunOptions,
) -> RunReport {
    let started = Instant::now();
    let concurrency = if opts.dry_run {
        1
    } else {
        opts.concurrency.max(1)
    };
    let sem = Arc::new(Semaphore::new(concurrency));
    let file = run_one_with_content(client, job, original, opts, &sem).await;

    let mut usage = Usage::default();
    if let Some(m) = &file.meta {
        usage.add(&m.usage);
    } else if let Some(p) = &file.dry_run {
        usage.add(&Usage {
            prompt_tokens: p.estimate.prompt_tokens,
            completion_tokens: p.estimate.max_completion_tokens,
            cost_usd: p.estimate.cost_usd,
        });
    }

    let ok = file.ok;
    RunReport {
        ok,
        dry_run: opts.dry_run,
        files: vec![file],
        verify: None,
        commit: None,
        error: None,
        usage,
        wall_ms: started.elapsed().as_millis() as u64,
        undo_saved: false,
    }
}

/// Run every job concurrently, then (if asked) write all changes, verify once,
/// and roll every write back on verification failure.
pub async fn run_jobs(client: &Client, jobs: &[FileJob], opts: &RunOptions) -> RunReport {
    run_jobs_with_normalized(client, jobs, opts, None, None, None::<fn(ProgressEvent)>).await
}

/// Like [`run_jobs`], invoking `on_progress` as each file job completes.
pub async fn run_jobs_with_progress<P>(
    client: &Client,
    jobs: &[FileJob],
    opts: &RunOptions,
    on_progress: P,
) -> RunReport
where
    P: FnMut(ProgressEvent),
{
    run_jobs_with_normalized_and_writer(
        client,
        jobs,
        opts,
        None,
        None,
        |path, content| Box::pin(write_atomic(path, content)),
        Some(on_progress),
    )
    .await
}

pub(crate) async fn run_jobs_with_normalized<P>(
    client: &Client,
    jobs: &[FileJob],
    opts: &RunOptions,
    normalized_paths: Option<&[PathBuf]>,
    permits: Option<Arc<Semaphore>>,
    on_progress: Option<P>,
) -> RunReport
where
    P: FnMut(ProgressEvent),
{
    run_jobs_with_normalized_and_writer(
        client,
        jobs,
        opts,
        normalized_paths,
        permits,
        |path, content| Box::pin(write_atomic(path, content)),
        on_progress,
    )
    .await
}

#[cfg(test)]
async fn run_jobs_with_writer<F>(
    client: &Client,
    jobs: &[FileJob],
    opts: &RunOptions,
    writer: F,
) -> RunReport
where
    F: for<'a> FnMut(&'a Path, &'a str) -> BoxFuture<'a, Result<()>>,
{
    run_jobs_with_normalized_and_writer(
        client,
        jobs,
        opts,
        None,
        None,
        writer,
        None::<fn(ProgressEvent)>,
    )
    .await
}

async fn run_jobs_with_normalized_and_writer<F, P>(
    client: &Client,
    jobs: &[FileJob],
    opts: &RunOptions,
    normalized_paths: Option<&[PathBuf]>,
    permits: Option<Arc<Semaphore>>,
    writer: F,
    mut on_progress: Option<P>,
) -> RunReport
where
    F: for<'a> FnMut(&'a Path, &'a str) -> BoxFuture<'a, Result<()>>,
    P: FnMut(ProgressEvent),
{
    let started = Instant::now();
    // Writing one file from two jobs would race; refuse the later duplicates.
    let dups = if opts.write || opts.check_duplicates {
        match normalized_paths {
            Some(normalized) if normalized.len() == jobs.len() => {
                let paths: Vec<PathBuf> = jobs.iter().map(|j| j.path.clone()).collect();
                duplicate_targets_from_normalized(&paths, normalized)
            }
            _ => duplicate_targets(jobs.iter().map(|j| j.path.as_path())).await,
        }
    } else {
        vec![None; jobs.len()]
    };
    let concurrency = if opts.dry_run { 1 } else { opts.concurrency };
    let sem = permits.unwrap_or_else(|| Arc::new(Semaphore::new(concurrency.max(1))));
    let total = jobs.len();
    let mut completed = 0usize;
    let mut failed_count = 0usize;
    let mut files: Vec<FileReport> = run_unordered_in_order_with_progress(
        0..jobs.len(),
        concurrency,
        opts.shutdown.clone(),
        |i| {
            let dup = dups[i].clone();
            let sem = Arc::clone(&sem);
            async move {
                match dup {
                    Some(e) => failed(&jobs[i].path, e, Some(crate::ErrorInfo::usage())),
                    None => run_one(client, &jobs[i], opts, &sem).await,
                }
            }
        },
        on_progress.as_mut().map(|cb| {
            move |_idx: usize, report: &FileReport| {
                completed += 1;
                if !report.ok {
                    failed_count += 1;
                }
                cb(ProgressEvent {
                    completed,
                    total,
                    failed: failed_count,
                    label: report.path.clone(),
                });
            }
        }),
    )
    .await;

    let mut usage = Usage::default();
    for f in &files {
        if let Some(m) = &f.meta {
            usage.add(&m.usage);
        } else if let Some(p) = &f.dry_run {
            usage.add(&Usage {
                prompt_tokens: p.estimate.prompt_tokens,
                completion_tokens: p.estimate.max_completion_tokens,
                cost_usd: p.estimate.cost_usd,
            });
        }
    }

    let post = {
        let needs_repair_context =
            opts.write && !opts.dry_run && opts.verify.is_some() && opts.verify_retries > 0;
        let opts_context: Vec<(&str, &str)> = if needs_repair_context {
            opts.context
                .iter()
                .map(|(p, b)| (p.as_str(), b.as_str()))
                .collect()
        } else {
            Vec::new()
        };
        let mut targets: Vec<RepairTarget<'_>> = jobs
            .iter()
            .zip(files.iter_mut())
            .map(|(job, report)| RepairTarget {
                path: job.path.as_path(),
                report,
                task: &job.task,
                client,
                opts,
                context: opts_context.clone(),
                temperature: opts.temperature,
                max_tokens: opts.max_tokens,
            })
            .collect();
        commit_and_verify_with_retries(
            &mut targets,
            opts,
            &sem,
            Some(&mut usage),
            None,
            None::<ConfirmRepairFn>,
            writer,
        )
        .await
    };

    let ok = shutdown_signal(opts.shutdown.as_ref()).is_none()
        && files.iter().all(|f| f.ok)
        && post.verify.as_ref().is_none_or(|v| v.passed)
        && post.commit_error.is_none();
    RunReport {
        ok,
        dry_run: opts.dry_run,
        files,
        verify: post.verify,
        commit: post.commit,
        error: post.commit_error,
        usage,
        wall_ms: started.elapsed().as_millis() as u64,
        undo_saved: post.undo_saved,
    }
}

const MAX_CONTEXT_FILES: usize = 64;
/// Maximum number of files expanded from target directories or globs by default.
pub const MAX_TARGET_FILES: usize = MAX_CONTEXT_FILES;
/// Maximum file size in bytes scanned for a fill marker during directory or glob expansion (2 MiB).
pub const MAX_TARGET_SCAN_BYTES: u64 = 2 * 1024 * 1024;
const MAX_CONTEXT_BYTES: usize = 512 * 1024;
const BINARY_SNIFF_BYTES: usize = 8 * 1024;
const MARKER_SCAN_CHUNK_BYTES: usize = 64 * 1024;

pub(crate) fn has_glob_meta(s: &str) -> bool {
    s.chars().any(|c| matches!(c, '*' | '?' | '['))
}

pub(crate) fn is_skipped_dir(name: &std::ffi::OsStr) -> bool {
    name.to_str()
        .is_some_and(|s| matches!(s, ".git" | ".hg" | ".svn" | "target" | "node_modules"))
}

fn is_valid_utf8_prefix(buf: &[u8], may_be_truncated: bool) -> bool {
    match std::str::from_utf8(buf) {
        Ok(_) => true,
        Err(e) => may_be_truncated && e.error_len().is_none(),
    }
}

/// Split a glob path into `(walk_root, synthesized_dot, relative_glob)`.
pub(crate) fn split_glob_path(pattern: &Path) -> (PathBuf, bool, String) {
    let mut root = PathBuf::new();
    let mut parts = Vec::new();
    for comp in pattern.components() {
        if parts.is_empty() {
            if let Component::Normal(s) = comp {
                if has_glob_meta(&s.to_string_lossy()) {
                    parts.push(s.to_string_lossy().into_owned());
                    continue;
                }
            }
            root.push(comp.as_os_str());
        } else {
            parts.push(comp.as_os_str().to_string_lossy().into_owned());
        }
    }
    let synthesized_dot = root.as_os_str().is_empty();
    if synthesized_dot {
        root.push(".");
    }
    (root, synthesized_dot, parts.join("/"))
}

fn compile_bracket_class(chars: &[char], i: usize, disallow_dot: bool, re: &mut String) -> usize {
    let negated = matches!(chars.get(i + 1), Some('!' | '^'));
    let start = i + 1 + usize::from(negated);
    let mut j = start + usize::from(chars.get(start) == Some(&']'));
    while j < chars.len() && chars[j] != ']' {
        j += 1;
    }
    if j < chars.len() {
        re.push('[');
        if negated {
            re.push('^');
        }
        for &ch in &chars[start..j] {
            if ch == '\\' {
                re.push_str("\\\\");
            } else {
                re.push(ch);
            }
        }
        if negated {
            re.push('/');
            if disallow_dot {
                re.push('.');
            }
        }
        re.push(']');
        j + 1
    } else {
        re.push_str("\\[");
        i + 1
    }
}

fn compile_glob_chars(chars: &[char], re: &mut String) {
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '*' => {
                re.push_str("[^/]*");
                i += 1;
            }
            '?' => {
                re.push_str("[^/]");
                i += 1;
            }
            '[' => {
                i = compile_bracket_class(chars, i, false, re);
            }
            c if ".+(){}|^$\\]".contains(c) => {
                re.push('\\');
                re.push(c);
                i += 1;
            }
            c => {
                re.push(c);
                i += 1;
            }
        }
    }
}

/// Compile a single glob path segment that does not start with `.`, ensuring
/// wildcards at the start of the segment do not match a leading `.`.
fn compile_non_dot_segment(chars: &[char], re: &mut String) {
    let Some(&first) = chars.first() else {
        return;
    };
    match first {
        '*' => {
            let mut rest_idx = 1;
            while rest_idx < chars.len() && chars[rest_idx] == '*' {
                rest_idx += 1;
            }
            let rest = &chars[rest_idx..];
            if rest.is_empty() {
                re.push_str("[^./][^/]*");
            } else if rest[0] == '.' {
                re.push_str("[^./][^/]*");
                compile_glob_chars(rest, re);
            } else if matches!(rest[0], '?' | '[') {
                re.push_str("(?:[^./][^/]*");
                compile_glob_chars(rest, re);
                re.push('|');
                compile_non_dot_segment(rest, re);
                re.push(')');
            } else {
                re.push_str("(?:[^./][^/]*)?");
                compile_glob_chars(rest, re);
            }
        }
        '?' => {
            re.push_str("[^./]");
            compile_glob_chars(&chars[1..], re);
        }
        '[' => {
            let next = compile_bracket_class(chars, 0, true, re);
            compile_glob_chars(&chars[next..], re);
        }
        _ => compile_glob_chars(chars, re),
    }
}

const MAX_DIAGNOSTIC_PROBE_ENTRIES: usize = 256;

/// Options controlling how [`read_context_with_options`] expands directories, globs, and URLs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ContextOptions {
    /// When true, include `.gitignore`-ignored and hidden files when expanding
    /// directories and globs (VCS/build noise directories in `is_skipped_dir`
    /// and the file/byte caps still apply).
    pub include_ignored: bool,
    /// When true, fetch `http://` and `https://` entries asynchronously.
    /// Disabled by default (e.g. for MCP tools).
    pub allow_urls: bool,
}

impl ContextOptions {
    pub fn with_urls(include_ignored: bool) -> Self {
        Self {
            include_ignored,
            allow_urls: true,
        }
    }
}

/// Options controlling how [`expand_targets`] expands target directories and globs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetOptions {
    /// When true, include `.gitignore`-ignored and hidden files when expanding
    /// directories and globs (VCS/build noise directories in `is_skipped_dir`
    /// and `max_expanded_files` still apply).
    pub include_ignored: bool,
    /// When `Some(marker)`, directory and glob expansion skips files that do
    /// not contain `marker` (and errors if zero expanded files contain it).
    /// Explicitly named literal files are kept even without the marker.
    pub fill_marker: Option<String>,
    /// Maximum number of files pulled in by directory/glob expansion
    /// (explicit literal files are not counted).
    pub max_expanded_files: usize,
    /// Maximum file size in bytes scanned for `fill_marker` during directory
    /// or glob expansion (explicit literal files are not subject to this cap).
    pub max_scan_bytes: u64,
}

impl Default for TargetOptions {
    fn default() -> Self {
        Self {
            include_ignored: false,
            fill_marker: None,
            max_expanded_files: MAX_TARGET_FILES,
            max_scan_bytes: MAX_TARGET_SCAN_BYTES,
        }
    }
}

/// Convert a relative glob (`*`, `**`, `?`, `[...]`) to a `regex_lite::Regex`.
/// When `allow_dot_wildcards` is false, wildcard segments do not match leading `.`
/// unless the glob segment explicitly starts with `.`.
fn glob_to_regex(
    rel_glob: &str,
    raw_pattern: &Path,
    allow_dot_wildcards: bool,
    scope: &str,
) -> Result<regex_lite::Regex> {
    let segments: Vec<&str> = rel_glob.split('/').collect();
    let mut re = String::with_capacity(rel_glob.len() * 2 + 2);
    re.push('^');
    for (idx, seg) in segments.iter().enumerate() {
        let is_last = idx + 1 == segments.len();
        if *seg == "**" {
            if allow_dot_wildcards {
                if is_last {
                    re.push_str("[^/]+(?:/[^/]+)*");
                } else {
                    re.push_str("(?:[^/]+/)*");
                }
            } else if is_last {
                re.push_str("[^./][^/]*(?:/[^./][^/]*)*");
            } else {
                re.push_str("(?:[^./][^/]*/)*");
            }
            continue;
        }
        let chars: Vec<char> = seg.chars().collect();
        if allow_dot_wildcards || seg.starts_with('.') {
            compile_glob_chars(&chars, &mut re);
        } else {
            compile_non_dot_segment(&chars, &mut re);
        }
        if !is_last {
            re.push('/');
        }
    }
    re.push('$');
    regex_lite::Regex::new(&re).map_err(|e| {
        UsageError::new(format!(
            "invalid {scope} glob pattern `{}`: {e}",
            raw_pattern.display()
        ))
        .into()
    })
}

fn is_dot_segment(seg: &str) -> bool {
    seg.starts_with('.') && seg != "." && seg != ".."
}

fn compile_segment_regex(
    seg: &str,
    raw_pattern: &Path,
    allow_dot_wildcards: bool,
    scope: &str,
) -> Result<regex_lite::Regex> {
    let mut re = String::with_capacity(seg.len() * 2 + 2);
    re.push('^');
    let chars: Vec<char> = seg.chars().collect();
    if allow_dot_wildcards || seg.starts_with('.') {
        compile_glob_chars(&chars, &mut re);
    } else {
        compile_non_dot_segment(&chars, &mut re);
    }
    re.push('$');
    regex_lite::Regex::new(&re).map_err(|e| {
        UsageError::new(format!(
            "invalid {scope} glob pattern `{}`: {e}",
            raw_pattern.display()
        ))
        .into()
    })
}

pub(crate) struct GlobPlan {
    regex: regex_lite::Regex,
    allow_hidden: bool,
    allow_dot_wildcards: bool,
    min_depth: usize,
    max_depth: Option<usize>,
    prefix_dir_matchers: Vec<regex_lite::Regex>,
    hidden_dir_matchers: Vec<regex_lite::Regex>,
}

impl GlobPlan {
    #[cfg(test)]
    fn compile(rel_glob: &str, raw_pattern: &Path) -> Result<Self> {
        Self::compile_with_dot_wildcards(rel_glob, raw_pattern, false, "context")
    }

    pub(crate) fn allow_hidden(&self) -> bool {
        self.allow_hidden
    }

    pub(crate) fn compile_with_dot_wildcards(
        rel_glob: &str,
        raw_pattern: &Path,
        allow_dot_wildcards: bool,
        scope: &str,
    ) -> Result<Self> {
        let regex = glob_to_regex(rel_glob, raw_pattern, allow_dot_wildcards, scope)?;
        let segments: Vec<&str> = rel_glob.split('/').collect();
        let first_double_star = segments.iter().position(|&seg| seg == "**");
        let max_depth = first_double_star.is_none().then_some(segments.len());
        let min_depth = segments
            .iter()
            .enumerate()
            .filter(|&(idx, seg)| *seg != "**" || idx + 1 == segments.len())
            .count();
        let allow_hidden = allow_dot_wildcards || segments.iter().any(|seg| is_dot_segment(seg));

        let prefix_end = first_double_star.unwrap_or_else(|| segments.len().saturating_sub(1));
        let mut prefix_dir_matchers = Vec::with_capacity(prefix_end);
        for &seg in &segments[..prefix_end] {
            prefix_dir_matchers.push(compile_segment_regex(
                seg,
                raw_pattern,
                allow_dot_wildcards,
                scope,
            )?);
        }

        let mut hidden_dir_matchers = Vec::new();
        if !allow_dot_wildcards {
            if let Some(ds_idx) = first_double_star {
                let last_dir_end = segments.len().saturating_sub(1);
                for &seg in segments[..last_dir_end].iter().skip(ds_idx + 1) {
                    if is_dot_segment(seg) {
                        hidden_dir_matchers.push(compile_segment_regex(
                            seg,
                            raw_pattern,
                            false,
                            scope,
                        )?);
                    }
                }
            }
        }

        Ok(Self {
            regex,
            allow_hidden,
            allow_dot_wildcards,
            min_depth,
            max_depth,
            prefix_dir_matchers,
            hidden_dir_matchers,
        })
    }
}

enum ExpandedOutcome {
    Matched,
    SkippedNonText,
    SkippedUnreadable,
    SkippedUnmarked,
    SkippedOversized,
}

#[derive(Default)]
struct WalkStats {
    matched: usize,
    skipped_non_text: usize,
    skipped_unmarked: usize,
    skipped_oversized: usize,
}

enum ZeroMatchReason {
    Empty,
    BinaryOnly(usize),
    GitIgnored,
    Hidden,
}

pub(crate) fn build_context_walker(
    root: &Path,
    plan: Option<&GlobPlan>,
    allow_hidden: bool,
    disable_git_ignore: bool,
) -> ignore::WalkBuilder {
    let max_depth = plan.and_then(|p| p.max_depth);
    let has_plan = plan.is_some();
    let allow_dot_wildcards = plan.is_some_and(|p| p.allow_dot_wildcards);
    let prefix_dir_matchers = plan
        .map(|p| p.prefix_dir_matchers.clone())
        .unwrap_or_default();
    let hidden_dir_matchers = plan
        .map(|p| p.hidden_dir_matchers.clone())
        .unwrap_or_default();

    let mut builder = ignore::WalkBuilder::new(root);
    builder
        .hidden(!allow_hidden)
        .follow_links(false)
        .parents(!disable_git_ignore)
        .ignore(false)
        .git_ignore(!disable_git_ignore)
        .git_global(!disable_git_ignore)
        .git_exclude(!disable_git_ignore)
        .require_git(false)
        .sort_by_file_name(|a, b| a.cmp(b));
    if let Some(max) = max_depth {
        builder.max_depth(Some(max));
    }
    builder.filter_entry(move |entry| {
        let depth = entry.depth();
        if depth == 0 {
            return true;
        }
        let is_dir = entry.file_type().is_some_and(|ft| ft.is_dir());
        if !is_dir {
            return true;
        }
        if is_skipped_dir(entry.file_name()) {
            return false;
        }
        if !has_plan {
            return true;
        }
        if max_depth.is_some_and(|max| depth >= max) {
            return false;
        }
        let name = entry.file_name().to_string_lossy();
        if depth <= prefix_dir_matchers.len() {
            return prefix_dir_matchers[depth - 1].is_match(&name);
        }
        if name.starts_with('.') {
            return allow_dot_wildcards || hidden_dir_matchers.iter().any(|re| re.is_match(&name));
        }
        true
    });
    builder
}

pub(crate) enum TextPrefixOutcome {
    Text { file: std::fs::File, buf: Vec<u8> },
    NonText,
    Unreadable,
}

pub(crate) fn open_and_sniff_text_prefix(path: &Path) -> TextPrefixOutcome {
    let Ok(mut file) = std::fs::File::open(path) else {
        return TextPrefixOutcome::Unreadable;
    };
    let mut buf = Vec::with_capacity(BINARY_SNIFF_BYTES);
    if std::io::Read::read_to_end(
        &mut std::io::Read::take(&mut file, BINARY_SNIFF_BYTES as u64),
        &mut buf,
    )
    .is_err()
    {
        return TextPrefixOutcome::Unreadable;
    }
    let may_be_truncated = buf.len() == BINARY_SNIFF_BYTES;
    if buf.contains(&0) || !is_valid_utf8_prefix(&buf, may_be_truncated) {
        return TextPrefixOutcome::NonText;
    }
    TextPrefixOutcome::Text { file, buf }
}

pub(crate) fn match_walk_entry(
    entry: &ignore::DirEntry,
    root: &Path,
    plan: Option<&GlobPlan>,
) -> Option<String> {
    let ft = entry.file_type()?;
    let path = entry.path();
    if !(ft.is_file() || (ft.is_symlink() && std::fs::metadata(path).is_ok_and(|m| m.is_file()))) {
        return None;
    }
    if plan.is_some_and(|p| entry.depth() < p.min_depth) {
        return None;
    }
    let stripped = path.strip_prefix(root).ok()?;
    let rel = stripped
        .components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/");
    if plan.is_some_and(|p| !p.regex.is_match(&rel)) {
        return None;
    }
    Some(rel)
}

/// Bounded probe that stops on the first readable text file matching the walk
/// configuration (or after inspecting `MAX_DIAGNOSTIC_PROBE_ENTRIES` files).
fn probe_has_readable_text(
    root: &Path,
    plan: Option<&GlobPlan>,
    allow_hidden: bool,
    disable_git_ignore: bool,
) -> bool {
    let builder = build_context_walker(root, plan, allow_hidden, disable_git_ignore);
    let mut inspected = 0usize;
    for entry in builder.build().filter_map(Result::ok) {
        if entry.depth() == 0 {
            continue;
        }
        if match_walk_entry(&entry, root, plan).is_none() {
            continue;
        }
        if matches!(
            open_and_sniff_text_prefix(entry.path()),
            TextPrefixOutcome::Text { .. }
        ) {
            return true;
        }
        inspected += 1;
        if inspected >= MAX_DIAGNOSTIC_PROBE_ENTRIES {
            break;
        }
    }
    false
}

fn diagnose_zero_match(
    root: &Path,
    plan: Option<&GlobPlan>,
    dot_plan: Option<&GlobPlan>,
    opts: ContextOptions,
    stats: &WalkStats,
) -> ZeroMatchReason {
    let allow_hidden = plan.is_some_and(|p| p.allow_hidden);
    if !opts.include_ignored && std::fs::metadata(root).is_ok_and(|m| m.is_dir()) {
        if probe_has_readable_text(root, plan, allow_hidden, true) {
            return ZeroMatchReason::GitIgnored;
        }
        if (!allow_hidden || dot_plan.is_some())
            && probe_has_readable_text(root, dot_plan.or(plan), true, true)
        {
            return ZeroMatchReason::Hidden;
        }
    }
    if stats.skipped_non_text > 0 {
        ZeroMatchReason::BinaryOnly(stats.skipped_non_text)
    } else {
        ZeroMatchReason::Empty
    }
}

fn format_zero_match_error(
    scope: &str,
    kind: &str,
    verb: &str,
    target: &Path,
    reason: ZeroMatchReason,
) -> String {
    let base = format!(
        "{scope} {kind} `{}` {verb} no readable text files",
        target.display()
    );
    match reason {
        ZeroMatchReason::Empty => base,
        ZeroMatchReason::BinaryOnly(n) => {
            let noun = if n == 1 { "file" } else { "files" };
            format!("{base} (skipped {n} binary or non-UTF-8 {noun})")
        }
        ZeroMatchReason::GitIgnored => {
            format!("{base} (files were excluded by .gitignore; pass --include-ignored to include them)")
        }
        ZeroMatchReason::Hidden => {
            format!("{base} (files were excluded as hidden dotfiles; pass --include-ignored to include them)")
        }
    }
}

trait PathExpansionCollector {
    fn scope(&self) -> &'static str;

    fn fill_marker(&self) -> Option<&str> {
        None
    }

    fn max_scan_bytes(&self) -> u64 {
        MAX_TARGET_SCAN_BYTES
    }

    fn len(&self) -> usize;

    fn push_explicit(&mut self, path: &Path) -> Result<()>;

    fn push_expanded(
        &mut self,
        path: &Path,
        rel: String,
        strip_dot_prefix: bool,
    ) -> Result<ExpandedOutcome>;

    fn sort_group(&mut self, start: usize);

    #[cfg(test)]
    fn record_visited(&mut self, _path: &Path) {}
}

fn walk_dir<C: PathExpansionCollector>(
    collector: &mut C,
    root: &Path,
    strip_dot_prefix: bool,
    plan: Option<&GlobPlan>,
    include_ignored: bool,
) -> Result<WalkStats> {
    let mut stats = WalkStats::default();
    let allow_hidden = plan.is_some_and(|p| p.allow_hidden) || include_ignored;
    let builder = build_context_walker(root, plan, allow_hidden, include_ignored);
    for entry in builder.build().filter_map(Result::ok) {
        if entry.depth() == 0 {
            continue;
        }
        #[cfg(test)]
        collector.record_visited(entry.path());
        let Some(rel) = match_walk_entry(&entry, root, plan) else {
            continue;
        };
        match collector.push_expanded(entry.path(), rel, strip_dot_prefix)? {
            ExpandedOutcome::Matched => stats.matched += 1,
            ExpandedOutcome::SkippedNonText => stats.skipped_non_text += 1,
            ExpandedOutcome::SkippedUnmarked => stats.skipped_unmarked += 1,
            ExpandedOutcome::SkippedOversized => stats.skipped_oversized += 1,
            ExpandedOutcome::SkippedUnreadable => {}
        }
    }
    Ok(stats)
}

fn check_zero_match<C: PathExpansionCollector>(
    collector: &C,
    target: &Path,
    root: &Path,
    plan: Option<&GlobPlan>,
    dot_plan: Option<&GlobPlan>,
    include_ignored: bool,
    stats: &WalkStats,
) -> Result<()> {
    if stats.matched > 0 {
        return Ok(());
    }
    let scope = collector.scope();
    let (kind, verb) = if plan.is_some() {
        ("glob", "matched")
    } else {
        ("directory", "contained")
    };
    if let Some(marker) = collector.fill_marker() {
        if stats.skipped_unmarked > 0 || stats.skipped_oversized > 0 {
            let unmarked_noun = if stats.skipped_unmarked == 1 {
                "file"
            } else {
                "files"
            };
            let oversized_noun = if stats.skipped_oversized == 1 {
                "file"
            } else {
                "files"
            };
            let detail = match (stats.skipped_unmarked, stats.skipped_oversized) {
                (u, 0) => format!("checked {u} readable text {unmarked_noun}"),
                (0, o) => format!(
                    "skipped {o} oversized {oversized_noun} exceeding {} bytes",
                    collector.max_scan_bytes()
                ),
                (u, o) => format!(
                    "checked {u} readable text {unmarked_noun}, skipped {o} oversized {oversized_noun} exceeding {} bytes",
                    collector.max_scan_bytes()
                ),
            };
            bail!(
                "{scope} {kind} `{}` {verb} no files with marker `{marker}` ({detail})",
                target.display()
            );
        }
    }
    let ctx_opts = ContextOptions {
        include_ignored,
        ..Default::default()
    };
    let reason = diagnose_zero_match(root, plan, dot_plan, ctx_opts, stats);
    bail!(
        "{}",
        format_zero_match_error(scope, kind, verb, target, reason)
    );
}

fn expand_paths_sync<C: PathExpansionCollector>(
    collector: &mut C,
    paths: &[PathBuf],
    include_ignored: bool,
) -> Result<()> {
    for p in paths {
        let meta = std::fs::metadata(p).ok();
        let start = collector.len();
        if meta.as_ref().is_some_and(|m| m.is_file()) {
            // A path that exists as a file is always literal, even if its name
            // contains glob characters (e.g. `app/[id]/page.tsx`).
            collector.push_explicit(p)?;
        } else if meta.as_ref().is_some_and(|m| m.is_dir()) {
            let stats = walk_dir(collector, p, false, None, include_ignored)?;
            check_zero_match(collector, p, p, None, None, include_ignored, &stats)?;
        } else if has_glob_meta(&p.to_string_lossy()) {
            let (root, synthesized_dot, rel_glob) = split_glob_path(p);
            let plan = GlobPlan::compile_with_dot_wildcards(
                &rel_glob,
                p,
                include_ignored,
                collector.scope(),
            )?;
            let stats = if std::fs::metadata(&root).is_ok_and(|m| m.is_dir()) {
                walk_dir(
                    collector,
                    &root,
                    synthesized_dot,
                    Some(&plan),
                    include_ignored,
                )?
            } else {
                WalkStats::default()
            };
            let dot_plan = if stats.matched == 0 && !include_ignored {
                Some(GlobPlan::compile_with_dot_wildcards(
                    &rel_glob,
                    p,
                    true,
                    collector.scope(),
                )?)
            } else {
                None
            };
            check_zero_match(
                collector,
                p,
                &root,
                Some(&plan),
                dot_plan.as_ref(),
                include_ignored,
                &stats,
            )?;
        } else {
            collector.push_explicit(p)?;
        }
        // Keep the user's argument order; sort only within each expanded group.
        collector.sort_group(start);
    }
    Ok(())
}

#[derive(Default)]
struct ContextCollector {
    seen: HashSet<PathBuf>,
    entries: Vec<(String, String)>,
    /// Files and bytes pulled in by directory/glob expansion. Explicitly listed
    /// files are not counted, so the caps only bound what a walk can pull in.
    expanded_files: usize,
    total_bytes: usize,
    #[cfg(test)]
    visited_paths: Vec<PathBuf>,
}

impl ContextCollector {
    fn check_caps(&self, added_bytes: usize) -> Result<()> {
        if self.expanded_files >= MAX_CONTEXT_FILES {
            bail!(
                "context exceeds maximum of {MAX_CONTEXT_FILES} files; narrow the directory or glob pattern"
            );
        }
        if self.total_bytes.saturating_add(added_bytes) > MAX_CONTEXT_BYTES {
            bail!(
                "context exceeds maximum of {} KiB ({MAX_CONTEXT_BYTES} bytes); narrow the directory or glob pattern",
                MAX_CONTEXT_BYTES / 1024
            );
        }
        Ok(())
    }

    #[cfg(test)]
    fn walk_dir(
        &mut self,
        root: &Path,
        strip_dot_prefix: bool,
        plan: Option<&GlobPlan>,
        opts: ContextOptions,
    ) -> Result<WalkStats> {
        walk_dir(self, root, strip_dot_prefix, plan, opts.include_ignored)
    }
}

impl PathExpansionCollector for ContextCollector {
    fn scope(&self) -> &'static str {
        "context"
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn push_explicit(&mut self, path: &Path) -> Result<()> {
        let body = std::fs::read_to_string(path)
            .with_context(|| format!("reading context file {}", path.display()))?;
        let canon = normalize_target_path(path);
        if !self.seen.insert(canon) {
            return Ok(());
        }
        self.entries.push((path.display().to_string(), body));
        Ok(())
    }

    /// Read a file found via directory/glob walk; returns whether the file
    /// matched (or was already seen), was skipped as binary/non-UTF-8, or was unreadable.
    fn push_expanded(
        &mut self,
        path: &Path,
        rel: String,
        strip_dot_prefix: bool,
    ) -> Result<ExpandedOutcome> {
        let canon = normalize_target_path(path);
        if self.seen.contains(&canon) {
            return Ok(ExpandedOutcome::Matched);
        }
        let (file, mut buf) = match open_and_sniff_text_prefix(path) {
            TextPrefixOutcome::Text { file, buf } => (file, buf),
            TextPrefixOutcome::NonText => return Ok(ExpandedOutcome::SkippedNonText),
            TextPrefixOutcome::Unreadable => return Ok(ExpandedOutcome::SkippedUnreadable),
        };
        self.check_caps(0)?;
        let remaining = MAX_CONTEXT_BYTES.saturating_sub(self.total_bytes);
        if file
            .metadata()
            .is_ok_and(|meta| meta.len() > remaining as u64)
        {
            self.check_caps(MAX_CONTEXT_BYTES.saturating_add(1))?;
        }
        let limit = remaining.saturating_sub(buf.len()).saturating_add(1) as u64;
        if std::io::Read::read_to_end(&mut std::io::Read::take(file, limit), &mut buf).is_err() {
            return Ok(ExpandedOutcome::SkippedUnreadable);
        }
        if buf.contains(&0) {
            return Ok(ExpandedOutcome::SkippedNonText);
        }
        self.check_caps(buf.len())?;
        let Ok(body) = String::from_utf8(buf) else {
            return Ok(ExpandedOutcome::SkippedNonText);
        };
        let display = if strip_dot_prefix {
            rel
        } else {
            path.display().to_string()
        };
        self.seen.insert(canon);
        self.expanded_files += 1;
        self.total_bytes += body.len();
        self.entries.push((display, body));
        Ok(ExpandedOutcome::Matched)
    }

    fn sort_group(&mut self, start: usize) {
        self.entries[start..].sort_by(|a, b| a.0.cmp(&b.0));
    }

    #[cfg(test)]
    fn record_visited(&mut self, path: &Path) {
        self.visited_paths.push(path.to_path_buf());
    }
}

fn read_context_sync(paths: &[PathBuf], opts: ContextOptions) -> Result<Vec<(String, String)>> {
    let mut collector = ContextCollector::default();
    expand_paths_sync(&mut collector, paths, opts.include_ignored)?;
    Ok(collector.entries)
}

const CONTEXT_URL_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_CONTEXT_URL_REDIRECTS: usize = 5;

fn is_context_url(path: &Path) -> Option<&str> {
    let s = path.to_str()?;
    let b = s.as_bytes();
    let http = b
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case(b"http://"));
    let https = b
        .get(..8)
        .is_some_and(|p| p.eq_ignore_ascii_case(b"https://"));
    (http || https).then_some(s)
}

fn is_allowed_ip(ip: std::net::IpAddr, allow_loopback: bool) -> bool {
    let ok_v4 = |v4: std::net::Ipv4Addr| {
        if v4.is_loopback() {
            return allow_loopback;
        }
        let [a, b, c, _] = v4.octets();
        let bad = v4.is_private() || v4.is_link_local() || v4.is_broadcast() || v4.is_multicast();
        let reserved = v4.is_documentation() || a == 0 || a >= 240;
        let special = (a == 100 && (b & 0xc0) == 64)
            || (a == 192 && b == 0 && c == 0)
            || (a == 198 && (b & 0xfe) == 18);
        !(bad || reserved || special)
    };
    match ip {
        std::net::IpAddr::V4(v4) => ok_v4(v4),
        std::net::IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or_else(
            || {
                let s = v6.segments();
                (v6.is_loopback() && allow_loopback)
                    || ((s[0] & 0xe000) == 0x2000 && !(s[0] == 0x2001 && s[1] == 0x0db8))
            },
            ok_v4,
        ),
    }
}

async fn resolve_and_validate_url(
    url: &reqwest::Url,
    allow_loopback: bool,
) -> Result<(String, Option<Vec<std::net::SocketAddr>>)> {
    if !matches!(url.scheme(), "http" | "https") {
        bail!("unsupported context URL scheme in {url}");
    }
    let host = url.host_str().context("context URL missing host")?;
    let port = url
        .port_or_known_default()
        .context("context URL missing port")?;
    let clean = host.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = clean.parse::<std::net::IpAddr>() {
        if !is_allowed_ip(ip, allow_loopback) {
            bail!("context URL {url} blocked by SSRF guard: non-global IP {ip}");
        }
        return Ok((host.to_string(), None));
    }
    let addrs: Vec<_> = tokio::net::lookup_host((clean, port)).await?.collect();
    if addrs.is_empty() {
        bail!("resolving {host}: no addresses returned");
    }
    if let Some(bad) = addrs
        .iter()
        .find(|a| !is_allowed_ip(a.ip(), allow_loopback))
    {
        bail!(
            "context URL {url} blocked by SSRF guard: {host} resolved to {}",
            bad.ip()
        );
    }
    Ok((host.to_string(), Some(addrs)))
}

fn is_text_media_type(mime: &str) -> bool {
    const SUBS: &str = "json xml xhtml+xml javascript ecmascript yaml x-yaml toml sql graphql x-sh x-www-form-urlencoded";
    mime.starts_with("text/")
        || mime.strip_prefix("application/").is_some_and(|sub| {
            sub.ends_with("+json") || sub.ends_with("+xml") || SUBS.split(' ').any(|s| s == sub)
        })
}

fn strip_html_to_text(html: &str) -> String {
    const BLOCKS: &str = "p div br li tr h1 h2 h3 h4 h5 h6 section article header footer nav main pre blockquote hr dt dd table ul ol title";
    let (mut raw, b, mut i) = (
        String::with_capacity(html.len().min(4096)),
        html.as_bytes(),
        0,
    );
    while i < b.len() {
        if b[i..].starts_with(b"<!--") {
            i = html[i + 4..].find("-->").map_or(b.len(), |p| i + p + 7);
        } else if b[i] == b'<' {
            let (mut j, mut q) = (i + 1, None);
            while j < b.len() && (q.is_some() || b[j] != b'>') {
                q = match (q, b[j]) {
                    (Some(c), x) if c == x => None,
                    (None, x @ (b'"' | b'\'')) => Some(x),
                    (cur, _) => cur,
                };
                j += 1;
            }
            let tag = html[i + 1..j].trim_start();
            let name = tag
                .trim_start_matches('/')
                .split(|c: char| c.is_ascii_whitespace() || c == '/')
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            i = (j + 1).min(b.len());
            if !tag.starts_with('/') && matches!(name.as_str(), "script" | "style" | "noscript") {
                let end = format!("</{name}");
                i = html[i..]
                    .to_ascii_lowercase()
                    .find(&end)
                    .map_or(b.len(), |p| {
                        let a = i + p + end.len();
                        html[a..].find('>').map_or(b.len(), |k| a + k + 1)
                    });
                raw.push('\n');
            } else {
                raw.push(if BLOCKS.split(' ').any(|t| t == name) {
                    '\n'
                } else {
                    ' '
                });
            }
        } else {
            let ch = html[i..].chars().next().unwrap();
            raw.push(ch);
            i += ch.len_utf8();
        }
    }
    let decoded = [
        ("&nbsp;", " "),
        ("&lt;", "<"),
        ("&gt;", ">"),
        ("&quot;", "\""),
        ("&#39;", "'"),
        ("&apos;", "'"),
        ("&amp;", "&"),
    ]
    .into_iter()
    .fold(raw, |s, (from, to)| s.replace(from, to));
    decoded
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

async fn fetch_context_url(raw_url: &str) -> Result<String> {
    // Test-only escape hatch for the SSRF guard: ignored in release builds so
    // an inherited environment variable can't open loopback to context fetches.
    let allow_loopback = cfg!(debug_assertions)
        && std::env::var("MERCURY_TEST_ALLOW_LOOPBACK_CONTEXT")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let timeout = std::env::var("MERCURY_TEST_CONTEXT_URL_TIMEOUT_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok().filter(|&ms| ms > 0))
        .map_or(CONTEXT_URL_TIMEOUT, Duration::from_millis);
    let fetch = async {
        let mut cur = reqwest::Url::parse(raw_url)
            .with_context(|| format!("invalid context URL {raw_url}"))?;
        let mut resp = None;
        for hop in 0..=MAX_CONTEXT_URL_REDIRECTS {
            let (host, pinned) = resolve_and_validate_url(&cur, allow_loopback).await?;
            let mut b = reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .no_proxy()
                .timeout(timeout);
            if let Some(addrs) = pinned {
                b = b.resolve_to_addrs(&host, &addrs);
            }
            let r = b
                .build()?
                .get(cur.clone())
                .send()
                .await
                .with_context(|| format!("fetching {cur}"))?;
            if r.status().is_redirection() {
                if hop == MAX_CONTEXT_URL_REDIRECTS {
                    bail!(
                        "context URL {raw_url} exceeded max {MAX_CONTEXT_URL_REDIRECTS} redirects"
                    );
                }
                let loc = r
                    .headers()
                    .get(reqwest::header::LOCATION)
                    .and_then(|v| v.to_str().ok())
                    .context("redirect missing Location")?;
                cur = cur
                    .join(loc)
                    .with_context(|| format!("invalid redirect {loc:?}"))?;
                continue;
            }
            resp = Some(r);
            break;
        }
        let mut resp = resp.context("context URL produced no response")?;
        if !resp.status().is_success() {
            bail!(
                "fetching context URL {cur} failed with HTTP {}",
                resp.status()
            );
        }
        let mime = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .map(|ct| {
                ct.split(';')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_ascii_lowercase()
            });
        if mime.as_deref().is_some_and(|m| !is_text_media_type(m)) {
            bail!(
                "context URL {cur} returned unsupported content-type '{}'",
                mime.as_deref().unwrap_or("")
            );
        }
        if resp
            .content_length()
            .is_some_and(|n| n > MAX_CONTEXT_BYTES as u64)
        {
            bail!(
                "context URL {cur} exceeds {} KiB ({MAX_CONTEXT_BYTES} bytes)",
                MAX_CONTEXT_BYTES / 1024
            );
        }
        let mut buf = Vec::new();
        while let Some(chunk) = resp
            .chunk()
            .await
            .with_context(|| format!("reading {cur}"))?
        {
            if buf.len().saturating_add(chunk.len()) > MAX_CONTEXT_BYTES {
                bail!(
                    "context URL {cur} exceeds {} KiB ({MAX_CONTEXT_BYTES} bytes)",
                    MAX_CONTEXT_BYTES / 1024
                );
            }
            if chunk.contains(&0) {
                bail!("context URL {cur} returned binary payload");
            }
            buf.extend_from_slice(&chunk);
        }
        let text = String::from_utf8(buf)
            .map_err(|_| anyhow::anyhow!("context URL {cur} returned non-UTF-8 payload"))?;
        Ok(
            if matches!(mime.as_deref(), Some("text/html" | "application/xhtml+xml")) {
                strip_html_to_text(&text)
            } else {
                text
            },
        )
    };
    tokio::time::timeout(timeout, fetch).await.map_err(|_| {
        anyhow::anyhow!(
            "fetching context URL {raw_url} timed out after {:.1}s",
            timeout.as_secs_f64()
        )
    })?
}

/// Validate glob syntax and URL policy for context paths without reading
/// file contents from disk or fetching remote URLs.
pub(crate) fn validate_context_globs(paths: &[PathBuf], opts: ContextOptions) -> Result<()> {
    for p in paths {
        if let Some(url) = is_context_url(p) {
            if !opts.allow_urls {
                return Err(UsageError::new(format!(
                    "remote context URLs are disabled by policy: {url}"
                ))
                .into());
            }
            continue;
        }
        if has_glob_meta(&p.to_string_lossy()) {
            let (_root, _synthesized_dot, rel_glob) = split_glob_path(p);
            if let Err(err) =
                GlobPlan::compile_with_dot_wildcards(&rel_glob, p, opts.include_ignored, "context")
            {
                // Only treat as an invalid glob if it is not an existing literal file/dir.
                if std::fs::metadata(p).is_err() {
                    return Err(err);
                }
            }
        }
    }
    Ok(())
}

/// Read `--context` files, directories, glob patterns, or HTTP(S) URLs as `(source, body)` pairs.
pub async fn read_context(paths: &[PathBuf]) -> Result<Vec<(String, String)>> {
    read_context_with_options(paths, ContextOptions::default()).await
}

/// Read `--context` files, directories, glob patterns, or HTTP(S) URLs with explicit options.
pub async fn read_context_with_options(
    paths: &[PathBuf],
    opts: ContextOptions,
) -> Result<Vec<(String, String)>> {
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    if !paths.iter().any(|p| is_context_url(p).is_some()) {
        let paths = paths.to_vec();
        return tokio::task::spawn_blocking(move || read_context_sync(&paths, opts))
            .await
            .context("context reader task panicked")?;
    }
    if !opts.allow_urls {
        let url = paths
            .iter()
            .find_map(|p| is_context_url(p))
            .unwrap_or_default();
        return Err(
            UsageError::new(format!("remote context URLs are disabled by policy: {url}")).into(),
        );
    }
    let (mut collector, mut seen_urls, mut local) =
        (ContextCollector::default(), HashSet::new(), Vec::new());
    for path in paths.iter().map(Some).chain(std::iter::once(None)) {
        let url = path.and_then(|p| is_context_url(p));
        if (url.is_some() || path.is_none()) && !local.is_empty() {
            let batch = std::mem::take(&mut local);
            let inc = opts.include_ignored;
            collector = tokio::task::spawn_blocking(move || {
                expand_paths_sync(&mut collector, &batch, inc)?;
                Ok::<_, anyhow::Error>(collector)
            })
            .await
            .context("context reader task panicked")??;
        }
        if let Some(u) = url {
            if seen_urls.insert(u.to_string()) {
                let body = fetch_context_url(u).await?;
                collector.entries.push((u.to_string(), body));
            }
        } else if let Some(p) = path {
            local.push(p.clone());
        }
    }
    Ok(collector.entries)
}

/// Incremental UTF-8 validator across chunk boundaries using a 3-byte trailing carry.
#[derive(Default)]
struct Utf8StreamValidator {
    carry: [u8; 4],
    carry_len: usize,
}

impl Utf8StreamValidator {
    fn push(&mut self, mut chunk: &[u8]) -> bool {
        if chunk.is_empty() {
            return true;
        }
        if self.carry_len > 0 {
            let take = chunk.len().min(self.carry.len() - self.carry_len);
            self.carry[self.carry_len..self.carry_len + take].copy_from_slice(&chunk[..take]);
            let combined_len = self.carry_len + take;
            match std::str::from_utf8(&self.carry[..combined_len]) {
                Ok(_) => {
                    self.carry_len = 0;
                    chunk = &chunk[take..];
                }
                Err(e) => {
                    if e.error_len().is_some() {
                        return false;
                    }
                    let valid = e.valid_up_to();
                    if valid == 0 {
                        self.carry_len = combined_len;
                        return true;
                    }
                    let consumed_from_chunk = valid - self.carry_len;
                    self.carry_len = 0;
                    chunk = &chunk[consumed_from_chunk..];
                }
            }
        }
        match std::str::from_utf8(chunk) {
            Ok(_) => true,
            Err(e) => {
                if e.error_len().is_some() {
                    return false;
                }
                let tail = &chunk[e.valid_up_to()..];
                self.carry[..tail.len()].copy_from_slice(tail);
                self.carry_len = tail.len();
                true
            }
        }
    }

    fn finish(&self) -> bool {
        self.carry_len == 0
    }
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    let Some((&first, rest)) = needle.split_first() else {
        return true;
    };
    if rest.is_empty() {
        return haystack.contains(&first);
    }
    let mut i = 0;
    while i + needle.len() <= haystack.len() {
        let Some(pos) = haystack[i..=haystack.len() - needle.len()]
            .iter()
            .position(|&b| b == first)
        else {
            return false;
        };
        i += pos;
        if &haystack[i + 1..i + needle.len()] == rest {
            return true;
        }
        i += 1;
    }
    false
}

struct TargetCollector<'a> {
    seen_all: HashSet<PathBuf>,
    seen_expanded: HashSet<PathBuf>,
    paths: Vec<PathBuf>,
    expanded_files: usize,
    max_expanded_files: usize,
    max_scan_bytes: u64,
    has_explicit: bool,
    scan_buf: Vec<u8>,
    overlap: Vec<u8>,
    fill_marker: Option<&'a str>,
}

impl<'a> TargetCollector<'a> {
    fn new(max_expanded_files: usize, max_scan_bytes: u64, fill_marker: Option<&'a str>) -> Self {
        Self {
            seen_all: HashSet::new(),
            seen_expanded: HashSet::new(),
            paths: Vec::new(),
            expanded_files: 0,
            max_expanded_files,
            max_scan_bytes,
            has_explicit: false,
            scan_buf: Vec::new(),
            overlap: Vec::new(),
            fill_marker,
        }
    }

    fn scan_file_for_marker(&mut self, path: &Path, marker: &str) -> ExpandedOutcome {
        let Ok(file) = std::fs::File::open(path) else {
            return ExpandedOutcome::SkippedUnreadable;
        };
        if file
            .metadata()
            .is_ok_and(|meta| meta.len() > self.max_scan_bytes)
        {
            return ExpandedOutcome::SkippedOversized;
        }
        if self.scan_buf.len() != MARKER_SCAN_CHUNK_BYTES {
            self.scan_buf.resize(MARKER_SCAN_CHUNK_BYTES, 0);
        }
        self.overlap.clear();

        let marker_bytes = marker.as_bytes();
        let overlap_max = marker_bytes.len().saturating_sub(1);
        let mut found_marker = marker_bytes.is_empty();
        let mut utf8 = Utf8StreamValidator::default();
        let mut reader = std::io::Read::take(file, self.max_scan_bytes.saturating_add(1));
        let mut total_read: u64 = 0;

        loop {
            let n = match std::io::Read::read(&mut reader, &mut self.scan_buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => return ExpandedOutcome::SkippedUnreadable,
            };
            total_read = total_read.saturating_add(n as u64);
            if total_read > self.max_scan_bytes {
                return ExpandedOutcome::SkippedOversized;
            }
            let chunk = &self.scan_buf[..n];
            if chunk.contains(&0) || !utf8.push(chunk) {
                return ExpandedOutcome::SkippedNonText;
            }
            if !found_marker {
                if !self.overlap.is_empty() {
                    let prefix_len = chunk.len().min(overlap_max);
                    self.overlap.extend_from_slice(&chunk[..prefix_len]);
                    if contains_subslice(&self.overlap, marker_bytes) {
                        found_marker = true;
                        self.overlap.clear();
                    }
                }
                if !found_marker && contains_subslice(chunk, marker_bytes) {
                    found_marker = true;
                    self.overlap.clear();
                }
                if !found_marker && overlap_max > 0 {
                    if chunk.len() >= overlap_max {
                        self.overlap.clear();
                        self.overlap
                            .extend_from_slice(&chunk[chunk.len() - overlap_max..]);
                    } else if self.overlap.is_empty() {
                        self.overlap.extend_from_slice(chunk);
                    } else if self.overlap.len() > overlap_max {
                        let excess = self.overlap.len() - overlap_max;
                        self.overlap.drain(..excess);
                    }
                }
            }
        }

        if !utf8.finish() {
            return ExpandedOutcome::SkippedNonText;
        }
        if found_marker {
            ExpandedOutcome::Matched
        } else {
            ExpandedOutcome::SkippedUnmarked
        }
    }
}

impl PathExpansionCollector for TargetCollector<'_> {
    fn scope(&self) -> &'static str {
        "target"
    }

    fn fill_marker(&self) -> Option<&str> {
        self.fill_marker
    }

    fn max_scan_bytes(&self) -> u64 {
        self.max_scan_bytes
    }

    fn len(&self) -> usize {
        self.paths.len()
    }

    fn push_explicit(&mut self, path: &Path) -> Result<()> {
        let canon = normalize_target_path(path);
        // Preserve duplicate explicit literal arguments (e.g. `a.rs ./a.rs`) so
        // `duplicate_targets` still rejects them, while deduplicating overlaps
        // with already-expanded directories or globs.
        if self.seen_expanded.contains(&canon) {
            return Ok(());
        }
        self.seen_all.insert(canon);
        self.has_explicit = true;
        self.paths.push(path.to_path_buf());
        Ok(())
    }

    fn push_expanded(
        &mut self,
        path: &Path,
        rel: String,
        strip_dot_prefix: bool,
    ) -> Result<ExpandedOutcome> {
        let mut canon = None;
        if self.has_explicit {
            let c = normalize_target_path(path);
            if self.seen_all.contains(&c) {
                return Ok(ExpandedOutcome::Matched);
            }
            canon = Some(c);
        }
        if let Some(marker) = self.fill_marker {
            match self.scan_file_for_marker(path, marker) {
                ExpandedOutcome::Matched => {}
                other => return Ok(other),
            }
        } else {
            match open_and_sniff_text_prefix(path) {
                TextPrefixOutcome::Text { .. } => {}
                TextPrefixOutcome::NonText => return Ok(ExpandedOutcome::SkippedNonText),
                TextPrefixOutcome::Unreadable => return Ok(ExpandedOutcome::SkippedUnreadable),
            }
        }
        let canon = canon.unwrap_or_else(|| normalize_target_path(path));
        if self.seen_all.contains(&canon) {
            return Ok(ExpandedOutcome::Matched);
        }
        if self.expanded_files >= self.max_expanded_files {
            bail!(
                "target expansion exceeds maximum of {} files; narrow the directory or glob pattern, or name the files yourself (an unquoted shell glob does)",
                self.max_expanded_files
            );
        }
        let pushed_path = if strip_dot_prefix {
            PathBuf::from(rel)
        } else {
            path.to_path_buf()
        };
        self.seen_all.insert(canon.clone());
        self.seen_expanded.insert(canon);
        self.expanded_files += 1;
        self.paths.push(pushed_path);
        Ok(ExpandedOutcome::Matched)
    }

    fn sort_group(&mut self, start: usize) {
        self.paths[start..].sort_by(|a, b| a.to_string_lossy().cmp(&b.to_string_lossy()));
    }
}

fn expand_targets_sync(paths: &[PathBuf], opts: &TargetOptions) -> Result<Vec<PathBuf>> {
    let mut collector = TargetCollector::new(
        opts.max_expanded_files,
        opts.max_scan_bytes,
        opts.fill_marker.as_deref(),
    );
    expand_paths_sync(&mut collector, paths, opts.include_ignored)?;
    Ok(collector.paths)
}

/// Expand target file, directory, and glob arguments into concrete file paths.
pub async fn expand_targets(paths: &[PathBuf], opts: TargetOptions) -> Result<Vec<PathBuf>> {
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    let paths = paths.to_vec();
    tokio::task::spawn_blocking(move || expand_targets_sync(&paths, &opts))
        .await
        .context("target expander task panicked")?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn verify_reports_exit_status() {
        let ok = run_verify("exit 0", Duration::from_secs(10)).await;
        assert!(ok.passed);
        let bad = run_verify("echo boom && exit 3", Duration::from_secs(10)).await;
        assert!(!bad.passed);
        assert_eq!(bad.exit_code, Some(3));
        assert!(bad.output_tail.contains("boom"));
    }

    #[tokio::test]
    async fn atomic_write_replaces_content() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("f.txt");
        std::fs::write(&p, "old").unwrap();
        write_atomic(&p, "new").await.unwrap();
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "new");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn atomic_write_private_tightens_existing_0644_while_write_atomic_preserves_it() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let priv_path = dir.path().join("private.toml");
        let pub_path = dir.path().join("public.toml");
        std::fs::write(&priv_path, "old-secret").unwrap();
        std::fs::write(&pub_path, "old-public").unwrap();
        std::fs::set_permissions(&priv_path, std::fs::Permissions::from_mode(0o644)).unwrap();
        std::fs::set_permissions(&pub_path, std::fs::Permissions::from_mode(0o644)).unwrap();

        write_atomic_private(&priv_path, "new-secret")
            .await
            .unwrap();
        write_atomic(&pub_path, "new-public").await.unwrap();

        assert_eq!(std::fs::read_to_string(&priv_path).unwrap(), "new-secret");
        assert_eq!(std::fs::read_to_string(&pub_path).unwrap(), "new-public");
        let priv_mode = std::fs::metadata(&priv_path).unwrap().permissions().mode() & 0o777;
        let pub_mode = std::fs::metadata(&pub_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(priv_mode, 0o600, "expected 0o600, got {priv_mode:o}");
        assert_eq!(pub_mode, 0o644, "expected 0o644, got {pub_mode:o}");
    }

    #[tokio::test]
    async fn atomic_write_creates_missing_parents_and_rejects_directory() {
        let dir = tempfile::tempdir().unwrap();
        let nested = dir.path().join("a").join("b").join("out.txt");
        write_atomic(&nested, "hello").await.unwrap();
        assert_eq!(std::fs::read_to_string(&nested).unwrap(), "hello");

        let existing_dir = dir.path().join("existing_dir");
        std::fs::create_dir(&existing_dir).unwrap();
        let err = write_atomic(&existing_dir, "nope").await.unwrap_err();
        assert!(format!("{err:#}").contains("directory"), "err: {err:#}");
        // Must not leave temporary files in parent dir.
        let temp_count = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains("mercury-tmp"))
            .count();
        assert_eq!(temp_count, 0);
    }

    #[test]
    fn validate_output_path_checks_targets_without_touching_disk() {
        let dir = tempfile::tempdir().unwrap();

        // Empty and nameless paths fail with UsageError.
        for bad in [
            Path::new(""),
            Path::new("."),
            Path::new(".."),
            Path::new("sub/"),
        ] {
            let err = validate_output_path(bad).unwrap_err();
            assert!(
                err.chain().any(|c| c.is::<UsageError>()),
                "expected UsageError for {}, got: {err:#}",
                bad.display()
            );
        }

        // Existing directory fails with UsageError.
        let sub = dir.path().join("sub");
        std::fs::create_dir(&sub).unwrap();
        let err = validate_output_path(&sub).unwrap_err();
        assert!(err.chain().any(|c| c.is::<UsageError>()));

        // Non-directory ancestor fails with UsageError.
        let blocker = dir.path().join("blocker");
        std::fs::write(&blocker, "not a dir").unwrap();
        for bad in [blocker.join("child.rs"), blocker.join("deep/child.rs")] {
            let err = validate_output_path(&bad).unwrap_err();
            assert!(err.chain().any(|c| c.is::<UsageError>()));
        }

        // Missing parent directories are allowed and not created by validation.
        let missing_parent = dir.path().join("will_not_be_created");
        let nested = missing_parent.join("deep").join("file.rs");
        assert!(validate_output_path(&nested).is_ok());
        assert!(!missing_parent.exists());

        // Existing regular file is allowed.
        assert!(validate_output_path(&blocker).is_ok());

        // Symlink pointing to a directory fails via metadata lookup with UsageError.
        #[cfg(unix)]
        {
            let link_to_dir = dir.path().join("link_to_dir");
            std::os::unix::fs::symlink(&sub, &link_to_dir).unwrap();
            let err = validate_output_path(&link_to_dir).unwrap_err();
            assert!(err.chain().any(|c| c.is::<UsageError>()));

            let link_to_file = dir.path().join("link_to_file");
            std::os::unix::fs::symlink(&blocker, &link_to_file).unwrap();
            assert!(validate_output_path(&link_to_file).is_ok());
            let err = validate_output_path(&link_to_file.join("nested.rs")).unwrap_err();
            assert!(err.chain().any(|c| c.is::<UsageError>()));
        }
    }

    #[test]
    fn glob_to_regex_invalid_character_range_returns_usage_error() {
        let err = glob_to_regex("[z-a]", Path::new("[z-a]"), false, "context").unwrap_err();
        assert!(
            err.chain().any(|c| c.is::<UsageError>()),
            "expected UsageError for invalid glob, got: {err:#}"
        );
        assert!(
            err.to_string()
                .contains("invalid context glob pattern `[z-a]`"),
            "got: {err}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn valid_pgid_rejects_invalid_pids() {
        assert_eq!(valid_pgid(None), None);
        assert_eq!(valid_pgid(Some(0)), None);
        assert_eq!(valid_pgid(Some(u32::MAX)), None);
        assert_eq!(valid_pgid(Some(4242)), Some(4242));
    }

    /// A killed descendant can linger as a zombie until init reaps it (slow in
    /// some containers); treat zombies as dead.
    #[cfg(unix)]
    fn pid_alive(pid: libc::pid_t) -> bool {
        // SAFETY: signal 0 only probes for existence.
        if unsafe { libc::kill(pid, 0) } != 0 {
            return false;
        }
        match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
            Ok(stat) => stat
                .rsplit_once(") ")
                .map(|(_, rest)| !rest.starts_with('Z'))
                .unwrap_or(true),
            Err(_) => !cfg!(target_os = "linux"),
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn verify_timeout_kills_descendant_processes() {
        let dir = tempfile::tempdir().unwrap();
        let pid_file = dir.path().join("child.pid");
        let cmd = format!("sleep 30 & echo $! > '{}'; wait", pid_file.display());
        let report = run_verify(&cmd, Duration::from_millis(300)).await;
        assert!(!report.passed);
        assert_eq!(report.exit_code, None);
        assert!(report.output_tail.contains("timed out"));

        let pid_str = std::fs::read_to_string(&pid_file)
            .expect("descendant should have written its PID before timeout");
        let pid: libc::pid_t = pid_str.trim().parse().expect("valid descendant PID");
        assert!(!pid_alive(pid), "descendant process {pid} should be dead");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn verify_timeout_sigkills_sigterm_ignoring_descendant() {
        let dir = tempfile::tempdir().unwrap();
        let pid_file = dir.path().join("stubborn.pid");
        let cmd = format!(
            "sh -c 'trap \"\" TERM; sleep 30' & echo $! > '{}'; wait",
            pid_file.display()
        );
        let report = run_verify(&cmd, Duration::from_millis(300)).await;
        assert!(!report.passed);
        assert_eq!(report.exit_code, None);
        assert!(report.output_tail.contains("timed out"));

        let pid_str = std::fs::read_to_string(&pid_file)
            .expect("stubborn descendant should have written its PID before timeout");
        let pid: libc::pid_t = pid_str.trim().parse().expect("valid descendant PID");
        assert!(
            !pid_alive(pid),
            "SIGTERM-ignoring descendant {pid} should be SIGKILLed"
        );
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn verify_timeout_reports_timeout() {
        let report = run_verify("ping -n 10 127.0.0.1 >nul", Duration::from_millis(300)).await;
        assert!(!report.passed);
        assert_eq!(report.exit_code, None);
        assert!(report.output_tail.contains("timed out"));
    }

    #[tokio::test]
    async fn read_tail_lines_truncates_to_last_n_lines() {
        let input = (1..=60).map(|i| format!("line-{i}\n")).collect::<String>();
        let lines = read_tail_lines(input.as_bytes(), VERIFY_TAIL_LINES, MAX_VERIFY_LINE_BYTES)
            .await
            .unwrap();
        assert_eq!(lines.len(), VERIFY_TAIL_LINES);
        assert_eq!(lines.front().map(String::as_str), Some("line-21"));
        assert_eq!(lines.back().map(String::as_str), Some("line-60"));
    }

    #[tokio::test]
    async fn read_tail_lines_caps_oversized_lines_and_keeps_following() {
        let mut input = vec![b'a'; 20];
        input.push(b'\n');
        input.extend_from_slice(b"short\r\n");
        input.extend_from_slice(&[b'b'; 15]);
        let lines = read_tail_lines(input.as_slice(), VERIFY_TAIL_LINES, 8)
            .await
            .unwrap();
        assert_eq!(
            lines.into_iter().collect::<Vec<_>>(),
            vec!["aaaaaaaa", "short", "bbbbbbbb"]
        );
    }

    #[tokio::test]
    async fn read_tail_lines_handles_crlf_and_invalid_utf8() {
        let input: &[u8] = b"first\r\nsecond \xff\xfe end\r\nthird";
        let lines = read_tail_lines(input, VERIFY_TAIL_LINES, MAX_VERIFY_LINE_BYTES)
            .await
            .unwrap();
        assert_eq!(
            lines.into_iter().collect::<Vec<_>>(),
            vec!["first", "second \u{FFFD}\u{FFFD} end", "third"]
        );
    }

    #[tokio::test]
    async fn verify_truncates_output_to_40_lines() {
        let cmd = if cfg!(windows) {
            "for /L %i in (1,1,60) do @echo line-%i"
        } else {
            "i=1; while [ $i -le 60 ]; do echo \"line-$i\"; i=$((i+1)); done"
        };
        let report = run_verify(cmd, Duration::from_secs(10)).await;
        assert!(report.passed);
        let lines: Vec<&str> = report.output_tail.lines().collect();
        assert_eq!(lines.len(), VERIFY_TAIL_LINES);
        assert_eq!(lines.first().copied(), Some("line-21"));
        assert_eq!(lines.last().copied(), Some("line-60"));
    }

    #[tokio::test]
    async fn verify_combines_stdout_and_stderr_on_nonzero_exit() {
        let cmd = "echo out-line && echo err-line 1>&2 && exit 5";
        let report = run_verify(cmd, Duration::from_secs(10)).await;
        assert!(!report.passed);
        assert_eq!(report.exit_code, Some(5));
        let lines: Vec<&str> = report.output_tail.lines().map(str::trim).collect();
        assert_eq!(lines, vec!["out-line", "err-line"]);
    }

    #[tokio::test]
    async fn verify_timeout_silent_keeps_only_timeout_message() {
        let cmd = if cfg!(windows) {
            "ping -n 10 127.0.0.1 >nul"
        } else {
            "sleep 10"
        };
        let report = run_verify(cmd, Duration::from_millis(200)).await;
        assert!(!report.passed);
        assert_eq!(report.exit_code, None);
        assert_eq!(report.output_tail, "timed out after 0s");
    }

    #[tokio::test]
    async fn verify_timeout_preserves_stdout_and_stderr() {
        let cmd = if cfg!(windows) {
            "(echo out-line)& (echo err-line 1>&2)& <nul set /p =partial-line& ping -n 10 127.0.0.1 >nul"
        } else {
            "printf 'out-line\\n'; printf 'err-line\\n' >&2; printf 'partial-line'; sleep 10"
        };
        let report = run_verify(cmd, Duration::from_millis(500)).await;
        assert!(!report.passed);
        assert_eq!(report.exit_code, None);
        let lines: Vec<&str> = report.output_tail.lines().map(str::trim).collect();
        assert_eq!(lines.first().copied(), Some("timed out after 0s"));
        assert!(
            lines.contains(&"out-line"),
            "missing stdout line: {:?}",
            lines
        );
        assert!(
            lines.contains(&"partial-line"),
            "missing partial stdout line: {:?}",
            lines
        );
        assert!(
            lines.contains(&"err-line"),
            "missing stderr line: {:?}",
            lines
        );
    }

    #[tokio::test]
    async fn verify_timeout_truncates_captured_output_to_40_lines() {
        let cmd = if cfg!(windows) {
            "(for /L %i in (1,1,60) do @echo line-%i)& ping -n 10 127.0.0.1 >nul"
        } else {
            "i=1; while [ $i -le 60 ]; do echo \"line-$i\"; i=$((i+1)); done; sleep 10"
        };
        let report = run_verify(cmd, Duration::from_millis(500)).await;
        assert!(!report.passed);
        assert_eq!(report.exit_code, None);
        let lines: Vec<&str> = report.output_tail.lines().map(str::trim).collect();
        assert_eq!(lines.first().copied(), Some("timed out after 0s"));
        let captured = &lines[1..];
        assert_eq!(captured.len(), VERIFY_TAIL_LINES);
        assert_eq!(captured.first().copied(), Some("line-21"));
        assert_eq!(captured.last().copied(), Some("line-60"));
    }

    #[tokio::test]
    async fn drain_tail_task_aborts_stalled_reader_at_deadline() {
        let (mut writer, reader) = tokio::io::duplex(64);
        tokio::io::AsyncWriteExt::write_all(&mut writer, b"stuck-line\n")
            .await
            .unwrap();
        // Keep `writer` alive so `read_tail_lines` never observes EOF.
        let task = tokio::spawn(async move {
            read_tail_lines(reader, VERIFY_TAIL_LINES, MAX_VERIFY_LINE_BYTES)
                .await
                .unwrap_or_default()
        });
        let started = Instant::now();
        let deadline = tokio::time::Instant::now() + Duration::from_millis(50);
        let lines = drain_tail_task(task, deadline).await;
        assert!(lines.is_empty());
        assert!(started.elapsed() < Duration::from_secs(1));
        drop(writer);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn verify_handles_oversized_line_and_invalid_utf8() {
        let cmd = format!(
            "head -c {} /dev/zero | tr '\\0' 'x'; printf '\\nhello \\377\\376 world\\n'",
            MAX_VERIFY_LINE_BYTES + 4096
        );
        let report = run_verify(&cmd, Duration::from_secs(10)).await;
        assert!(report.passed);
        let lines: Vec<&str> = report.output_tail.lines().collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].len(), MAX_VERIFY_LINE_BYTES);
        assert!(lines[0].bytes().all(|b| b == b'x'));
        assert_eq!(lines[1], "hello \u{FFFD}\u{FFFD} world");
    }

    #[tokio::test]
    async fn read_context_preserves_order_and_error_context() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.txt");
        let b = dir.path().join("b.txt");
        std::fs::write(&a, "first").unwrap();
        std::fs::write(&b, "second").unwrap();

        let got = read_context(&[a.clone(), b.clone()]).await.unwrap();
        assert_eq!(
            got,
            vec![
                (a.display().to_string(), "first".to_string()),
                (b.display().to_string(), "second".to_string()),
            ]
        );

        let missing = dir.path().join("missing.txt");
        let err = read_context(&[a, missing.clone()]).await.unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains(&format!("reading context file {}", missing.display())),
            "got: {msg}"
        );
    }

    #[tokio::test]
    async fn duplicate_targets_detects_aliases_in_input_order() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("sub");
        std::fs::create_dir(&sub).unwrap();
        let file = dir.path().join("target.rs");
        std::fs::write(&file, "fn main() {}\n").unwrap();
        let alias = sub.join("..").join("target.rs");
        let other = dir.path().join("other.rs");
        std::fs::write(&other, "fn other() {}\n").unwrap();

        assert!(duplicate_targets(std::iter::empty()).await.is_empty());
        assert_eq!(duplicate_targets([file.as_path()]).await.len(), 1);

        let dups = duplicate_targets([file.as_path(), other.as_path(), alias.as_path()]).await;
        assert_eq!(dups.len(), 3);
        assert!(dups[0].is_none());
        assert!(dups[1].is_none());
        let err = dups[2]
            .as_ref()
            .expect("alias should be flagged as duplicate");
        assert_eq!(err.first, file);
        assert_eq!(err.second, alias);
    }

    #[tokio::test]
    async fn normalize_target_paths_and_duplicate_targets_from_normalized_match() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("sub");
        std::fs::create_dir(&sub).unwrap();
        let file = dir.path().join("target.rs");
        std::fs::write(&file, "fn main() {}\n").unwrap();
        let alias = sub.join("..").join("target.rs");
        let other = dir.path().join("other.rs");
        std::fs::write(&other, "fn other() {}\n").unwrap();

        assert!(normalize_target_paths(Vec::new()).await.is_empty());

        let inputs = vec![file.clone(), other.clone(), alias.clone()];
        let normalized = normalize_target_paths(inputs.clone()).await;
        assert_eq!(normalized.len(), 3);
        assert_eq!(normalized[0], normalized[2]);
        assert_ne!(normalized[0], normalized[1]);

        let dups = duplicate_targets_from_normalized(&inputs, &normalized);
        assert_eq!(dups.len(), 3);
        assert!(dups[0].is_none());
        assert!(dups[1].is_none());
        let err = dups[2]
            .as_ref()
            .expect("alias should be flagged as duplicate");
        assert_eq!(err.canonical, normalized[0]);
        assert_eq!(err.first, file);
        assert_eq!(err.second, alias);
    }

    #[tokio::test]
    async fn verify_and_rollback_respects_guards() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.txt");
        std::fs::write(&p, "modified").unwrap();

        let no_write = RunOptions {
            write: false,
            verify: Some("exit 1".into()),
            verify_timeout: Duration::from_secs(10),
            ..Default::default()
        };
        assert!(
            verify_and_rollback(&no_write, &[(p.as_path(), Some("orig"))])
                .await
                .is_none()
        );

        let no_verify = RunOptions {
            write: true,
            verify: None,
            verify_timeout: Duration::from_secs(10),
            ..Default::default()
        };
        assert!(
            verify_and_rollback(&no_verify, &[(p.as_path(), Some("orig"))])
                .await
                .is_none()
        );

        let with_verify = RunOptions {
            write: true,
            verify: Some("exit 1".into()),
            verify_timeout: Duration::from_secs(10),
            ..Default::default()
        };
        assert!(verify_and_rollback(&with_verify, &[]).await.is_none());
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "modified");
    }

    #[tokio::test]
    async fn verify_and_rollback_pass_leaves_files_modified() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.txt");
        std::fs::write(&p, "modified").unwrap();
        let opts = RunOptions {
            write: true,
            verify: Some("exit 0".into()),
            verify_timeout: Duration::from_secs(10),
            ..Default::default()
        };

        let outcome = verify_and_rollback(&opts, &[(p.as_path(), Some("original"))])
            .await
            .expect("verify should run");
        assert!(outcome.report.passed);
        assert!(outcome.report.revert_errors.is_empty());
        assert!(outcome.reverted.is_empty());
        assert!(outcome.failed.is_empty());
        assert!(
            serde_json::to_value(&outcome.report)
                .unwrap()
                .get("revert_errors")
                .is_none(),
            "empty revert_errors should be omitted from JSON"
        );
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "modified");
    }

    #[tokio::test]
    async fn verify_and_rollback_fail_reverts_all_written_files() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.txt");
        let b = dir.path().join("b.txt");
        std::fs::write(&a, "new-a").unwrap();
        std::fs::write(&b, "new-b").unwrap();
        let opts = RunOptions {
            write: true,
            verify: Some("exit 2".into()),
            verify_timeout: Duration::from_secs(10),
            ..Default::default()
        };

        let outcome = verify_and_rollback(
            &opts,
            &[(a.as_path(), Some("orig-a")), (b.as_path(), Some("orig-b"))],
        )
        .await
        .expect("verify should run");
        assert!(!outcome.report.passed);
        assert_eq!(outcome.report.exit_code, Some(2));
        assert!(outcome.report.revert_errors.is_empty());
        assert!(outcome.failed.is_empty());
        assert_eq!(outcome.reverted.len(), 2);
        assert!(outcome.reverted.contains(&a));
        assert!(outcome.reverted.contains(&b));
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "orig-a");
        assert_eq!(std::fs::read_to_string(&b).unwrap(), "orig-b");
    }

    #[tokio::test]
    async fn verify_and_rollback_partial_revert_failure_reports_only_restored() {
        let dir = tempfile::tempdir().unwrap();
        let good = dir.path().join("good.txt");
        let blocker = dir.path().join("not_a_dir");
        std::fs::write(&blocker, "file blocking directory").unwrap();
        let missing = blocker.join("bad.txt");
        std::fs::write(&good, "new-good").unwrap();
        let opts = RunOptions {
            write: true,
            verify: Some("exit 1".into()),
            verify_timeout: Duration::from_secs(10),
            ..Default::default()
        };

        let outcome = verify_and_rollback(
            &opts,
            &[
                (missing.as_path(), Some("orig-bad")),
                (good.as_path(), Some("orig-good")),
            ],
        )
        .await
        .expect("verify should run");
        assert!(!outcome.report.passed);
        assert_eq!(outcome.reverted.len(), 1);
        assert!(outcome.reverted.contains(&good));
        assert!(!outcome.reverted.contains(&missing));
        assert_eq!(outcome.failed.len(), 1);
        let failed_err = outcome
            .failed
            .get(&missing)
            .expect("missing path should be in failed map");
        assert!(!failed_err.is_empty());
        assert_eq!(outcome.report.revert_errors.len(), 1);
        assert_eq!(
            outcome.report.revert_errors[0].path,
            missing.display().to_string()
        );
        assert_eq!(outcome.report.revert_errors[0].error, *failed_err);
        let json = serde_json::to_value(&outcome.report).unwrap();
        assert_eq!(
            json["revert_errors"][0]["path"],
            missing.display().to_string()
        );
        assert_eq!(json["revert_errors"][0]["error"], failed_err.as_str());
        assert_eq!(std::fs::read_to_string(&good).unwrap(), "orig-good");
    }

    #[tokio::test]
    async fn commit_staged_writes_with_skips_unchanged_and_deduplicates_rollback_paths() {
        let dir = tempfile::tempdir().unwrap();
        let changed_path = dir.path().join("changed.txt");
        let unchanged_path = dir.path().join("unchanged.txt");
        let failed_path = dir.path().join("failed.txt");
        std::fs::write(&changed_path, "orig-first").unwrap();
        std::fs::write(&unchanged_path, "keep-me").unwrap();
        std::fs::write(&failed_path, "keep-failed").unwrap();

        let make_report =
            |path: &Path, ok: bool, changed: bool, orig: &str, new: &str| FileReport {
                path: path.display().to_string(),
                ok,
                changed,
                written: false,
                reverted: false,
                created: false,
                diff: String::new(),
                error: None,
                error_info: None,
                meta: None,
                dry_run: None,
                new_content: Some(new.to_string()),
                original: Some(orig.to_string()),
            };

        // Guard check: !write and dry_run skip writer and return None.
        let mut guard_report = make_report(&changed_path, true, true, "orig-first", "new");
        let mut guard_entries = vec![(changed_path.as_path(), &mut guard_report)];
        let called = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let called_c = called.clone();
        let no_write = RunOptions {
            write: false,
            verify: Some("exit 1".into()),
            ..Default::default()
        };
        assert!(
            commit_staged_writes_with(&mut guard_entries, &no_write, None, |_, _| {
                let called_c = called_c.clone();
                Box::pin(async move {
                    called_c.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    Ok(())
                })
            })
            .await
            .verify
            .is_none()
        );
        let dry_run = RunOptions {
            write: true,
            dry_run: true,
            verify: Some("exit 1".into()),
            ..Default::default()
        };
        let called_c = called.clone();
        assert!(
            commit_staged_writes_with(&mut guard_entries, &dry_run, None, |_, _| {
                let called_c = called_c.clone();
                Box::pin(async move {
                    called_c.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    Ok(())
                })
            })
            .await
            .verify
            .is_none()
        );
        assert_eq!(called.load(std::sync::atomic::Ordering::SeqCst), 0);

        // Two entries targeting the same changed path (with distinct originals to confirm
        // the first wins during deduplication), plus an unchanged entry and a failed entry.
        let mut first = make_report(&changed_path, true, true, "orig-first", "new-1");
        let mut dup = make_report(&changed_path, true, true, "orig-second", "new-2");
        let mut unchanged = make_report(&unchanged_path, true, false, "keep-me", "ignored");
        let mut failed_rep = make_report(&failed_path, false, true, "keep-failed", "ignored");

        let written_paths = std::sync::Arc::new(std::sync::Mutex::new(Vec::<PathBuf>::new()));
        let written_paths_c = written_paths.clone();
        let opts = RunOptions {
            write: true,
            concurrency: 1,
            verify: Some("exit 1".into()),
            verify_timeout: Duration::from_secs(10),
            ..Default::default()
        };

        let verify = {
            let mut entries = vec![
                (changed_path.as_path(), &mut first),
                (changed_path.as_path(), &mut dup),
                (unchanged_path.as_path(), &mut unchanged),
                (failed_path.as_path(), &mut failed_rep),
            ];
            commit_staged_writes_with(&mut entries, &opts, None, move |path, content| {
                let written_paths_c = written_paths_c.clone();
                let owned = path.to_path_buf();
                Box::pin(async move {
                    written_paths_c.lock().unwrap().push(owned);
                    write_atomic(path, content).await
                })
            })
            .await
            .verify
            .expect("verify should run")
        };

        assert!(!verify.passed);
        assert!(verify.revert_errors.is_empty());
        // Only the ok && changed entries were passed to the writer.
        assert_eq!(
            *written_paths.lock().unwrap(),
            vec![changed_path.clone(), changed_path.clone()]
        );
        // Both duplicate entries are marked reverted and the file was restored to the first
        // entry's original content (confirming path deduplication before rollback).
        assert!(!first.written && first.reverted && first.ok);
        assert!(!dup.written && dup.reverted && dup.ok);
        assert!(!unchanged.written && !unchanged.reverted && unchanged.ok);
        assert!(!failed_rep.written && !failed_rep.reverted && !failed_rep.ok);
        assert_eq!(
            std::fs::read_to_string(&changed_path).unwrap(),
            "orig-first"
        );
        assert_eq!(std::fs::read_to_string(&unchanged_path).unwrap(), "keep-me");
        assert_eq!(
            std::fs::read_to_string(&failed_path).unwrap(),
            "keep-failed"
        );
    }

    #[tokio::test]
    async fn run_jobs_marks_unreverted_file_failed_with_error_on_partial_rollback() {
        let dir = tempfile::tempdir().unwrap();
        let good = dir.path().join("good.txt");
        let subdir = dir.path().join("sub");
        std::fs::create_dir(&subdir).unwrap();
        let bad = subdir.join("bad.txt");
        std::fs::write(&good, "orig-good\n").unwrap();
        std::fs::write(&bad, "orig-bad\n").unwrap();

        let client = spawn_edit_stub("modified\n", None);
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
        let jobs = vec![
            FileJob {
                path: bad.clone(),
                task: FileTask::Edit {
                    instruction: "modify".into(),
                    lines: None,
                    regex: None,
                    symbol: None,
                    system: None,
                    no_instructions: false,
                    skip_safety_guards: false,
                    patch: false,
                },
            },
            FileJob {
                path: good.clone(),
                task: FileTask::Edit {
                    instruction: "modify".into(),
                    lines: None,
                    regex: None,
                    symbol: None,
                    system: None,
                    no_instructions: false,
                    skip_safety_guards: false,
                    patch: false,
                },
            },
        ];

        let report = run_jobs(&client, &jobs, &opts).await;
        assert!(!report.ok);
        let bad_report = &report.files[0];
        assert!(!bad_report.ok);
        assert!(bad_report.written);
        assert!(!bad_report.reverted);
        let err = bad_report
            .error
            .as_deref()
            .expect("un-reverted file should have an error");
        assert!(
            err.starts_with("rollback failed: "),
            "unexpected error: {err}"
        );

        let good_report = &report.files[1];
        assert!(good_report.ok);
        assert!(!good_report.written);
        assert!(good_report.reverted);
        assert!(good_report.error.is_none());
        assert_eq!(std::fs::read_to_string(&good).unwrap(), "orig-good\n");

        let verify = report.verify.as_ref().expect("verify should run");
        assert!(!verify.passed);
        assert_eq!(verify.revert_errors.len(), 1);
        assert_eq!(verify.revert_errors[0].path, bad.display().to_string());
        assert!(!verify.revert_errors[0].error.is_empty());
    }

    type RequestHook = std::sync::Arc<dyn Fn(&str) + Send + Sync>;

    pub(super) fn spawn_edit_stub(
        replacement: &'static str,
        on_request: Option<RequestHook>,
    ) -> Client {
        use crate::provider::Ledger;
        use crate::test_support::{ok_completion_body, stub_provider, MockServer};

        let server = MockServer::start_with_handler(move |_, body| {
            if let Some(hook) = &on_request {
                hook(body);
            }
            (200, ok_completion_body(replacement))
        });
        let mut provider = stub_provider(&server.url);
        provider.timeout_secs = Some(30);
        Client::new(vec![("stub".into(), provider)], Ledger::new(None))
    }

    #[tokio::test]
    async fn write_atomic_many_overlaps_and_respects_concurrency_bounds() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use tokio::sync::Barrier;

        let dir = tempfile::tempdir().unwrap();
        let paths: Vec<PathBuf> = (0..8)
            .map(|i| {
                let p = dir.path().join(format!("file-{i}.txt"));
                std::fs::write(&p, format!("old-{i}")).unwrap();
                p
            })
            .collect();
        let contents: Vec<String> = (0..8).map(|i| format!("new-{i}")).collect();
        let items: Vec<(&Path, &str)> = paths
            .iter()
            .zip(contents.iter())
            .map(|(p, c)| (p.as_path(), c.as_str()))
            .collect();

        // With concurrency = 4, four real write_atomic operations must overlap
        // (barrier of 4 would time out otherwise) and never exceed 4 in flight.
        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(4));
        let results = write_atomic_many_with(&items, 4, |path, content| {
            let in_flight = in_flight.clone();
            let max_in_flight = max_in_flight.clone();
            let barrier = barrier.clone();
            async move {
                let cur = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                max_in_flight.fetch_max(cur, Ordering::SeqCst);
                tokio::time::timeout(Duration::from_secs(5), barrier.wait())
                    .await
                    .expect("expected 4 concurrent writes to overlap");
                let res = write_atomic(path, content).await;
                in_flight.fetch_sub(1, Ordering::SeqCst);
                res
            }
        })
        .await;

        assert_eq!(results.len(), 8);
        assert!(results.iter().all(Result::is_ok));
        assert_eq!(max_in_flight.load(Ordering::SeqCst), 4);
        for (i, p) in paths.iter().enumerate() {
            assert_eq!(std::fs::read_to_string(p).unwrap(), format!("new-{i}"));
        }

        // With concurrency = 0 or 1, writes must stay strictly serial (max_in_flight == 1).
        for bound in [0usize, 1] {
            let in_flight = Arc::new(AtomicUsize::new(0));
            let max_in_flight = Arc::new(AtomicUsize::new(0));
            let results = write_atomic_many_with(&items[..4], bound, |path, content| {
                let in_flight = in_flight.clone();
                let max_in_flight = max_in_flight.clone();
                async move {
                    let cur = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                    max_in_flight.fetch_max(cur, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(5)).await;
                    let res = write_atomic(path, content).await;
                    in_flight.fetch_sub(1, Ordering::SeqCst);
                    res
                }
            })
            .await;
            assert_eq!(results.len(), 4);
            assert!(results.iter().all(Result::is_ok));
            assert_eq!(
                max_in_flight.load(Ordering::SeqCst),
                1,
                "concurrency={bound} must stay bounded at 1"
            );
        }
    }

    #[tokio::test]
    async fn run_jobs_writes_multiple_files_concurrently_in_input_order() {
        let dir = tempfile::tempdir().unwrap();
        let mut jobs = Vec::new();
        for i in 0..12 {
            let p = dir.path().join(format!("f-{i:02}.txt"));
            std::fs::write(&p, format!("original-{i}\n")).unwrap();
            jobs.push(FileJob {
                path: p,
                task: FileTask::Edit {
                    instruction: "update".into(),
                    lines: None,
                    regex: None,
                    symbol: None,
                    system: None,
                    no_instructions: false,
                    skip_safety_guards: false,
                    patch: false,
                },
            });
        }
        let client = spawn_edit_stub("updated\n", None);
        let opts = RunOptions {
            write: true,
            concurrency: 4,
            ..Default::default()
        };
        let report = run_jobs(&client, &jobs, &opts).await;
        assert!(report.ok);
        assert_eq!(report.files.len(), 12);
        for (i, (job, f)) in jobs.iter().zip(report.files.iter()).enumerate() {
            assert_eq!(f.path, job.path.display().to_string(), "index {i}");
            assert!(f.ok && f.changed && f.written && !f.reverted);
            assert_eq!(std::fs::read_to_string(&job.path).unwrap(), "updated\n");
        }
    }

    #[tokio::test]
    async fn run_jobs_overlaps_forward_writes_and_respects_concurrency_bounds() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use tokio::sync::Barrier;

        let dir = tempfile::tempdir().unwrap();
        let mut jobs = Vec::new();
        for i in 0..8 {
            let p = dir.path().join(format!("f-{i:02}.txt"));
            std::fs::write(&p, format!("original-{i}\n")).unwrap();
            jobs.push(FileJob {
                path: p,
                task: FileTask::Edit {
                    instruction: "update".into(),
                    lines: None,
                    regex: None,
                    symbol: None,
                    system: None,
                    no_instructions: false,
                    skip_safety_guards: false,
                    patch: false,
                },
            });
        }
        let client = spawn_edit_stub("updated\n", None);

        // With concurrency = 4, four forward writes must overlap
        // (barrier of 4 would time out otherwise) and never exceed 4 in flight.
        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(4));
        let opts = RunOptions {
            write: true,
            concurrency: 4,
            ..Default::default()
        };
        let report = run_jobs_with_writer(&client, &jobs, &opts, |path, content| {
            let in_flight = in_flight.clone();
            let max_in_flight = max_in_flight.clone();
            let barrier = barrier.clone();
            Box::pin(async move {
                let cur = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                max_in_flight.fetch_max(cur, Ordering::SeqCst);
                tokio::time::timeout(Duration::from_secs(5), barrier.wait())
                    .await
                    .expect("expected 4 concurrent forward writes to overlap");
                let res = write_atomic(path, content).await;
                in_flight.fetch_sub(1, Ordering::SeqCst);
                res
            })
        })
        .await;

        assert!(report.ok);
        assert_eq!(max_in_flight.load(Ordering::SeqCst), 4);
        assert_eq!(report.files.len(), 8);
        for (i, (job, f)) in jobs.iter().zip(report.files.iter()).enumerate() {
            assert_eq!(f.path, job.path.display().to_string(), "index {i}");
            assert!(f.ok && f.changed && f.written && !f.reverted);
            assert_eq!(std::fs::read_to_string(&job.path).unwrap(), "updated\n");
        }

        // With concurrency = 0 or 1, forward writes must stay strictly serial (max_in_flight == 1).
        for bound in [0usize, 1] {
            for (i, job) in jobs[..4].iter().enumerate() {
                std::fs::write(&job.path, format!("original-{i}\n")).unwrap();
            }
            let in_flight = Arc::new(AtomicUsize::new(0));
            let max_in_flight = Arc::new(AtomicUsize::new(0));
            let opts = RunOptions {
                write: true,
                concurrency: bound,
                ..Default::default()
            };
            let report = run_jobs_with_writer(&client, &jobs[..4], &opts, |path, content| {
                let in_flight = in_flight.clone();
                let max_in_flight = max_in_flight.clone();
                Box::pin(async move {
                    let cur = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                    max_in_flight.fetch_max(cur, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(5)).await;
                    let res = write_atomic(path, content).await;
                    in_flight.fetch_sub(1, Ordering::SeqCst);
                    res
                })
            })
            .await;
            assert!(report.ok);
            assert_eq!(
                max_in_flight.load(Ordering::SeqCst),
                1,
                "concurrency={bound} must stay bounded at 1"
            );
            assert_eq!(report.files.len(), 4);
            for (i, (job, f)) in jobs[..4].iter().zip(report.files.iter()).enumerate() {
                assert_eq!(f.path, job.path.display().to_string(), "index {i}");
                assert!(f.ok && f.changed && f.written && !f.reverted);
                assert_eq!(std::fs::read_to_string(&job.path).unwrap(), "updated\n");
            }
        }
    }

    #[tokio::test]
    async fn run_jobs_rolls_back_all_files_on_failed_verify() {
        let dir = tempfile::tempdir().unwrap();
        let mut jobs = Vec::new();
        for i in 0..12 {
            let p = dir.path().join(format!("f-{i:02}.txt"));
            std::fs::write(&p, format!("original-{i}\n")).unwrap();
            jobs.push(FileJob {
                path: p,
                task: FileTask::Edit {
                    instruction: "update".into(),
                    lines: None,
                    regex: None,
                    symbol: None,
                    system: None,
                    no_instructions: false,
                    skip_safety_guards: false,
                    patch: false,
                },
            });
        }
        let client = spawn_edit_stub("updated\n", None);
        let opts = RunOptions {
            write: true,
            verify: Some("exit 1".into()),
            verify_timeout: Duration::from_secs(10),
            concurrency: 4,
            ..Default::default()
        };
        let report = run_jobs(&client, &jobs, &opts).await;
        assert!(!report.ok);
        assert!(!report.verify.as_ref().unwrap().passed);
        assert_eq!(report.files.len(), 12);
        for (i, (job, f)) in jobs.iter().zip(report.files.iter()).enumerate() {
            assert_eq!(f.path, job.path.display().to_string());
            assert!(f.ok && f.changed && !f.written && f.reverted);
            assert_eq!(
                std::fs::read_to_string(&job.path).unwrap(),
                format!("original-{i}\n")
            );
        }
    }

    #[tokio::test]
    async fn run_jobs_handles_partial_write_failure_and_reverts_written_files() {
        use std::sync::Arc;

        for verify in [None, Some("exit 1".to_string())] {
            let dir = tempfile::tempdir().unwrap();
            let mut jobs = Vec::new();
            for i in 0..6 {
                let p = dir.path().join(format!("f-{i:02}.txt"));
                std::fs::write(&p, format!("original-{i}\n")).unwrap();
                jobs.push(FileJob {
                    path: p,
                    task: FileTask::Edit {
                        instruction: "update".into(),
                        lines: None,
                        regex: None,
                        symbol: None,
                        system: None,
                        no_instructions: false,
                        skip_safety_guards: false,
                        patch: false,
                    },
                });
            }
            let bad_path = jobs[2].path.clone();
            let hook: Arc<dyn Fn(&str) + Send + Sync> = Arc::new(move |body: &str| {
                if body.contains("original-2") && bad_path.is_file() {
                    let _ = std::fs::remove_file(&bad_path);
                    let _ = std::fs::create_dir(&bad_path);
                }
            });
            let client = spawn_edit_stub("updated\n", Some(hook));
            let opts = RunOptions {
                write: true,
                verify: verify.clone(),
                verify_timeout: Duration::from_secs(10),
                concurrency: 4,
                ..Default::default()
            };
            let report = run_jobs(&client, &jobs, &opts).await;
            assert!(!report.ok);
            assert_eq!(report.files.len(), 6);
            for (i, (job, f)) in jobs.iter().zip(report.files.iter()).enumerate() {
                assert_eq!(f.path, job.path.display().to_string());
                if i == 2 {
                    assert!(!f.ok);
                    assert!(!f.written);
                    assert!(!f.reverted);
                    assert!(f.error.is_some());
                } else if verify.is_some() {
                    assert!(f.ok);
                    assert!(!f.written);
                    assert!(f.reverted);
                    assert_eq!(
                        std::fs::read_to_string(&job.path).unwrap(),
                        format!("original-{i}\n")
                    );
                } else {
                    assert!(f.ok);
                    assert!(f.written);
                    assert!(!f.reverted);
                    assert_eq!(std::fs::read_to_string(&job.path).unwrap(), "updated\n");
                }
            }
        }
    }

    #[tokio::test]
    async fn run_jobs_forwards_max_tokens_to_edit_requests() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.rs");
        std::fs::write(&path, "fn a() {}\n").unwrap();
        let (client, recorded) = crate::test_support::mock_client("```rs\nfn b() {}\n```");
        let job = FileJob {
            path: path.clone(),
            task: FileTask::Edit {
                instruction: "rename".into(),
                lines: None,
                regex: None,
                symbol: None,
                system: None,
                no_instructions: false,
                skip_safety_guards: false,
                patch: false,
            },
        };
        let opts = RunOptions {
            max_tokens: Some(77),
            ..Default::default()
        };
        let report = run_jobs(&client, std::slice::from_ref(&job), &opts).await;
        assert!(report.ok);
        let defaults = RunOptions::default();
        let report = run_jobs(&client, &[job], &defaults).await;
        assert!(report.ok);
        let reqs = recorded.lock().unwrap();
        assert_eq!(reqs[0]["max_tokens"], 77);
        assert_ne!(reqs[1]["max_tokens"], 77);
        assert!(reqs[1]["max_tokens"].as_u64().unwrap() > 0);
    }

    #[tokio::test]
    async fn read_context_expands_directory_skips_noise_and_binary_and_sorts() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src");
        let nested = src.join("sub");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::create_dir_all(src.join(".git")).unwrap();
        std::fs::create_dir_all(src.join(".hidden")).unwrap();
        std::fs::create_dir_all(src.join("target")).unwrap();
        std::fs::create_dir_all(src.join("node_modules")).unwrap();

        std::fs::write(src.join("z.rs"), "pub fn z() {}").unwrap();
        std::fs::write(src.join("a.rs"), "pub fn a() {}").unwrap();
        std::fs::write(nested.join("m.rs"), "pub fn m() {}").unwrap();
        std::fs::write(src.join("bin.dat"), b"hello\0world").unwrap();
        std::fs::write(src.join("bad_utf8.txt"), [0xff, 0xfe, 0xfd]).unwrap();
        std::fs::write(src.join(".git/config"), "ignored").unwrap();
        std::fs::write(src.join(".hidden/secret.rs"), "ignored").unwrap();
        std::fs::write(src.join("target/out.rs"), "ignored").unwrap();
        std::fs::write(src.join("node_modules/pkg.js"), "ignored").unwrap();

        let got = read_context(std::slice::from_ref(&src)).await.unwrap();
        let paths: Vec<&str> = got.iter().map(|(p, _)| p.as_str()).collect();
        let expected = vec![
            src.join("a.rs").display().to_string(),
            nested.join("m.rs").display().to_string(),
            src.join("z.rs").display().to_string(),
        ];
        assert_eq!(paths, expected);
        assert_eq!(got[0].1, "pub fn a() {}");
        assert_eq!(got[1].1, "pub fn m() {}");
        assert_eq!(got[2].1, "pub fn z() {}");

        // Explicitly named hidden directory IS walked.
        let hidden_got = read_context(&[src.join(".hidden")]).await.unwrap();
        assert_eq!(hidden_got.len(), 1);
        assert_eq!(hidden_got[0].1, "ignored");
    }

    #[tokio::test]
    async fn read_context_explicit_invalid_utf8_fails_strictly() {
        let dir = tempfile::tempdir().unwrap();
        let bad = dir.path().join("bad.bin");
        std::fs::write(&bad, [0xff, 0xfe]).unwrap();
        let err = read_context(std::slice::from_ref(&bad)).await.unwrap_err();
        assert!(format!("{err:#}").contains(&format!("reading context file {}", bad.display())));
    }

    #[tokio::test]
    async fn read_context_supports_globs_and_deduplicates() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("nested/deep");
        std::fs::create_dir_all(&sub).unwrap();
        let a1 = dir.path().join("a1.rs");
        let b2 = dir.path().join("b2.rs");
        let c1 = dir.path().join("c1.txt");
        let deep = sub.join("x.rs");
        std::fs::write(&a1, "a1").unwrap();
        std::fs::write(&b2, "b2").unwrap();
        std::fs::write(&c1, "c1").unwrap();
        std::fs::write(&deep, "deep").unwrap();
        std::fs::write(dir.path().join("bin.rs"), b"\0binary").unwrap();

        // Single-level `*` and `?` and `[...]` character class.
        let got = read_context(&[dir.path().join("[ab]?.rs")]).await.unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].1, "a1");
        assert_eq!(got[1].1, "b2");

        // Recursive `**` combined with overlapping explicit file and alias deduplicates.
        let alias = sub.join("../..").join("a1.rs");
        let got = read_context(&[
            dir.path().join("**/*.rs"),
            a1.clone(),
            alias,
            dir.path().join("*.rs"),
        ])
        .await
        .unwrap();
        assert_eq!(got.len(), 3);
        let bodies: Vec<&str> = got.iter().map(|(_, b)| b.as_str()).collect();
        assert_eq!(bodies, vec!["a1", "b2", "deep"]);
    }

    #[tokio::test]
    async fn read_context_empty_glob_returns_error() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("only.bin"), b"bad\0data").unwrap();

        let err = read_context(&[dir.path().join("*.rs")]).await.unwrap_err();
        assert!(format!("{err:#}").contains("matched no readable text files"));

        let err = read_context(&[dir.path().join("*.bin")]).await.unwrap_err();
        assert!(format!("{err:#}").contains("matched no readable text files"));

        let err = read_context(&[dir.path().join("missing/*.rs")])
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("matched no readable text files"));
    }

    #[tokio::test]
    async fn read_context_enforces_file_and_byte_caps() {
        let dir = tempfile::tempdir().unwrap();
        let many = dir.path().join("many");
        std::fs::create_dir(&many).unwrap();
        for i in 0..=MAX_CONTEXT_FILES {
            std::fs::write(many.join(format!("f{i:03}.txt")), "x").unwrap();
        }
        let err = read_context(&[many]).await.unwrap_err();
        assert!(format!("{err:#}").contains(&format!("maximum of {MAX_CONTEXT_FILES} files")));

        let big = dir.path().join("big");
        std::fs::create_dir(&big).unwrap();
        std::fs::write(big.join("large.txt"), "a".repeat(MAX_CONTEXT_BYTES + 1)).unwrap();
        let err = read_context(&[big]).await.unwrap_err();
        assert!(format!("{err:#}").contains(&format!("{MAX_CONTEXT_BYTES} bytes")));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn read_context_explicit_files_are_literal_uncapped_and_keep_order() {
        let dir = tempfile::tempdir().unwrap();
        // A real file whose name contains glob characters is read literally.
        let route = dir.path().join("app").join("[id]");
        std::fs::create_dir_all(&route).unwrap();
        let page = route.join("page.tsx");
        std::fs::write(&page, "export default function Page() {}").unwrap();
        // Explicitly listed files are not limited by the expansion caps.
        let large = dir.path().join("zz_large.txt");
        std::fs::write(&large, "a".repeat(MAX_CONTEXT_BYTES + 1)).unwrap();
        let first = dir.path().join("b_first.txt");
        std::fs::write(&first, "first").unwrap();

        let got = read_context(&[large.clone(), page.clone(), first.clone()])
            .await
            .unwrap();
        let paths: Vec<String> = got.iter().map(|(p, _)| p.clone()).collect();
        assert_eq!(
            paths,
            vec![
                large.display().to_string(),
                page.display().to_string(),
                first.display().to_string(),
            ]
        );
        assert_eq!(got[0].1.len(), MAX_CONTEXT_BYTES + 1);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn read_context_does_not_follow_directory_symlinks() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src");
        std::fs::create_dir(&src).unwrap();
        std::fs::write(src.join("a.rs"), "pub fn a() {}").unwrap();
        symlink(&src, src.join("loop")).unwrap();

        let got = read_context(&[src]).await.unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].1, "pub fn a() {}");
    }

    #[tokio::test]
    async fn read_context_excludes_dotfiles_by_default_and_allows_explicit_targets() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("sub")).unwrap();
        std::fs::create_dir_all(root.join(".github/workflows")).unwrap();
        std::fs::create_dir_all(root.join(".hidden/.github")).unwrap();

        std::fs::write(root.join("main.rs"), "fn main() {}").unwrap();
        std::fs::write(root.join("sub/lib.rs"), "pub fn lib() {}").unwrap();
        std::fs::write(root.join(".env"), "SECRET=1").unwrap();
        std::fs::write(root.join(".env.local"), "SECRET=2").unwrap();
        std::fs::write(root.join(".env.example"), "EXAMPLE=1").unwrap();
        std::fs::write(root.join(".npmrc"), "//registry/:_authToken=tok").unwrap();
        std::fs::write(root.join("sub/.env"), "SUB_SECRET=1").unwrap();
        std::fs::write(root.join(".github/workflows/ci.yml"), "name: CI").unwrap();
        std::fs::write(root.join(".github/workflows/.secret.yml"), "secret: 1").unwrap();
        std::fs::write(root.join(".github/.env"), "GH_SECRET=1").unwrap();
        std::fs::write(root.join(".hidden/.github/skip.yml"), "skip: 1").unwrap();

        // Directory walk excludes all hidden files and hidden directories.
        let got = read_context(&[root.to_path_buf()]).await.unwrap();
        let bodies: Vec<&str> = got.iter().map(|(_, b)| b.as_str()).collect();
        assert_eq!(bodies, vec!["fn main() {}", "pub fn lib() {}"]);

        // Single-level `*` excludes dotfiles.
        let got = read_context(&[root.join("*")]).await.unwrap();
        let bodies: Vec<&str> = got.iter().map(|(_, b)| b.as_str()).collect();
        assert_eq!(bodies, vec!["fn main() {}"]);

        // Recursive `**/*` excludes dotfiles and hidden directories.
        let got = read_context(&[root.join("**/*")]).await.unwrap();
        let bodies: Vec<&str> = got.iter().map(|(_, b)| b.as_str()).collect();
        assert_eq!(bodies, vec!["fn main() {}", "pub fn lib() {}"]);

        // Explicit hidden file is read literally.
        let got = read_context(&[root.join(".env.example")]).await.unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].1, "EXAMPLE=1");

        // Explicit dot-directory glob reads matching non-hidden files inside it
        // while still excluding unrelated hidden files.
        let got = read_context(&[root.join(".github/**/*.yml")])
            .await
            .unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].1, "name: CI");

        // Glob with an explicit dot segment mid-path matches only that segment.
        let got = read_context(&[root.join("**/.github/**/*.yml")])
            .await
            .unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].1, "name: CI");

        // Explicit dotfile glob matches only matching dotfiles.
        let got = read_context(&[root.join(".env.*")]).await.unwrap();
        let bodies: Vec<&str> = got.iter().map(|(_, b)| b.as_str()).collect();
        assert_eq!(bodies, vec!["EXAMPLE=1", "SECRET=2"]);
    }

    #[tokio::test]
    async fn read_context_respects_gitignore_nested_negated_and_git_exclude() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join(".git/info")).unwrap();
        std::fs::create_dir_all(root.join("dist")).unwrap();
        std::fs::create_dir_all(root.join("build")).unwrap();
        std::fs::create_dir_all(root.join("venv")).unwrap();
        std::fs::create_dir_all(root.join("pkg")).unwrap();

        std::fs::write(
            root.join(".gitignore"),
            "dist/\nbuild/\nvenv/\n*.log\n!keep.log\n",
        )
        .unwrap();
        std::fs::write(root.join(".git/info/exclude"), "local_only.txt\n").unwrap();
        std::fs::write(root.join("pkg/.gitignore"), "generated.rs\n").unwrap();

        std::fs::write(root.join("src.rs"), "pub fn ok() {}").unwrap();
        std::fs::write(root.join("dist/bundle.js"), "ignored dist").unwrap();
        std::fs::write(root.join("build/out.txt"), "ignored build").unwrap();
        std::fs::write(root.join("venv/site.py"), "ignored venv").unwrap();
        std::fs::write(root.join("debug.log"), "ignored log").unwrap();
        std::fs::write(root.join("keep.log"), "kept log").unwrap();
        std::fs::write(root.join("local_only.txt"), "excluded").unwrap();
        std::fs::write(root.join("pkg/mod.rs"), "pub mod pkg;").unwrap();
        std::fs::write(root.join("pkg/generated.rs"), "ignored nested").unwrap();

        // Directory expansion respects all gitignore sources.
        let got = read_context(&[root.to_path_buf()]).await.unwrap();
        let bodies: Vec<&str> = got.iter().map(|(_, b)| b.as_str()).collect();
        assert_eq!(bodies, vec!["kept log", "pub mod pkg;", "pub fn ok() {}"]);

        // Glob expansion respects the same gitignore rules.
        let got = read_context(&[root.join("**/*")]).await.unwrap();
        let bodies: Vec<&str> = got.iter().map(|(_, b)| b.as_str()).collect();
        assert_eq!(bodies, vec!["kept log", "pub mod pkg;", "pub fn ok() {}"]);

        // Explicit file path still bypasses .gitignore.
        let got = read_context(&[root.join("dist/bundle.js")]).await.unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].1, "ignored dist");
    }

    #[tokio::test]
    async fn read_context_skips_large_binary_and_invalid_utf8_and_handles_boundary() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();

        // 1 MiB binary file (with NUL byte) should be skipped without tripping 512 KiB cap.
        let mut large_bin = vec![b'x'; 1024 * 1024];
        large_bin[100] = 0;
        std::fs::write(root.join("asset.bin"), &large_bin).unwrap();

        // 1 MiB invalid UTF-8 file (no NUL bytes) should also be skipped before the cap.
        let large_bad_utf8 = vec![0xffu8; 1024 * 1024];
        std::fs::write(root.join("invalid.dat"), &large_bad_utf8).unwrap();

        // Small file with trailing incomplete UTF-8 sequence should be skipped.
        std::fs::write(root.join("truncated.txt"), [b'a', b'b', 0xe2, 0x82]).unwrap();

        // Valid UTF-8 file with a 4-byte character straddling the 8 KiB sniff boundary.
        let mut boundary_utf8 = "a".repeat(BINARY_SNIFF_BYTES - 2);
        boundary_utf8.push('🦀');
        boundary_utf8.push_str("tail");
        std::fs::write(root.join("boundary.txt"), &boundary_utf8).unwrap();

        std::fs::write(root.join("good.rs"), "pub fn good() {}").unwrap();

        let got = read_context(&[root.to_path_buf()]).await.unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].1, boundary_utf8);
        assert_eq!(got[1].1, "pub fn good() {}");
    }

    #[tokio::test]
    async fn read_context_empty_or_all_filtered_directory_returns_error() {
        let dir = tempfile::tempdir().unwrap();

        let empty = dir.path().join("empty");
        std::fs::create_dir(&empty).unwrap();
        let err = read_context(&[empty]).await.unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("contained no readable text files"));
        assert!(!msg.contains("--include-ignored"));
        assert!(!msg.contains("binary"));

        let filtered = dir.path().join("filtered");
        std::fs::create_dir(&filtered).unwrap();
        std::fs::write(filtered.join(".gitignore"), "ignored.txt\n").unwrap();
        std::fs::write(filtered.join("ignored.txt"), "skip").unwrap();
        std::fs::write(filtered.join(".env"), "SECRET=1").unwrap();
        std::fs::write(filtered.join("bin.dat"), b"bad\0data").unwrap();
        let err = read_context(std::slice::from_ref(&filtered))
            .await
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("contained no readable text files"));
        assert!(msg.contains(".gitignore"));
        assert!(msg.contains("--include-ignored"));

        let got = read_context_with_options(
            &[filtered],
            ContextOptions {
                include_ignored: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let bodies: Vec<&str> = got.iter().map(|(_, b)| b.as_str()).collect();
        assert_eq!(bodies, vec!["SECRET=1", "ignored.txt\n", "skip"]);
    }

    #[tokio::test]
    async fn read_context_distinguishes_binary_gitignored_and_hidden_targets() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();

        // 1. Binary / non-UTF-8 only directory.
        let bin_dir = root.join("bin_only");
        std::fs::create_dir(&bin_dir).unwrap();
        std::fs::write(bin_dir.join("a.bin"), b"bad\0data").unwrap();
        std::fs::write(bin_dir.join("b.dat"), [0xffu8, 0xfe]).unwrap();
        let err = read_context(std::slice::from_ref(&bin_dir))
            .await
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("contained no readable text files"));
        assert!(msg.contains("2 binary or non-UTF-8 files"));
        assert!(!msg.contains("--include-ignored"));

        // Binary-only glob also reports binary skip without suggesting --include-ignored.
        let err = read_context(&[bin_dir.join("*")]).await.unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("matched no readable text files"));
        assert!(msg.contains("2 binary or non-UTF-8 files"));
        assert!(!msg.contains("--include-ignored"));

        // 2. Parent .gitignore-filtered directory and glob.
        std::fs::write(root.join(".gitignore"), "generated/**\n").unwrap();
        let gen_dir = root.join("generated");
        std::fs::create_dir(&gen_dir).unwrap();
        std::fs::write(gen_dir.join("schema.rs"), "pub struct Gen;").unwrap();

        let err = read_context(std::slice::from_ref(&gen_dir))
            .await
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("contained no readable text files"));
        assert!(msg.contains(".gitignore"));
        assert!(msg.contains("--include-ignored"));

        let err = read_context(&[gen_dir.join("*.rs")]).await.unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("matched no readable text files"));
        assert!(msg.contains(".gitignore"));
        assert!(msg.contains("--include-ignored"));

        let got = read_context_with_options(
            std::slice::from_ref(&gen_dir),
            ContextOptions {
                include_ignored: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].1, "pub struct Gen;");

        let got = read_context_with_options(
            &[gen_dir.join("*.rs")],
            ContextOptions {
                include_ignored: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].1, "pub struct Gen;");

        // 3. Hidden-only directory and glob.
        let hidden_dir = root.join("dotfiles_only");
        std::fs::create_dir(&hidden_dir).unwrap();
        std::fs::write(hidden_dir.join(".env"), "TOKEN=abc").unwrap();

        let err = read_context(std::slice::from_ref(&hidden_dir))
            .await
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("contained no readable text files"));
        assert!(msg.contains("hidden dotfiles"));
        assert!(msg.contains("--include-ignored"));

        let err = read_context(&[hidden_dir.join("*")]).await.unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("matched no readable text files"));
        assert!(msg.contains("hidden dotfiles"));
        assert!(msg.contains("--include-ignored"));

        let got = read_context_with_options(
            std::slice::from_ref(&hidden_dir),
            ContextOptions {
                include_ignored: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].1, "TOKEN=abc");

        let got = read_context_with_options(
            &[hidden_dir.join("*")],
            ContextOptions {
                include_ignored: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].1, "TOKEN=abc");
    }

    #[tokio::test]
    async fn read_context_include_ignored_keeps_vcs_skips_and_caps() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();

        // VCS and build noise directories stay skipped even with include_ignored: true.
        std::fs::create_dir_all(root.join(".git")).unwrap();
        std::fs::create_dir_all(root.join("target")).unwrap();
        std::fs::create_dir_all(root.join("node_modules")).unwrap();
        std::fs::write(root.join(".git/config"), "[core]\n").unwrap();
        std::fs::write(root.join("target/out.txt"), "build").unwrap();
        std::fs::write(root.join("node_modules/pkg.js"), "dep").unwrap();
        std::fs::write(root.join(".gitignore"), "ignored.txt\n").unwrap();
        std::fs::write(root.join("ignored.txt"), "kept").unwrap();

        let got = read_context_with_options(
            &[root.to_path_buf()],
            ContextOptions {
                include_ignored: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let paths: Vec<&str> = got.iter().map(|(p, _)| p.as_str()).collect();
        assert!(paths.iter().any(|p| p.ends_with("ignored.txt")));
        assert!(!paths.iter().any(|p| p.contains(".git/config")));
        assert!(!paths.iter().any(|p| p.contains("target/out.txt")));
        assert!(!paths.iter().any(|p| p.contains("node_modules/pkg.js")));

        // MAX_CONTEXT_FILES cap remains enforced when include_ignored is true.
        let many = dir.path().join("many_ignored");
        std::fs::create_dir(&many).unwrap();
        std::fs::write(many.join(".gitignore"), "*.txt\n").unwrap();
        for i in 0..=MAX_CONTEXT_FILES {
            std::fs::write(many.join(format!("f{i:03}.txt")), "x").unwrap();
        }
        let err = read_context_with_options(
            &[many],
            ContextOptions {
                include_ignored: true,
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
        assert!(format!("{err:#}").contains("maximum of 64 files"));
    }

    #[test]
    fn glob_plan_computes_depths_and_directory_matchers() {
        let p = GlobPlan::compile("*.toml", Path::new("*.toml")).unwrap();
        assert_eq!(p.min_depth, 1);
        assert_eq!(p.max_depth, Some(1));
        assert!(!p.allow_hidden);
        assert!(p.prefix_dir_matchers.is_empty());
        assert!(p.hidden_dir_matchers.is_empty());

        let p = GlobPlan::compile("*/Cargo.toml", Path::new("packages/*/Cargo.toml")).unwrap();
        assert_eq!(p.min_depth, 2);
        assert_eq!(p.max_depth, Some(2));
        assert!(!p.allow_hidden);
        assert_eq!(p.prefix_dir_matchers.len(), 1);
        assert!(p.prefix_dir_matchers[0].is_match("pkg-a"));
        assert!(!p.prefix_dir_matchers[0].is_match(".hidden"));

        let p = GlobPlan::compile("*/src/**/*.rs", Path::new("packages/*/src/**/*.rs")).unwrap();
        assert_eq!(p.min_depth, 3);
        assert_eq!(p.max_depth, None);
        assert!(!p.allow_hidden);
        assert_eq!(p.prefix_dir_matchers.len(), 2);
        assert!(p.prefix_dir_matchers[1].is_match("src"));
        assert!(!p.prefix_dir_matchers[1].is_match("docs"));

        let p = GlobPlan::compile("**/.github/**/*.yml", Path::new("**/.github/**/*.yml")).unwrap();
        assert_eq!(p.min_depth, 2);
        assert_eq!(p.max_depth, None);
        assert!(p.allow_hidden);
        assert!(p.prefix_dir_matchers.is_empty());
        assert_eq!(p.hidden_dir_matchers.len(), 1);
        assert!(p.hidden_dir_matchers[0].is_match(".github"));
        assert!(!p.hidden_dir_matchers[0].is_match(".venv"));

        let p = GlobPlan::compile("**/.env.*", Path::new("**/.env.*")).unwrap();
        assert_eq!(p.min_depth, 1);
        assert_eq!(p.max_depth, None);
        assert!(p.allow_hidden);
        assert!(p.prefix_dir_matchers.is_empty());
        assert!(p.hidden_dir_matchers.is_empty());

        // Trailing `**` requires at least one segment and must not panic when slicing.
        let p = GlobPlan::compile("**", Path::new("**")).unwrap();
        assert_eq!(p.min_depth, 1);
        assert_eq!(p.max_depth, None);
        assert!(p.prefix_dir_matchers.is_empty());
        assert!(p.hidden_dir_matchers.is_empty());

        let p = GlobPlan::compile("*/**", Path::new("packages/*/**")).unwrap();
        assert_eq!(p.min_depth, 2);
        assert_eq!(p.max_depth, None);
        assert_eq!(p.prefix_dir_matchers.len(), 1);
        assert!(p.hidden_dir_matchers.is_empty());
    }

    #[test]
    fn glob_plan_prunes_unmatched_and_hidden_directories() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("src/deep/sub")).unwrap();
        std::fs::create_dir_all(root.join("packages/pkg_a/src/inner")).unwrap();
        std::fs::create_dir_all(root.join("packages/pkg_a/docs")).unwrap();
        std::fs::create_dir_all(root.join("packages/pkg_b/src")).unwrap();
        std::fs::create_dir_all(root.join("packages/pkg_b/docs")).unwrap();
        std::fs::create_dir_all(root.join(".venv/lib/site")).unwrap();
        std::fs::create_dir_all(root.join(".cache/items")).unwrap();
        std::fs::create_dir_all(root.join(".mypy_cache/3.12")).unwrap();
        std::fs::create_dir_all(root.join(".github/workflows")).unwrap();
        std::fs::create_dir_all(root.join("sub/.github/workflows")).unwrap();

        std::fs::write(root.join("Cargo.toml"), "root-toml").unwrap();
        std::fs::write(root.join(".env.example"), "ENV=1").unwrap();
        std::fs::write(root.join("src/lib.rs"), "src-lib").unwrap();
        std::fs::write(root.join("src/deep/sub/nested.rs"), "deep-rs").unwrap();
        std::fs::write(root.join("packages/pkg_a/Cargo.toml"), "pkg-a-toml").unwrap();
        std::fs::write(root.join("packages/pkg_a/src/inner/a.rs"), "pkg-a-rs").unwrap();
        std::fs::write(root.join("packages/pkg_a/docs/readme.md"), "pkg-a-doc").unwrap();
        std::fs::write(root.join("packages/pkg_b/Cargo.toml"), "pkg-b-toml").unwrap();
        std::fs::write(root.join("packages/pkg_b/src/b.rs"), "pkg-b-rs").unwrap();
        std::fs::write(root.join("packages/pkg_b/docs/guide.md"), "pkg-b-doc").unwrap();
        std::fs::write(root.join(".venv/lib/site/mod.py"), "venv").unwrap();
        std::fs::write(root.join(".cache/items/a.toml"), "cache").unwrap();
        std::fs::write(root.join(".mypy_cache/3.12/.env.cached"), "mypy").unwrap();
        std::fs::write(root.join(".github/workflows/ci.yml"), "root-ci").unwrap();
        std::fs::write(root.join("sub/.github/workflows/sub.yml"), "sub-ci").unwrap();
        std::fs::write(root.join("sub/.env.sub"), "ENV=sub").unwrap();

        let run_walk = |pattern: PathBuf| -> (Vec<String>, Vec<PathBuf>) {
            let (walk_root, strip_dot, rel_glob) = split_glob_path(&pattern);
            let plan = GlobPlan::compile(&rel_glob, &pattern).unwrap();
            let mut collector = ContextCollector::default();
            let stats = collector
                .walk_dir(
                    &walk_root,
                    strip_dot,
                    Some(&plan),
                    ContextOptions::default(),
                )
                .unwrap();
            assert_eq!(stats.matched, collector.entries.len());
            collector.entries.sort_by(|a, b| a.0.cmp(&b.0));
            let bodies = collector.entries.into_iter().map(|(_, b)| b).collect();
            (bodies, collector.visited_paths)
        };

        // Shallow root glob `*.toml` must not descend into any subdirectory.
        let (bodies, visited) = run_walk(root.join("*.toml"));
        assert_eq!(bodies, vec!["root-toml"]);
        assert!(visited.iter().all(|p| p.parent() == Some(root)));
        assert!(!visited.iter().any(|p| p.starts_with(root.join("src"))));
        assert!(!visited.iter().any(|p| p.starts_with(root.join(".venv"))));

        // Shallow dotfile glob `.env.*` must not descend into `.venv`, `.cache`, `.mypy_cache`, or `src`.
        let (bodies, visited) = run_walk(root.join(".env.*"));
        assert_eq!(bodies, vec!["ENV=1"]);
        assert!(visited.iter().all(|p| p.parent() == Some(root)));
        assert!(!visited.iter().any(|p| p.starts_with(root.join(".venv"))));
        assert!(!visited.iter().any(|p| p.starts_with(root.join(".cache"))));
        assert!(!visited
            .iter()
            .any(|p| p.starts_with(root.join(".mypy_cache"))));

        // Fixed-prefix shallow glob `src/*.rs` must not descend into `src/deep`.
        let (bodies, visited) = run_walk(root.join("src/*.rs"));
        assert_eq!(bodies, vec!["src-lib"]);
        assert!(!visited.iter().any(|p| p.starts_with(root.join("src/deep"))));

        // Fixed-prefix glob `packages/*/Cargo.toml` must not descend into `src` or `docs`.
        let (bodies, visited) = run_walk(root.join("packages/*/Cargo.toml"));
        assert_eq!(bodies, vec!["pkg-a-toml", "pkg-b-toml"]);
        assert!(!visited
            .iter()
            .any(|p| p.starts_with(root.join("packages/pkg_a/src"))));
        assert!(!visited
            .iter()
            .any(|p| p.starts_with(root.join("packages/pkg_a/docs"))));

        // Prefixed recursive glob `packages/*/src/**/*.rs` prunes sibling `docs` dirs.
        let (bodies, visited) = run_walk(root.join("packages/*/src/**/*.rs"));
        assert_eq!(bodies, vec!["pkg-a-rs", "pkg-b-rs"]);
        assert!(!visited
            .iter()
            .any(|p| p.starts_with(root.join("packages/pkg_a/docs"))));
        assert!(!visited
            .iter()
            .any(|p| p.starts_with(root.join("packages/pkg_b/docs"))));

        // Mid-path dot-directory glob `**/.github/**/*.yml` skips unrelated hidden caches.
        let (bodies, visited) = run_walk(root.join("**/.github/**/*.yml"));
        assert_eq!(bodies, vec!["root-ci", "sub-ci"]);
        assert!(!visited.iter().any(|p| p.starts_with(root.join(".venv"))));
        assert!(!visited.iter().any(|p| p.starts_with(root.join(".cache"))));
        assert!(!visited
            .iter()
            .any(|p| p.starts_with(root.join(".mypy_cache"))));

        // Recursive dotfile glob `**/.env.*` matches dotfiles in non-hidden dirs while pruning hidden caches.
        let (bodies, visited) = run_walk(root.join("**/.env.*"));
        assert_eq!(bodies, vec!["ENV=1", "ENV=sub"]);
        assert!(!visited.iter().any(|p| p.starts_with(root.join(".venv"))));
        assert!(!visited.iter().any(|p| p.starts_with(root.join(".cache"))));
        assert!(!visited
            .iter()
            .any(|p| p.starts_with(root.join(".mypy_cache"))));
    }

    #[tokio::test]
    async fn read_context_glob_edge_cases_character_classes_and_nested_gitignore() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("d1/sub")).unwrap();
        std::fs::create_dir_all(root.join("d2/sub")).unwrap();
        std::fs::create_dir_all(root.join("dx/sub")).unwrap();
        std::fs::write(root.join("d1/.gitignore"), "ignored.rs\n").unwrap();

        std::fs::write(root.join("d1/a.rs"), "d1-a").unwrap();
        std::fs::write(root.join("d1/ignored.rs"), "d1-ignored").unwrap();
        std::fs::write(root.join("d2/b.rs"), "d2-b").unwrap();
        std::fs::write(root.join("dx/c.rs"), "dx-c").unwrap();

        // `?`, `[ab]`, and `[!a]` in directory and file segments with nested `.gitignore`.
        let got = read_context(&[root.join("d[12]/*.rs")]).await.unwrap();
        let bodies: Vec<&str> = got.iter().map(|(_, b)| b.as_str()).collect();
        assert_eq!(bodies, vec!["d1-a", "d2-b"]);

        let got = read_context(&[root.join("d[!1]/[bc].rs")]).await.unwrap();
        let bodies: Vec<&str> = got.iter().map(|(_, b)| b.as_str()).collect();
        assert_eq!(bodies, vec!["d2-b", "dx-c"]);

        let got = read_context(&[root.join("d?/[!a].rs")]).await.unwrap();
        let bodies: Vec<&str> = got.iter().map(|(_, b)| b.as_str()).collect();
        assert_eq!(bodies, vec!["d2-b", "dx-c"]);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn read_context_glob_follows_file_symlinks_and_skips_directory_symlinks() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("real")).unwrap();
        let target_file = root.join("real/target.toml");
        std::fs::write(&target_file, "linked-toml").unwrap();
        symlink(&target_file, root.join("link.toml")).unwrap();
        symlink(root.join("real"), root.join("dir_link")).unwrap();

        // Shallow glob matches file symlink at depth 1.
        let got = read_context(&[root.join("*.toml")]).await.unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].1, "linked-toml");

        // Recursive glob does not follow directory symlink into duplicate matches.
        let got = read_context(&[root.join("**/*.toml")]).await.unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].1, "linked-toml");
    }

    #[test]
    fn build_file_request_edit_gates_instructions_and_merges_safety_guards() {
        let original = "fn one() {}\nfn two() {}\n";
        let base_opts = RunOptions {
            context: vec![("ctx.rs".into(), "// context".into())],
            instructions: Some("project instructions".into()),
            temperature: Some(0.3),
            max_tokens: Some(256),
            skip_safety_guards: false,
            ..Default::default()
        };

        // Instructions enabled, job-level and opts-level guards both false.
        let job = FileJob {
            path: PathBuf::from("src/demo.rs"),
            task: FileTask::Edit {
                instruction: "rename fn".into(),
                lines: Some("1:1".into()),
                regex: None,
                symbol: None,
                system: Some("custom system".into()),
                no_instructions: false,
                skip_safety_guards: false,
                patch: false,
            },
        };
        match build_file_request(&job, original, &base_opts).unwrap() {
            FileRequest::Edit(req) => {
                assert_eq!(req.path, Path::new("src/demo.rs"));
                assert_eq!(req.original, original);
                assert_eq!(req.instruction, "rename fn");
                assert_eq!(req.range.map(|r| (r.start, r.end)), Some((1, 1)));
                assert_eq!(req.context.len(), 1);
                assert_eq!(req.instructions, Some("project instructions"));
                assert_eq!(req.system, Some("custom system"));
                assert_eq!(req.temperature, Some(0.3));
                assert_eq!(req.max_tokens, Some(256));
                assert!(!req.skip_safety_guards);
            }
            _ => panic!("expected EditRequest"),
        }

        // `no_instructions: true` suppresses `opts.instructions`, and job-level `skip_safety_guards` wins.
        let job_suppressed = FileJob {
            path: PathBuf::from("src/demo.rs"),
            task: FileTask::Edit {
                instruction: "rename fn".into(),
                lines: None,
                regex: None,
                symbol: None,
                system: None,
                no_instructions: true,
                skip_safety_guards: true,
                patch: false,
            },
        };
        match build_file_request(&job_suppressed, original, &base_opts).unwrap() {
            FileRequest::Edit(req) => {
                assert_eq!(req.instructions, None);
                assert!(req.skip_safety_guards);
                assert!(req.range.is_none());
            }
            _ => panic!("expected EditRequest"),
        }

        // `opts.skip_safety_guards: true` also enables guard bypass when job-level is false.
        let opts_skip = RunOptions {
            skip_safety_guards: true,
            ..base_opts
        };
        match build_file_request(&job, original, &opts_skip).unwrap() {
            FileRequest::Edit(req) => assert!(req.skip_safety_guards),
            _ => panic!("expected EditRequest"),
        }
    }

    #[test]
    fn build_file_request_fill_applies_default_marker_and_gates_instructions() {
        let original = "fn main() {\n    // TODO: fill\n}\n";
        let opts = RunOptions {
            context: vec![("ctx.rs".into(), "// ctx".into())],
            instructions: Some("project instructions".into()),
            temperature: Some(0.4),
            max_tokens: Some(128),
            ..Default::default()
        };

        // Default marker fallback + instructions forwarded.
        let default_job = FileJob {
            path: PathBuf::from("src/main.rs"),
            task: FileTask::Fill {
                marker: None,
                hint: Some("print hi".into()),
                system: Some("fill system".into()),
                no_instructions: false,
            },
        };
        match build_file_request(&default_job, original, &opts).unwrap() {
            FileRequest::Fill(req) => {
                assert_eq!(req.path, Path::new("src/main.rs"));
                assert_eq!(req.original, original);
                assert_eq!(req.marker, tasks::DEFAULT_FILL_MARKER);
                assert_eq!(req.hint, Some("print hi"));
                assert_eq!(req.context.len(), 1);
                assert_eq!(req.instructions, Some("project instructions"));
                assert_eq!(req.system, Some("fill system"));
                assert_eq!(req.temperature, Some(0.4));
                assert_eq!(req.max_tokens, Some(128));
            }
            _ => panic!("expected FillRequest"),
        }

        // Custom marker preserved + `no_instructions: true` suppresses `opts.instructions`.
        let custom_job = FileJob {
            path: PathBuf::from("src/main.rs"),
            task: FileTask::Fill {
                marker: Some("CUSTOM_MARKER".into()),
                hint: None,
                system: None,
                no_instructions: true,
            },
        };
        match build_file_request(&custom_job, original, &opts).unwrap() {
            FileRequest::Fill(req) => {
                assert_eq!(req.marker, "CUSTOM_MARKER");
                assert_eq!(req.hint, None);
                assert_eq!(req.instructions, None);
                assert_eq!(req.system, None);
            }
            _ => panic!("expected FillRequest"),
        }
    }

    #[test]
    fn build_file_request_edit_rejects_invalid_range() {
        let original = "line 1\nline 2\n";
        let opts = RunOptions::default();

        // Inverted line range fails.
        let bad_lines = FileJob {
            path: PathBuf::from("src/demo.rs"),
            task: FileTask::Edit {
                instruction: "change".into(),
                lines: Some("2:1".into()),
                regex: None,
                symbol: None,
                system: None,
                no_instructions: false,
                skip_safety_guards: false,
                patch: false,
            },
        };
        assert!(build_file_request(&bad_lines, original, &opts).is_err());

        // Conflicting selectors fail.
        let conflicting = FileJob {
            path: PathBuf::from("src/demo.rs"),
            task: FileTask::Edit {
                instruction: "change".into(),
                lines: Some("1:1".into()),
                regex: Some("line 1".into()),
                symbol: None,
                system: None,
                no_instructions: false,
                skip_safety_guards: false,
                patch: false,
            },
        };
        assert!(build_file_request(&conflicting, original, &opts).is_err());
    }
}

#[cfg(test)]
mod order_tests {
    use super::*;

    #[tokio::test]
    async fn unordered_completion_is_returned_in_input_order() {
        let delays = [60u64, 5, 30, 1];
        let out = run_unordered_in_order(delays.iter().enumerate(), 4, |(i, &ms)| async move {
            tokio::time::sleep(Duration::from_millis(ms)).await;
            i
        })
        .await;
        assert_eq!(out, vec![0, 1, 2, 3]);
    }

    #[tokio::test]
    async fn slow_head_does_not_block_other_slots() {
        // One slow job plus many fast ones with 2 slots: with `buffered` the fast
        // jobs would wait behind the slow head; here they finish around it.
        let started = Instant::now();
        let out = run_unordered_in_order(0..9usize, 2, |i| async move {
            let ms = if i == 0 { 200 } else { 20 };
            tokio::time::sleep(Duration::from_millis(ms)).await;
            i
        })
        .await;
        assert_eq!(out, (0..9).collect::<Vec<_>>());
        assert!(started.elapsed() < Duration::from_millis(330));
    }

    #[tokio::test]
    async fn unordered_with_stop_skips_queued_items_and_finishes_in_flight() {
        use std::sync::atomic::AtomicUsize;

        let stop = AtomicBool::new(false);
        let started = AtomicUsize::new(0);
        let out = run_unordered_in_order_with_stop(
            0..5usize,
            2,
            &stop,
            |i| {
                let stop = &stop;
                let started = &started;
                async move {
                    started.fetch_add(1, Ordering::SeqCst);
                    if i == 0 {
                        tokio::time::sleep(Duration::from_millis(60)).await;
                        format!("done-{i}")
                    } else {
                        stop.store(true, Ordering::Release);
                        format!("fail-{i}")
                    }
                }
            },
            |i| format!("skip-{i}"),
        )
        .await;

        assert_eq!(started.load(Ordering::SeqCst), 2);
        assert_eq!(out, vec!["done-0", "fail-1", "skip-2", "skip-3", "skip-4"]);
    }

    #[tokio::test]
    async fn unordered_progress_fires_in_completion_order() {
        let delays = [80u64, 10, 40];
        let mut seen = Vec::new();
        let out = run_unordered_in_order_with_progress(
            delays.iter().enumerate(),
            3,
            None,
            |(i, &ms)| async move {
                tokio::time::sleep(Duration::from_millis(ms)).await;
                i
            },
            Some(|idx: usize, value: &usize| seen.push((idx, *value))),
        )
        .await;
        assert_eq!(out, vec![0, 1, 2]);
        assert_eq!(seen, vec![(1, 1), (2, 2), (0, 0)]);
    }

    #[tokio::test]
    async fn unordered_with_stop_progress_includes_skipped_items() {
        let stop = AtomicBool::new(false);
        let mut seen = Vec::new();
        let out = run_unordered_in_order_with_stop_and_progress(
            0..4usize,
            2,
            &stop,
            None,
            |i| {
                let stop = &stop;
                async move {
                    if i == 0 {
                        tokio::time::sleep(Duration::from_millis(50)).await;
                        format!("done-{i}")
                    } else {
                        stop.store(true, Ordering::Release);
                        format!("fail-{i}")
                    }
                }
            },
            |i| format!("skip-{i}"),
            Some(|idx: usize, value: &String| seen.push((idx, value.clone()))),
        )
        .await;
        assert_eq!(out, vec!["done-0", "fail-1", "skip-2", "skip-3"]);
        assert_eq!(seen.len(), 4);
        assert!(seen.iter().any(|(idx, v)| *idx == 2 && v == "skip-2"));
        assert!(seen.iter().any(|(idx, v)| *idx == 3 && v == "skip-3"));
        // Slow in-flight item 0 finishes after fast fail-1.
        let pos_fail = seen.iter().position(|(idx, _)| *idx == 1).unwrap();
        let pos_done = seen.iter().position(|(idx, _)| *idx == 0).unwrap();
        assert!(pos_fail < pos_done);
    }

    #[tokio::test]
    async fn unordered_job_loops_cancel_active_futures_and_skip_queued_on_shutdown() {
        use std::sync::atomic::AtomicUsize;

        struct DropCounter(Arc<AtomicUsize>);
        impl Drop for DropCounter {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        // 1. run_unordered_in_order_with_progress
        let (tx, rx) = watch::channel(None);
        let started = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicUsize::new(0));
        let (active_tx, active_rx) = tokio::sync::oneshot::channel();
        let active_tx = Arc::new(std::sync::Mutex::new(Some(active_tx)));

        let started_c = started.clone();
        let dropped_c = dropped.clone();
        let active_tx_c = active_tx.clone();
        let fut = run_unordered_in_order_with_progress(
            0..5usize,
            2,
            Some(rx),
            move |i| {
                let started = started_c.clone();
                let dropped = dropped_c.clone();
                let active_tx = active_tx_c.clone();
                async move {
                    let _guard = DropCounter(dropped);
                    if started.fetch_add(1, Ordering::SeqCst) == 1 {
                        if let Some(t) = active_tx.lock().unwrap().take() {
                            let _ = t.send(());
                        }
                    }
                    std::future::pending::<usize>().await;
                    i
                }
            },
            None::<fn(usize, &usize)>,
        );
        tokio::pin!(fut);
        let out = tokio::select! {
            res = &mut fut => res,
            _ = active_rx => {
                let _ = tx.send(Some(143));
                fut.await
            }
        };
        assert!(out.is_empty());
        assert_eq!(started.load(Ordering::SeqCst), 2);
        assert_eq!(dropped.load(Ordering::SeqCst), 2);

        // 2. run_unordered_in_order_with_stop_and_progress
        let stop = AtomicBool::new(false);
        let (tx2, rx2) = watch::channel(None);
        let started2 = Arc::new(AtomicUsize::new(0));
        let dropped2 = Arc::new(AtomicUsize::new(0));
        let (active_tx2, active_rx2) = tokio::sync::oneshot::channel();
        let active_tx2 = Arc::new(std::sync::Mutex::new(Some(active_tx2)));

        let started2_c = started2.clone();
        let dropped2_c = dropped2.clone();
        let active_tx2_c = active_tx2.clone();
        let fut2 = run_unordered_in_order_with_stop_and_progress(
            0..5usize,
            2,
            &stop,
            Some(rx2),
            move |i| {
                let started = started2_c.clone();
                let dropped = dropped2_c.clone();
                let active_tx = active_tx2_c.clone();
                async move {
                    let _guard = DropCounter(dropped);
                    if started.fetch_add(1, Ordering::SeqCst) == 1 {
                        if let Some(t) = active_tx.lock().unwrap().take() {
                            let _ = t.send(());
                        }
                    }
                    std::future::pending::<usize>().await;
                    i
                }
            },
            |i| i,
            None::<fn(usize, &usize)>,
        );
        tokio::pin!(fut2);
        let out2 = tokio::select! {
            res = &mut fut2 => res,
            _ = active_rx2 => {
                let _ = tx2.send(Some(130));
                fut2.await
            }
        };
        assert!(out2.is_empty());
        assert_eq!(started2.load(Ordering::SeqCst), 2);
        assert_eq!(dropped2.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn run_options_with_overrides_merges_exec_and_verify_settings() {
        let base = RunOptions {
            write: false,
            verify: None,
            verify_timeout: Duration::from_secs(DEFAULT_VERIFY_TIMEOUT_SECS),
            concurrency: 4,
            temperature: Some(0.2),
            max_tokens: Some(512),
            ..Default::default()
        };

        // Empty overrides inherit base values.
        let inherited = base.with_overrides(&ExecOverrides::default(), None);
        assert_eq!(inherited.temperature, Some(0.2));
        assert_eq!(inherited.max_tokens, Some(512));
        assert_eq!(
            inherited.verify_timeout,
            Duration::from_secs(DEFAULT_VERIFY_TIMEOUT_SECS)
        );
        assert!(!inherited.write);

        // Overrides replace base values; verify implies write=true and preserves base timeout if unset.
        let overrides = ExecOverrides {
            max_tokens: Some(128),
            temperature: Some(0.8),
            profile: Some("fast".into()),
            ..Default::default()
        };
        let verify_default_timeout = VerifyOptions {
            write: false,
            verify: Some("cargo check".into()),
            verify_timeout: None,
            verify_retries: 0,
            keep_passing: false,
        };
        assert!(verify_default_timeout.effective_write());
        let merged = base.with_overrides(&overrides, Some(&verify_default_timeout));
        assert!(merged.write);
        assert_eq!(merged.verify.as_deref(), Some("cargo check"));
        assert_eq!(
            merged.verify_timeout,
            Duration::from_secs(DEFAULT_VERIFY_TIMEOUT_SECS)
        );
        assert_eq!(merged.verify_retries, 0);
        assert_eq!(merged.max_tokens, Some(128));
        assert_eq!(merged.temperature, Some(0.8));

        // Explicit verify_timeout and verify_retries override base values.
        let verify_custom_timeout = VerifyOptions {
            write: false,
            verify: Some("cargo test".into()),
            verify_timeout: Some(45),
            verify_retries: 2,
            keep_passing: true,
        };
        let merged_timeout =
            base.with_overrides(&ExecOverrides::default(), Some(&verify_custom_timeout));
        assert_eq!(merged_timeout.verify_timeout, Duration::from_secs(45));
        assert_eq!(merged_timeout.verify_retries, 2);
        assert_eq!(merged_timeout.temperature, Some(0.2));
    }

    #[test]
    fn dry_run_preview_to_json_envelope_inserts_ok_and_dry_run() {
        let preview = DryRunPreview {
            estimate: RequestEstimate {
                provider: "stub".into(),
                model: "stub-model".into(),
                diffusion: true,
                prompt_tokens: 42,
                max_completion_tokens: 128,
                cost_usd: Some(0.0015),
            },
            lines: None,
            line: None,
            messages: vec![Message::user("hello")],
        };

        let val = preview.to_json_envelope().unwrap();
        assert_eq!(val["ok"], json!(true));
        assert_eq!(val["dry_run"], json!(true));
        assert_eq!(val["provider"], json!("stub"));
        assert_eq!(val["model"], json!("stub-model"));
        assert_eq!(val["diffusion"], json!(true));
        assert_eq!(val["prompt_tokens"], json!(42));
        assert_eq!(val["max_completion_tokens"], json!(128));
        assert_eq!(val["cost_usd"], json!(0.0015));
        assert_eq!(val["messages"].as_array().unwrap().len(), 1);
        assert!(val.get("lines").is_none());
        assert!(val.get("line").is_none());
    }

    #[test]
    fn dry_run_preview_for_gen_prepares_messages_and_charges_estimate() {
        let mut provider = crate::test_support::stub_provider("http://127.0.0.1:1/v1");
        provider.price_in_per_mtok = Some(1.0);
        provider.price_out_per_mtok = Some(2.0);
        let client = Client::new(
            vec![("stub".into(), provider)],
            crate::provider::Ledger::new(Some(1.0)),
        );
        let req = GenRequest {
            prompt: "Write a helper".into(),
            system: None,
            instructions: None,
            context: vec![],
            history: vec![],
            code_only: false,
            schema: None,
            max_tokens: Some(64),
            temperature: None,
        };

        let preview = DryRunPreview::for_gen(&client, &req).unwrap();
        assert_eq!(preview.estimate.provider, "stub");
        assert_eq!(preview.estimate.max_completion_tokens, 64);
        assert!(preview.lines.is_none());
        assert!(preview.line.is_none());
        assert!(!preview.messages.is_empty());
        assert!(client.ledger.spent() > 0.0);

        let envelope = preview.to_json_envelope().unwrap();
        assert_eq!(envelope["ok"], json!(true));
        assert_eq!(envelope["dry_run"], json!(true));
        assert_eq!(envelope["provider"], json!("stub"));
    }

    #[tokio::test]
    async fn multi_file_fill_respects_concurrency_cap_and_is_deterministic() {
        use std::sync::atomic::AtomicUsize;

        for cap in [4usize, 8usize] {
            let dir = tempfile::tempdir().unwrap();
            let in_flight = Arc::new(AtomicUsize::new(0));
            let peak = Arc::new(AtomicUsize::new(0));
            let rate_limited = Arc::new(AtomicUsize::new(0));

            let in_flight_bg = Arc::clone(&in_flight);
            let peak_bg = Arc::clone(&peak);
            let rate_limited_bg = Arc::clone(&rate_limited);

            let server = crate::test_support::MockServer::start_concurrent_with_handler(
                move |_n, body| {
                    let cur = in_flight_bg.fetch_add(1, Ordering::SeqCst) + 1;
                    peak_bg.fetch_max(cur, Ordering::SeqCst);
                    if cur > cap {
                        rate_limited_bg.fetch_add(1, Ordering::SeqCst);
                        in_flight_bg.fetch_sub(1, Ordering::SeqCst);
                        return (
                            429,
                            serde_json::json!({ "error": { "message": "concurrency limit exceeded" } }),
                        );
                    }

                    // Extract the slot tag from the fill prompt and stagger delays in reverse
                    // order so markers complete out of order.
                    let tag = body
                        .split("What belongs in the hole: slot_")
                        .nth(1)
                        .and_then(|rest| {
                            rest.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                                .next()
                        })
                        .unwrap_or("unknown");
                    let marker_idx: u64 = tag
                        .rsplit('_')
                        .next()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0);
                    let delay_ms = 20 + ((cap as u64).saturating_sub(marker_idx)) * 5;
                    std::thread::sleep(Duration::from_millis(delay_ms));

                    in_flight_bg.fetch_sub(1, Ordering::SeqCst);
                    (
                        200,
                        crate::test_support::ok_completion_body(&format!(
                            "```rust\nlet v_{tag} = {marker_idx};\n```"
                        )),
                    )
                },
            );

            let client = Client::new(
                vec![(
                    "stub".into(),
                    crate::test_support::stub_provider(&server.url),
                )],
                crate::provider::Ledger::new(None),
            );

            let mut jobs = Vec::with_capacity(cap);
            let mut expected = Vec::with_capacity(cap);
            for f in 0..cap {
                let path = dir.path().join(format!("f{f}.rs"));
                let mut src = String::from("fn run() {\n");
                let mut exp = String::from("fn run() {\n");
                for m in 0..cap {
                    src.push_str(&format!("    // MERCURY:FILL slot_{f}_{m}\n"));
                    exp.push_str(&format!("    let v_{f}_{m} = {m};\n"));
                }
                src.push_str("}\n");
                exp.push_str("}\n");
                std::fs::write(&path, &src).unwrap();
                expected.push(exp);
                jobs.push(FileJob {
                    path,
                    task: FileTask::Fill {
                        marker: None,
                        hint: None,
                        system: None,
                        no_instructions: false,
                    },
                });
            }

            let opts = RunOptions {
                concurrency: cap,
                ..Default::default()
            };
            let report = run_jobs(&client, &jobs, &opts).await;

            assert!(report.ok, "cap={cap}: expected all files ok: {report:?}");
            assert_eq!(
                rate_limited.load(Ordering::SeqCst),
                0,
                "cap={cap}: expected 0 HTTP 429 errors"
            );
            let observed_peak = peak.load(Ordering::SeqCst);
            assert!(
                observed_peak <= cap,
                "cap={cap}: peak in-flight {observed_peak} exceeded cap"
            );
            assert!(
                observed_peak >= 2,
                "cap={cap}: expected concurrent execution, got peak={observed_peak}"
            );
            assert_eq!(server.count(), (cap * cap) as u64);

            for (idx, file) in report.files.iter().enumerate() {
                assert!(file.ok, "cap={cap} file {idx} failed: {:?}", file.error);
                assert_eq!(
                    file.new_content.as_deref(),
                    Some(expected[idx].as_str()),
                    "cap={cap} file {idx} output was not deterministic"
                );
            }
        }
    }

    #[tokio::test]
    async fn run_jobs_check_duplicates_rejects_duplicate_target_without_write() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("dup.rs");
        std::fs::write(&path, "fn main() {}\n").unwrap();
        let alias = dir.path().join(".").join("dup.rs");

        let server = crate::test_support::MockServer::start(|_| {
            (
                200,
                crate::test_support::ok_completion_body(
                    "```rust\nfn main() { println!(\"hi\"); }\n```",
                ),
            )
        });
        let client = Client::new(
            vec![(
                "stub".into(),
                crate::test_support::stub_provider(&server.url),
            )],
            crate::provider::Ledger::new(None),
        );
        let make_job = |p: PathBuf| FileJob {
            path: p,
            task: FileTask::Edit {
                instruction: "print hi".into(),
                lines: None,
                regex: None,
                symbol: None,
                system: None,
                no_instructions: false,
                skip_safety_guards: false,
                patch: false,
            },
        };
        let opts = RunOptions {
            write: false,
            check_duplicates: true,
            concurrency: 2,
            ..Default::default()
        };
        let report = run_jobs(&client, &[make_job(path.clone()), make_job(alias)], &opts).await;
        assert_eq!(
            server.count(),
            1,
            "duplicate target must fail before model call"
        );
        assert!(report.files[0].ok && !report.files[0].written && report.files[0].changed);
        assert!(!report.files[1].ok);
        assert!(report.files[1]
            .error
            .as_deref()
            .unwrap_or("")
            .contains("duplicate target"));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "fn main() {}\n");
    }

    #[tokio::test]
    async fn expand_targets_directory_glob_gitignore_binary_and_include_ignored() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::write(root.join(".gitignore"), "ignored.rs\nignored_dir/\n").unwrap();
        std::fs::create_dir_all(root.join("src/sub")).unwrap();
        std::fs::create_dir_all(root.join("src/ignored_dir")).unwrap();
        std::fs::create_dir_all(root.join("src/.hidden")).unwrap();
        std::fs::create_dir_all(root.join("src/target")).unwrap();
        std::fs::write(root.join("src/b.rs"), "fn b() {}\n").unwrap();
        std::fs::write(root.join("src/a.rs"), "fn a() {}\n").unwrap();
        std::fs::write(root.join("src/sub/c.rs"), "fn c() {}\n").unwrap();
        std::fs::write(root.join("src/ignored.rs"), "fn ignored() {}\n").unwrap();
        std::fs::write(root.join("src/ignored_dir/d.rs"), "fn d() {}\n").unwrap();
        std::fs::write(root.join("src/.hidden/h.rs"), "fn h() {}\n").unwrap();
        std::fs::write(root.join("src/target/t.rs"), "fn t() {}\n").unwrap();
        std::fs::write(root.join("src/bin.rs"), [0u8, 1, 2, 3]).unwrap();

        // Directory expansion skips .gitignore, hidden, target/, and binary files.
        let expanded = expand_targets(&[root.join("src")], TargetOptions::default())
            .await
            .unwrap();
        let rels: Vec<String> = expanded
            .iter()
            .map(|p| {
                p.strip_prefix(root)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/")
            })
            .collect();
        assert_eq!(rels, vec!["src/a.rs", "src/b.rs", "src/sub/c.rs"]);

        // Recursive glob expansion produces the same filtered set.
        let glob_pat = root.join("src/**/*.rs");
        let globbed = expand_targets(&[glob_pat], TargetOptions::default())
            .await
            .unwrap();
        let glob_rels: Vec<String> = globbed
            .iter()
            .map(|p| {
                p.strip_prefix(root)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/")
            })
            .collect();
        assert_eq!(glob_rels, vec!["src/a.rs", "src/b.rs", "src/sub/c.rs"]);

        // include_ignored includes .gitignore'd and hidden files, but still skips target/ and binary.
        let all = expand_targets(
            &[root.join("src")],
            TargetOptions {
                include_ignored: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let all_rels: Vec<String> = all
            .iter()
            .map(|p| {
                p.strip_prefix(root)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/")
            })
            .collect();
        assert_eq!(
            all_rels,
            vec![
                "src/.hidden/h.rs",
                "src/a.rs",
                "src/b.rs",
                "src/ignored.rs",
                "src/ignored_dir/d.rs",
                "src/sub/c.rs",
            ]
        );
    }

    #[tokio::test]
    async fn expand_targets_preserves_order_deduplicates_and_handles_bracket_literals() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("app/[id]")).unwrap();
        std::fs::create_dir_all(root.join("src")).unwrap();
        let bracket_file = root.join("app/[id]/page.tsx");
        std::fs::write(&bracket_file, "export default function Page() {}\n").unwrap();
        let z_file = root.join("src/z.rs");
        let a_file = root.join("src/a.rs");
        let m_file = root.join("src/m.rs");
        std::fs::write(&z_file, "fn z() {}\n").unwrap();
        std::fs::write(&a_file, "fn a() {}\n").unwrap();
        std::fs::write(&m_file, "fn m() {}\n").unwrap();

        // Argument order preserved, expanded group sorted, overlaps deduplicated,
        // and existing literal path with brackets treated as literal.
        let expanded = expand_targets(
            &[
                z_file.clone(),
                root.join("src"),
                bracket_file.clone(),
                root.join("src/*.rs"),
            ],
            TargetOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(expanded, vec![z_file, a_file, m_file, bracket_file]);

        // Duplicate explicit literal arguments remain intact for duplicate_targets rejection.
        let explicit_dups = expand_targets(
            &[root.join("src/a.rs"), root.join("src/./a.rs")],
            TargetOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(explicit_dups.len(), 2);
    }

    #[tokio::test]
    async fn expand_targets_fill_marker_skips_unmarked_and_keeps_explicit_strict() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("src")).unwrap();
        let marked = root.join("src/marked.rs");
        let unmarked = root.join("src/unmarked.rs");
        let custom = root.join("src/custom.rs");
        std::fs::write(&marked, "fn a() {\n    // MERCURY:FILL body\n}\n").unwrap();
        std::fs::write(&unmarked, "fn b() {}\n").unwrap();
        std::fs::write(&custom, "fn c() {\n    // CUSTOM:HOLE\n}\n").unwrap();

        let opts = TargetOptions {
            fill_marker: Some("MERCURY:FILL".into()),
            ..Default::default()
        };
        let expanded = expand_targets(&[root.join("src")], opts.clone())
            .await
            .unwrap();
        assert_eq!(expanded, vec![marked]);

        // Explicit literal file without marker is preserved so prepare_fill reports it strictly.
        let explicit = expand_targets(std::slice::from_ref(&unmarked), opts)
            .await
            .unwrap();
        assert_eq!(explicit, vec![unmarked]);

        // Directory with zero files matching the requested marker fails with diagnostic.
        let err = expand_targets(
            &[root.join("src")],
            TargetOptions {
                fill_marker: Some("MISSING:MARKER".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("MISSING:MARKER"), "got: {msg}");
        assert!(msg.contains("checked 3 readable text files"), "got: {msg}");

        // Custom marker works on glob expansion.
        let custom_expanded = expand_targets(
            &[root.join("src/*.rs")],
            TargetOptions {
                fill_marker: Some("CUSTOM:HOLE".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(custom_expanded, vec![custom]);
    }

    #[tokio::test]
    async fn expand_targets_enforces_cap_and_diagnoses_zero_matches() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("many")).unwrap();
        for i in 0..4 {
            std::fs::write(
                root.join(format!("many/f{i}.rs")),
                format!("fn f{i}() {{}}\n"),
            )
            .unwrap();
        }
        let err = expand_targets(
            &[root.join("many")],
            TargetOptions {
                max_expanded_files: 3,
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("exceeds maximum of 3 files"),
            "got: {err}"
        );

        // Gitignored-only directory names .gitignore and --include-ignored.
        std::fs::write(root.join(".gitignore"), "ignored_only/*.rs\n").unwrap();
        std::fs::create_dir_all(root.join("ignored_only")).unwrap();
        std::fs::write(root.join("ignored_only/x.rs"), "fn x() {}\n").unwrap();
        let err = expand_targets(&[root.join("ignored_only")], TargetOptions::default())
            .await
            .unwrap_err();
        assert!(err.to_string().contains(".gitignore"), "got: {err}");
        assert!(err.to_string().contains("--include-ignored"), "got: {err}");

        // Binary-only directory names binary skipping.
        std::fs::create_dir_all(root.join("bin_only")).unwrap();
        std::fs::write(root.join("bin_only/data.bin"), [0u8, 0, 1, 2]).unwrap();
        let err = expand_targets(&[root.join("bin_only")], TargetOptions::default())
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("binary or non-UTF-8"),
            "got: {err}"
        );

        // Invalid glob returns UsageError.
        let err = expand_targets(&[root.join("[z-a].rs")], TargetOptions::default())
            .await
            .unwrap_err();
        assert!(
            err.chain().any(|c| c.is::<UsageError>()),
            "expected UsageError, got: {err:#}"
        );
    }

    #[tokio::test]
    async fn expand_targets_fill_marker_matches_across_chunk_and_utf8_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("src")).unwrap();

        let marker = "MERCURY:FILL";
        // Split marker right across the 64 KiB chunk boundary.
        let split_marker = root.join("src/split_marker.rs");
        let mut content = vec![b'a'; MARKER_SCAN_CHUNK_BYTES - 5];
        content.extend_from_slice(marker.as_bytes());
        content.extend_from_slice(b"\nfn end() {}\n");
        std::fs::write(&split_marker, &content).unwrap();

        // Split 2-, 3-, and 4-byte UTF-8 characters across 64 KiB boundaries before the marker.
        let split_utf8 = root.join("src/split_utf8.rs");
        let mut utf8_bytes = vec![b'x'; MARKER_SCAN_CHUNK_BYTES - 1];
        utf8_bytes.extend_from_slice("é".as_bytes()); // 2-byte char split 1+1
        let pad_to_second = 2 * MARKER_SCAN_CHUNK_BYTES - 2 - utf8_bytes.len();
        utf8_bytes.extend(std::iter::repeat_n(b'y', pad_to_second));
        utf8_bytes.extend_from_slice("€".as_bytes()); // 3-byte char split 2+1
        let pad_to_third = 3 * MARKER_SCAN_CHUNK_BYTES - 1 - utf8_bytes.len();
        utf8_bytes.extend(std::iter::repeat_n(b'z', pad_to_third));
        utf8_bytes.extend_from_slice("😀".as_bytes()); // 4-byte char split 1+3
        utf8_bytes.extend_from_slice(b"\n// MERCURY:FILL\n");
        std::fs::write(&split_utf8, &utf8_bytes).unwrap();

        // Incomplete multi-byte UTF-8 sequence at EOF after a valid marker must be rejected.
        let truncated_utf8 = root.join("src/truncated_utf8.rs");
        let mut trunc = b"// MERCURY:FILL\n".to_vec();
        trunc.push(0xF0);
        trunc.push(0x9F);
        std::fs::write(&truncated_utf8, &trunc).unwrap();

        let expanded = expand_targets(
            &[root.join("src")],
            TargetOptions {
                fill_marker: Some(marker.into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(expanded, vec![split_marker, split_utf8]);
    }

    #[tokio::test]
    async fn expand_targets_fill_marker_rejects_nul_and_invalid_utf8_after_marker() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("src")).unwrap();

        // NUL byte appearing in a subsequent chunk after the marker must still be rejected.
        let nul_after = root.join("src/nul_after.rs");
        let mut nul_bytes = b"// MERCURY:FILL\n".to_vec();
        nul_bytes.extend(std::iter::repeat_n(b'a', MARKER_SCAN_CHUNK_BYTES));
        nul_bytes.push(0);
        nul_bytes.extend_from_slice(b"tail\n");
        std::fs::write(&nul_after, &nul_bytes).unwrap();

        // Invalid UTF-8 appearing in a subsequent chunk after the marker must still be rejected.
        let bad_utf8_after = root.join("src/bad_utf8_after.rs");
        let mut bad_bytes = b"// MERCURY:FILL\n".to_vec();
        bad_bytes.extend(std::iter::repeat_n(b'b', MARKER_SCAN_CHUNK_BYTES));
        bad_bytes.extend_from_slice(&[0xFF, 0xFE]);
        std::fs::write(&bad_utf8_after, &bad_bytes).unwrap();

        let err = expand_targets(
            &[root.join("src")],
            TargetOptions {
                include_ignored: true,
                fill_marker: Some("MERCURY:FILL".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("binary or non-UTF-8"), "got: {msg}");
        assert!(msg.contains("skipped 2"), "got: {msg}");

        // Alongside a valid marked file, only the valid file is returned.
        let good = root.join("src/good.rs");
        std::fs::write(&good, "fn ok() {\n    // MERCURY:FILL\n}\n").unwrap();
        let expanded = expand_targets(
            &[root.join("src")],
            TargetOptions {
                fill_marker: Some("MERCURY:FILL".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(expanded, vec![good]);
    }

    #[tokio::test]
    async fn expand_targets_fill_skips_oversized_reports_diagnostics_and_keeps_explicit_large_file()
    {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("mixed")).unwrap();
        std::fs::create_dir_all(root.join("oversized_only")).unwrap();
        std::fs::create_dir_all(root.join("unmarked_and_oversized")).unwrap();

        let cap: u64 = 1024;
        let opts = TargetOptions {
            fill_marker: Some("MERCURY:FILL".into()),
            max_scan_bytes: cap,
            ..Default::default()
        };

        // Regression test: directory with oversized file (> max_scan_bytes) alongside a marked file
        // skips the oversized file and returns only the marked file (including exact-cap boundary).
        let oversized = root.join("mixed/big.rs");
        let mut big_body = vec![b'a'; cap as usize + 1];
        big_body[..15].copy_from_slice(b"// MERCURY:FILL");
        std::fs::write(&oversized, &big_body).unwrap();

        let exact_cap = root.join("mixed/exact.rs");
        let mut exact_body = vec![b'b'; cap as usize - 15];
        exact_body.extend_from_slice(b"// MERCURY:FILL");
        std::fs::write(&exact_cap, &exact_body).unwrap();

        let expanded = expand_targets(&[root.join("mixed")], opts.clone())
            .await
            .unwrap();
        assert_eq!(expanded, vec![exact_cap.clone()]);

        // Explicit literal file larger than max_scan_bytes is retained uncapped.
        let explicit = expand_targets(std::slice::from_ref(&oversized), opts.clone())
            .await
            .unwrap();
        assert_eq!(explicit, vec![oversized.clone()]);

        // Explicit oversized file + directory preserves explicit and deduplicates cleanly.
        let combined = expand_targets(&[oversized.clone(), root.join("mixed")], opts.clone())
            .await
            .unwrap();
        assert_eq!(combined, vec![oversized, exact_cap]);

        // Zero-match diagnostic when directory contains only oversized files.
        std::fs::write(
            root.join("oversized_only/huge.txt"),
            vec![b'x'; cap as usize + 64],
        )
        .unwrap();
        let err = expand_targets(&[root.join("oversized_only")], opts.clone())
            .await
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("MERCURY:FILL"), "got: {msg}");
        assert!(msg.contains("skipped 1 oversized file"), "got: {msg}");
        assert!(msg.contains("1024 bytes"), "got: {msg}");

        // Zero-match diagnostic when directory contains both unmarked and oversized files.
        std::fs::write(root.join("unmarked_and_oversized/small.rs"), "fn ok() {}\n").unwrap();
        std::fs::write(
            root.join("unmarked_and_oversized/big1.txt"),
            vec![b'y'; cap as usize + 1],
        )
        .unwrap();
        std::fs::write(
            root.join("unmarked_and_oversized/big2.txt"),
            vec![b'z'; cap as usize + 2],
        )
        .unwrap();
        let err = expand_targets(&[root.join("unmarked_and_oversized")], opts)
            .await
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("checked 1 readable text file"), "got: {msg}");
        assert!(msg.contains("skipped 2 oversized files"), "got: {msg}");
    }

    #[tokio::test]
    async fn run_jobs_preserves_partial_meta_and_usage_on_failed_fill_and_edit() {
        let dir = tempfile::tempdir().unwrap();
        let fill_path = dir.path().join("multi.rs");
        let fill_orig = "\
fn demo() {
    // MERCURY:FILL marker-a
    // MERCURY:FILL marker-b
    // MERCURY:FILL marker-c
}
";
        std::fs::write(&fill_path, fill_orig).unwrap();

        let edit_path = dir.path().join("edit.rs");
        let edit_orig = "fn main() {}\n";
        std::fs::write(&edit_path, edit_orig).unwrap();

        let missing_path = dir.path().join("missing.rs");

        let server = crate::test_support::MockServer::start_with_handler(|_, body| {
            let (content, finish, prompt_tok, comp_tok) =
                if body.contains("What belongs in the hole: marker-a") {
                    ("```rs\nlet a = 1;\n```", "stop", 10, 5)
                } else if body.contains("What belongs in the hole: marker-b") {
                    ("```rs\nlet b = 2;\n```", "stop", 20, 10)
                } else if body.contains("What belongs in the hole: marker-c") {
                    ("```rs\n\n```", "stop", 30, 15)
                } else {
                    ("```rs\nfn main(", "length", 40, 20)
                };
            (
                200,
                serde_json::json!({
                    "model": "test-model",
                    "choices": [{
                        "message": { "role": "assistant", "content": content },
                        "finish_reason": finish,
                    }],
                    "usage": {
                        "prompt_tokens": prompt_tok,
                        "completion_tokens": comp_tok,
                    }
                }),
            )
        });
        let client = crate::test_support::mock_client_for_url(&server.url);
        let jobs = vec![
            FileJob {
                path: fill_path.clone(),
                task: FileTask::Fill {
                    marker: None,
                    hint: None,
                    system: None,
                    no_instructions: false,
                },
            },
            FileJob {
                path: edit_path.clone(),
                task: FileTask::Edit {
                    instruction: "update".into(),
                    lines: None,
                    regex: None,
                    symbol: None,
                    system: None,
                    no_instructions: false,
                    skip_safety_guards: false,
                    patch: false,
                },
            },
            FileJob {
                path: missing_path,
                task: FileTask::Fill {
                    marker: None,
                    hint: None,
                    system: None,
                    no_instructions: false,
                },
            },
        ];
        let opts = RunOptions {
            write: true,
            ..Default::default()
        };
        let report = run_jobs(&client, &jobs, &opts).await;

        assert!(!report.ok);
        assert_eq!(report.files.len(), 3);

        // Multi-marker fill: 2 succeeded + 1 empty -> failed with aggregated Meta
        let fill_rep = &report.files[0];
        assert!(!fill_rep.ok);
        assert!(!fill_rep.written);
        assert!(fill_rep
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("multi.rs:4: model returned an empty fill"));
        let fill_meta = fill_rep.meta.as_ref().expect("fill should preserve Meta");
        assert_eq!(fill_meta.usage.prompt_tokens, 60);
        assert_eq!(fill_meta.usage.completion_tokens, 30);

        // Truncated edit -> failed with Meta
        let edit_rep = &report.files[1];
        assert!(!edit_rep.ok);
        assert!(!edit_rep.written);
        assert!(edit_rep
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("finish_reason=length"));
        let edit_meta = edit_rep.meta.as_ref().expect("edit should preserve Meta");
        assert_eq!(edit_meta.usage.prompt_tokens, 40);
        assert_eq!(edit_meta.usage.completion_tokens, 20);

        // Missing file -> failed before LLM call -> meta is None
        assert!(!report.files[2].ok);
        assert!(report.files[2].meta.is_none());

        // Total RunReport.usage sums all partial spend
        assert_eq!(report.usage.prompt_tokens, 100);
        assert_eq!(report.usage.completion_tokens, 50);

        // Files remain untouched on disk
        assert_eq!(std::fs::read_to_string(&fill_path).unwrap(), fill_orig);
        assert_eq!(std::fs::read_to_string(&edit_path).unwrap(), edit_orig);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn run_verify_with_shutdown_terminates_process_group_on_signal() {
        let dir = tempfile::tempdir().unwrap();
        let pid_file = dir.path().join("verify.pid");
        let tmp_pid = dir.path().join("verify.pid.tmp");
        let cmd = format!(
            "sleep 30 & echo $! > '{}' && mv '{}' '{}' && wait",
            tmp_pid.display(),
            tmp_pid.display(),
            pid_file.display()
        );
        let (tx, rx) = watch::channel(None);
        let verify_fut = tokio::spawn(async move {
            run_verify_with_shutdown(&cmd, Duration::from_secs(30), Some(rx)).await
        });

        let deadline = Instant::now() + Duration::from_secs(10);
        let child_pid: libc::pid_t = loop {
            if let Ok(raw) = std::fs::read_to_string(&pid_file) {
                if let Ok(pid) = raw.trim().parse::<libc::pid_t>() {
                    break pid;
                }
            }
            assert!(
                Instant::now() < deadline,
                "verify subprocess did not publish its PID in time"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        };

        // Trigger SIGTERM shutdown on the watch channel.
        tx.send(Some(143)).unwrap();
        let report = verify_fut.await.unwrap();
        assert!(!report.passed);
        assert!(
            report.output_tail.contains("SIGTERM"),
            "expected SIGTERM in output_tail, got: {:?}",
            report.output_tail
        );

        // Descendant process in the verify process group must be gone.
        // SAFETY: signal 0 only checks process existence.
        let rc = unsafe { libc::kill(child_pid, 0) };
        assert_eq!(rc, -1, "verify descendant PID {child_pid} is still alive");
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::ESRCH)
        );
    }

    #[tokio::test]
    async fn commit_staged_writes_skips_writes_when_shutdown_already_signaled() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target.txt");
        std::fs::write(&target, "original\n").unwrap();

        let (tx, rx) = watch::channel(Some(143));
        let _keep_tx = tx;
        let opts = RunOptions {
            write: true,
            verify: Some("exit 0".into()),
            verify_timeout: Duration::from_secs(5),
            concurrency: 1,
            shutdown: Some(rx),
            ..Default::default()
        };

        let mut report = FileReport {
            path: target.display().to_string(),
            ok: true,
            changed: true,
            written: false,
            reverted: false,
            created: false,
            diff: String::new(),
            meta: None,
            error: None,
            error_info: None,
            dry_run: None,
            new_content: Some("modified\n".into()),
            original: Some("original\n".into()),
        };
        let mut entries = [(target.as_path(), &mut report)];
        let verify = commit_staged_writes(&mut entries, &opts).await.verify;
        assert!(verify.is_none());
        assert!(!report.ok);
        assert!(!report.written);
        assert!(report
            .error
            .as_deref()
            .is_some_and(|e| e.contains("SIGTERM")));
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "original\n");
    }

    #[tokio::test]
    async fn commit_and_verify_with_retries_skips_writes_when_shutdown_signaled() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target.txt");
        std::fs::write(&target, "original\n").unwrap();

        let client = tests::spawn_edit_stub("repaired\n", None);
        let task = FileTask::Edit {
            instruction: "modify".into(),
            lines: None,
            regex: None,
            symbol: None,
            system: None,
            no_instructions: false,
            skip_safety_guards: false,
            patch: false,
        };
        let (tx, rx) = watch::channel(Some(143));
        let _keep_tx = tx;
        let opts = RunOptions {
            write: true,
            verify: Some("exit 0".into()),
            verify_timeout: Duration::from_secs(5),
            verify_retries: 1,
            concurrency: 1,
            shutdown: Some(rx),
            ..Default::default()
        };

        let mut report = FileReport {
            path: target.display().to_string(),
            ok: true,
            changed: true,
            written: false,
            reverted: false,
            created: false,
            diff: String::new(),
            meta: None,
            error: None,
            error_info: None,
            dry_run: None,
            new_content: Some("modified\n".into()),
            original: Some("original\n".into()),
        };
        let sem = Arc::new(Semaphore::new(1));
        let called = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let called_c = Arc::clone(&called);
        let mut targets = [RepairTarget {
            path: target.as_path(),
            report: &mut report,
            task: &task,
            client: &client,
            opts: &opts,
            context: Vec::new(),
            temperature: None,
            max_tokens: None,
        }];
        let verify = commit_and_verify_with_retries(
            &mut targets,
            &opts,
            &sem,
            None,
            None,
            None::<ConfirmRepairFn>,
            |_, _| {
                let called_c = Arc::clone(&called_c);
                Box::pin(async move {
                    called_c.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    Ok(())
                })
            },
        )
        .await
        .verify;
        assert!(verify.is_none());
        assert_eq!(called.load(std::sync::atomic::Ordering::SeqCst), 0);
        assert!(!report.ok);
        assert!(!report.written);
        assert!(report
            .error
            .as_deref()
            .is_some_and(|e| e.contains("SIGTERM")));
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "original\n");
    }

    #[tokio::test]
    async fn commit_paths_record_write_errors_and_skip_verify_when_none_written() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("fail_write.txt");
        std::fs::write(&target, "original\n").unwrap();

        let make_report = || FileReport {
            path: target.display().to_string(),
            ok: true,
            changed: true,
            written: false,
            reverted: false,
            created: false,
            diff: String::new(),
            meta: None,
            error: None,
            error_info: None,
            dry_run: None,
            new_content: Some("modified\n".into()),
            original: Some("original\n".into()),
        };

        // 1. Standard staged write path.
        let opts_std = RunOptions {
            write: true,
            verify: Some("exit 1".into()),
            verify_timeout: Duration::from_secs(5),
            concurrency: 1,
            ..Default::default()
        };
        let mut report_std = make_report();
        let mut entries = [(target.as_path(), &mut report_std)];
        let verify_std = commit_staged_writes_with(&mut entries, &opts_std, None, |_, _| {
            Box::pin(async { Err(anyhow::anyhow!("disk full")) })
        })
        .await
        .verify;
        assert!(
            verify_std.is_none(),
            "verify must not run when all writes fail"
        );
        assert!(!report_std.ok);
        assert!(!report_std.written);
        assert!(report_std
            .error
            .as_deref()
            .is_some_and(|e| e.contains("disk full")));
        assert!(report_std.error_info.is_some());

        // 2. Verify-retries path.
        let client = tests::spawn_edit_stub("repaired\n", None);
        let task = FileTask::Edit {
            instruction: "modify".into(),
            lines: None,
            regex: None,
            symbol: None,
            system: None,
            no_instructions: false,
            skip_safety_guards: false,
            patch: false,
        };
        let opts_retry = RunOptions {
            write: true,
            verify: Some("exit 1".into()),
            verify_timeout: Duration::from_secs(5),
            verify_retries: 1,
            concurrency: 1,
            ..Default::default()
        };
        let mut report_retry = make_report();
        let sem = Arc::new(Semaphore::new(1));
        let mut targets = [RepairTarget {
            path: target.as_path(),
            report: &mut report_retry,
            task: &task,
            client: &client,
            opts: &opts_retry,
            context: Vec::new(),
            temperature: None,
            max_tokens: None,
        }];
        let verify_retry = commit_and_verify_with_retries(
            &mut targets,
            &opts_retry,
            &sem,
            None,
            None,
            None::<ConfirmRepairFn>,
            |_, _| Box::pin(async { Err(anyhow::anyhow!("disk full")) }),
        )
        .await
        .verify;
        assert!(
            verify_retry.is_none(),
            "verify must not run when all writes fail"
        );
        assert!(!report_retry.ok);
        assert!(!report_retry.written);
        assert!(report_retry
            .error
            .as_deref()
            .is_some_and(|e| e.contains("disk full")));
        assert!(report_retry.error_info.is_some());
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "original\n");
    }

    #[tokio::test]
    async fn commit_and_verify_with_retries_propagates_rollback_revert_errors() {
        let dir = tempfile::tempdir().unwrap();
        let good = dir.path().join("good.txt");
        let subdir = dir.path().join("sub");
        std::fs::create_dir(&subdir).unwrap();
        let bad = subdir.join("bad.txt");
        std::fs::write(&good, "orig-good\n").unwrap();
        std::fs::write(&bad, "orig-bad\n").unwrap();

        let client = tests::spawn_edit_stub("still-bad\n", None);
        let task = FileTask::Edit {
            instruction: "modify".into(),
            lines: None,
            regex: None,
            symbol: None,
            system: None,
            no_instructions: false,
            skip_safety_guards: false,
            patch: false,
        };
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
            verify_retries: 1,
            concurrency: 1,
            ..Default::default()
        };

        let make_report = |p: &Path, orig: &str, new: &str| FileReport {
            path: p.display().to_string(),
            ok: true,
            changed: true,
            written: false,
            reverted: false,
            created: false,
            diff: String::new(),
            meta: None,
            error: None,
            error_info: None,
            dry_run: None,
            new_content: Some(new.into()),
            original: Some(orig.into()),
        };
        let mut bad_report = make_report(&bad, "orig-bad\n", "still-bad\n");
        let mut good_report = make_report(&good, "orig-good\n", "still-bad\n");
        let sem = Arc::new(Semaphore::new(1));
        let mut targets = [
            RepairTarget {
                path: bad.as_path(),
                report: &mut bad_report,
                task: &task,
                client: &client,
                opts: &opts,
                context: Vec::new(),
                temperature: None,
                max_tokens: None,
            },
            RepairTarget {
                path: good.as_path(),
                report: &mut good_report,
                task: &task,
                client: &client,
                opts: &opts,
                context: Vec::new(),
                temperature: None,
                max_tokens: None,
            },
        ];

        let verify = commit_and_verify_with_retries(
            &mut targets,
            &opts,
            &sem,
            None,
            None,
            None::<ConfirmRepairFn>,
            |path, content| Box::pin(write_atomic(path, content)),
        )
        .await
        .verify
        .expect("verify should run");

        assert!(!verify.passed);
        assert_eq!(verify.revert_errors.len(), 1);
        assert_eq!(verify.revert_errors[0].path, bad.display().to_string());
        assert!(!verify.revert_errors[0].error.is_empty());

        assert!(good_report.ok);
        assert!(!good_report.written);
        assert!(good_report.reverted);
        assert_eq!(std::fs::read_to_string(&good).unwrap(), "orig-good\n");

        assert!(!bad_report.ok);
        assert!(bad_report.written);
        assert!(!bad_report.reverted);
        assert_eq!(
            bad_report.error.as_deref(),
            Some(format!("rollback failed: {}", verify.revert_errors[0].error).as_str())
        );
        assert_eq!(bad_report.error_info, Some(crate::ErrorInfo::io()));
    }

    #[tokio::test]
    async fn commit_and_verify_with_retries_updates_all_duplicate_paths_on_rollback() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("dup.txt");
        std::fs::write(&target, "orig-first\n").unwrap();

        let client = tests::spawn_edit_stub("new-1\n", None);
        let task = FileTask::Edit {
            instruction: "modify".into(),
            lines: None,
            regex: None,
            symbol: None,
            system: None,
            no_instructions: false,
            skip_safety_guards: false,
            patch: false,
        };
        let opts = RunOptions {
            write: true,
            verify: Some("exit 1".into()),
            verify_timeout: Duration::from_secs(10),
            verify_retries: 1,
            concurrency: 1,
            ..Default::default()
        };

        let make_report = |orig: &str, new: &str| FileReport {
            path: target.display().to_string(),
            ok: true,
            changed: true,
            written: false,
            reverted: false,
            created: false,
            diff: String::new(),
            meta: None,
            error: None,
            error_info: None,
            dry_run: None,
            new_content: Some(new.into()),
            original: Some(orig.into()),
        };
        let mut first = make_report("orig-first\n", "new-1\n");
        let mut dup = make_report("orig-first\n", "new-2\n");
        let sem = Arc::new(Semaphore::new(1));
        let mut targets = [
            RepairTarget {
                path: target.as_path(),
                report: &mut first,
                task: &task,
                client: &client,
                opts: &opts,
                context: Vec::new(),
                temperature: None,
                max_tokens: None,
            },
            RepairTarget {
                path: target.as_path(),
                report: &mut dup,
                task: &task,
                client: &client,
                opts: &opts,
                context: Vec::new(),
                temperature: None,
                max_tokens: None,
            },
        ];

        let verify = commit_and_verify_with_retries(
            &mut targets,
            &opts,
            &sem,
            None,
            None,
            None::<ConfirmRepairFn>,
            |path, content| Box::pin(write_atomic(path, content)),
        )
        .await
        .verify
        .expect("verify should run");

        assert!(!verify.passed);
        assert!(verify.revert_errors.is_empty());
        assert!(!first.written && first.reverted && first.ok);
        assert!(!dup.written && dup.reverted && dup.ok);
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "orig-first\n");
    }

    #[test]
    fn context_url_ssrf_ip_classification() {
        use std::net::IpAddr;
        let ip = |s: &str| s.parse::<IpAddr>().unwrap();
        // Public global IPs allowed regardless of loopback override
        assert!(is_allowed_ip(ip("93.184.216.34"), false));
        assert!(is_allowed_ip(ip("1.1.1.1"), false));
        assert!(is_allowed_ip(
            ip("2606:2800:220:1:248:1893:25c8:1946"),
            false
        ));
        // Loopback blocked by default, allowed only with explicit override
        assert!(!is_allowed_ip(ip("127.0.0.1"), false));
        assert!(is_allowed_ip(ip("127.0.0.1"), true));
        assert!(!is_allowed_ip(ip("::1"), false));
        assert!(is_allowed_ip(ip("::1"), true));
        assert!(!is_allowed_ip(ip("::ffff:127.0.0.1"), false));
        assert!(is_allowed_ip(ip("::ffff:127.0.0.1"), true));
        // Private, link-local, unspecified, CGNAT, documentation, multicast always blocked
        for blocked in [
            "10.0.0.1",
            "172.16.0.1",
            "192.168.1.1",
            "169.254.169.254",
            "0.0.0.0",
            "100.64.0.1",
            "198.18.0.1",
            "224.0.0.1",
            "255.255.255.255",
            "::",
            "fc00::1",
            "fd12:3456::1",
            "fe80::1",
            "ff02::1",
            "2001:db8::1",
            "::ffff:169.254.169.254",
            "::ffff:10.0.0.1",
        ] {
            assert!(
                !is_allowed_ip(ip(blocked), false),
                "{blocked} must be blocked"
            );
            assert!(
                !is_allowed_ip(ip(blocked), true),
                "{blocked} must stay blocked even with loopback override"
            );
        }
    }

    #[test]
    fn context_url_html_stripping_and_media_types() {
        let html = "<!doctype html><html><head><title>Spec</title><style>body { color: red; }</style><script>const x = 1 < 2;</script></head><body><!-- secret --><h1>Hello &amp; Welcome</h1><p>Use <code>mercury</code> &nbsp; &lt;now&gt;.</p></body></html>";
        let stripped = strip_html_to_text(html);
        assert!(stripped.contains("Spec"), "{stripped}");
        assert!(stripped.contains("Hello & Welcome"), "{stripped}");
        assert!(stripped.contains("Use mercury <now>."), "{stripped}");
        assert!(!stripped.contains("color: red"), "{stripped}");
        assert!(!stripped.contains("const x"), "{stripped}");
        assert!(!stripped.contains("secret"), "{stripped}");
        assert!(!stripped.contains("<h1>"), "{stripped}");

        assert!(is_text_media_type("text/plain"));
        assert!(is_text_media_type("text/html"));
        assert!(is_text_media_type("application/json"));
        assert!(is_text_media_type("application/vnd.api+json"));
        assert!(is_text_media_type("application/atom+xml"));
        assert!(!is_text_media_type("application/octet-stream"));
        assert!(!is_text_media_type("image/png"));
        assert!(!is_text_media_type("application/pdf"));
    }

    #[tokio::test]
    async fn read_context_rejects_urls_when_policy_disallows() {
        let err = read_context(&[PathBuf::from("https://example.com/spec.md")])
            .await
            .unwrap_err();
        assert!(err.chain().any(|c| c.is::<UsageError>()));
        assert!(format!("{err:#}").contains("disabled by policy"));
    }

    #[test]
    fn verify_report_json_omits_retry_telemetry_when_unset_and_includes_when_set() {
        let base = VerifyReport {
            command: "cargo check".into(),
            passed: true,
            exit_code: Some(0),
            duration_ms: 10,
            output_tail: String::new(),
            revert_errors: Vec::new(),
            retries_used: None,
            stop_reason: None,
            repair_errors: Vec::new(),
            kept_passing: None,
        };
        let base_val = serde_json::to_value(&base).unwrap();
        assert!(base_val.get("retries_used").is_none());
        assert!(base_val.get("stop_reason").is_none());
        assert!(base_val.get("repair_errors").is_none());

        let with_telemetry = VerifyReport {
            retries_used: Some(1),
            stop_reason: Some("repair_error".into()),
            repair_errors: vec![
                RepairError {
                    path: Some("a.rs".into()),
                    error: "symbol not found".into(),
                },
                RepairError {
                    path: None,
                    error: "spend limit exceeded".into(),
                },
            ],
            ..base
        };
        let tel_val = serde_json::to_value(&with_telemetry).unwrap();
        assert_eq!(tel_val["retries_used"], 1);
        assert_eq!(tel_val["stop_reason"], "repair_error");
        assert_eq!(tel_val["repair_errors"][0]["path"], "a.rs");
        assert_eq!(tel_val["repair_errors"][0]["error"], "symbol not found");
        assert!(tel_val["repair_errors"][1].get("path").is_none());
        assert_eq!(tel_val["repair_errors"][1]["error"], "spend limit exceeded");
    }

    #[tokio::test]
    async fn commit_selected_jobs_with_retries_repairs_only_approved_and_handles_decline() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.rs");
        let b = dir.path().join("b.rs");
        std::fs::write(&a, "fn a() -> i32 { 0 }\n").unwrap();
        std::fs::write(&b, "fn b() -> i32 { 0 }\n").unwrap();

        let calls = Arc::new(AtomicUsize::new(0));
        let calls_cap = Arc::clone(&calls);
        let server = crate::test_support::MockServer::start_with_handler(move |_n, _body| {
            calls_cap.fetch_add(1, Ordering::SeqCst);
            (
                200,
                crate::test_support::ok_completion_body("```rust\nfn a() -> i32 { 42 }\n```"),
            )
        });
        let client = Client::new(
            vec![(
                "stub".into(),
                crate::test_support::stub_provider(&server.url),
            )],
            crate::provider::Ledger::new(None),
        );

        let jobs = vec![
            FileJob {
                path: a.clone(),
                task: FileTask::Edit {
                    instruction: "return 42".into(),
                    lines: None,
                    regex: None,
                    symbol: None,
                    system: None,
                    no_instructions: false,
                    skip_safety_guards: false,
                    patch: false,
                },
            },
            FileJob {
                path: b.clone(),
                task: FileTask::Edit {
                    instruction: "return 99".into(),
                    lines: None,
                    regex: None,
                    symbol: None,
                    system: None,
                    no_instructions: false,
                    skip_safety_guards: false,
                    patch: false,
                },
            },
        ];

        let make_files = || {
            vec![
                FileReport {
                    path: a.display().to_string(),
                    ok: true,
                    changed: true,
                    written: false,
                    reverted: false,
                    created: false,
                    diff: String::new(),
                    error: None,
                    error_info: None,
                    meta: None,
                    dry_run: None,
                    new_content: Some("fn a() -> i32 { 1 }\n".into()),
                    original: Some("fn a() -> i32 { 0 }\n".into()),
                },
                FileReport {
                    path: b.display().to_string(),
                    ok: true,
                    changed: true,
                    written: false,
                    reverted: false,
                    created: false,
                    diff: String::new(),
                    error: None,
                    error_info: None,
                    meta: None,
                    dry_run: None,
                    new_content: Some("fn b() -> i32 { 99 }\n".into()),
                    original: Some("fn b() -> i32 { 0 }\n".into()),
                },
            ]
        };

        #[cfg(windows)]
        let verify_cmd = format!("findstr /C:\"42\" \"{}\" >nul", a.display());
        #[cfg(not(windows))]
        let verify_cmd = format!("grep -q '42' '{}'", a.display());
        let opts = RunOptions {
            concurrency: 2,
            verify: Some(verify_cmd),
            verify_timeout: Duration::from_secs(10),
            verify_retries: 1,
            ..Default::default()
        };

        // 1. Approving repair diff repairs only a.rs and passes verify.
        let mut files = make_files();
        let mut usage = Usage::default();
        let mut repair_prompted_paths = Vec::new();
        let verify = commit_selected_jobs_with_retries(
            &client,
            &jobs,
            &mut files,
            &[true, false],
            &opts,
            &mut usage,
            |entries| {
                repair_prompted_paths.extend(entries.iter().map(|(p, _)| p.to_path_buf()));
                let approved = vec![true; entries.len()];
                Box::pin(async move { approved })
            },
        )
        .await
        .verify
        .expect("verify report");
        assert!(verify.passed);
        assert_eq!(verify.retries_used, Some(1));
        assert_eq!(verify.stop_reason.as_deref(), Some("passed"));
        assert!(verify.repair_errors.is_empty());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(repair_prompted_paths, vec![a.clone()]);
        assert_eq!(
            std::fs::read_to_string(&a).unwrap(),
            "fn a() -> i32 { 42 }\n"
        );
        assert_eq!(
            std::fs::read_to_string(&b).unwrap(),
            "fn b() -> i32 { 0 }\n"
        );

        // 2. Declining repair diff rolls back a.rs with stop_reason=user_declined.
        std::fs::write(&a, "fn a() -> i32 { 0 }\n").unwrap();
        let mut files2 = make_files();
        let mut usage2 = Usage::default();
        let verify2 = commit_selected_jobs_with_retries(
            &client,
            &jobs,
            &mut files2,
            &[true, false],
            &opts,
            &mut usage2,
            |entries| {
                let declined = vec![false; entries.len()];
                Box::pin(async move { declined })
            },
        )
        .await
        .verify
        .expect("verify report");
        assert!(!verify2.passed);
        assert_eq!(verify2.retries_used, Some(1));
        assert_eq!(verify2.stop_reason.as_deref(), Some("user_declined"));
        assert!(!files2[0].written && files2[0].reverted);
        assert!(!files2[1].written && !files2[1].reverted);
        assert_eq!(
            std::fs::read_to_string(&a).unwrap(),
            "fn a() -> i32 { 0 }\n"
        );
        assert_eq!(
            std::fs::read_to_string(&b).unwrap(),
            "fn b() -> i32 { 0 }\n"
        );
    }

    #[tokio::test]
    async fn verify_retries_preserves_scoped_edit_range_and_aborts_on_unresolvable_range() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let dir = tempfile::tempdir().unwrap();

        // 1. --lines 2:2 keeps lines 1 and 3 untouched across repair.
        let scoped = dir.path().join("scoped.rs");
        let scoped_orig = "const HEADER: i32 = 1;\nconst MID: i32 = 2;\nconst FOOTER: i32 = 3;\n";
        std::fs::write(&scoped, scoped_orig).unwrap();

        let server1 = crate::test_support::MockServer::start_with_handler(|n, _body| {
            if n == 1 {
                (
                    200,
                    crate::test_support::ok_completion_body("```rust\nconst MID: i32 = 999;\n```"),
                )
            } else {
                (
                    200,
                    crate::test_support::ok_completion_body("```rust\nconst MID: i32 = 42;\n```"),
                )
            }
        });
        let client1 = Client::new(
            vec![(
                "stub".into(),
                crate::test_support::stub_provider(&server1.url),
            )],
            crate::provider::Ledger::new(None),
        );
        #[cfg(windows)]
        let verify_cmd1 = format!("findstr /C:\"MID: i32 = 42\" \"{}\" >nul", scoped.display());
        #[cfg(not(windows))]
        let verify_cmd1 = format!("grep -q 'MID: i32 = 42' '{}'", scoped.display());
        let report1 = run_jobs(
            &client1,
            &[FileJob {
                path: scoped.clone(),
                task: FileTask::Edit {
                    instruction: "set MID to 42".into(),
                    lines: Some("2:2".into()),
                    regex: None,
                    symbol: None,
                    system: None,
                    no_instructions: false,
                    skip_safety_guards: false,
                    patch: false,
                },
            }],
            &RunOptions {
                write: true,
                verify: Some(verify_cmd1),
                verify_timeout: Duration::from_secs(10),
                verify_retries: 2,
                concurrency: 1,
                ..Default::default()
            },
        )
        .await;
        assert!(report1.ok);
        let v1 = report1.verify.as_ref().unwrap();
        assert!(v1.passed);
        assert_eq!(v1.retries_used, Some(1));
        assert_eq!(v1.stop_reason.as_deref(), Some("passed"));
        assert_eq!(
            std::fs::read_to_string(&scoped).unwrap(),
            "const HEADER: i32 = 1;\nconst MID: i32 = 42;\nconst FOOTER: i32 = 3;\n"
        );

        // 2. Unresolvable --symbol during repair aborts immediately without calling provider again.
        let sym_file = dir.path().join("sym.rs");
        let sym_orig = "fn keep() {}\nfn target_fn() -> i32 { 1 }\n";
        std::fs::write(&sym_file, sym_orig).unwrap();
        let sym_calls = Arc::new(AtomicUsize::new(0));
        let sym_calls_cap = Arc::clone(&sym_calls);
        let server2 = crate::test_support::MockServer::start_with_handler(move |_n, _body| {
            sym_calls_cap.fetch_add(1, Ordering::SeqCst);
            (
                200,
                crate::test_support::ok_completion_body(
                    "```rust\nfn renamed_fn() -> i32 { 2 }\n```",
                ),
            )
        });
        let client2 = Client::new(
            vec![(
                "stub".into(),
                crate::test_support::stub_provider(&server2.url),
            )],
            crate::provider::Ledger::new(None),
        );
        let report2 = run_jobs(
            &client2,
            &[FileJob {
                path: sym_file.clone(),
                task: FileTask::Edit {
                    instruction: "update target_fn".into(),
                    lines: None,
                    regex: None,
                    symbol: Some("target_fn".into()),
                    system: None,
                    no_instructions: false,
                    skip_safety_guards: false,
                    patch: false,
                },
            }],
            &RunOptions {
                write: true,
                verify: Some("exit 1".into()),
                verify_timeout: Duration::from_secs(10),
                verify_retries: 2,
                concurrency: 1,
                ..Default::default()
            },
        )
        .await;
        assert!(!report2.ok);
        assert_eq!(sym_calls.load(Ordering::SeqCst), 1);
        let v2 = report2.verify.as_ref().unwrap();
        assert!(!v2.passed);
        assert_eq!(v2.retries_used, Some(1));
        assert_eq!(v2.stop_reason.as_deref(), Some("repair_error"));
        assert_eq!(v2.repair_errors.len(), 1);
        assert_eq!(
            v2.repair_errors[0].path.as_deref(),
            Some(sym_file.to_string_lossy().as_ref())
        );
        assert!(
            v2.repair_errors[0].error.contains("target_fn"),
            "unexpected repair error: {:?}",
            v2.repair_errors
        );
        assert_eq!(std::fs::read_to_string(&sym_file).unwrap(), sym_orig);
    }
}
