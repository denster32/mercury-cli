//! Minimal Model Context Protocol server over stdio (newline-delimited
//! JSON-RPC 2.0), so agents such as Claude Code, Codex or Cursor can call
//! Mercury as native tools:
//!
//! ```text
//! claude mcp add mercury -- mercury mcp
//! ```

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex as StdMutex, Weak};
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::{
    mpsc, watch, Mutex, Notify, OwnedMutexGuard, OwnedRwLockWriteGuard, RwLock, Semaphore,
};
use tokio::task::JoinSet;

use crate::batch;
use crate::config;
use crate::mcp_schema::tool_list;
use crate::ops::{self, ExecOverrides, FileJob, FileTask, RunOptions, VerifyOptions};
use crate::provider::Client;
use crate::tasks::{self, GenRequest, SchemaInput};
use crate::undo;

const PROTOCOL_VERSION: &str = "2025-06-18";
const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &[PROTOCOL_VERSION];

fn negotiate_protocol_version(requested: Option<&str>) -> &'static str {
    match requested {
        Some(ver) => SUPPORTED_PROTOCOL_VERSIONS
            .iter()
            .copied()
            .find(|&supported| supported == ver)
            .unwrap_or(PROTOCOL_VERSION),
        None => PROTOCOL_VERSION,
    }
}

enum McpError {
    InvalidParams(anyhow::Error),
    ToolExecution(anyhow::Error),
}

fn classify_mcp_error(e: anyhow::Error) -> McpError {
    if e.chain().any(|c| c.is::<crate::UsageError>()) {
        McpError::InvalidParams(e)
    } else {
        McpError::ToolExecution(e)
    }
}

/// Resolved per-call provider `Client` and config-derived `RunOptions` snapshot.
#[derive(Clone)]
pub struct ResolvedClient {
    pub client: Client,
    pub base: RunOptions,
}

/// Resolves a provider-backed `Client` and `RunOptions` snapshot on demand for
/// provider-backed MCP `tools/call` requests.
pub trait ClientResolver: Send + Sync {
    fn resolve(&self) -> Result<ResolvedClient>;
}

/// Static resolver that always returns the same prebuilt `Client` (with a fresh
/// per-call spend ledger) and `RunOptions`.
pub struct StaticClientResolver {
    client: Client,
    base: RunOptions,
}

impl StaticClientResolver {
    pub fn new(client: Client, base: RunOptions) -> Self {
        Self { client, base }
    }
}

impl ClientResolver for StaticClientResolver {
    fn resolve(&self) -> Result<ResolvedClient> {
        Ok(ResolvedClient {
            client: self.client.with_fresh_ledger(),
            base: self.base.clone(),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FileStamp {
    exists: bool,
    len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    dev: u64,
}

impl FileStamp {
    fn of(path: &Path) -> Self {
        match std::fs::metadata(path) {
            Ok(meta) => {
                #[cfg(unix)]
                let (ino, dev) = {
                    use std::os::unix::fs::MetadataExt;
                    (meta.ino(), meta.dev())
                };
                Self {
                    exists: true,
                    len: meta.len(),
                    modified: meta.modified().ok(),
                    #[cfg(unix)]
                    ino,
                    #[cfg(unix)]
                    dev,
                }
            }
            Err(_) => Self {
                exists: false,
                len: 0,
                modified: None,
                #[cfg(unix)]
                ino: 0,
                #[cfg(unix)]
                dev: 0,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ConfigFingerprint {
    entries: Vec<(PathBuf, FileStamp)>,
}

impl ConfigFingerprint {
    fn capture(explicit: Option<&Path>, instructions_file: Option<&Path>) -> Self {
        let mut paths = Vec::with_capacity(4);
        if let Some(p) = explicit {
            paths.push(p.to_path_buf());
        } else {
            if let Some(global) = crate::config::global_config_path() {
                paths.push(global);
            }
            if let Ok(cwd) = std::env::current_dir() {
                if let Some(project) = crate::config::find_project_config(&cwd) {
                    paths.push(project);
                } else {
                    paths.push(cwd.join(crate::config::PROJECT_CONFIG_NAME));
                }
            }
        }
        if let Some(instr) = instructions_file {
            paths.push(instr.to_path_buf());
        }
        if let Some(keys_path) = crate::keys::default_keys_path() {
            paths.push(keys_path);
        }
        let entries = paths
            .into_iter()
            .map(|p| {
                let stamp = FileStamp::of(&p);
                (p, stamp)
            })
            .collect();
        Self { entries }
    }
}

type ClientBuilder =
    Box<dyn Fn(&crate::config::Config, reqwest::Client) -> Result<ResolvedClient> + Send + Sync>;

struct CachedClient {
    fingerprint: ConfigFingerprint,
    instructions_file: Option<PathBuf>,
    resolved: ResolvedClient,
}

/// Lazy, metadata-checked client resolver for `mercury mcp`.
///
/// Defers `Client` construction until a provider-backed tool is called, checks
/// lightweight `std::fs::metadata` fingerprints of active config paths and
/// `keys.json` on each call, and reloads `Config::load` only when uncached or
/// when file metadata changes. Shares a single `reqwest::Client` across reloads
/// to preserve HTTP connection pooling.
pub struct ReloadingClientResolver {
    explicit_config: Option<PathBuf>,
    http: reqwest::Client,
    builder: ClientBuilder,
    state: StdMutex<Option<CachedClient>>,
}

impl ReloadingClientResolver {
    pub fn new<F>(explicit_config: Option<PathBuf>, http: reqwest::Client, builder: F) -> Self
    where
        F: Fn(&crate::config::Config, reqwest::Client) -> Result<ResolvedClient>
            + Send
            + Sync
            + 'static,
    {
        Self {
            explicit_config,
            http,
            builder: Box::new(builder),
            state: StdMutex::new(None),
        }
    }
}

impl ClientResolver for ReloadingClientResolver {
    fn resolve(&self) -> Result<ResolvedClient> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cached) = guard.as_ref() {
            let current = ConfigFingerprint::capture(
                self.explicit_config.as_deref(),
                cached.instructions_file.as_deref(),
            );
            if current == cached.fingerprint {
                return Ok(ResolvedClient {
                    client: cached.resolved.client.with_fresh_ledger(),
                    base: cached.resolved.base.clone(),
                });
            }
        }

        let cfg = match crate::config::Config::load(self.explicit_config.as_deref()) {
            Ok(cfg) => cfg,
            Err(err) => {
                *guard = None;
                return Err(err);
            }
        };
        let instructions_file = cfg.instructions_file.as_ref().map(PathBuf::from);
        let resolved = match (self.builder)(&cfg, self.http.clone()) {
            Ok(resolved) => resolved,
            Err(err) => {
                *guard = None;
                return Err(err);
            }
        };
        let fingerprint = ConfigFingerprint::capture(
            self.explicit_config.as_deref(),
            instructions_file.as_deref(),
        );
        let snapshot = ResolvedClient {
            client: resolved.client.with_fresh_ledger(),
            base: resolved.base.clone(),
        };
        *guard = Some(CachedClient {
            fingerprint,
            instructions_file,
            resolved,
        });
        Ok(snapshot)
    }
}

#[cfg(test)]
type PathNormalizer = Arc<dyn Fn(&std::path::Path) -> PathBuf + Send + Sync>;

/// Coordinates concurrent writing tool calls within one `mercury mcp` process.
///
/// A call holds a mutex per target file from reading it to writing it, so two
/// edits of one file queue up. The workspace lock is only taken after the model
/// has answered (see `commit_gate`), so calls on different files wait for the
/// model side by side even when each runs its own `verify`.
#[derive(Default)]
struct WorkspaceLocks {
    workspace: Arc<RwLock<()>>,
    paths: StdMutex<HashMap<PathBuf, Weak<Mutex<()>>>>,
    #[cfg(test)]
    normalizer: Option<PathNormalizer>,
}

/// Per-path guards held for a whole write call, from reading the files to
/// writing them, plus the normalized form of each requested path.
type PathGuards = (Option<Vec<OwnedMutexGuard<()>>>, Option<Vec<PathBuf>>);

impl WorkspaceLocks {
    #[cfg(test)]
    fn with_normalizer(normalizer: PathNormalizer) -> Self {
        Self {
            normalizer: Some(normalizer),
            ..Self::default()
        }
    }

    async fn normalize_paths(&self, paths: Vec<PathBuf>) -> Vec<PathBuf> {
        #[cfg(test)]
        if let Some(normalizer) = &self.normalizer {
            let normalizer = Arc::clone(normalizer);
            return ops::normalize_target_paths_with(paths, move |p| normalizer(p)).await;
        }
        ops::normalize_target_paths(paths).await
    }

    async fn acquire_exclusive(&self) -> OwnedRwLockWriteGuard<()> {
        Arc::clone(&self.workspace).write_owned().await
    }

    /// The lock a call takes once the model has answered, just for writing and
    /// checking. Calls that run a shell check (or commit) get the workspace to
    /// themselves; plain writes only wait for those.
    fn commit_gate(&self, exclusive: bool) -> ops::CommitGate {
        ops::CommitGate {
            lock: Arc::clone(&self.workspace),
            exclusive,
        }
    }

    async fn acquire(&self, paths: &[PathBuf]) -> PathGuards {
        if paths.is_empty() {
            return (None, None);
        }

        // Canonicalize off the async workers. Sorted order keeps two calls that
        // want the same files from deadlocking.
        let normalized = self.normalize_paths(paths.to_vec()).await;
        let mut canonical = normalized.clone();
        canonical.sort();
        canonical.dedup();

        let path_mutexes: Vec<Arc<Mutex<()>>> = {
            let mut map = self.paths.lock().unwrap_or_else(|e| e.into_inner());
            map.retain(|_, weak| weak.strong_count() > 0);
            canonical
                .into_iter()
                .map(|path| {
                    if let Some(existing) = map.get(&path).and_then(Weak::upgrade) {
                        existing
                    } else {
                        let mutex = Arc::new(Mutex::new(()));
                        map.insert(path, Arc::downgrade(&mutex));
                        mutex
                    }
                })
                .collect()
        };

        let mut guards = Vec::with_capacity(path_mutexes.len());
        for mutex in path_mutexes {
            guards.push(mutex.lock_owned().await);
        }

        (Some(guards), Some(normalized))
    }
}

/// How much of each change a tool result carries back to the calling agent. A
/// file that did not exist before always gets line counts once it is written:
/// repeating it would cost the caller what writing it by hand would have.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum DiffDetail {
    #[default]
    Full,
    Stat,
}

impl DiffDetail {
    /// Replace each entry's `diff` with line counts when only `stat` was asked for.
    fn apply(self, report: &mut Value) {
        for list in ["files", "results"] {
            let Some(entries) = report.get_mut(list).and_then(Value::as_array_mut) else {
                continue;
            };
            for entry in entries.iter_mut().filter_map(Value::as_object_mut) {
                let is = |key: &str| entry.get(key) == Some(&Value::Bool(true));
                if self == Self::Full && !(is("created") && is("written")) {
                    continue;
                }
                if let Some(Value::String(diff)) = entry.remove("diff") {
                    let (added, removed) = tasks::diff_stats(&diff);
                    entry.insert("added".into(), added.into());
                    entry.insert("removed".into(), removed.into());
                }
            }
        }
    }
}

#[derive(Debug, Deserialize, Serialize)]
struct EditArgs {
    files: Vec<PathBuf>,
    instruction: String,
    #[serde(default)]
    lines: Option<String>,
    #[serde(default)]
    regex: Option<String>,
    #[serde(default)]
    symbol: Option<String>,
    #[serde(default, alias = "context")]
    context_files: Vec<PathBuf>,
    #[serde(default)]
    include_ignored: bool,
    system: Option<String>,
    #[serde(default)]
    no_instructions: bool,
    #[serde(flatten)]
    overrides: ExecOverrides,
    #[serde(flatten)]
    verify: VerifyOptions,
    #[serde(default)]
    skip_safety_guards: bool,
    #[serde(default)]
    patch: bool,
    #[serde(default)]
    require_clean_git: bool,
    #[serde(default)]
    auto_commit: Option<bool>,
    #[serde(default)]
    commit_message: Option<String>,
    #[serde(default)]
    no_undo: bool,
    #[serde(default)]
    dry_run: bool,
    #[serde(default)]
    diff: DiffDetail,
}

#[derive(Debug, Deserialize, Serialize)]
struct FillArgs {
    #[serde(default)]
    file: Option<PathBuf>,
    #[serde(default)]
    files: Option<Vec<PathBuf>>,
    #[serde(default)]
    hint: Option<String>,
    #[serde(default)]
    marker: Option<String>,
    #[serde(default, alias = "context")]
    context_files: Vec<PathBuf>,
    #[serde(default)]
    include_ignored: bool,
    system: Option<String>,
    #[serde(default)]
    no_instructions: bool,
    #[serde(flatten)]
    overrides: ExecOverrides,
    #[serde(flatten)]
    verify: VerifyOptions,
    #[serde(default)]
    require_clean_git: bool,
    #[serde(default)]
    auto_commit: Option<bool>,
    #[serde(default)]
    commit_message: Option<String>,
    #[serde(default)]
    no_undo: bool,
    #[serde(default)]
    dry_run: bool,
    #[serde(default)]
    diff: DiffDetail,
}

#[derive(Debug, Deserialize, Serialize)]
struct GenerateArgs {
    prompt: String,
    #[serde(default)]
    system: Option<String>,
    #[serde(default)]
    no_instructions: bool,
    #[serde(default, alias = "context")]
    context_files: Vec<PathBuf>,
    #[serde(default)]
    include_ignored: bool,
    #[serde(default, alias = "code")]
    code_only: bool,
    #[serde(default)]
    schema: Option<SchemaInput>,
    #[serde(flatten)]
    overrides: ExecOverrides,
    #[serde(default)]
    dry_run: bool,
}

#[derive(Debug, Deserialize, Serialize)]
struct BatchArgs {
    jobs: Vec<Value>,
    #[serde(default, alias = "context")]
    context_files: Vec<PathBuf>,
    #[serde(default)]
    include_ignored: bool,
    #[serde(flatten)]
    overrides: ExecOverrides,
    #[serde(flatten)]
    verify: VerifyOptions,
    #[serde(default)]
    no_instructions: bool,
    #[serde(default)]
    skip_safety_guards: bool,
    #[serde(default)]
    fail_fast: bool,
    #[serde(default)]
    require_clean_git: bool,
    #[serde(default)]
    auto_commit: Option<bool>,
    #[serde(default)]
    commit_message: Option<String>,
    #[serde(default)]
    no_undo: bool,
    #[serde(default)]
    dry_run: bool,
    #[serde(default)]
    diff: DiffDetail,
}

#[derive(Debug, Deserialize, Serialize)]
struct UndoArgs {
    #[serde(default)]
    force: bool,
    #[serde(default)]
    dry_run: bool,
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct StatusArgs {}

trait ToolArgs: DeserializeOwned {
    const OWN_KEYS: &'static [&'static str];
    const ALIAS_PAIRS: &'static [(&'static str, &'static str)] = &[];
    const HAS_OVERRIDES: bool = true;
    const HAS_VERIFY: bool;

    fn is_allowed_key(key: &str) -> bool {
        Self::OWN_KEYS.contains(&key)
            || (Self::HAS_OVERRIDES && ExecOverrides::KEYS.contains(&key))
            || (Self::HAS_VERIFY && VerifyOptions::KEYS.contains(&key))
    }
}

impl ToolArgs for EditArgs {
    const OWN_KEYS: &'static [&'static str] = &[
        "files",
        "instruction",
        "lines",
        "regex",
        "symbol",
        "context_files",
        "context",
        "include_ignored",
        "system",
        "no_instructions",
        "skip_safety_guards",
        "patch",
        "require_clean_git",
        "auto_commit",
        "commit_message",
        "no_undo",
        "dry_run",
        "diff",
    ];
    const ALIAS_PAIRS: &'static [(&'static str, &'static str)] = &[("context_files", "context")];
    const HAS_VERIFY: bool = true;
}

impl ToolArgs for FillArgs {
    const OWN_KEYS: &'static [&'static str] = &[
        "file",
        "files",
        "hint",
        "marker",
        "context_files",
        "context",
        "dry_run",
        "diff",
        "include_ignored",
        "system",
        "no_instructions",
        "require_clean_git",
        "auto_commit",
        "commit_message",
        "no_undo",
    ];
    const ALIAS_PAIRS: &'static [(&'static str, &'static str)] = &[("context_files", "context")];
    const HAS_VERIFY: bool = true;
}

impl ToolArgs for GenerateArgs {
    const OWN_KEYS: &'static [&'static str] = &[
        "prompt",
        "system",
        "no_instructions",
        "context_files",
        "context",
        "include_ignored",
        "code_only",
        "code",
        "schema",
        "dry_run",
    ];
    const ALIAS_PAIRS: &'static [(&'static str, &'static str)] =
        &[("context_files", "context"), ("code_only", "code")];
    const HAS_VERIFY: bool = false;
}

impl ToolArgs for BatchArgs {
    const OWN_KEYS: &'static [&'static str] = &[
        "jobs",
        "context_files",
        "context",
        "include_ignored",
        "no_instructions",
        "skip_safety_guards",
        "fail_fast",
        "require_clean_git",
        "auto_commit",
        "commit_message",
        "no_undo",
        "dry_run",
        "diff",
    ];
    const ALIAS_PAIRS: &'static [(&'static str, &'static str)] = &[("context_files", "context")];
    const HAS_VERIFY: bool = true;
}

impl ToolArgs for StatusArgs {
    const OWN_KEYS: &'static [&'static str] = &[];
    const HAS_VERIFY: bool = false;
    const HAS_OVERRIDES: bool = false;
}

impl ToolArgs for UndoArgs {
    const OWN_KEYS: &'static [&'static str] = &["force", "dry_run"];
    const HAS_OVERRIDES: bool = false;
    const HAS_VERIFY: bool = false;
}

fn parse_args<T: ToolArgs>(tool: &str, args: &Value) -> Result<T> {
    if let Some(obj) = args.as_object() {
        for key in obj.keys() {
            if !T::is_allowed_key(key) {
                anyhow::bail!("invalid arguments for `{tool}`: unknown field `{key}`");
            }
        }
        for &(primary, alias) in T::ALIAS_PAIRS {
            if obj.contains_key(primary) && obj.contains_key(alias) {
                anyhow::bail!(
                    "invalid arguments for `{tool}`: pass either `{primary}` or `{alias}`, not both"
                );
            }
        }
    }
    serde_json::from_value(args.clone()).with_context(|| format!("invalid arguments for `{tool}`"))
}

const PROGRESS_FLUSH_INTERVAL: Duration = Duration::from_millis(50);
const PROGRESS_FLUSH_BYTES: usize = 4 * 1024;
const STDOUT_CHANNEL_CAPACITY: usize = 256;

#[derive(Clone)]
struct StdoutWriter {
    tx: mpsc::Sender<Vec<u8>>,
}

impl StdoutWriter {
    fn spawn() -> (Self, tokio::task::JoinHandle<Result<()>>) {
        Self::spawn_with(std::io::stdout())
    }

    fn spawn_with<W: Write + Send + 'static>(
        writer: W,
    ) -> (Self, tokio::task::JoinHandle<Result<()>>) {
        let (tx, mut rx) = mpsc::channel::<Vec<u8>>(STDOUT_CHANNEL_CAPACITY);
        let handle = tokio::task::spawn_blocking(move || {
            let mut out = std::io::BufWriter::new(writer);
            while let Some(first) = rx.blocking_recv() {
                out.write_all(&first)?;
                while let Ok(next) = rx.try_recv() {
                    out.write_all(&next)?;
                }
                out.flush()?;
            }
            Ok(())
        });
        (Self { tx }, handle)
    }

    async fn write_value(&self, value: &Value) -> Result<()> {
        let mut bytes = serde_json::to_vec(value)?;
        bytes.push(b'\n');
        self.tx
            .send(bytes)
            .await
            .map_err(|_| anyhow::anyhow!("stdout writer closed"))
    }
}

struct ProgressEmitter {
    token: Value,
    stdout: StdoutWriter,
}

struct ProgressBuffer {
    schema_mode: bool,
    text: String,
    buffered_bytes: usize,
    dirty: bool,
    closed: bool,
    broken: bool,
}

struct ProgressState {
    buf: StdMutex<ProgressBuffer>,
    notify: Notify,
    flush_bytes: usize,
}

impl ProgressState {
    fn new(schema_mode: bool, flush_bytes: usize) -> Arc<Self> {
        Arc::new(Self {
            buf: StdMutex::new(ProgressBuffer {
                schema_mode,
                text: String::new(),
                buffered_bytes: 0,
                dirty: false,
                closed: false,
                broken: false,
            }),
            notify: Notify::new(),
            flush_bytes,
        })
    }

    fn push(&self, delta: &str) {
        if delta.is_empty() {
            return;
        }
        let should_notify = {
            let mut buf = self.buf.lock().expect("progress buffer poisoned");
            if buf.broken || buf.closed {
                return;
            }
            let was_dirty = buf.dirty;
            buf.dirty = true;
            if buf.schema_mode {
                buf.buffered_bytes += delta.len();
                !was_dirty
            } else {
                buf.text.push_str(delta);
                !was_dirty || buf.text.len() >= self.flush_bytes
            }
        };
        if should_notify {
            self.notify.notify_one();
        }
    }

    fn close(&self) {
        {
            let mut buf = self.buf.lock().expect("progress buffer poisoned");
            buf.closed = true;
        }
        self.notify.notify_one();
    }
}

async fn run_progress_forwarder(
    state: Arc<ProgressState>,
    emitter: ProgressEmitter,
    flush_interval: Duration,
) {
    let mut progress = 0u64;
    loop {
        let ready_now = {
            let notified = state.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let (has_data, closed, ready_now) = {
                let buf = state.buf.lock().expect("progress buffer poisoned");
                let ready_now =
                    buf.closed || (!buf.schema_mode && buf.text.len() >= state.flush_bytes);
                (buf.dirty, buf.closed, ready_now)
            };
            if !has_data {
                if closed {
                    break;
                }
                notified.await;
                continue;
            }
            ready_now
        };

        if !ready_now {
            let deadline = tokio::time::Instant::now() + flush_interval;
            loop {
                let notified = state.notify.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                let should_flush = {
                    let buf = state.buf.lock().expect("progress buffer poisoned");
                    buf.closed || (!buf.schema_mode && buf.text.len() >= state.flush_bytes)
                };
                if should_flush {
                    break;
                }
                match tokio::time::timeout_at(deadline, notified).await {
                    Ok(()) => continue,
                    Err(_) => break,
                }
            }
        }

        let message = {
            let mut buf = state.buf.lock().expect("progress buffer poisoned");
            if !buf.dirty {
                if buf.closed {
                    break;
                }
                continue;
            }
            buf.dirty = false;
            if buf.schema_mode {
                format!("receiving structured output ({} bytes)", buf.buffered_bytes)
            } else {
                std::mem::take(&mut buf.text)
            }
        };

        progress += 1;
        let note = json!({
            "jsonrpc": "2.0",
            "method": "notifications/progress",
            "params": {
                "progressToken": emitter.token,
                "progress": progress,
                "message": message,
            }
        });
        if emitter.stdout.write_value(&note).await.is_err() {
            let mut buf = state.buf.lock().expect("progress buffer poisoned");
            buf.broken = true;
            buf.text.clear();
            buf.text.shrink_to_fit();
            buf.dirty = false;
            break;
        }
    }
}

type OnProgress = Box<dyn FnMut(ops::ProgressEvent) + Send>;

impl ProgressEmitter {
    /// One note per finished file or job. A client that does not read its
    /// pipe loses notes rather than holding up the work.
    fn into_job_callback(self) -> OnProgress {
        Box::new(move |event| {
            let failed = match event.failed {
                0 => String::new(),
                n => format!(" ({n} failed)"),
            };
            let note = json!({
                "jsonrpc": "2.0",
                "method": "notifications/progress",
                "params": {
                    "progressToken": self.token,
                    "progress": event.completed,
                    "total": event.total,
                    "message": format!("{}{failed}", event.label),
                }
            });
            let _ = self.stdout.tx.try_send(format!("{note}\n").into_bytes());
        })
    }
}

fn extract_progress_token(params: &Value) -> Option<Value> {
    params
        .get("_meta")
        .and_then(|meta| meta.get("progressToken"))
        .filter(|tok| tok.is_string() || tok.is_number())
        .cloned()
}

async fn generate_with_progress(
    client: &Client,
    req: &GenRequest,
    emitter: ProgressEmitter,
) -> Result<tasks::GenResult> {
    let state = ProgressState::new(req.schema.is_some(), PROGRESS_FLUSH_BYTES);
    let forwarder = tokio::spawn(run_progress_forwarder(
        Arc::clone(&state),
        emitter,
        PROGRESS_FLUSH_INTERVAL,
    ));

    let res = {
        let mut sink = |delta: &str| state.push(delta);
        tasks::generate_stream(client, req, &mut sink).await
    };
    state.close();
    let _ = forwarder.await;

    let mut r = res?;
    if let Some(schema) = &req.schema {
        // Same contract as `tasks::generate`: structured output must be complete, valid JSON.
        if r.truncated {
            return Err(tasks::TruncatedError.into());
        }
        r.output = tasks::extract_and_validate_json(&r.output, schema.validator())?;
    } else if req.code_only {
        r.output = tasks::extract_code(&r.output);
    }
    Ok(r)
}

fn scope_call_client(
    client: &Client,
    overrides: &ExecOverrides,
) -> std::result::Result<Client, McpError> {
    client.with_overrides(overrides).map_err(classify_mcp_error)
}

fn build_status_report(client: &Client, base: &RunOptions) -> Value {
    let active_chain: Vec<Value> = client
        .candidates()
        .iter()
        .map(|(name, p)| {
            json!({
                "provider": name,
                "model": p.model,
                "diffusion": p.diffusion,
            })
        })
        .collect();
    let instructions_active = base
        .instructions
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty());

    let (default, fallback, providers, ready_providers) = if let Some(cfg) = client.config() {
        let report = cfg.inspect(None, None);
        let ready: Vec<String> = report
            .providers
            .values()
            .filter(|p| p.ready)
            .map(|p| p.name.clone())
            .collect();
        let rows: Vec<Value> = report
            .providers
            .into_values()
            .map(|p| {
                let profile_names: Vec<String> = p.profiles.keys().cloned().collect();
                json!({
                    "name": p.name,
                    "base_url": p.base_url,
                    "model": p.model,
                    "diffusion": p.diffusion,
                    "api_key_env": p.api_key_env,
                    "api_key_set": p.api_key_set,
                    "ready": p.ready,
                    "price_in_per_mtok": p.price_in_per_mtok,
                    "price_out_per_mtok": p.price_out_per_mtok,
                    "request_usage_cost": p.request_usage_cost,
                    "timeout_secs": p.timeout_secs,
                    "profiles": profile_names,
                    "extra": p.extra,
                    "profile_params": p.profiles,
                })
            })
            .collect();
        (report.default, report.fallback, rows, ready)
    } else {
        let fallback: Vec<String> = client
            .candidates()
            .iter()
            .map(|(name, _)| name.clone())
            .collect();
        let default = fallback
            .first()
            .cloned()
            .unwrap_or_else(|| "auto".to_string());
        let ready: Vec<String> = client
            .candidates()
            .iter()
            .filter(|(_, p)| p.is_ready())
            .map(|(name, _)| name.clone())
            .collect();
        let rows: Vec<Value> = client
            .candidates()
            .iter()
            .map(|(name, p)| {
                let profile_names: Vec<String> = p.profiles.keys().cloned().collect();
                let profile_params: std::collections::BTreeMap<
                    String,
                    std::collections::BTreeMap<String, Value>,
                > = p
                    .profiles
                    .iter()
                    .map(|(k, v)| (k.clone(), config::redact_toml_map(v)))
                    .collect();
                json!({
                    "name": name,
                    "base_url": config::redact_url(&p.base_url),
                    "model": p.model,
                    "diffusion": p.diffusion,
                    "api_key_env": p.api_key_env,
                    "api_key_set": p.api_key().is_some(),
                    "ready": p.is_ready(),
                    "price_in_per_mtok": p.price_in_per_mtok,
                    "price_out_per_mtok": p.price_out_per_mtok,
                    "request_usage_cost": p.request_usage_cost,
                    "timeout_secs": p.timeout_secs,
                    "profiles": profile_names,
                    "extra": config::redact_toml_map(&p.extra),
                    "profile_params": profile_params,
                })
            })
            .collect();
        (default, fallback, rows, ready)
    };

    json!({
        "ok": true,
        "default": default,
        "fallback": fallback,
        "active_chain": active_chain,
        "active_profile": client.profile(),
        "max_cost_usd": client.ledger.ceiling_usd(),
        "concurrency": base.concurrency,
        "dry_run": base.dry_run,
        "instructions_active": instructions_active,
        "ready_providers": ready_providers,
        "providers": providers,
    })
}

struct FileToolExec<'a> {
    context_files: &'a [PathBuf],
    include_ignored: bool,
    overrides: &'a ExecOverrides,
    verify: &'a VerifyOptions,
    require_clean_git: bool,
    auto_commit: Option<bool>,
    commit_message: Option<String>,
    no_undo: bool,
    dry_run: bool,
    diff: DiffDetail,
}

fn validate_commit_message(msg: Option<&str>) -> std::result::Result<(), McpError> {
    if let Some(m) = msg {
        if m.trim().is_empty() {
            return Err(McpError::InvalidParams(anyhow::anyhow!(
                "`commit_message` must not be empty"
            )));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn run_file_tool(
    client: &Client,
    base: &RunOptions,
    locks: &WorkspaceLocks,
    llm_permits: Option<&Arc<Semaphore>>,
    files: Vec<PathBuf>,
    exec: FileToolExec<'_>,
    task: FileTask,
    progress: Option<ProgressEmitter>,
) -> std::result::Result<(Value, bool), McpError> {
    validate_commit_message(exec.commit_message.as_deref())?;
    exec.verify.validate().map_err(McpError::InvalidParams)?;
    let client = scope_call_client(client, exec.overrides)?;
    let dry_run = base.dry_run || exec.dry_run;
    let write = exec.verify.effective_write();
    let require_clean_git = exec.require_clean_git || base.require_clean_git;
    let auto_commit = exec
        .auto_commit
        .unwrap_or_else(|| exec.commit_message.is_some() || base.auto_commit);
    let record_undo = !exec.no_undo && base.undo;
    let context = ops::read_context_with_options(
        exec.context_files,
        ops::ContextOptions {
            include_ignored: exec.include_ignored,
            allow_urls: false,
        },
    )
    .await
    .map_err(classify_mcp_error)?;
    let (_guard, normalized_paths) = if write && !dry_run {
        locks.acquire(&files).await
    } else {
        (None, None)
    };
    if write && !dry_run && require_clean_git {
        undo::check_clean_git(&files)
            .await
            .map_err(McpError::ToolExecution)?;
    }
    let (command_kind, commit_detail) = match &task {
        FileTask::Edit { instruction, .. } => ("edit", Some(instruction.clone())),
        FileTask::Fill { hint, .. } => ("fill", hint.clone()),
        FileTask::Gen { prompt, .. } => ("gen", Some(prompt.clone())),
    };
    let jobs: Vec<FileJob> = files
        .into_iter()
        .map(|path| FileJob {
            path,
            task: task.clone(),
        })
        .collect();
    let mut opts = base.with_overrides(exec.overrides, Some(exec.verify));
    opts.dry_run = dry_run;
    opts.context = context;
    opts.commit_gate = Some(locks.commit_gate(exec.verify.verify.is_some() || auto_commit));
    opts.auto_commit = write && !dry_run && auto_commit;
    opts.commit_message = exec.commit_message;
    opts.commit_command = Some(command_kind.to_string());
    opts.commit_detail = commit_detail;
    opts.undo_command = (write && !dry_run && record_undo).then(|| command_kind.to_string());
    let report = ops::run_jobs_with_normalized(
        &client,
        &jobs,
        &opts,
        normalized_paths.as_deref(),
        llm_permits.cloned(),
        progress.map(ProgressEmitter::into_job_callback),
    )
    .await;
    let mut value = serde_json::to_value(&report).map_err(|e| McpError::ToolExecution(e.into()))?;
    exec.diff.apply(&mut value);
    Ok((value, report.ok))
}

/// Resolve the client for one call, tied to that call's own stop signal.
fn resolve_for_call(
    resolver: &dyn ClientResolver,
    base: &RunOptions,
) -> std::result::Result<ResolvedClient, McpError> {
    let mut resolved = resolver.resolve().map_err(McpError::ToolExecution)?;
    resolved.base.shutdown = base.shutdown.clone();
    Ok(resolved)
}

async fn call_tool(
    resolver: &dyn ClientResolver,
    base: &RunOptions,
    locks: &WorkspaceLocks,
    llm_permits: Option<&Arc<Semaphore>>,
    progress: Option<ProgressEmitter>,
    name: &str,
    args: &Value,
) -> std::result::Result<(Value, bool), McpError> {
    match name {
        "mercury_edit" => {
            let parsed: EditArgs = parse_args(name, args).map_err(McpError::InvalidParams)?;
            if parsed.files.is_empty() {
                return Err(McpError::InvalidParams(anyhow::anyhow!(
                    "`files` must list at least one path"
                )));
            }
            if parsed.instruction.trim().is_empty() {
                return Err(McpError::InvalidParams(anyhow::anyhow!(
                    "empty instruction"
                )));
            }
            tasks::validate_edit_selectors(
                parsed.lines.as_deref(),
                parsed.regex.as_deref(),
                parsed.symbol.as_deref(),
                parsed.patch,
            )
            .map_err(McpError::InvalidParams)?;
            tasks::validate_lines_target_count(parsed.lines.as_deref(), parsed.files.len())
                .map_err(McpError::InvalidParams)?;
            let files = ops::expand_targets(
                &parsed.files,
                ops::TargetOptions {
                    include_ignored: parsed.include_ignored,
                    ..Default::default()
                },
            )
            .await
            .map_err(classify_mcp_error)?;
            tasks::validate_lines_target_count(parsed.lines.as_deref(), files.len())
                .map_err(McpError::InvalidParams)?;
            let resolved = resolve_for_call(resolver, base)?;
            let exec = FileToolExec {
                context_files: &parsed.context_files,
                include_ignored: parsed.include_ignored,
                overrides: &parsed.overrides,
                verify: &parsed.verify,
                require_clean_git: parsed.require_clean_git,
                auto_commit: parsed.auto_commit,
                commit_message: parsed.commit_message,
                no_undo: parsed.no_undo,
                dry_run: parsed.dry_run,
                diff: parsed.diff,
            };
            let task = FileTask::Edit {
                instruction: parsed.instruction,
                lines: parsed.lines,
                regex: parsed.regex,
                symbol: parsed.symbol,
                system: parsed.system,
                no_instructions: parsed.no_instructions,
                skip_safety_guards: parsed.skip_safety_guards,
                patch: parsed.patch,
            };
            run_file_tool(
                &resolved.client,
                &resolved.base,
                locks,
                llm_permits,
                files,
                exec,
                task,
                progress,
            )
            .await
        }
        "mercury_fill" => {
            let parsed: FillArgs = parse_args(name, args).map_err(McpError::InvalidParams)?;
            let files = match (parsed.file, parsed.files) {
                (Some(file), None) => vec![file],
                (None, Some(files)) => {
                    if files.is_empty() {
                        return Err(McpError::InvalidParams(anyhow::anyhow!(
                            "`files` must list at least one path"
                        )));
                    }
                    files
                }
                (Some(_), Some(_)) => {
                    return Err(McpError::InvalidParams(anyhow::anyhow!(
                        "pass either `file` or `files`, not both"
                    )));
                }
                (None, None) => {
                    return Err(McpError::InvalidParams(anyhow::anyhow!(
                        "missing required `file` or `files` argument"
                    )));
                }
            };
            if let Some(m) = parsed.marker.as_deref() {
                tasks::validate_fill_marker(m).map_err(McpError::InvalidParams)?;
            }
            let fill_marker = parsed
                .marker
                .clone()
                .unwrap_or_else(|| tasks::DEFAULT_FILL_MARKER.to_string());
            let files = ops::expand_targets(
                &files,
                ops::TargetOptions {
                    include_ignored: parsed.include_ignored,
                    fill_marker: Some(fill_marker),
                    ..Default::default()
                },
            )
            .await
            .map_err(classify_mcp_error)?;
            let resolved = resolve_for_call(resolver, base)?;
            let exec = FileToolExec {
                context_files: &parsed.context_files,
                include_ignored: parsed.include_ignored,
                overrides: &parsed.overrides,
                verify: &parsed.verify,
                require_clean_git: parsed.require_clean_git,
                auto_commit: parsed.auto_commit,
                commit_message: parsed.commit_message,
                no_undo: parsed.no_undo,
                dry_run: parsed.dry_run,
                diff: parsed.diff,
            };
            let task = FileTask::Fill {
                marker: parsed.marker,
                hint: parsed.hint,
                system: parsed.system,
                no_instructions: parsed.no_instructions,
            };
            run_file_tool(
                &resolved.client,
                &resolved.base,
                locks,
                llm_permits,
                files,
                exec,
                task,
                progress,
            )
            .await
        }
        "mercury_generate" => {
            let parsed: GenerateArgs = parse_args(name, args).map_err(McpError::InvalidParams)?;
            if parsed.prompt.trim().is_empty() {
                return Err(McpError::InvalidParams(anyhow::anyhow!("empty prompt")));
            }
            if parsed.code_only && parsed.schema.is_some() {
                return Err(McpError::InvalidParams(anyhow::anyhow!(
                    "`schema` cannot be combined with `code_only`"
                )));
            }
            let schema = match parsed.schema {
                Some(input) => Some(
                    input
                        .resolve_compiled_async()
                        .await
                        .map_err(McpError::InvalidParams)?,
                ),
                None => None,
            };
            let resolved = resolve_for_call(resolver, base)?;
            let client = scope_call_client(&resolved.client, &parsed.overrides)?;
            let base = &resolved.base;
            let dry_run = base.dry_run || parsed.dry_run;
            let opts = base.with_overrides(&parsed.overrides, None);
            let req = GenRequest {
                prompt: parsed.prompt,
                system: parsed.system,
                instructions: (!parsed.no_instructions)
                    .then(|| base.instructions.clone())
                    .flatten(),
                context: ops::read_context_with_options(
                    &parsed.context_files,
                    ops::ContextOptions {
                        include_ignored: parsed.include_ignored,
                        allow_urls: false,
                    },
                )
                .await
                .map_err(classify_mcp_error)?,
                history: Vec::new(),
                code_only: parsed.code_only,
                schema,
                max_tokens: opts.max_tokens,
                temperature: opts.temperature,
            };
            if dry_run {
                let preview =
                    ops::DryRunPreview::for_gen(&client, &req).map_err(McpError::ToolExecution)?;
                let val = preview
                    .to_json_envelope()
                    .map_err(McpError::ToolExecution)?;
                return Ok((val, true));
            }
            let answer = async {
                let _permit = match llm_permits {
                    Some(sem) => Some(sem.acquire().await.expect("semaphore open")),
                    None => None,
                };
                match progress {
                    Some(emitter) => generate_with_progress(&client, &req, emitter).await,
                    None => tasks::generate(&client, &req).await,
                }
            };
            let mut stop = base.shutdown.clone();
            let res = tokio::select! {
                biased;
                sig = ops::wait_for_shutdown(&mut stop) => {
                    Err(anyhow::anyhow!("interrupted by {}", ops::signal_label(sig)))
                }
                res = answer => res,
            };
            let r = res.map_err(McpError::ToolExecution)?;
            let ok = !r.truncated;
            let mut val =
                serde_json::to_value(&r).map_err(|e| McpError::ToolExecution(e.into()))?;
            if let Some(obj) = val.as_object_mut() {
                obj.insert("ok".into(), json!(ok));
                if r.truncated {
                    obj.insert("error".into(), json!(crate::OUTPUT_TRUNCATED_MSG));
                    crate::ErrorInfo::output_truncated().insert_into(obj);
                }
            }
            Ok((val, ok))
        }
        "mercury_batch" => {
            let parsed: BatchArgs = parse_args(name, args).map_err(McpError::InvalidParams)?;
            if parsed.jobs.is_empty() {
                return Err(McpError::InvalidParams(anyhow::anyhow!(
                    "`jobs` must list at least one job"
                )));
            }
            validate_commit_message(parsed.commit_message.as_deref())?;
            parsed.verify.validate().map_err(McpError::InvalidParams)?;
            let resolved = resolve_for_call(resolver, base)?;
            let client = scope_call_client(&resolved.client, &parsed.overrides)?;
            let base = &resolved.base;
            let dry_run = base.dry_run || parsed.dry_run;
            let write = parsed.verify.effective_write();
            let require_clean_git = parsed.require_clean_git || base.require_clean_git;
            let auto_commit = parsed
                .auto_commit
                .unwrap_or_else(|| parsed.commit_message.is_some() || base.auto_commit);
            let record_undo = !parsed.no_undo && base.undo;
            let jobs = batch::parse_values(parsed.jobs)
                .await
                .map_err(classify_mcp_error)?;
            let shared_context = ops::read_context_with_options(
                &parsed.context_files,
                ops::ContextOptions {
                    include_ignored: parsed.include_ignored,
                    allow_urls: false,
                },
            )
            .await
            .map_err(classify_mcp_error)?;
            let target_paths: Vec<PathBuf> = if write && !dry_run {
                jobs.iter()
                    .filter_map(|j| match j {
                        batch::Job::File { job, .. } => Some(job.path.clone()),
                        batch::Job::Gen { .. } => None,
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let (_guard, normalized_paths) = if write && !dry_run {
                locks.acquire(&target_paths).await
            } else {
                (None, None)
            };
            if write && !dry_run && require_clean_git {
                undo::check_clean_git(&target_paths)
                    .await
                    .map_err(McpError::ToolExecution)?;
            }
            let mut opts = base.with_overrides(&parsed.overrides, Some(&parsed.verify));
            opts.dry_run = dry_run;
            opts.context = shared_context;
            opts.commit_gate =
                Some(locks.commit_gate(parsed.verify.verify.is_some() || auto_commit));
            if parsed.no_instructions {
                opts.instructions = None;
            }
            opts.skip_safety_guards = parsed.skip_safety_guards;
            opts.fail_fast = base.fail_fast || parsed.fail_fast;
            opts.auto_commit = write && !dry_run && auto_commit;
            opts.commit_message = parsed.commit_message;
            opts.commit_command = Some("batch".to_string());
            opts.undo_command = (write && !dry_run && record_undo).then(|| "batch".to_string());
            let report = batch::run_with_report_and_normalized_with_progress(
                &client,
                jobs,
                &opts,
                normalized_paths.as_deref(),
                "skipped due to fail_fast",
                llm_permits.cloned(),
                progress.map(ProgressEmitter::into_job_callback),
            )
            .await;
            let (mut value, ok) = report
                .to_json_envelope(dry_run)
                .map_err(McpError::ToolExecution)?;
            parsed.diff.apply(&mut value);
            Ok((value, ok))
        }
        "mercury_status" => {
            let _parsed: StatusArgs = parse_args(name, args).map_err(McpError::InvalidParams)?;
            let resolved = resolve_for_call(resolver, base)?;
            let value = build_status_report(&resolved.client, &resolved.base);
            Ok((value, true))
        }
        "mercury_undo" => {
            let parsed: UndoArgs = parse_args(name, args).map_err(McpError::InvalidParams)?;
            let dry_run = base.dry_run || parsed.dry_run;
            let _guard = if !dry_run {
                Some(locks.acquire_exclusive().await)
            } else {
                None
            };
            let undo_dir = crate::config::default_undo_dir()
                .context("cannot resolve undo state directory (set XDG_STATE_HOME or HOME)")
                .map_err(McpError::ToolExecution)?;
            let cwd = std::env::current_dir()
                .context("cannot determine current working directory")
                .map_err(McpError::ToolExecution)?;
            let workspace_root = undo::resolve_workspace_root(&cwd);
            let report = undo::restore_latest(
                &undo_dir,
                &workspace_root,
                parsed.force,
                dry_run,
                base.concurrency,
            )
            .await
            .map_err(McpError::ToolExecution)?;
            let value =
                serde_json::to_value(&report).map_err(|e| McpError::ToolExecution(e.into()))?;
            Ok((value, report.ok))
        }
        other => Err(McpError::InvalidParams(anyhow::anyhow!(
            "unknown tool `{other}`"
        ))),
    }
}

fn response(id: Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

fn error(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message.into() } })
}

pub async fn handle(client: &Client, base: &RunOptions, msg: &Value) -> Option<Value> {
    let resolver = StaticClientResolver::new(client.clone(), base.clone());
    handle_with_resolver(&resolver, base, msg).await
}

pub async fn handle_with_resolver(
    resolver: &dyn ClientResolver,
    base: &RunOptions,
    msg: &Value,
) -> Option<Value> {
    let locks = WorkspaceLocks::default();
    handle_with_resolver_and_locks(resolver, base, &locks, None, None, msg).await
}

#[cfg(test)]
async fn handle_with_locks(
    client: &Client,
    base: &RunOptions,
    locks: &WorkspaceLocks,
    llm_permits: Option<&Arc<Semaphore>>,
    stdout: Option<&StdoutWriter>,
    msg: &Value,
) -> Option<Value> {
    let resolver = StaticClientResolver::new(client.clone(), base.clone());
    handle_with_resolver_and_locks(&resolver, base, locks, llm_permits, stdout, msg).await
}

async fn handle_with_resolver_and_locks(
    resolver: &dyn ClientResolver,
    base: &RunOptions,
    locks: &WorkspaceLocks,
    llm_permits: Option<&Arc<Semaphore>>,
    stdout: Option<&StdoutWriter>,
    msg: &Value,
) -> Option<Value> {
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
    // Notifications (no id) get no response.
    let id = msg.get("id").cloned()?;
    Some(match method {
        "initialize" => response(
            id,
            json!({
                "protocolVersion": negotiate_protocol_version(
                    msg["params"]["protocolVersion"].as_str()
                ),
                "capabilities": { "tools": { "listChanged": false } },
                "serverInfo": { "name": "mercury", "version": env!("CARGO_PKG_VERSION") },
                "instructions": "Mercury is a fast, cheap worker model (diffusion LLM when available). \
            Delegate well-specified mechanical edits, infills, boilerplate and bulk fan-out to it; keep \
            planning and hard reasoning yourself. Review returned diffs before relying on them."
            }),
        ),
        "ping" => response(id, json!({})),
        "tools/list" => response(id, json!({ "tools": tool_list() })),
        "tools/call" => {
            let name_res = match msg["params"].get("name").and_then(Value::as_str) {
                Some(name) => Ok(name),
                None => Err(McpError::InvalidParams(anyhow::anyhow!(
                    "missing required string `name` in `params`"
                ))),
            };
            let args_res = match msg["params"].get("arguments") {
                None => Ok(json!({})),
                Some(v) if v.is_object() => Ok(v.clone()),
                Some(_) => Err(McpError::InvalidParams(anyhow::anyhow!(
                    "`arguments` must be a JSON object"
                ))),
            };
            let progress = stdout.and_then(|out| {
                extract_progress_token(&msg["params"]).map(|token| ProgressEmitter {
                    token,
                    stdout: out.clone(),
                })
            });
            let outcome = match (name_res, args_res) {
                (Ok(name), Ok(args)) => {
                    call_tool(resolver, base, locks, llm_permits, progress, name, &args).await
                }
                (Err(e), _) | (_, Err(e)) => Err(e),
            };
            match outcome {
                Ok((value, ok)) => response(
                    id,
                    json!({
                        "content": [{ "type": "text", "text": value.to_string() }],
                        "structuredContent": value,
                        "isError": !ok
                    }),
                ),
                Err(McpError::InvalidParams(e)) => error(id, -32602, format!("{e:#}")),
                Err(McpError::ToolExecution(e)) => {
                    let msg = format!("{e:#}");
                    let structured = crate::ErrorInfo::from_anyhow(&e).to_error_envelope(&msg);
                    response(
                        id,
                        json!({
                            "content": [{ "type": "text", "text": msg }],
                            "structuredContent": structured,
                            "isError": true
                        }),
                    )
                }
            }
        }
        other => error(id, -32601, format!("method not found: {other}")),
    })
}

async fn write_reply(stdout: &StdoutWriter, reply: &Value) -> Result<()> {
    stdout.write_value(reply).await
}

/// Stop signals of the tool calls in flight, by request id.
#[derive(Default)]
struct RunningCalls {
    calls: StdMutex<HashMap<String, watch::Sender<Option<u8>>>>,
}

impl RunningCalls {
    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, watch::Sender<Option<u8>>>> {
        self.calls.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn start(&self, id: &Value) -> ops::ShutdownRx {
        let (tx, rx) = watch::channel(None);
        self.lock().insert(id.to_string(), tx);
        rx
    }

    fn finish(&self, id: &Value) {
        self.lock().remove(&id.to_string());
    }

    /// The client no longer wants this call: stop asking the model, write
    /// nothing, and roll back if its check is already running.
    fn cancel(&self, id: &Value) {
        if let Some(tx) = self.lock().get(&id.to_string()) {
            let _ = tx.send(Some(CANCELLED));
        }
    }

    fn stop_all(&self, code: u8) {
        for tx in self.lock().values() {
            let _ = tx.send(Some(code));
        }
    }
}

/// Reported to the run like Ctrl-C would be.
const CANCELLED: u8 = 130;

pub async fn serve(resolver: Arc<dyn ClientResolver>, base: RunOptions) -> Result<()> {
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    let (stdout, writer_handle) = StdoutWriter::spawn();
    let mut shutdown = base.shutdown.clone();
    let base = Arc::new(base);
    let locks = Arc::new(WorkspaceLocks::default());
    let sem = Arc::new(Semaphore::new(base.concurrency.max(1)));
    let llm_sem = Arc::new(Semaphore::new(base.concurrency.max(1)));
    let mut tasks = JoinSet::new();
    let running = Arc::new(RunningCalls::default());
    // Each call listens to its own signal, so pass a process-wide one on.
    let relay = tokio::spawn({
        let (running, mut rx) = (Arc::clone(&running), base.shutdown.clone());
        async move {
            let code = ops::wait_for_shutdown(&mut rx).await;
            running.stop_all(code);
        }
    });

    loop {
        let next = tokio::select! {
            biased;
            _ = ops::wait_for_shutdown(&mut shutdown) => break,
            line = lines.next_line() => line?,
        };
        let Some(line) = next else {
            break;
        };
        while let Some(res) = tasks.try_join_next() {
            res??;
        }
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<Value>(&line) {
            Ok(msg) => {
                let method = msg.get("method").and_then(Value::as_str);
                if method == Some("notifications/cancelled") {
                    running.cancel(&msg["params"]["requestId"]);
                    continue;
                }
                let call_id = msg
                    .get("id")
                    .filter(|_| method == Some("tools/call"))
                    .cloned();
                // Registered before the next line is read, so a cancellation
                // right behind the call cannot miss it.
                let stop = call_id.as_ref().map(|id| running.start(id));
                let running = Arc::clone(&running);
                let resolver = Arc::clone(&resolver);
                let base = Arc::clone(&base);
                let locks = Arc::clone(&locks);
                let stdout = stdout.clone();
                let sem = Arc::clone(&sem);
                let llm_sem = Arc::clone(&llm_sem);
                tasks.spawn(async move {
                    let mut call_base = (*base).clone();
                    if stop.is_some() {
                        call_base.shutdown = stop;
                    }
                    let reply = async {
                        let _permit = match &call_id {
                            Some(_) => {
                                let mut rx = call_base.shutdown.clone();
                                tokio::select! {
                                    biased;
                                    _ = ops::wait_for_shutdown(&mut rx) => return None,
                                    permit = sem.acquire_owned() => {
                                        Some(permit.expect("semaphore open"))
                                    }
                                }
                            }
                            None => None,
                        };
                        handle_with_resolver_and_locks(
                            resolver.as_ref(),
                            &call_base,
                            &locks,
                            Some(&llm_sem),
                            Some(&stdout),
                            &msg,
                        )
                        .await
                    }
                    .await;
                    if let Some(id) = &call_id {
                        running.finish(id);
                    }
                    // A cancelled call gets no answer; the client has moved on.
                    let shutting_down = ops::shutdown_signal(base.shutdown.as_ref()).is_some();
                    let stopped = ops::shutdown_signal(call_base.shutdown.as_ref()).is_some();
                    if let Some(reply) = reply.filter(|_| shutting_down || !stopped) {
                        write_reply(&stdout, &reply).await?;
                    }
                    Ok::<(), anyhow::Error>(())
                });
            }
            Err(e) => {
                let reply = error(Value::Null, -32700, format!("parse error: {e}"));
                write_reply(&stdout, &reply).await?;
            }
        }
    }

    let mut first_err: Option<anyhow::Error> = None;
    while let Some(res) = tasks.join_next().await {
        match res {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                if ops::shutdown_signal(base.shutdown.as_ref()).is_none() && first_err.is_none() {
                    first_err = Some(e);
                }
            }
            Err(e) => {
                if first_err.is_none() {
                    first_err = Some(e.into());
                }
            }
        }
    }
    relay.abort();
    if let Some(err) = first_err {
        return Err(err);
    }
    drop(stdout);
    writer_handle.await??;
    Ok(())
}

/// Defaults for tool calls made through MCP.
pub fn default_options(concurrency: usize) -> RunOptions {
    RunOptions {
        concurrency,
        verify_timeout: Duration::from_secs(ops::DEFAULT_VERIFY_TIMEOUT_SECS),
        undo: true,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::Ledger;

    fn test_client() -> Arc<Client> {
        let mut provider = crate::test_support::stub_provider("http://127.0.0.1:1/v1");
        provider.timeout_secs = Some(1);
        Arc::new(Client::new(
            vec![("stub".into(), provider)],
            Ledger::new(None),
        ))
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "current_thread")]
    async fn ping_completes_while_context_read_blocks_on_fifo() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let dir = tempfile::tempdir().unwrap();
        let fifo = dir.path().join("ctx.fifo");
        let c_path = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: c_path is a valid NUL-terminated path string.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);

        let client = test_client();
        let base = Arc::new(default_options(4));

        let gen_msg = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "mercury_generate",
                "arguments": {
                    "prompt": "hello",
                    "context_files": [fifo.to_string_lossy()]
                }
            }
        });
        let c = Arc::clone(&client);
        let b = Arc::clone(&base);
        let gen_task = tokio::spawn(async move { handle(&c, &b, &gen_msg).await });

        // Let gen_task enter ops::read_context and block in the OS open() syscall
        // on the blocking pool waiting for a FIFO writer.
        tokio::task::yield_now().await;

        let ping_msg = json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" });
        let ping_reply =
            tokio::time::timeout(Duration::from_secs(2), handle(&client, &base, &ping_msg))
                .await
                .expect("ping must not be blocked by context file reading")
                .expect("ping should return a response");
        assert_eq!(
            ping_reply,
            json!({ "jsonrpc": "2.0", "id": 2, "result": {} })
        );

        // Unblock the FIFO reader so gen_task finishes cleanly.
        let writer = tokio::task::spawn_blocking(move || std::fs::write(&fifo, "ctx"));
        writer.await.unwrap().unwrap();
        let gen_reply = tokio::time::timeout(Duration::from_secs(2), gen_task)
            .await
            .expect("gen_task should finish after FIFO closes")
            .unwrap()
            .expect("tools/call should return a response");
        assert_eq!(gen_reply["id"], 1);
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "current_thread")]
    async fn ping_completes_while_generate_schema_read_blocks_on_fifo() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let dir = tempfile::tempdir().unwrap();
        let fifo = dir.path().join("schema.fifo");
        let c_path = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: c_path is a valid NUL-terminated path string.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);

        let (client, _) = crate::test_support::mock_client(r#"{"ok":true}"#);
        let client = Arc::new(client);
        let base = Arc::new(default_options(4));

        let gen_msg = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "mercury_generate",
                "arguments": {
                    "prompt": "hello",
                    "schema": fifo.to_string_lossy()
                }
            }
        });
        let c = Arc::clone(&client);
        let b = Arc::clone(&base);
        let gen_task = tokio::spawn(async move { handle(&c, &b, &gen_msg).await });

        // Let gen_task enter SchemaInput::resolve_compiled_async and block in the OS
        // open() syscall on the blocking pool waiting for a FIFO writer.
        tokio::task::yield_now().await;

        let ping_msg = json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" });
        let ping_reply =
            tokio::time::timeout(Duration::from_secs(2), handle(&client, &base, &ping_msg))
                .await
                .expect("ping must not be blocked by generate schema reading")
                .expect("ping should return a response");
        assert_eq!(
            ping_reply,
            json!({ "jsonrpc": "2.0", "id": 2, "result": {} })
        );

        // Unblock the FIFO reader with a valid schema so gen_task finishes cleanly.
        let schema_json =
            r#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}"#;
        let writer = tokio::task::spawn_blocking(move || std::fs::write(&fifo, schema_json));
        writer.await.unwrap().unwrap();
        let gen_reply = tokio::time::timeout(Duration::from_secs(2), gen_task)
            .await
            .expect("gen_task should finish after FIFO closes")
            .unwrap()
            .expect("tools/call should return a response");
        assert_eq!(gen_reply["id"], 1);
        assert_eq!(
            gen_reply["result"]["isError"], false,
            "unexpected reply: {gen_reply}"
        );
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "current_thread")]
    async fn ping_completes_while_batch_schema_read_blocks_on_fifo() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let dir = tempfile::tempdir().unwrap();
        let fifo = dir.path().join("batch_schema.fifo");
        let c_path = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: c_path is a valid NUL-terminated path string.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);

        let (client, _) = crate::test_support::mock_client(r#"{"ok":true}"#);
        let client = Arc::new(client);
        let base = Arc::new(default_options(4));

        let batch_msg = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "mercury_batch",
                "arguments": {
                    "jobs": [
                        {
                            "id": "j1",
                            "op": "gen",
                            "prompt": "hello",
                            "schema": fifo.to_string_lossy()
                        }
                    ]
                }
            }
        });
        let c = Arc::clone(&client);
        let b = Arc::clone(&base);
        let batch_task = tokio::spawn(async move { handle(&c, &b, &batch_msg).await });

        // Let batch_task enter resolve_cached_schema -> resolve_compiled_async and block
        // in the OS open() syscall on the blocking pool waiting for a FIFO writer.
        tokio::task::yield_now().await;

        let ping_msg = json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" });
        let ping_reply =
            tokio::time::timeout(Duration::from_secs(2), handle(&client, &base, &ping_msg))
                .await
                .expect("ping must not be blocked by batch schema reading")
                .expect("ping should return a response");
        assert_eq!(
            ping_reply,
            json!({ "jsonrpc": "2.0", "id": 2, "result": {} })
        );

        // Unblock the FIFO reader with a valid schema so batch_task finishes cleanly.
        let schema_json =
            r#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}"#;
        let writer = tokio::task::spawn_blocking(move || std::fs::write(&fifo, schema_json));
        writer.await.unwrap().unwrap();
        let batch_reply = tokio::time::timeout(Duration::from_secs(2), batch_task)
            .await
            .expect("batch_task should finish after FIFO closes")
            .unwrap()
            .expect("tools/call should return a response");
        assert_eq!(batch_reply["id"], 1);
        assert_eq!(
            batch_reply["result"]["isError"], false,
            "unexpected reply: {batch_reply}"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn ping_runs_concurrently_with_duplicate_target_resolution() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("sub");
        std::fs::create_dir(&sub).unwrap();
        let mut files = Vec::with_capacity(64);
        for i in 0..63 {
            let p = dir.path().join(format!("file_{i}.rs"));
            std::fs::write(&p, "fn f() {}\n").unwrap();
            files.push(p.to_string_lossy().into_owned());
        }
        // Alias the first file through `sub/..` so duplicate_targets rejects it.
        files.push(
            sub.join("..")
                .join("file_0.rs")
                .to_string_lossy()
                .into_owned(),
        );

        let client = test_client();
        let base = Arc::new(default_options(4));

        let edit_msg = json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "mercury_edit",
                "arguments": {
                    "files": files,
                    "instruction": "noop",
                    "write": true
                }
            }
        });
        let c = Arc::clone(&client);
        let b = Arc::clone(&base);
        let edit_task = tokio::spawn(async move { handle(&c, &b, &edit_msg).await });

        let ping_msg = json!({ "jsonrpc": "2.0", "id": 11, "method": "ping" });
        let ping_reply =
            tokio::time::timeout(Duration::from_secs(2), handle(&client, &base, &ping_msg))
                .await
                .expect("ping must complete concurrently")
                .expect("ping should return a response");
        assert_eq!(
            ping_reply,
            json!({ "jsonrpc": "2.0", "id": 11, "result": {} })
        );

        let edit_reply = edit_task
            .await
            .unwrap()
            .expect("mercury_edit should return a response");
        let last_err = edit_reply["result"]["structuredContent"]["files"][63]["error"]
            .as_str()
            .unwrap_or("");
        assert!(
            last_err.contains("duplicate target path"),
            "expected duplicate target error, got: {last_err}"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn ping_and_workspace_write_lock_do_not_block_during_lock_path_normalization() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("sub");
        std::fs::create_dir(&sub).unwrap();
        let file = dir.path().join("a.rs");
        std::fs::write(&file, "fn f() {}\n").unwrap();
        let alias = sub.join("..").join("a.rs");

        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
        let entered_tx = StdMutex::new(Some(entered_tx));
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let release_rx = StdMutex::new(Some(release_rx));

        let locks = Arc::new(WorkspaceLocks::with_normalizer(Arc::new(move |path| {
            if let Some(tx) = entered_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
            if let Some(rx) = release_rx.lock().unwrap().take() {
                let _ = rx.recv();
            }
            ops::normalize_target_path(path)
        })));

        let client = test_client();
        let base = Arc::new(default_options(4));

        let edit_msg = json!({
            "jsonrpc": "2.0",
            "id": 20,
            "method": "tools/call",
            "params": {
                "name": "mercury_edit",
                "arguments": {
                    "files": [
                        file.to_string_lossy(),
                        alias.to_string_lossy()
                    ],
                    "instruction": "noop",
                    "write": true
                }
            }
        });
        let c = Arc::clone(&client);
        let b = Arc::clone(&base);
        let l = Arc::clone(&locks);
        let edit_task =
            tokio::spawn(async move { handle_with_locks(&c, &b, &l, None, None, &edit_msg).await });

        // Wait until the blocking pool thread has entered path normalization.
        tokio::time::timeout(Duration::from_secs(2), entered_rx)
            .await
            .expect("normalizer should start on blocking thread")
            .expect("entered channel should not close");

        // While normalization is paused on the blocking thread, a concurrent ping on the
        // current-thread runtime must complete immediately.
        let ping_msg = json!({ "jsonrpc": "2.0", "id": 21, "method": "ping" });
        let ping_reply = tokio::time::timeout(
            Duration::from_secs(2),
            handle_with_locks(&client, &base, &locks, None, None, &ping_msg),
        )
        .await
        .expect("ping must not be blocked by lock path normalization")
        .expect("ping should return a response");
        assert_eq!(
            ping_reply,
            json!({ "jsonrpc": "2.0", "id": 21, "result": {} })
        );

        // The workspace read lock must not be held while normalization is still running.
        let write_guard = locks
            .workspace
            .try_write()
            .expect("workspace write lock must remain available during path normalization");
        drop(write_guard);

        // Resume normalization and verify duplicate-target alias detection still runs.
        release_tx.send(()).unwrap();
        let edit_reply = tokio::time::timeout(Duration::from_secs(5), edit_task)
            .await
            .expect("edit_task should finish after normalization resumes")
            .unwrap()
            .expect("mercury_edit should return a response");
        let second_err = edit_reply["result"]["structuredContent"]["files"][1]["error"]
            .as_str()
            .unwrap_or("");
        assert!(
            second_err.contains("duplicate target path"),
            "expected duplicate target error, got: {second_err}"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn mercury_batch_rejects_duplicate_target_aliases_without_verify() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("sub");
        std::fs::create_dir(&sub).unwrap();
        let file = dir.path().join("target.rs");
        std::fs::write(&file, "fn f() {}\n").unwrap();
        let alias = sub.join("..").join("target.rs");

        let client = test_client();
        let base = Arc::new(default_options(4));
        let batch_msg = json!({
            "jsonrpc": "2.0",
            "id": 30,
            "method": "tools/call",
            "params": {
                "name": "mercury_batch",
                "arguments": {
                    "jobs": [
                        { "id": "first", "op": "edit", "file": file.to_string_lossy(), "instruction": "noop" },
                        { "id": "dup", "op": "edit", "file": alias.to_string_lossy(), "instruction": "noop" }
                    ],
                    "write": true
                }
            }
        });

        let reply = handle(&client, &base, &batch_msg)
            .await
            .expect("mercury_batch should return a response");
        assert_eq!(reply["result"]["isError"], true);
        let results = reply["result"]["structuredContent"]["results"]
            .as_array()
            .expect("batch results array");
        assert_eq!(results.len(), 2);
        assert_eq!(results[1]["id"], "dup");
        assert_eq!(results[1]["ok"], false);
        let dup_err = results[1]["error"].as_str().unwrap_or("");
        assert!(
            dup_err.contains("duplicate target path"),
            "expected duplicate target error, got: {dup_err}"
        );
    }

    #[tokio::test]
    async fn workspace_locks_prunes_dropped_entries() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.txt");
        let b = dir.path().join("b.txt");
        std::fs::write(&a, "a").unwrap();
        std::fs::write(&b, "b").unwrap();

        let locks = WorkspaceLocks::default();
        {
            let _g = locks.acquire(std::slice::from_ref(&a)).await;
            assert_eq!(locks.paths.lock().unwrap().len(), 1);
        }
        // After dropping the first guard, acquiring a different path prunes the dead entry.
        let _g2 = locks.acquire(std::slice::from_ref(&b)).await;
        assert_eq!(locks.paths.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn workspace_locks_serialize_same_file_and_exclusive_commits() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("sub");
        std::fs::create_dir(&sub).unwrap();
        let a = dir.path().join("a.txt");
        let a_alias = sub.join("..").join("a.txt");
        let b = dir.path().join("b.txt");
        std::fs::write(&a, "a").unwrap();
        std::fs::write(&b, "b").unwrap();

        let locks = Arc::new(WorkspaceLocks::default());

        // Hold write lock on a.txt.
        let guard_a = locks.acquire(std::slice::from_ref(&a)).await;

        // Disjoint write lock on b.txt succeeds immediately.
        let guard_b = tokio::time::timeout(
            Duration::from_millis(200),
            locks.acquire(std::slice::from_ref(&b)),
        )
        .await
        .expect("disjoint path should not block");

        // Same canonical path via `sub/../a.txt` must block while guard_a is held.
        assert!(tokio::time::timeout(
            Duration::from_millis(50),
            locks.acquire(std::slice::from_ref(&a_alias)),
        )
        .await
        .is_err());

        drop(guard_a);
        drop(guard_b);

        // An exclusive commit gate keeps every other commit out; shared ones
        // only keep the exclusive one out.
        let blocked = |r: std::result::Result<_, _>| r.is_err();
        let wait = Duration::from_millis(50);
        let shared = Arc::clone(&locks.commit_gate(false).lock)
            .read_owned()
            .await;
        assert!(blocked(
            tokio::time::timeout(wait, locks.acquire_exclusive()).await
        ));
        drop(shared);
        let exclusive = locks.acquire_exclusive().await;
        assert!(blocked(
            tokio::time::timeout(wait, locks.acquire_exclusive()).await
        ));
        drop(exclusive);
    }

    #[tokio::test]
    async fn workspace_locks_sorted_multi_path_does_not_deadlock() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.txt");
        let b = dir.path().join("b.txt");
        std::fs::write(&a, "a").unwrap();
        std::fs::write(&b, "b").unwrap();

        let locks = Arc::new(WorkspaceLocks::default());
        let l1 = Arc::clone(&locks);
        let l2 = Arc::clone(&locks);
        let (a1, b1) = (a.clone(), b.clone());
        let (a2, b2) = (a, b);

        let t1 = tokio::spawn(async move {
            for _ in 0..20 {
                let _g = l1.acquire(&[a1.clone(), b1.clone()]).await;
                tokio::task::yield_now().await;
            }
        });
        let t2 = tokio::spawn(async move {
            for _ in 0..20 {
                let _g = l2.acquire(&[b2.clone(), a2.clone()]).await;
                tokio::task::yield_now().await;
            }
        });

        tokio::time::timeout(Duration::from_secs(5), async {
            t1.await.unwrap();
            t2.await.unwrap();
        })
        .await
        .expect("sorted path locking must not deadlock");
    }

    #[test]
    fn extract_progress_token_accepts_string_and_number_only() {
        assert_eq!(
            extract_progress_token(&json!({ "_meta": { "progressToken": "tok-1" } })),
            Some(json!("tok-1"))
        );
        assert_eq!(
            extract_progress_token(&json!({ "_meta": { "progressToken": 42 } })),
            Some(json!(42))
        );
        assert_eq!(extract_progress_token(&json!({})), None);
        assert_eq!(extract_progress_token(&json!({ "_meta": {} })), None);
        assert_eq!(
            extract_progress_token(&json!({ "_meta": { "progressToken": null } })),
            None
        );
        assert_eq!(
            extract_progress_token(&json!({ "_meta": { "progressToken": true } })),
            None
        );
        assert_eq!(
            extract_progress_token(&json!({ "_meta": { "progressToken": ["a"] } })),
            None
        );
    }

    #[tokio::test]
    async fn generate_schema_conflicts_with_code_only_and_rejects_non_object() {
        let client = test_client();
        let base = default_options(1);

        let tools = tool_list();
        let gen_tool = tools
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["name"] == "mercury_generate")
            .unwrap();
        assert_eq!(
            gen_tool["inputSchema"]["properties"]["schema"]["type"],
            json!(["object", "string"])
        );

        let conflict = handle(
            &client,
            &base,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "mercury_generate",
                    "arguments": {
                        "prompt": "hi",
                        "code_only": true,
                        "schema": {"type": "object"}
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert!(conflict.get("result").is_none());
        assert_eq!(conflict["error"]["code"], -32602);
        assert!(conflict["error"]["message"]
            .as_str()
            .unwrap()
            .contains("code_only"));

        let bad_type = handle(
            &client,
            &base,
            &json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "mercury_generate",
                    "arguments": {
                        "prompt": "hi",
                        "schema": [1, 2]
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert!(bad_type.get("result").is_none());
        assert_eq!(bad_type["error"]["code"], -32602);
    }

    #[tokio::test]
    async fn edit_rejects_conflicting_selectors_before_acquiring_locks() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("a.rs");
        std::fs::write(&file, "fn main() {}\n").unwrap();

        let client = test_client();
        let base = default_options(1);
        let locks = WorkspaceLocks::default();

        // Hold an exclusive lock on the target file to verify conflicting selectors
        // fail fast without blocking on workspace lock acquisition.
        let _guard = locks.acquire(std::slice::from_ref(&file)).await;

        let reply = tokio::time::timeout(
            Duration::from_millis(200),
            handle_with_locks(
                &client,
                &base,
                &locks,
                None,
                None,
                &json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "mercury_edit",
                        "arguments": {
                            "files": [file.to_string_lossy()],
                            "instruction": "noop",
                            "lines": "1:1",
                            "regex": "main",
                            "write": true
                        }
                    }
                }),
            ),
        )
        .await
        .expect("conflicting selectors must fail fast before acquiring locks")
        .unwrap();

        assert!(reply.get("result").is_none());
        assert_eq!(reply["error"]["code"], -32602);
        let text = reply["error"]["message"].as_str().unwrap_or("");
        assert!(
            text.contains("specify at most one of `lines`, `regex`, or `symbol`"),
            "got: {text}"
        );
    }

    fn json_value_type(v: &Value) -> &'static str {
        match v {
            Value::Null => "null",
            Value::Bool(_) => "boolean",
            Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
            Value::Number(_) => "number",
            Value::String(_) => "string",
            Value::Array(_) => "array",
            Value::Object(_) => "object",
        }
    }

    fn schema_allows_type(schema: &Value, expected: &str) -> bool {
        match &schema["type"] {
            Value::String(s) => s == expected || (s == "number" && expected == "integer"),
            Value::Array(types) => types.iter().any(|t| t.as_str() == Some(expected)),
            _ => false,
        }
    }

    fn assert_tool_contract<T: ToolArgs + Serialize + std::fmt::Debug>(
        tools: &[Value],
        tool_name: &str,
        sample: &T,
    ) {
        use std::collections::BTreeSet;

        let tool = tools
            .iter()
            .find(|t| t["name"] == tool_name)
            .unwrap_or_else(|| panic!("missing tool `{tool_name}` in tool_list()"));
        let input_schema = &tool["inputSchema"];
        assert_eq!(input_schema["type"], "object");
        assert_eq!(input_schema["additionalProperties"], false);

        let props = input_schema["properties"]
            .as_object()
            .expect("inputSchema.properties must be an object");
        let serialized = serde_json::to_value(sample)
            .unwrap()
            .as_object()
            .unwrap()
            .clone();

        let schema_keys: BTreeSet<&str> = props.keys().map(String::as_str).collect();
        let struct_keys: BTreeSet<&str> = serialized.keys().map(String::as_str).collect();
        let mut accepted_keys: BTreeSet<&str> = T::OWN_KEYS.iter().copied().collect();
        if T::HAS_OVERRIDES {
            accepted_keys.extend(ExecOverrides::KEYS.iter().copied());
        }
        if T::HAS_VERIFY {
            accepted_keys.extend(VerifyOptions::KEYS.iter().copied());
        }
        // Older names still parse, but only one name per argument is advertised.
        for &(primary, alias) in T::ALIAS_PAIRS {
            accepted_keys.remove(primary);
            assert!(
                accepted_keys.contains(alias),
                "alias `{alias}` not accepted"
            );
        }
        if tool_name == "mercury_fill" {
            accepted_keys.remove("file");
        }
        assert_eq!(
            accepted_keys, schema_keys,
            "tool `{tool_name}` accepted keys and inputSchema properties drifted"
        );
        for &key in &struct_keys {
            assert!(
                T::is_allowed_key(key),
                "tool `{tool_name}` field `{key}` missing from accepted keys"
            );
        }
        for &(primary, alias) in T::ALIAS_PAIRS {
            assert!(
                struct_keys.contains(primary),
                "tool `{tool_name}` alias primary `{primary}` not on struct"
            );
            assert!(
                schema_keys.contains(alias),
                "tool `{tool_name}` alias `{alias}` missing from inputSchema.properties"
            );
        }

        // Every serialized field's JSON type matches its inputSchema property type.
        for (key, val) in &serialized {
            let advertised = T::ALIAS_PAIRS
                .iter()
                .find(|(primary, _)| primary == key)
                .map_or(key.as_str(), |(_, alias)| alias);
            let Some(prop_schema) = props.get(advertised) else {
                continue;
            };
            let actual_type = json_value_type(val);
            assert!(
                schema_allows_type(prop_schema, actual_type),
                "tool `{tool_name}` field `{key}` has runtime type `{actual_type}`, incompatible with schema {prop_schema}"
            );
            if let Value::Array(items) = val {
                if let Some(first) = items.first() {
                    let item_type = json_value_type(first);
                    assert!(
                        schema_allows_type(&prop_schema["items"], item_type),
                        "tool `{tool_name}` array field `{key}` item type `{item_type}` incompatible with {}",
                        prop_schema["items"]
                    );
                }
            }
        }

        // Full sample round-trips through parse_args.
        parse_args::<T>(tool_name, &Value::Object(serialized.clone()))
            .unwrap_or_else(|e| panic!("tool `{tool_name}` failed to parse full sample: {e:#}"));

        // Minimal object containing only `required` fields parses cleanly.
        let required: Vec<&str> = input_schema["required"]
            .as_array()
            .expect("inputSchema.required must be an array")
            .iter()
            .map(|v| v.as_str().expect("required entries must be strings"))
            .collect();
        let mut minimal = serde_json::Map::new();
        for &req in &required {
            assert!(
                struct_keys.contains(req),
                "tool `{tool_name}` required key `{req}` not on struct"
            );
            minimal.insert(req.to_string(), serialized[req].clone());
        }
        parse_args::<T>(tool_name, &Value::Object(minimal.clone())).unwrap_or_else(|e| {
            panic!("tool `{tool_name}` failed to parse required-only args: {e:#}")
        });

        // Omitting any required field fails parse_args. `mercury_fill` also takes
        // the older `file`, so it checks for a missing target after parsing.
        for &req in required.iter().filter(|_| tool_name != "mercury_fill") {
            let mut missing = minimal.clone();
            missing.remove(req);
            assert!(
                parse_args::<T>(tool_name, &Value::Object(missing)).is_err(),
                "tool `{tool_name}` should fail when required field `{req}` is omitted"
            );
        }

        // Simultaneous primary + alias keys are rejected.
        for &(primary, alias) in T::ALIAS_PAIRS {
            let mut colliding = serialized.clone();
            colliding.insert(alias.into(), serialized[primary].clone());
            let err = parse_args::<T>(tool_name, &Value::Object(colliding))
                .unwrap_err()
                .to_string();
            assert!(
                err.contains(primary) && err.contains(alias) && err.contains("not both"),
                "tool `{tool_name}` unexpected alias collision error: {err}"
            );
        }

        // Unknown fields are rejected.
        let mut with_unknown = minimal;
        with_unknown.insert("__unknown_contract_key__".into(), json!(true));
        let err = parse_args::<T>(tool_name, &Value::Object(with_unknown))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("unknown field `__unknown_contract_key__`"),
            "tool `{tool_name}` unexpected unknown-field error: {err}"
        );
    }

    #[test]
    fn mcp_tool_schemas_match_argument_structs() {
        let tools_val = tool_list();
        let tools = tools_val.as_array().unwrap();
        assert_eq!(tools.len(), 6);

        let overrides = ExecOverrides {
            max_tokens: Some(128),
            temperature: Some(0.25),
            profile: Some("fast".into()),
            provider: Some("openrouter".into()),
            model: Some("qwen/qwen3-coder".into()),
            max_cost: Some(0.05),
        };
        let verify = VerifyOptions {
            write: true,
            verify: Some("cargo check".into()),
            verify_timeout: Some(ops::DEFAULT_VERIFY_TIMEOUT_SECS),
            verify_retries: 0,
            keep_passing: false,
        };

        assert_tool_contract(
            tools,
            "mercury_edit",
            &EditArgs {
                files: vec![PathBuf::from("a.rs")],
                instruction: "rename foo".into(),
                lines: Some("1:2".into()),
                regex: Some("foo".into()),
                symbol: Some("bar".into()),
                context_files: vec![PathBuf::from("ctx.rs")],
                include_ignored: false,
                system: Some("sys".into()),
                no_instructions: false,
                overrides: overrides.clone(),
                verify: verify.clone(),
                skip_safety_guards: true,
                patch: false,
                require_clean_git: true,
                auto_commit: Some(true),
                commit_message: Some("custom commit".into()),
                no_undo: true,
                dry_run: true,
                diff: DiffDetail::Stat,
            },
        );

        assert_tool_contract(
            tools,
            "mercury_fill",
            &FillArgs {
                file: Some(PathBuf::from("a.rs")),
                files: Some(vec![PathBuf::from("b.rs")]),
                hint: Some("implement".into()),
                marker: Some("MERCURY:FILL".into()),
                context_files: vec![PathBuf::from("ctx.rs")],
                include_ignored: false,
                system: Some("sys".into()),
                no_instructions: false,
                overrides: overrides.clone(),
                verify: verify.clone(),
                require_clean_git: true,
                auto_commit: Some(true),
                commit_message: Some("custom fill".into()),
                no_undo: true,
                dry_run: true,
                diff: DiffDetail::Stat,
            },
        );

        assert_tool_contract(
            tools,
            "mercury_generate",
            &GenerateArgs {
                prompt: "hello".into(),
                system: Some("sys".into()),
                no_instructions: false,
                context_files: vec![PathBuf::from("ctx.rs")],
                include_ignored: false,
                code_only: false,
                schema: Some(SchemaInput::Object(serde_json::Map::new())),
                overrides: overrides.clone(),
                dry_run: true,
            },
        );
        // Also verify string schema path variant satisfies mercury_generate schema contract.
        assert_tool_contract(
            tools,
            "mercury_generate",
            &GenerateArgs {
                prompt: "hello".into(),
                system: Some("sys".into()),
                no_instructions: false,
                context_files: vec![PathBuf::from("ctx.rs")],
                include_ignored: false,
                code_only: false,
                schema: Some(SchemaInput::String("schema.json".into())),
                overrides: overrides.clone(),
                dry_run: true,
            },
        );

        assert_tool_contract(
            tools,
            "mercury_batch",
            &BatchArgs {
                jobs: vec![json!({"op": "gen", "prompt": "hi"})],
                context_files: vec![PathBuf::from("ctx.rs")],
                include_ignored: true,
                overrides,
                verify,
                no_instructions: true,
                skip_safety_guards: true,
                fail_fast: true,
                require_clean_git: true,
                auto_commit: Some(true),
                commit_message: Some("custom batch".into()),
                no_undo: true,
                dry_run: true,
                diff: DiffDetail::Stat,
            },
        );

        assert_tool_contract(
            tools,
            "mercury_undo",
            &UndoArgs {
                force: true,
                dry_run: true,
            },
        );

        assert_tool_contract(tools, "mercury_status", &StatusArgs {});

        // The flat job schema covers exactly the keys batch.rs accepts.
        let batch_tool = tools
            .iter()
            .find(|t| t["name"] == "mercury_batch")
            .expect("mercury_batch in tool_list()");
        let items = &batch_tool["inputSchema"]["properties"]["jobs"]["items"];
        assert_eq!(items["additionalProperties"], false);
        assert_eq!(items["required"], json!(["op"]));
        let advertised: std::collections::BTreeSet<&str> = items["properties"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        let accepted: std::collections::BTreeSet<&str> = batch::EDIT_JOB_KEYS
            .iter()
            .chain(batch::FILL_JOB_KEYS)
            .chain(batch::GEN_JOB_KEYS)
            .chain(ExecOverrides::KEYS)
            .copied()
            .filter(|k| !["context_files", "code_only"].contains(k))
            .collect();
        assert_eq!(advertised, accepted);
    }

    #[test]
    fn mcp_tool_schemas_avoid_top_level_one_of_and_empty_targets() {
        let tools_val = tool_list();
        let tools = tools_val.as_array().unwrap();
        for tool in tools {
            let name = tool["name"].as_str().unwrap();
            let input_schema = &tool["inputSchema"];
            for forbidden in ["oneOf", "anyOf", "not"] {
                assert!(
                    input_schema.get(forbidden).is_none(),
                    "tool `{name}` must not use top-level `{forbidden}` in inputSchema"
                );
            }
        }

        let tool_by_name = |name: &str| {
            tools
                .iter()
                .find(|t| t["name"] == name)
                .unwrap_or_else(|| panic!("{name} tool missing"))
        };
        let edit_tool = tool_by_name("mercury_edit");
        assert_eq!(
            edit_tool["inputSchema"]["properties"]["files"]["minItems"],
            1
        );
        assert_eq!(
            edit_tool["inputSchema"]["properties"]["instruction"]["minLength"],
            1
        );

        let fill_tool = tool_by_name("mercury_fill");
        assert_eq!(
            fill_tool["inputSchema"]["properties"]["files"]["minItems"],
            1
        );

        let gen_tool = tool_by_name("mercury_generate");
        assert_eq!(
            gen_tool["inputSchema"]["properties"]["prompt"]["minLength"],
            1
        );
        let gen_out_props = gen_tool["outputSchema"]["properties"].as_object().unwrap();
        assert!(
            !gen_out_props.contains_key("lines") && !gen_out_props.contains_key("line"),
            "gen_schema must not advertise unused lines/line fields: {gen_out_props:?}"
        );

        let batch_tool = tool_by_name("mercury_batch");
        assert_eq!(
            batch_tool["inputSchema"]["properties"]["jobs"]["minItems"],
            1
        );
        let fill_dry_run_desc = fill_tool["inputSchema"]["properties"]["dry_run"]["description"]
            .as_str()
            .expect("mercury_fill dry_run description missing");
        assert!(
            fill_dry_run_desc.contains("resolved marker lines")
                && fill_dry_run_desc.contains("assembled prompts"),
            "unexpected mercury_fill dry_run description: {fill_dry_run_desc}"
        );
    }

    #[tokio::test]
    async fn mcp_tools_apply_per_call_temperature_and_schema_file_path() {
        let dir = tempfile::tempdir().unwrap();
        let edit_file = dir.path().join("edit.txt");
        let fill_file = dir.path().join("fill.txt");
        let schema_file = dir.path().join("schema.json");
        std::fs::write(&edit_file, "old\n").unwrap();
        std::fs::write(&fill_file, "before\n// MERCURY:FILL\nafter\n").unwrap();
        std::fs::write(
            &schema_file,
            r#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}"#,
        )
        .unwrap();

        let (client, recorded) = crate::test_support::mock_client(r#"{"ok":true}"#);
        let mut base = default_options(1);
        base.temperature = Some(0.1);

        let calls = [
            json!({
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {
                    "name": "mercury_edit",
                    "arguments": {
                        "files": [edit_file.to_string_lossy()],
                        "instruction": "update",
                        "temperature": 0.4
                    }
                }
            }),
            json!({
                "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {
                    "name": "mercury_fill",
                    "arguments": {
                        "file": fill_file.to_string_lossy(),
                        "temperature": 0.5
                    }
                }
            }),
            json!({
                "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {
                    "name": "mercury_generate",
                    "arguments": {
                        "prompt": "json",
                        "schema": schema_file.to_string_lossy(),
                        "temperature": 0.6
                    }
                }
            }),
            json!({
                "jsonrpc": "2.0", "id": 4, "method": "tools/call",
                "params": {
                    "name": "mercury_batch",
                    "arguments": {
                        "jobs": [{"op": "gen", "prompt": "batch-gen"}],
                        "temperature": 0.7
                    }
                }
            }),
        ];

        for msg in &calls {
            let reply = handle(&client, &base, msg).await.unwrap();
            assert_eq!(
                reply["result"]["isError"], false,
                "unexpected error: {reply}"
            );
        }

        let reqs = recorded.lock().unwrap();
        assert_eq!(reqs.len(), 4);
        assert!((reqs[0]["temperature"].as_f64().unwrap() - 0.4).abs() < 1e-5);
        assert!((reqs[1]["temperature"].as_f64().unwrap() - 0.5).abs() < 1e-5);
        assert!((reqs[2]["temperature"].as_f64().unwrap() - 0.6).abs() < 1e-5);
        assert_eq!(
            reqs[2]["response_format"]["json_schema"]["schema"]["properties"]["ok"]["type"],
            "boolean"
        );
        assert!((reqs[3]["temperature"].as_f64().unwrap() - 0.7).abs() < 1e-5);
    }

    #[tokio::test]
    async fn mcp_per_call_verify_timeout_overrides_base_timeout() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("a.txt");
        std::fs::write(&file, "old\n").unwrap();

        let (client, _) = crate::test_support::mock_client("```\nnew\n```");
        let base = default_options(1);

        let verify_cmd = if cfg!(windows) {
            "ping -n 6 127.0.0.1 >nul"
        } else {
            "sleep 5"
        };

        let reply = handle(
            &client,
            &base,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "mercury_edit",
                    "arguments": {
                        "files": [file.to_string_lossy()],
                        "instruction": "update",
                        "verify": verify_cmd,
                        "verify_timeout": 0
                    }
                }
            }),
        )
        .await
        .unwrap();

        assert_eq!(reply["result"]["isError"], true);
        let verify = &reply["result"]["structuredContent"]["verify"];
        assert_eq!(verify["passed"], false);
        assert!(
            verify["output_tail"]
                .as_str()
                .unwrap_or("")
                .contains("timed out after 0s"),
            "got: {verify}"
        );
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "old\n");
    }

    #[tokio::test]
    async fn mcp_verify_timeout_includes_captured_output_tail_after_rollback() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("a.txt");
        std::fs::write(&file, "old\n").unwrap();

        let (client, _) = crate::test_support::mock_client("```\nnew\n```");
        let base = default_options(1);

        let verify_cmd = if cfg!(windows) {
            "(echo verify-stdout-diag)& (echo verify-stderr-diag 1>&2)& ping -n 10 127.0.0.1 >nul"
        } else {
            "echo verify-stdout-diag; echo verify-stderr-diag >&2; sleep 10"
        };

        let reply = handle(
            &client,
            &base,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "mercury_edit",
                    "arguments": {
                        "files": [file.to_string_lossy()],
                        "instruction": "update",
                        "verify": verify_cmd,
                        "verify_timeout": 1
                    }
                }
            }),
        )
        .await
        .unwrap();

        assert_eq!(reply["result"]["isError"], true);
        let verify = &reply["result"]["structuredContent"]["verify"];
        assert_eq!(verify["passed"], false);
        let output_tail = verify["output_tail"].as_str().unwrap_or("");
        assert!(
            output_tail.starts_with("timed out after 1s\n"),
            "expected timeout prefix with newline, got: {output_tail:?}"
        );
        assert!(
            output_tail.contains("verify-stdout-diag"),
            "expected stdout diagnostic in output_tail, got: {output_tail:?}"
        );
        assert!(
            output_tail.contains("verify-stderr-diag"),
            "expected stderr diagnostic in output_tail, got: {output_tail:?}"
        );
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "old\n");
    }

    #[tokio::test]
    async fn schemas_require_ok_and_generate_and_batch_emit_top_level_ok() {
        let tools = tool_list();
        for name in ["mercury_generate", "mercury_batch"] {
            let tool = tools
                .as_array()
                .unwrap()
                .iter()
                .find(|t| t["name"] == name)
                .unwrap();
            let schema = &tool["outputSchema"];
            assert_eq!(schema["properties"]["ok"]["type"], "boolean", "{name}");
            let required: Vec<&str> = schema["required"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(Value::as_str)
                .collect();
            assert!(
                required.contains(&"ok"),
                "{name} outputSchema.required missing `ok`: {required:?}"
            );
        }

        let (client, _) = crate::test_support::mock_client("hello");
        let base = default_options(1);

        let gen_reply = handle(
            &client,
            &base,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "mercury_generate",
                    "arguments": { "prompt": "say hi" }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(gen_reply["result"]["isError"], false);
        assert_eq!(gen_reply["result"]["structuredContent"]["ok"], true);
        assert_eq!(gen_reply["result"]["structuredContent"]["output"], "hello");

        let batch_reply = handle(
            &client,
            &base,
            &json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "mercury_batch",
                    "arguments": {
                        "jobs": [{ "id": "g1", "op": "gen", "prompt": "say hi" }]
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(batch_reply["result"]["isError"], false);
        assert_eq!(batch_reply["result"]["structuredContent"]["ok"], true);
    }

    #[tokio::test]
    async fn mcp_rejects_empty_instructions_and_prompts() {
        let client = test_client();
        let base = default_options(1);

        let cases = [
            (
                "mercury_edit",
                json!({ "files": ["a.rs"], "instruction": "   " }),
                "empty instruction",
            ),
            (
                "mercury_generate",
                json!({ "prompt": " \n\t " }),
                "empty prompt",
            ),
            (
                "mercury_batch",
                json!({ "jobs": [{ "op": "edit", "file": "a.rs", "instruction": "" }] }),
                "empty instruction",
            ),
            (
                "mercury_batch",
                json!({ "jobs": [{ "op": "gen", "prompt": "   " }] }),
                "empty prompt",
            ),
        ];

        for (i, (name, arguments, expected)) in cases.into_iter().enumerate() {
            let reply = handle(
                &client,
                &base,
                &json!({
                    "jsonrpc": "2.0",
                    "id": i + 1,
                    "method": "tools/call",
                    "params": { "name": name, "arguments": arguments }
                }),
            )
            .await
            .unwrap();
            assert!(reply.get("result").is_none(), "{name}: {reply}");
            assert_eq!(reply["error"]["code"], -32602, "{name}: {reply}");
            let text = reply["error"]["message"].as_str().unwrap_or("");
            assert!(text.contains(expected), "{name}: got {text}");
        }
    }

    #[tokio::test]
    async fn mcp_returns_invalid_params_for_unknown_or_missing_tool_and_empty_files() {
        let client = test_client();
        let base = default_options(1);

        let cases = [
            (
                json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": { "name": "mercury_nope", "arguments": {} }
                }),
                "unknown tool `mercury_nope`",
            ),
            (
                json!({
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": { "arguments": {} }
                }),
                "missing required string `name`",
            ),
            (
                json!({
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": { "name": 42, "arguments": {} }
                }),
                "missing required string `name`",
            ),
            (
                json!({
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call"
                }),
                "missing required string `name`",
            ),
            (
                json!({
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "mercury_edit",
                        "arguments": { "files": [], "instruction": "noop" }
                    }
                }),
                "at least one path",
            ),
        ];

        for (msg, expected) in cases {
            let reply = handle(&client, &base, &msg).await.unwrap();
            assert!(reply.get("result").is_none(), "unexpected result: {reply}");
            assert_eq!(reply["error"]["code"], -32602, "reply: {reply}");
            let message = reply["error"]["message"].as_str().unwrap_or("");
            assert!(
                message.contains(expected),
                "expected `{expected}` in `{message}`"
            );
        }
    }

    #[tokio::test]
    async fn mcp_preserves_is_error_true_for_runtime_tool_execution_errors() {
        let client = test_client();
        let base = default_options(1);

        // Missing batch-level context file in mercury_batch fails fast as a runtime I/O error (not UsageError).
        let batch_io_err = handle(
            &client,
            &base,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "mercury_batch",
                    "arguments": {
                        "context_files": ["/nonexistent/mercury_mcp_missing_batch_ctx.txt"],
                        "jobs": [{
                            "op": "gen",
                            "prompt": "hello"
                        }]
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert!(batch_io_err.get("error").is_none(), "got: {batch_io_err}");
        assert_eq!(batch_io_err["result"]["isError"], true);
        let text = batch_io_err["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or("");
        assert!(
            text.contains("reading context file")
                && text.contains("/nonexistent/mercury_mcp_missing_batch_ctx.txt"),
            "got: {text}"
        );
        assert!(!text.contains("batch line"), "got: {text}");
    }

    #[tokio::test]
    async fn initialize_negotiates_protocol_version_strictly() {
        let client = test_client();
        let base = default_options(1);

        let cases = [
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-06-18" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "initialize",
                "params": { "protocolVersion": "2024-11-05" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "initialize",
                "params": { "protocolVersion": "9999-01-01" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "initialize",
                "params": {}
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "initialize"
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "initialize",
                "params": { "protocolVersion": 20250618 }
            }),
        ];

        for msg in cases {
            let reply = handle(&client, &base, &msg).await.unwrap();
            assert!(reply.get("error").is_none(), "unexpected error: {reply}");
            assert_eq!(
                reply["result"]["protocolVersion"], PROTOCOL_VERSION,
                "for request {msg}, got reply {reply}"
            );
        }
    }

    #[tokio::test]
    async fn mercury_generate_compiles_schema_once_without_recompiling_in_progress_path() {
        let (client, _) = crate::test_support::mock_client(r#"{"ok":true}"#);
        let base = default_options(1);
        let schema = json!({
            "type": "object",
            "properties": { "ok": { "type": "boolean" } },
            "required": ["ok"]
        });

        tasks::reset_schema_compile_count();
        let reply = handle(
            &client,
            &base,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "mercury_generate",
                    "arguments": {
                        "prompt": "emit json",
                        "schema": schema
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(reply["result"]["isError"], false, "unexpected: {reply}");
        assert_eq!(
            tasks::schema_compile_count(),
            1,
            "mercury_generate must compile the schema once, not twice"
        );

        let compiled = tasks::CompiledSchema::from_value(schema).unwrap();
        let req = GenRequest {
            prompt: "emit json".into(),
            instructions: None,
            system: None,
            context: Vec::new(),
            history: Vec::new(),
            code_only: false,
            schema: Some(compiled),
            max_tokens: None,
            temperature: None,
        };
        let (stdout, writer_handle) = StdoutWriter::spawn_with(std::io::sink());
        let emitter = ProgressEmitter {
            token: json!("tok-1"),
            stdout,
        };
        tasks::reset_schema_compile_count();
        let res = generate_with_progress(&client, &req, emitter)
            .await
            .unwrap();
        writer_handle.await.unwrap().unwrap();
        assert_eq!(res.output, r#"{"ok":true}"#);
        assert_eq!(
            tasks::schema_compile_count(),
            0,
            "generate_with_progress must reuse the pre-compiled validator"
        );
    }

    #[tokio::test]
    async fn edit_rejects_multi_file_lines_before_acquiring_locks() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.rs");
        let b = dir.path().join("b.rs");
        std::fs::write(&a, "fn a() {}\n").unwrap();
        std::fs::write(&b, "fn b() {}\n").unwrap();

        let client = test_client();
        let base = default_options(1);
        let locks = WorkspaceLocks::default();

        // Hold an exclusive workspace lock to confirm multi-file `lines` fails fast without blocking.
        let _guard = locks.acquire_exclusive().await;

        let reply = tokio::time::timeout(
            Duration::from_millis(200),
            handle_with_locks(
                &client,
                &base,
                &locks,
                None,
                None,
                &json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "mercury_edit",
                        "arguments": {
                            "files": [a.to_string_lossy(), b.to_string_lossy()],
                            "instruction": "noop",
                            "lines": "1:1",
                            "write": true
                        }
                    }
                }),
            ),
        )
        .await
        .expect("multi-file lines must fail fast before acquiring locks")
        .unwrap();

        assert!(reply.get("result").is_none());
        assert_eq!(reply["error"]["code"], -32602);
        let text = reply["error"]["message"].as_str().unwrap_or("");
        assert!(
            text.contains(tasks::MULTI_FILE_LINES_ERR),
            "expected multi-file lines error, got: {text}"
        );
    }

    #[tokio::test]
    async fn edit_directory_acquires_workspace_locks_on_expanded_paths() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.rs");
        std::fs::write(&a, "fn a() {}\n").unwrap();

        let client = test_client();
        let base = default_options(1);
        let locks = Arc::new(WorkspaceLocks::default());

        // Hold a per-file lock on the expanded file `a.rs` (not the directory path).
        let guard = locks.acquire(std::slice::from_ref(&a)).await;

        let locks_clone = Arc::clone(&locks);
        let dir_str = dir.path().to_string_lossy().into_owned();
        let mut handle = tokio::spawn(async move {
            handle_with_locks(
                &client,
                &base,
                &locks_clone,
                None,
                None,
                &json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "mercury_edit",
                        "arguments": {
                            "files": [dir_str],
                            "instruction": "noop",
                            "write": true
                        }
                    }
                }),
            )
            .await
        });

        // Must block while `a.rs` is locked, proving locks were acquired on expanded paths.
        assert!(
            tokio::time::timeout(Duration::from_millis(80), &mut handle)
                .await
                .is_err(),
            "directory edit must block while expanded file lock is held"
        );
        drop(guard);

        // Once the expanded file lock is released, the call proceeds (and fails on the stub
        // endpoint). Windows can take ~2s to report a refused localhost connection.
        let reply = tokio::time::timeout(Duration::from_secs(15), handle)
            .await
            .expect("call should proceed after lock release")
            .unwrap()
            .unwrap();
        assert_eq!(reply["id"], 1);
    }

    #[tokio::test]
    async fn dry_run_bypasses_workspace_locks_even_with_write_and_verify() {
        let dir = tempfile::tempdir().unwrap();
        let edit_file = dir.path().join("edit.rs");
        let fill_file = dir.path().join("fill.rs");
        std::fs::write(&edit_file, "fn main() {}\n").unwrap();
        std::fs::write(&fill_file, "fn main() {\n    // MERCURY:FILL body\n}\n").unwrap();

        let client = test_client();
        let base = default_options(1);
        let locks = WorkspaceLocks::default();

        // Hold an exclusive verify lock on the workspace; dry-run calls must never block on it.
        let _guard = locks.acquire_exclusive().await;

        let calls = [
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "mercury_edit",
                    "arguments": {
                        "files": [edit_file.to_string_lossy()],
                        "instruction": "rename main",
                        "write": true,
                        "verify": "exit 1",
                        "dry_run": true
                    }
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "mercury_fill",
                    "arguments": {
                        "file": fill_file.to_string_lossy(),
                        "write": true,
                        "verify": "exit 1",
                        "dry_run": true
                    }
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "mercury_batch",
                    "arguments": {
                        "jobs": [
                            { "id": "e1", "op": "edit", "file": edit_file.to_string_lossy(), "instruction": "rename" },
                            { "id": "f1", "op": "fill", "file": fill_file.to_string_lossy() },
                            { "id": "g1", "op": "gen", "prompt": "hi" }
                        ],
                        "write": true,
                        "verify": "exit 1",
                        "dry_run": true
                    }
                }
            }),
        ];

        for msg in &calls {
            let reply = tokio::time::timeout(
                Duration::from_millis(500),
                handle_with_locks(&client, &base, &locks, None, None, msg),
            )
            .await
            .expect("dry_run must not block on WorkspaceLocks")
            .unwrap();
            assert_eq!(reply["result"]["isError"], false, "reply: {reply}");
            assert_eq!(
                reply["result"]["structuredContent"]["dry_run"], true,
                "reply: {reply}"
            );
            assert!(
                reply["result"]["structuredContent"].get("verify").is_none(),
                "dry_run must not run verify: {reply}"
            );
        }
    }

    #[tokio::test]
    async fn base_dry_run_forces_preview_even_when_call_omits_or_sets_false() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("a.rs");
        std::fs::write(&file, "fn main() {}\n").unwrap();

        let client = test_client();
        let mut base = default_options(1);
        base.dry_run = true;

        let gen_reply = handle(
            &client,
            &base,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "mercury_generate",
                    "arguments": { "prompt": "say hi", "dry_run": false }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(gen_reply["result"]["isError"], false);
        assert_eq!(gen_reply["result"]["structuredContent"]["ok"], true);
        assert_eq!(gen_reply["result"]["structuredContent"]["dry_run"], true);
        assert_eq!(gen_reply["result"]["structuredContent"]["provider"], "stub");
        assert!(gen_reply["result"]["structuredContent"]["messages"].is_array());

        let edit_reply = handle(
            &client,
            &base,
            &json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "mercury_edit",
                    "arguments": {
                        "files": [file.to_string_lossy()],
                        "instruction": "noop",
                        "write": true
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(edit_reply["result"]["isError"], false);
        assert_eq!(edit_reply["result"]["structuredContent"]["dry_run"], true);
        assert_eq!(
            edit_reply["result"]["structuredContent"]["files"][0]["written"],
            false
        );
    }

    #[tokio::test]
    async fn mercury_batch_applies_batch_level_skip_safety_guards() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("big.rs");
        let original = (0..30)
            .map(|i| format!("let line_{i} = \"some boilerplate content here\";\n"))
            .collect::<String>();
        std::fs::write(&file, &original).unwrap();

        // Model deletes almost the whole file -> triggers severe truncation guard unless skipped.
        let (client, _) = crate::test_support::mock_client("```\nlet line_0 = 1;\n```");
        let base = default_options(1);

        let blocked = handle(
            &client,
            &base,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "mercury_batch",
                    "arguments": {
                        "jobs": [{
                            "id": "b1",
                            "op": "edit",
                            "file": file.to_string_lossy(),
                            "instruction": "remove boilerplate"
                        }]
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(blocked["result"]["isError"], true);
        assert_eq!(
            blocked["result"]["structuredContent"]["results"][0]["ok"],
            false
        );

        let allowed = handle(
            &client,
            &base,
            &json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "mercury_batch",
                    "arguments": {
                        "jobs": [{
                            "id": "b1",
                            "op": "edit",
                            "file": file.to_string_lossy(),
                            "instruction": "remove boilerplate"
                        }],
                        "skip_safety_guards": true
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(allowed["result"]["isError"], false, "reply: {allowed}");
        assert_eq!(
            allowed["result"]["structuredContent"]["results"][0]["ok"],
            true
        );
        assert_eq!(
            allowed["result"]["structuredContent"]["results"][0]["changed"],
            true
        );
    }

    #[tokio::test]
    async fn mercury_status_reports_redacted_config_and_rejects_extra_args() {
        let cfg_toml = r#"
default = "fast"
fallback = ["fast", "missing"]
max_cost_usd = 0.50

[providers.fast]
base_url = "https://alice:top-secret-pass@example.test/v1?api_key=leak-me&ok=1"
model = "llada-fast"
diffusion = true
price_in_per_mtok = 0.14
price_out_per_mtok = 0.40

[providers.fast.extra]
auth_token = "extra-secret-val"
steps = 16

[providers.fast.profiles.quick]
steps = 8
api_key = "profile-secret-val"

[providers.missing]
base_url = "https://missing.example.test/v1"
model = "fallback-model"
diffusion = false
api_key_env = "MERCURY_TEST_MISSING_STATUS_KEY_999"
"#;
        let file: crate::config::ConfigFile = toml::from_str(cfg_toml).unwrap();
        let cfg = crate::config::Config::from_file(file, Vec::new()).unwrap();
        let candidates = cfg.candidates(Some("fast")).unwrap();
        let client = Client::new(candidates, Ledger::new(Some(0.25)))
            .with_config(Arc::new(cfg))
            .with_optional_profile(Some("quick"))
            .unwrap();
        let mut base = default_options(4);
        base.instructions = Some("Keep diffs minimal.".into());

        let reply = handle(
            &client,
            &base,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "mercury_status",
                    "arguments": {}
                }
            }),
        )
        .await
        .unwrap();

        assert_eq!(reply["result"]["isError"], false, "reply: {reply}");
        let body = &reply["result"]["structuredContent"];
        assert_eq!(body["ok"], true);
        assert_eq!(body["default"], "fast");
        assert_eq!(body["fallback"], json!(["fast", "missing"]));
        assert_eq!(body["active_profile"], "quick");
        assert_eq!(body["max_cost_usd"], 0.25);
        assert_eq!(body["concurrency"], 4);
        assert_eq!(body["dry_run"], false);
        assert_eq!(body["instructions_active"], true);
        assert_eq!(body["ready_providers"], json!(["fast"]));
        assert_eq!(body["active_chain"][0]["provider"], "fast");
        assert_eq!(body["active_chain"][0]["model"], "llada-fast");

        let serialized = serde_json::to_string(&reply).unwrap();
        for secret in [
            "top-secret-pass",
            "leak-me",
            "extra-secret-val",
            "profile-secret-val",
        ] {
            assert!(
                !serialized.contains(secret),
                "mercury_status leaked secret `{secret}` in: {serialized}"
            );
        }

        let providers = body["providers"].as_array().unwrap();
        let fast = providers.iter().find(|p| p["name"] == "fast").unwrap();
        assert_eq!(fast["ready"], true);
        assert_eq!(fast["profiles"], json!(["quick"]));
        assert_eq!(fast["price_in_per_mtok"], 0.14);
        assert_eq!(fast["price_out_per_mtok"], 0.40);
        assert_eq!(fast["extra"]["auth_token"], "[REDACTED]");
        assert_eq!(fast["profile_params"]["quick"]["api_key"], "[REDACTED]");
        assert!(fast["base_url"].as_str().unwrap().contains("[REDACTED]"));

        // Passing unknown arguments to mercury_status returns -32602 InvalidParams.
        let bad = handle(
            &client,
            &base,
            &json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "mercury_status",
                    "arguments": { "provider": "fast" }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(bad["error"]["code"], -32602);
    }

    #[tokio::test]
    async fn mercury_batch_applies_batch_level_no_instructions() {
        let dir = tempfile::tempdir().unwrap();
        let edit_file = dir.path().join("edit.txt");
        let fill_file = dir.path().join("fill.txt");
        std::fs::write(&edit_file, "old\n").unwrap();
        std::fs::write(&fill_file, "before\n// MERCURY:FILL\nafter\n").unwrap();

        let (client, recorded) = crate::test_support::mock_client("```\nnew\n```");
        let mut base = default_options(1);
        base.instructions = Some("PROJECT_RULE_SENTINEL".into());

        let make_req = |id: i64, no_instructions: bool| {
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": {
                    "name": "mercury_batch",
                    "arguments": {
                        "no_instructions": no_instructions,
                        "jobs": [
                            {"id": "e1", "op": "edit", "file": edit_file.to_string_lossy(), "instruction": "update"},
                            {"id": "f1", "op": "fill", "file": fill_file.to_string_lossy()},
                            {"id": "g1", "op": "gen", "prompt": "say hi"}
                        ]
                    }
                }
            })
        };

        let with_instr = handle(&client, &base, &make_req(1, false)).await.unwrap();
        assert_eq!(with_instr["result"]["isError"], false, "got: {with_instr}");
        let recorded_with: Vec<Value> = recorded.lock().unwrap().drain(..).collect();
        assert_eq!(recorded_with.len(), 3);
        for req in &recorded_with {
            assert!(
                req.to_string().contains("PROJECT_RULE_SENTINEL"),
                "expected config instructions when no_instructions=false: {req}"
            );
        }

        let without_instr = handle(&client, &base, &make_req(2, true)).await.unwrap();
        assert_eq!(
            without_instr["result"]["isError"], false,
            "got: {without_instr}"
        );
        let recorded_without: Vec<Value> = recorded.lock().unwrap().drain(..).collect();
        assert_eq!(recorded_without.len(), 3);
        for req in &recorded_without {
            assert!(
                !req.to_string().contains("PROJECT_RULE_SENTINEL"),
                "expected no config instructions when no_instructions=true: {req}"
            );
        }
    }

    #[tokio::test]
    async fn mercury_batch_fail_fast_stops_queued_jobs_with_mcp_skip_reason() {
        let server = crate::test_support::MockServer::start(|hit| {
            if hit == 1 {
                // First job returns truncated output -> ok: false.
                (
                    200,
                    json!({
                        "model": "stub",
                        "choices": [{
                            "message": { "role": "assistant", "content": "partial" },
                            "finish_reason": "length"
                        }],
                        "usage": { "prompt_tokens": 1, "completion_tokens": 1 }
                    }),
                )
            } else {
                (200, crate::test_support::ok_completion_body("ok"))
            }
        });
        let client = Client::new(
            vec![(
                "stub".into(),
                crate::test_support::stub_provider(&server.url),
            )],
            crate::provider::Ledger::new(None),
        );
        let base = default_options(1);

        let reply = handle(
            &client,
            &base,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "mercury_batch",
                    "arguments": {
                        "fail_fast": true,
                        "jobs": [
                            {"id": "j0", "op": "gen", "prompt": "first"},
                            {"id": "j1", "op": "gen", "prompt": "second"},
                            {"id": "j2", "op": "gen", "prompt": "third"}
                        ]
                    }
                }
            }),
        )
        .await
        .unwrap();

        assert_eq!(server.count(), 1, "fail_fast must not launch queued jobs");
        assert_eq!(reply["result"]["isError"], true);
        let results = reply["result"]["structuredContent"]["results"]
            .as_array()
            .unwrap();
        assert_eq!(results.len(), 3);
        assert_eq!(results[0]["id"], "j0");
        assert_eq!(results[0]["ok"], false);
        assert_eq!(results[0]["truncated"], true);
        for (i, expected_id) in [(1, "j1"), (2, "j2")] {
            assert_eq!(results[i]["id"], expected_id);
            assert_eq!(results[i]["ok"], false);
            assert_eq!(results[i]["error"], "skipped due to fail_fast");
        }
    }

    #[tokio::test]
    async fn mercury_batch_reports_jobs_index_paths_on_invalid_params() {
        let client = test_client();
        let base = default_options(1);

        let cases = [
            // Unknown key in jobs[1]
            (
                json!([
                    {"op": "gen", "prompt": "ok"},
                    {"op": "gen", "prompt": "bad", "lines": "1:5"}
                ]),
                "unknown field `lines`",
            ),
            // Invalid type in jobs[1]
            (
                json!([
                    {"op": "gen", "prompt": "ok"},
                    {"op": "gen", "prompt": 123}
                ]),
                "invalid type",
            ),
            // Invalid selector in jobs[1]
            (
                json!([
                    {"op": "gen", "prompt": "ok"},
                    {"op": "edit", "file": "a.rs", "instruction": "x", "lines": "1:2", "symbol": "foo"}
                ]),
                "at most one",
            ),
            // Non-object element in jobs[1]
            (
                json!([
                    {"op": "gen", "prompt": "ok"},
                    "not-an-object"
                ]),
                "invalid type",
            ),
        ];

        for (idx, (jobs, expected_detail)) in cases.into_iter().enumerate() {
            let reply = handle(
                &client,
                &base,
                &json!({
                    "jsonrpc": "2.0",
                    "id": idx + 1,
                    "method": "tools/call",
                    "params": {
                        "name": "mercury_batch",
                        "arguments": { "jobs": jobs }
                    }
                }),
            )
            .await
            .unwrap();
            assert_eq!(reply["error"]["code"], -32602, "case {idx} reply: {reply}");
            let msg = reply["error"]["message"].as_str().unwrap_or("");
            assert!(
                msg.contains("jobs[1]"),
                "case {idx} expected jobs[1] in error: {msg}"
            );
            assert!(
                !msg.contains("batch line"),
                "case {idx} must not mention batch line: {msg}"
            );
            assert!(
                msg.contains(expected_detail),
                "case {idx} expected `{expected_detail}` in error: {msg}"
            );
        }
    }

    #[tokio::test]
    async fn mercury_fill_rejects_empty_and_whitespace_markers_as_invalid_params() {
        let client = Client::new(
            vec![(
                "stub".into(),
                crate::config::Provider {
                    base_url: "http://127.0.0.1:1/v1".into(),
                    model: "m".into(),
                    diffusion: false,
                    api_key_env: None,
                    price_in_per_mtok: None,
                    price_out_per_mtok: None,
                    extra: Default::default(),
                    profiles: Default::default(),
                    timeout_secs: Some(1),
                    request_usage_cost: false,
                    headers: Default::default(),
                    auth_header: None,
                    auth_prefix: None,
                },
            )],
            Ledger::new(None),
        );
        let base = default_options(1);

        for marker in ["", "   ", "\t"] {
            let reply = handle(
                &client,
                &base,
                &json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "mercury_fill",
                        "arguments": {
                            "file": "a.rs",
                            "marker": marker
                        }
                    }
                }),
            )
            .await
            .unwrap();
            assert_eq!(reply["error"]["code"], -32602, "reply: {reply}");
            assert!(
                reply["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("marker"),
                "reply: {reply}"
            );
        }
    }

    #[tokio::test]
    async fn mercury_batch_emits_usage_and_wall_ms_and_shares_deduplicated_context() {
        let dir = tempfile::tempdir().unwrap();
        let shared = dir.path().join("shared.rs");
        let extra = dir.path().join("extra.rs");
        let target_edit = dir.path().join("edit.rs");
        let target_fill = dir.path().join("fill.rs");
        std::fs::write(
            &shared,
            "pub const SHARED_TOKEN: &str = \"SHARED_CTX_MARKER\";\n",
        )
        .unwrap();
        std::fs::write(
            &extra,
            "pub const EXTRA_TOKEN: &str = \"EXTRA_CTX_MARKER\";\n",
        )
        .unwrap();
        std::fs::write(&target_edit, "fn old() {}\n").unwrap();
        std::fs::write(&target_fill, "fn run() {\n    // MERCURY:FILL body\n}\n").unwrap();

        let (client, recorded) = crate::test_support::mock_client("```rust\nfn updated() {}\n```");
        let base = default_options(1);

        // Verify outputSchema declares required usage and wall_ms.
        let tools = tool_list();
        let batch_tool = tools
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["name"] == "mercury_batch")
            .unwrap();
        let req_fields: Vec<&str> = batch_tool["outputSchema"]["required"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert!(req_fields.contains(&"usage"), "required: {req_fields:?}");
        assert!(req_fields.contains(&"wall_ms"), "required: {req_fields:?}");

        // Normal run with batch-level context_files and overlapping per-job context.
        let shared_alias = dir.path().join(".").join("shared.rs");
        let resp = handle(
            &client,
            &base,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "mercury_batch",
                    "arguments": {
                        "context_files": [shared],
                        "jobs": [
                            {"id": "e1", "op": "edit", "file": target_edit, "instruction": "rename", "context": [shared_alias, extra]},
                            {"id": "f1", "op": "fill", "file": target_fill},
                            {"id": "g1", "op": "gen", "prompt": "write code", "context": [shared_alias]}
                        ]
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(resp["result"]["isError"], false, "resp: {resp}");
        let sc = &resp["result"]["structuredContent"];
        assert_eq!(sc["ok"], true);
        assert!(sc["usage"]["prompt_tokens"].is_u64());
        assert!(sc["usage"]["completion_tokens"].is_u64());
        assert!(sc["wall_ms"].is_u64());

        // Every job received SHARED_CTX_MARKER exactly once (no duplication on e1 or g1).
        {
            let calls = recorded.lock().unwrap();
            assert_eq!(calls.len(), 3);
            for (idx, body) in calls.iter().enumerate() {
                let body_str = body.to_string();
                let count = body_str.matches("SHARED_CTX_MARKER").count();
                assert_eq!(
                    count, 1,
                    "job {idx} should include shared context once, got {count}"
                );
            }
            assert_eq!(calls[0].to_string().matches("EXTRA_CTX_MARKER").count(), 1);
        }

        // Dry-run also emits top-level usage and wall_ms, and accepts `context` alias.
        let dry_resp = handle(
            &client,
            &base,
            &json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "mercury_batch",
                    "arguments": {
                        "dry_run": true,
                        "context": [shared],
                        "jobs": [
                            {"id": "g1", "op": "gen", "prompt": "say hi"}
                        ]
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(dry_resp["result"]["isError"], false, "dry_resp: {dry_resp}");
        let dry_sc = &dry_resp["result"]["structuredContent"];
        assert_eq!(dry_sc["dry_run"], true);
        assert!(dry_sc["usage"]["prompt_tokens"].as_u64().unwrap() > 0);
        assert!(dry_sc["wall_ms"].is_u64());
    }

    #[tokio::test]
    async fn mercury_batch_isolates_missing_gen_context_when_fail_fast_disabled() {
        let (client, _recorded) = crate::test_support::mock_client("hello");
        let base = default_options(1);

        let resp = handle(
            &client,
            &base,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "mercury_batch",
                    "arguments": {
                        "fail_fast": false,
                        "jobs": [
                            {"id": "bad", "op": "gen", "prompt": "p1", "context": ["/nonexistent/mcp_gen_missing.txt"]},
                            {"id": "good", "op": "gen", "prompt": "p2"}
                        ]
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert!(resp.get("error").is_none(), "resp: {resp}");
        assert_eq!(resp["result"]["isError"], true);
        let sc = &resp["result"]["structuredContent"];
        assert_eq!(sc["ok"], false);
        assert_eq!(sc["results"].as_array().unwrap().len(), 2);
        assert_eq!(sc["results"][0]["id"], "bad");
        assert_eq!(sc["results"][0]["ok"], false);
        assert!(
            sc["results"][0]["error"]
                .as_str()
                .unwrap_or("")
                .contains("mcp_gen_missing.txt"),
            "sc: {sc}"
        );
        assert_eq!(sc["results"][1]["id"], "good");
        assert_eq!(sc["results"][1]["ok"], true);
        assert!(sc["usage"]["prompt_tokens"].is_u64());
        assert!(sc["wall_ms"].is_u64());
    }

    #[derive(Clone, Default)]
    struct CaptureWriter {
        buf: Arc<StdMutex<Vec<u8>>>,
        flushes: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl CaptureWriter {
        fn frames(&self) -> Vec<Value> {
            let data = self.buf.lock().unwrap();
            String::from_utf8(data.clone())
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect()
        }

        fn flush_count(&self) -> usize {
            self.flushes.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    impl Write for CaptureWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.buf.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.flushes
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }
    }

    struct BrokenPipeWriter;

    impl Write for BrokenPipeWriter {
        fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "broken pipe",
            ))
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "broken pipe",
            ))
        }
    }

    #[tokio::test]
    async fn progress_coalesces_rapid_text_deltas_and_preserves_exact_text() {
        let capture = CaptureWriter::default();
        let (stdout, writer_handle) = StdoutWriter::spawn_with(capture.clone());
        let emitter = ProgressEmitter {
            token: json!("text-1000"),
            stdout,
        };
        let state = ProgressState::new(false, PROGRESS_FLUSH_BYTES);
        let forwarder = tokio::spawn(run_progress_forwarder(
            Arc::clone(&state),
            emitter,
            PROGRESS_FLUSH_INTERVAL,
        ));

        let mut expected = String::new();
        for i in 0..1000 {
            let chunk = format!("tok-{i} ");
            expected.push_str(&chunk);
            state.push(&chunk);
        }
        state.close();
        forwarder.await.unwrap();
        writer_handle.await.unwrap().unwrap();

        let frames = capture.frames();
        assert!(
            !frames.is_empty() && frames.len() < 50,
            "expected 1,000 rapid deltas to coalesce into far fewer frames, got {}",
            frames.len()
        );
        let mut combined = String::new();
        for (idx, frame) in frames.iter().enumerate() {
            assert_eq!(frame["jsonrpc"], "2.0");
            assert_eq!(frame["method"], "notifications/progress");
            assert_eq!(frame["params"]["progressToken"], "text-1000");
            assert_eq!(frame["params"]["progress"], (idx + 1) as u64);
            combined.push_str(frame["params"]["message"].as_str().unwrap());
        }
        assert_eq!(combined, expected);
    }

    #[tokio::test]
    async fn progress_schema_mode_coalesces_into_byte_counts_only() {
        let capture = CaptureWriter::default();
        let (stdout, writer_handle) = StdoutWriter::spawn_with(capture.clone());
        let emitter = ProgressEmitter {
            token: json!("schema-1000"),
            stdout,
        };
        let state = ProgressState::new(true, PROGRESS_FLUSH_BYTES);
        let forwarder = tokio::spawn(run_progress_forwarder(
            Arc::clone(&state),
            emitter,
            PROGRESS_FLUSH_INTERVAL,
        ));

        let mut total_bytes = 0usize;
        for i in 0..1000 {
            let chunk = format!(r#"{{"secret":{i}}},"#);
            total_bytes += chunk.len();
            state.push(&chunk);
        }
        state.close();
        forwarder.await.unwrap();
        writer_handle.await.unwrap().unwrap();

        let frames = capture.frames();
        assert!(
            !frames.is_empty() && frames.len() <= 5,
            "expected schema-mode rapid deltas to coalesce heavily, got {}",
            frames.len()
        );
        for (idx, frame) in frames.iter().enumerate() {
            assert_eq!(frame["method"], "notifications/progress");
            assert_eq!(frame["params"]["progressToken"], "schema-1000");
            assert_eq!(frame["params"]["progress"], (idx + 1) as u64);
            let msg = frame["params"]["message"].as_str().unwrap();
            assert!(msg.starts_with("receiving structured output ("));
            assert!(msg.ends_with(" bytes)"));
            assert!(!msg.contains("secret"));
        }
        let last_msg = frames.last().unwrap()["params"]["message"]
            .as_str()
            .unwrap();
        assert_eq!(
            last_msg,
            format!("receiving structured output ({total_bytes} bytes)")
        );
    }

    #[tokio::test]
    async fn progress_emits_zero_frames_on_empty_stream() {
        let capture = CaptureWriter::default();
        let (stdout, writer_handle) = StdoutWriter::spawn_with(capture.clone());
        let emitter = ProgressEmitter {
            token: json!("empty"),
            stdout,
        };
        let state = ProgressState::new(false, PROGRESS_FLUSH_BYTES);
        let forwarder = tokio::spawn(run_progress_forwarder(
            Arc::clone(&state),
            emitter,
            PROGRESS_FLUSH_INTERVAL,
        ));

        state.push("");
        state.close();
        forwarder.await.unwrap();
        writer_handle.await.unwrap().unwrap();

        assert!(capture.frames().is_empty());
    }

    #[tokio::test]
    async fn progress_stops_buffering_on_broken_pipe() {
        let (stdout, writer_handle) = StdoutWriter::spawn_with(BrokenPipeWriter);
        let emitter = ProgressEmitter {
            token: json!("broken"),
            stdout,
        };
        let state = ProgressState::new(false, 16);
        let forwarder = tokio::spawn(run_progress_forwarder(
            Arc::clone(&state),
            emitter,
            PROGRESS_FLUSH_INTERVAL,
        ));

        // Trigger flushes until the forwarder observes the broken pipe and exits.
        let payload = "x".repeat(32);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        while !forwarder.is_finished() && tokio::time::Instant::now() < deadline {
            state.push(&payload);
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        forwarder.await.unwrap();
        assert!(writer_handle.await.unwrap().is_err());

        // Subsequent pushes after broken pipe must not buffer or grow memory.
        state.push("more text that must be ignored");
        let buf = state.buf.lock().unwrap();
        assert!(buf.broken);
        assert!(buf.text.is_empty());
        assert!(!buf.dirty);
    }

    #[tokio::test]
    async fn stdout_writer_batches_queued_frames_into_fewer_flushes() {
        let capture = CaptureWriter::default();
        let (stdout, writer_handle) = StdoutWriter::spawn_with(capture.clone());
        for i in 0..64 {
            stdout
                .write_value(&json!({"jsonrpc": "2.0", "id": i, "result": {}}))
                .await
                .unwrap();
        }
        drop(stdout);
        writer_handle.await.unwrap().unwrap();

        let frames = capture.frames();
        assert_eq!(frames.len(), 64);
        assert!(
            capture.flush_count() < 64,
            "expected batched flushes (< 64), got {}",
            capture.flush_count()
        );
    }

    #[tokio::test]
    async fn mcp_classifies_usage_errors_as_invalid_params_before_locks_and_preserves_io_errors() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("a.rs");
        std::fs::write(&file, "fn main() {\n    // MERCURY:FILL\n}\n").unwrap();

        let client = test_client();
        let base = default_options(1);
        let locks = WorkspaceLocks::default();
        // Hold an exclusive workspace lock to verify -32602 parameter errors fail fast without blocking.
        let _guard = locks.acquire_exclusive().await;

        let invalid_cases = [
            // Unknown profile across all four tools
            (
                "mercury_edit",
                json!({ "files": [file.to_string_lossy()], "instruction": "noop", "profile": "no_such_profile", "write": true }),
                "unknown profile",
            ),
            (
                "mercury_fill",
                json!({ "file": file.to_string_lossy(), "profile": "no_such_profile", "write": true }),
                "unknown profile",
            ),
            (
                "mercury_generate",
                json!({ "prompt": "hi", "profile": "no_such_profile" }),
                "unknown profile",
            ),
            (
                "mercury_batch",
                json!({ "jobs": [{ "op": "gen", "prompt": "hi" }], "profile": "no_such_profile", "write": true }),
                "unknown profile",
            ),
            // Invalid context glob across edit, fill, generate, and batch
            (
                "mercury_edit",
                json!({ "files": [file.to_string_lossy()], "instruction": "noop", "context": ["[z-a]"], "write": true }),
                "invalid",
            ),
            (
                "mercury_fill",
                json!({ "file": file.to_string_lossy(), "context_files": ["[z-a]"], "write": true }),
                "invalid",
            ),
            (
                "mercury_generate",
                json!({ "prompt": "hi", "context": ["[z-a]"] }),
                "invalid",
            ),
            (
                "mercury_batch",
                json!({ "jobs": [{ "op": "gen", "prompt": "hi" }], "context": ["[z-a]"], "write": true }),
                "invalid",
            ),
            // Invalid inline JSON schema and missing schema file on mercury_generate
            (
                "mercury_generate",
                json!({ "prompt": "hi", "schema": { "type": 123 } }),
                "schema",
            ),
            (
                "mercury_generate",
                json!({ "prompt": "hi", "schema": "/nonexistent/mercury_missing_schema.json" }),
                "schema",
            ),
            // Empty jobs array on mercury_batch
            (
                "mercury_batch",
                json!({ "jobs": [], "write": true }),
                "at least one job",
            ),
            // Simultaneous alias collisions
            (
                "mercury_edit",
                json!({ "files": [file.to_string_lossy()], "instruction": "noop", "context": ["a.rs"], "context_files": ["b.rs"] }),
                "not both",
            ),
            (
                "mercury_fill",
                json!({ "file": file.to_string_lossy(), "context": ["a.rs"], "context_files": ["b.rs"] }),
                "not both",
            ),
            (
                "mercury_generate",
                json!({ "prompt": "hi", "context": ["a.rs"], "context_files": ["b.rs"] }),
                "not both",
            ),
            (
                "mercury_generate",
                json!({ "prompt": "hi", "code": true, "code_only": false }),
                "not both",
            ),
            (
                "mercury_batch",
                json!({ "jobs": [{ "op": "gen", "prompt": "hi", "code": true, "code_only": false }] }),
                "not both",
            ),
            (
                "mercury_batch",
                json!({ "jobs": [{ "op": "gen", "prompt": "hi" }], "context": ["a.rs"], "context_files": ["b.rs"] }),
                "not both",
            ),
            (
                "mercury_batch",
                json!({ "jobs": [{ "op": "edit", "file": "a.rs", "instruction": "x", "context": ["a"], "context_files": ["b"] }] }),
                "not both",
            ),
        ];

        for (i, (name, arguments, expected)) in invalid_cases.into_iter().enumerate() {
            let reply = tokio::time::timeout(
                Duration::from_millis(200),
                handle_with_locks(
                    &client,
                    &base,
                    &locks,
                    None,
                    None,
                    &json!({
                        "jsonrpc": "2.0",
                        "id": i + 1,
                        "method": "tools/call",
                        "params": { "name": name, "arguments": arguments }
                    }),
                ),
            )
            .await
            .unwrap_or_else(|_| panic!("case {i} ({name}) blocked on workspace lock"))
            .unwrap();
            assert!(reply.get("result").is_none(), "case {i} ({name}): {reply}");
            assert_eq!(reply["error"]["code"], -32602, "case {i} ({name}): {reply}");
            let msg = reply["error"]["message"].as_str().unwrap_or("");
            assert!(
                msg.to_lowercase().contains(expected),
                "case {i} ({name}): expected `{expected}` in `{msg}`"
            );
        }

        // Missing context file is a runtime I/O error (result.isError: true, NOT -32602).
        let missing_ctx = "/nonexistent/mercury_mcp_missing_ctx.txt";
        for (name, arguments) in [
            (
                "mercury_edit",
                json!({ "files": [file.to_string_lossy()], "instruction": "noop", "context": [missing_ctx] }),
            ),
            (
                "mercury_fill",
                json!({ "file": file.to_string_lossy(), "context_files": [missing_ctx] }),
            ),
            (
                "mercury_generate",
                json!({ "prompt": "hi", "context": [missing_ctx] }),
            ),
            (
                "mercury_batch",
                json!({ "jobs": [{ "op": "gen", "prompt": "hi" }], "context_files": [missing_ctx] }),
            ),
        ] {
            let reply = handle(
                &client,
                &base,
                &json!({
                    "jsonrpc": "2.0",
                    "id": 99,
                    "method": "tools/call",
                    "params": { "name": name, "arguments": arguments }
                }),
            )
            .await
            .unwrap();
            assert!(reply.get("error").is_none(), "{name}: {reply}");
            assert_eq!(reply["result"]["isError"], true, "{name}: {reply}");
        }
    }

    #[tokio::test]
    async fn mercury_undo_acquires_exclusive_lock_only_when_not_dry_run() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("a.rs");
        std::fs::write(&file, "fn main() {}\n").unwrap();

        let client = test_client();
        let base = default_options(1);
        let locks = Arc::new(WorkspaceLocks::default());

        // Another call is writing right now.
        let write_guard = Arc::clone(&locks.workspace).read_owned().await;

        // `mercury_undo` with `dry_run: true` does NOT wait for the exclusive lock.
        let dry_reply = tokio::time::timeout(
            Duration::from_millis(200),
            handle_with_locks(
                &client,
                &base,
                &locks,
                None,
                None,
                &json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "mercury_undo",
                        "arguments": { "dry_run": true }
                    }
                }),
            ),
        )
        .await
        .expect("dry_run mercury_undo must not block on workspace lock")
        .unwrap();
        assert_eq!(dry_reply["id"], 1);

        // `mercury_undo` with `dry_run: false` MUST wait for the exclusive workspace lock.
        let c = Arc::clone(&client);
        let b = base.clone();
        let l = Arc::clone(&locks);
        let mut undo_task = tokio::spawn(async move {
            handle_with_locks(
                &c,
                &b,
                &l,
                None,
                None,
                &json!({
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "mercury_undo",
                        "arguments": { "dry_run": false }
                    }
                }),
            )
            .await
        });

        assert!(
            tokio::time::timeout(Duration::from_millis(80), &mut undo_task)
                .await
                .is_err(),
            "mutating mercury_undo must wait for the exclusive workspace lock"
        );

        // Releasing the write guard unblocks mercury_undo.
        drop(write_guard);
        let reply = tokio::time::timeout(Duration::from_secs(2), undo_task)
            .await
            .expect("mercury_undo should complete once workspace lock is released")
            .unwrap()
            .unwrap();
        assert_eq!(reply["id"], 2);
    }

    #[tokio::test]
    async fn provider_free_methods_and_undo_succeed_without_ready_provider() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct UnconfiguredResolver {
            calls: AtomicUsize,
        }
        impl ClientResolver for UnconfiguredResolver {
            fn resolve(&self) -> Result<ResolvedClient> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                Err(crate::ProviderNotConfiguredError::new(
                    "no provider is ready. Run `mercury keys set zenmux`",
                )
                .into())
            }
        }

        let resolver = UnconfiguredResolver {
            calls: AtomicUsize::new(0),
        };
        let base = default_options(1);

        let init = handle_with_resolver(
            &resolver,
            &base,
            &json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}),
        )
        .await
        .unwrap();
        assert_eq!(init["result"]["serverInfo"]["name"], "mercury");

        let ping = handle_with_resolver(
            &resolver,
            &base,
            &json!({"jsonrpc":"2.0","id":2,"method":"ping"}),
        )
        .await
        .unwrap();
        assert_eq!(ping["result"], json!({}));

        let list = handle_with_resolver(
            &resolver,
            &base,
            &json!({"jsonrpc":"2.0","id":3,"method":"tools/list"}),
        )
        .await
        .unwrap();
        assert!(list["result"]["tools"].as_array().unwrap().len() >= 5);

        // Provider-free tool must not touch resolver.
        let undo = handle_with_resolver(
            &resolver,
            &base,
            &json!({
                "jsonrpc":"2.0",
                "id":4,
                "method":"tools/call",
                "params":{"name":"mercury_undo","arguments":{"dry_run":true}}
            }),
        )
        .await
        .unwrap();
        assert_eq!(undo["id"], 4);
        assert_eq!(
            resolver.calls.load(Ordering::SeqCst),
            0,
            "initialize, ping, tools/list, and mercury_undo must not invoke ClientResolver"
        );

        // Provider-backed tool returns structured provider_not_configured error.
        let gen = handle_with_resolver(
            &resolver,
            &base,
            &json!({
                "jsonrpc":"2.0",
                "id":5,
                "method":"tools/call",
                "params":{"name":"mercury_generate","arguments":{"prompt":"hi"}}
            }),
        )
        .await
        .unwrap();
        assert_eq!(resolver.calls.load(Ordering::SeqCst), 1);
        assert_eq!(gen["result"]["isError"], true);
        assert_eq!(
            gen["result"]["structuredContent"]["error_code"],
            "provider_not_configured"
        );
        assert_eq!(gen["result"]["structuredContent"]["retryable"], false);
        assert!(gen["result"]["structuredContent"]["error"]
            .as_str()
            .unwrap()
            .contains("mercury keys set"));
    }

    #[test]
    fn reloading_resolver_caches_reloads_recovers_and_deduplicates_concurrent_calls() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Barrier;

        let dir = tempfile::tempdir().unwrap();
        let instr_path = dir.path().join("instructions.md");
        std::fs::write(&instr_path, "rules v1\n").unwrap();
        let cfg_path = dir.path().join("config.toml");
        std::fs::write(
            &cfg_path,
            format!(
                "default = \"stub\"\nfallback = [\"stub\"]\ninstructions_file = \"{}\"\n\n[providers.stub]\nbase_url = \"http://127.0.0.1:1/v1\"\nmodel = \"model-v1\"\n",
                instr_path.display().to_string().replace('\\', "\\\\")
            ),
        )
        .unwrap();

        let builds = Arc::new(AtomicUsize::new(0));
        let builds_clone = Arc::clone(&builds);
        let resolver = Arc::new(ReloadingClientResolver::new(
            Some(cfg_path.clone()),
            Client::default_http_client(),
            move |cfg, http| {
                builds_clone.fetch_add(1, Ordering::SeqCst);
                let candidates = cfg.candidates(None)?;
                let client =
                    Client::new_with_http(http, candidates, crate::provider::Ledger::new(None));
                let mut base = default_options(cfg.concurrency);
                base.instructions = cfg.instructions.clone();
                Ok(ResolvedClient { client, base })
            },
        ));

        // Concurrent initial calls synchronize and build only once.
        let barrier = Arc::new(Barrier::new(4));
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let r = Arc::clone(&resolver);
                let b = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    b.wait();
                    r.resolve().unwrap()
                })
            })
            .collect();
        for h in handles {
            let resolved = h.join().unwrap();
            assert_eq!(resolved.client.candidates()[0].1.model, "model-v1");
            assert_eq!(resolved.base.instructions.as_deref(), Some("rules v1"));
        }
        assert_eq!(builds.load(Ordering::SeqCst), 1);

        // Subsequent unchanged call hits cache.
        let cached = resolver.resolve().unwrap();
        assert_eq!(cached.client.candidates()[0].1.model, "model-v1");
        assert_eq!(builds.load(Ordering::SeqCst), 1);

        // Editing instructions_file changes fingerprint and triggers reload.
        std::fs::write(&instr_path, "rules v2 updated\n").unwrap();
        let reloaded_instr = resolver.resolve().unwrap();
        assert_eq!(
            reloaded_instr.base.instructions.as_deref(),
            Some("rules v2 updated")
        );
        assert_eq!(builds.load(Ordering::SeqCst), 2);

        // Editing config file changes model and triggers reload.
        std::fs::write(
            &cfg_path,
            format!(
                "default = \"stub\"\nfallback = [\"stub\"]\ninstructions_file = \"{}\"\n\n[providers.stub]\nbase_url = \"http://127.0.0.1:1/v1\"\nmodel = \"model-v2-longer\"\n",
                instr_path.display().to_string().replace('\\', "\\\\")
            ),
        )
        .unwrap();
        let reloaded_cfg = resolver.resolve().unwrap();
        assert_eq!(
            reloaded_cfg.client.candidates()[0].1.model,
            "model-v2-longer"
        );
        assert_eq!(builds.load(Ordering::SeqCst), 3);

        // Writing invalid TOML clears cache and returns an error.
        std::fs::write(&cfg_path, "[[broken = ").unwrap();
        assert!(resolver.resolve().is_err());

        // Fixing config restores normal execution.
        std::fs::write(
            &cfg_path,
            "default = \"stub\"\nfallback = [\"stub\"]\ninstructions = \"recovered\"\n\n[providers.stub]\nbase_url = \"http://127.0.0.1:1/v1\"\nmodel = \"model-v3\"\n",
        )
        .unwrap();
        let recovered = resolver.resolve().unwrap();
        assert_eq!(recovered.client.candidates()[0].1.model, "model-v3");
        assert_eq!(recovered.base.instructions.as_deref(), Some("recovered"));
        assert_eq!(builds.load(Ordering::SeqCst), 4);
    }
}
