//! Model Context Protocol server over stdio (newline-delimited JSON-RPC 2.0),
//! so agents such as Claude Code, Codex or Cursor can call Mercury as native
//! tools:
//!
//! ```text
//! claude mcp add mercury -- mercury mcp
//! ```
//!
//! Runs an async session runtime that:
//! - Tracks active requests by JSON-RPC `id` and serializes atomic replies on `stdout`
//! - Responds immediately to `ping` / control calls while slow tool calls run
//! - Cancels in-flight tasks on `notifications/cancelled` (killing verify subprocesses)
//! - Enforces per-call (`max_cost_usd`) and optional session (`max_session_cost_usd`) budgets
//! - Coordinates concurrent file writes and exclusive `verify` runs via a workspace lock manager

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use anyhow::Result;
use serde_json::{json, Value};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::{
    mpsc, Mutex as AsyncMutex, OwnedMutexGuard, OwnedRwLockReadGuard, OwnedRwLockWriteGuard,
    RwLock, Semaphore,
};
use tokio::task::{AbortHandle, JoinSet};

use crate::batch::{self, Job};
use crate::ops::{self, FileJob, FileTask, RunOptions};
use crate::provider::{Client, Ledger};
use crate::tasks::{self, GenRequest};

const PROTOCOL_VERSION: &str = "2025-06-18";

/// Budget configuration for an MCP session.
#[derive(Debug, Clone, Default)]
pub struct SessionBudgets {
    /// Per-tool-call spend cap (`max_cost_usd`). Each tool call starts with a fresh ledger.
    pub max_call_cost_usd: Option<f64>,
    /// Optional cumulative spend cap across the entire MCP session (`max_session_cost_usd`).
    pub max_session_cost_usd: Option<f64>,
}

fn tool_list() -> Value {
    json!([
        {
            "name": "mercury_edit",
            "description": "Delegate a mechanical code edit to a fast, cheap diffusion LLM worker. \
    Applies one instruction to each listed file in parallel. Returns unified diffs. Best for \
    well-specified, local changes (renames, signature changes, adding fields, boilerplate, \
    converting styles, adding docs/tests) where you already know what to do and want it done fast \
    and cheaply. Set write=true to apply; add verify (a shell command such as `cargo check`) to \
    imply write=true and roll back all files automatically if verification fails. The `lines` \
    range is only valid when editing a single file.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "files": {"type": "array", "items": {"type": "string"}, "description": "Paths to edit (relative to the server's working directory)."},
                    "instruction": {"type": "string", "description": "Precise description of the change."},
                    "lines": {"type": "string", "description": "Optional 1-based inclusive START:END range; only valid when editing a single file (cheaper and safer for big files)."},
                    "context_files": {"type": "array", "items": {"type": "string"}, "description": "Read-only reference files to include."},
                    "write": {"type": "boolean", "default": false, "description": "Write changes to disk. Omitting write while setting verify implies write=true; explicitly passing write=false with verify is an error."},
                    "verify": {"type": "string", "description": "Shell command run after writing; implies write=true if write is omitted; non-zero exit reverts every file."}
                },
                "required": ["files", "instruction"]
            }
        },
        {
            "name": "mercury_fill",
            "description": "Infill a hole in a file. Put a line containing MERCURY:FILL (optionally \
    followed by a hint, e.g. `// MERCURY:FILL validate the input and return errors`) where code \
    should go; the worker writes the code for that line using the surrounding file as context. \
    Set write=true to apply; add verify (a shell command such as `cargo check`) to imply \
    write=true and roll back the file automatically if verification fails.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "file": {"type": "string", "description": "Path to the file containing the fill marker."},
                    "hint": {"type": "string", "description": "Optional description of what belongs in the hole."},
                    "marker": {"type": "string", "default": "MERCURY:FILL"},
                    "context_files": {"type": "array", "items": {"type": "string"}, "description": "Read-only reference files to include."},
                    "max_tokens": {"type": "integer", "description": "Maximum completion tokens for the fill."},
                    "write": {"type": "boolean", "default": false, "description": "Write changes to disk. Omitting write while setting verify implies write=true; explicitly passing write=false with verify is an error."},
                    "verify": {"type": "string", "description": "Shell command run after writing; implies write=true if write is omitted; non-zero exit reverts the file."}
                },
                "required": ["file"]
            }
        },
        {
            "name": "mercury_generate",
            "description": "Generate text or code with a fast, cheap diffusion LLM worker \
    (boilerplate, fixtures, test data, docstrings, first drafts). Not for hard reasoning.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "system": {"type": "string"},
                    "context_files": {"type": "array", "items": {"type": "string"}},
                    "code_only": {"type": "boolean", "default": false},
                    "max_tokens": {"type": "integer", "description": "Maximum completion tokens."}
                },
                "required": ["prompt"]
            }
        },
        {
            "name": "mercury_batch",
            "description": "Run many independent edit/fill/gen jobs concurrently. Each job is an \
    object like {\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"...\"}, \
    {\"op\":\"fill\",\"file\":\"b.rs\"} or {\"op\":\"gen\",\"prompt\":\"...\"}.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "jobs": {"type": "array", "items": {"type": "object"}},
                    "write": {"type": "boolean", "default": false},
                    "verify": {"type": "string", "description": "Shell command run after writing; non-zero exit reverts every written file. Implies write=true."}
                },
                "required": ["jobs"]
            }
        }
    ])
}

fn str_arg<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key).and_then(Value::as_str)
}

fn bool_arg(args: &Value, key: &str) -> Option<bool> {
    args.get(key).and_then(Value::as_bool)
}

fn u32_arg(args: &Value, key: &str) -> Option<u32> {
    args.get(key)
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
}

fn paths_arg(args: &Value, key: &str) -> Vec<PathBuf> {
    args.get(key)
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(PathBuf::from)
                .collect()
        })
        .unwrap_or_default()
}

fn canonical_lock_path(path: &Path) -> PathBuf {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return canon;
    }
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    };
    if let (Some(parent), Some(name)) = (abs.parent(), abs.file_name()) {
        if let Ok(canon_parent) = std::fs::canonicalize(parent) {
            return canon_parent.join(name);
        }
    }
    abs
}

/// Coordinates concurrent file writes and exclusive workspace-wide `verify` runs.
///
/// - Plain writes take a shared workspace lock plus per-canonical-file locks
///   acquired in strictly sorted order to prevent deadlocks.
/// - Verified writes take an exclusive workspace lock so rollback cannot race
///   with concurrent file mutations.
#[derive(Default)]
pub struct WorkspaceLocks {
    workspace: Arc<RwLock<()>>,
    files: StdMutex<HashMap<PathBuf, Arc<AsyncMutex<()>>>>,
}

pub enum WorkspaceLockGuard {
    Exclusive(OwnedRwLockWriteGuard<()>),
    Files {
        _workspace: OwnedRwLockReadGuard<()>,
        _files: Vec<OwnedMutexGuard<()>>,
    },
}

impl WorkspaceLocks {
    pub fn new() -> Self {
        Self::default()
    }

    pub async fn acquire_exclusive(&self) -> WorkspaceLockGuard {
        let guard = Arc::clone(&self.workspace).write_owned().await;
        WorkspaceLockGuard::Exclusive(guard)
    }

    pub async fn acquire_files(&self, paths: &[PathBuf]) -> WorkspaceLockGuard {
        let ws = Arc::clone(&self.workspace).read_owned().await;
        let sorted: BTreeSet<PathBuf> = paths.iter().map(|p| canonical_lock_path(p)).collect();
        let mutexes: Vec<Arc<AsyncMutex<()>>> = {
            let mut map = self.files.lock().expect("workspace lock map poisoned");
            sorted
                .into_iter()
                .map(|p| {
                    Arc::clone(
                        map.entry(p)
                            .or_insert_with(|| Arc::new(AsyncMutex::new(()))),
                    )
                })
                .collect()
        };
        let mut guards = Vec::with_capacity(mutexes.len());
        for m in mutexes {
            guards.push(m.lock_owned().await);
        }
        WorkspaceLockGuard::Files {
            _workspace: ws,
            _files: guards,
        }
    }
}

struct SessionState {
    client: Client,
    base: RunOptions,
    per_call_limit_usd: Option<f64>,
    session_ledger: Arc<Ledger>,
    locks: WorkspaceLocks,
}

impl SessionState {
    fn new(client: Client, base: RunOptions, budgets: SessionBudgets) -> Self {
        Self {
            client,
            base,
            per_call_limit_usd: budgets.max_call_cost_usd,
            session_ledger: Ledger::new_session(budgets.max_session_cost_usd),
            locks: WorkspaceLocks::new(),
        }
    }

    fn call_client(&self) -> Client {
        let ledger = Ledger::with_parent(self.per_call_limit_usd, Arc::clone(&self.session_ledger));
        self.client.with_ledger(ledger)
    }

    fn attach_session_budget(&self, value: &mut Value) {
        if let Some(limit_usd) = self.session_ledger.limit_usd {
            if let Some(obj) = value.as_object_mut() {
                obj.insert(
                    "session_budget".into(),
                    json!({
                        "spent_usd": self.session_ledger.spent(),
                        "limit_usd": limit_usd,
                        "remaining_usd": self.session_ledger.remaining().unwrap_or(0.0),
                    }),
                );
            }
        }
    }
}

async fn call_tool_with_state(
    state: &SessionState,
    name: &str,
    args: &Value,
) -> Result<(Value, bool)> {
    let client = state.call_client();
    let (mut value, ok) = match name {
        "mercury_edit" => {
            let instruction = str_arg(args, "instruction")
                .ok_or_else(|| anyhow::anyhow!("`instruction` is required"))?;
            let files = paths_arg(args, "files");
            let lines = str_arg(args, "lines").map(String::from);
            let jobs = ops::prepare_edit_jobs(files, instruction.to_string(), lines)?;
            let apply = ops::normalize_apply(
                bool_arg(args, "write"),
                str_arg(args, "verify").map(String::from),
            )?;
            client.ledger.check()?;

            let _lock = if apply.verify.is_some() {
                Some(state.locks.acquire_exclusive().await)
            } else if apply.write {
                let paths: Vec<PathBuf> = jobs.iter().map(|j| j.path.clone()).collect();
                Some(state.locks.acquire_files(&paths).await)
            } else {
                None
            };

            let opts = RunOptions {
                write: apply.write,
                verify: apply.verify,
                context: ops::read_context(&paths_arg(args, "context_files"))?,
                ..state.base.clone()
            };
            let report = ops::run_jobs(&client, &jobs, &opts).await;
            (serde_json::to_value(&report)?, report.ok)
        }
        "mercury_fill" => {
            let file =
                str_arg(args, "file").ok_or_else(|| anyhow::anyhow!("`file` is required"))?;
            let path = PathBuf::from(file);
            let apply = ops::normalize_apply(
                bool_arg(args, "write"),
                str_arg(args, "verify").map(String::from),
            )?;
            client.ledger.check()?;

            let _lock = if apply.verify.is_some() {
                Some(state.locks.acquire_exclusive().await)
            } else if apply.write {
                Some(state.locks.acquire_files(std::slice::from_ref(&path)).await)
            } else {
                None
            };

            let job = FileJob {
                path,
                task: FileTask::Fill {
                    marker: str_arg(args, "marker").map(String::from),
                    hint: str_arg(args, "hint").map(String::from),
                },
            };
            let opts = RunOptions {
                write: apply.write,
                verify: apply.verify,
                context: ops::read_context(&paths_arg(args, "context_files"))?,
                max_tokens: u32_arg(args, "max_tokens").or(state.base.max_tokens),
                ..state.base.clone()
            };
            let report = ops::run_jobs(&client, &[job], &opts).await;
            (serde_json::to_value(&report)?, report.ok)
        }
        "mercury_generate" => {
            let prompt =
                str_arg(args, "prompt").ok_or_else(|| anyhow::anyhow!("`prompt` is required"))?;
            client.ledger.check()?;
            let req = GenRequest {
                prompt: prompt.to_string(),
                system: str_arg(args, "system").map(String::from),
                context: ops::read_context(&paths_arg(args, "context_files"))?,
                code_only: bool_arg(args, "code_only").unwrap_or(false),
                max_tokens: u32_arg(args, "max_tokens").or(state.base.max_tokens),
                temperature: state.base.temperature,
            };
            let r = tasks::generate(&client, &req).await?;
            let ok = !r.truncated;
            (serde_json::to_value(&r)?, ok)
        }
        "mercury_batch" => {
            let jobs = args
                .get("jobs")
                .and_then(Value::as_array)
                .ok_or_else(|| anyhow::anyhow!("`jobs` must be an array"))?;
            let jsonl = jobs
                .iter()
                .map(|j| j.to_string())
                .collect::<Vec<_>>()
                .join("\n");
            let parsed = batch::parse(&jsonl)?;
            let apply = ops::normalize_apply(
                bool_arg(args, "write"),
                str_arg(args, "verify").map(String::from),
            )?;
            client.ledger.check()?;

            let _lock = if apply.verify.is_some() {
                Some(state.locks.acquire_exclusive().await)
            } else if apply.write {
                let paths: Vec<PathBuf> = parsed
                    .iter()
                    .filter_map(|j| match j {
                        Job::File { job, .. } => Some(job.path.clone()),
                        Job::Gen { .. } => None,
                    })
                    .collect();
                if paths.is_empty() {
                    None
                } else {
                    Some(state.locks.acquire_files(&paths).await)
                }
            } else {
                None
            };

            let opts = RunOptions {
                write: apply.write,
                verify: apply.verify,
                ..state.base.clone()
            };
            let report = batch::run_with_report(&client, parsed, &opts).await;
            let verify_ok = report.verify.as_ref().is_none_or(|v| v.passed);
            let ok = verify_ok
                && report
                    .results
                    .iter()
                    .all(|r| r["ok"].as_bool().unwrap_or(false));
            let mut body = json!({ "results": report.results });
            if let Some(v) = report.verify {
                body["verify"] = serde_json::to_value(v)?;
            }
            (body, ok)
        }
        other => anyhow::bail!("unknown tool `{other}`"),
    };
    state.attach_session_budget(&mut value);
    Ok((value, ok))
}

fn response(id: Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

fn error(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message.into() } })
}

fn tool_call_response(id: Value, outcome: Result<(Value, bool)>) -> Value {
    match outcome {
        Ok((value, ok)) => response(
            id,
            json!({
                "content": [{ "type": "text", "text": serde_json::to_string_pretty(&value).unwrap_or_default() }],
                "structuredContent": value,
                "isError": !ok
            }),
        ),
        Err(e) => response(
            id,
            json!({
                "content": [{ "type": "text", "text": format!("{e:#}") }],
                "isError": true
            }),
        ),
    }
}

fn handle_control(method: &str, id: Value, msg: &Value) -> Value {
    match method {
        "initialize" => response(
            id,
            json!({
                "protocolVersion": msg["params"]["protocolVersion"].as_str().unwrap_or(PROTOCOL_VERSION),
                "capabilities": { "tools": { "listChanged": false } },
                "serverInfo": { "name": "mercury", "version": env!("CARGO_PKG_VERSION") },
                "instructions": "Mercury is a fast, cheap worker model (diffusion LLM when available). \
            Delegate well-specified mechanical edits, infills, boilerplate and bulk fan-out to it; keep \
            planning and hard reasoning yourself. Review returned diffs before relying on them."
            }),
        ),
        "ping" => response(id, json!({})),
        "tools/list" => response(id, json!({ "tools": tool_list() })),
        other => error(id, -32601, format!("method not found: {other}")),
    }
}

/// Handle a single JSON-RPC message directly (useful for stateless callers and tests).
pub async fn handle(client: &Client, base: &RunOptions, msg: &Value) -> Option<Value> {
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
    let id = msg.get("id").cloned()?;
    if method == "tools/call" {
        let state = SessionState::new(
            client.clone(),
            base.clone(),
            SessionBudgets {
                max_call_cost_usd: client.ledger.limit_usd,
                max_session_cost_usd: None,
            },
        );
        let name = msg["params"]["name"].as_str().unwrap_or("");
        let args = msg["params"].get("arguments").cloned().unwrap_or(json!({}));
        let outcome = call_tool_with_state(&state, name, &args).await;
        Some(tool_call_response(id, outcome))
    } else {
        Some(handle_control(method, id, msg))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum RequestId {
    String(String),
    Int(i64),
    Uint(u64),
    Other(String),
}

impl RequestId {
    fn from_value(v: &Value) -> Option<Self> {
        match v {
            Value::String(s) => Some(Self::String(s.clone())),
            Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    Some(Self::Int(i))
                } else if let Some(u) = n.as_u64() {
                    Some(Self::Uint(u))
                } else {
                    Some(Self::Other(n.to_string()))
                }
            }
            Value::Null => None,
            other => Some(Self::Other(other.to_string())),
        }
    }
}

struct InFlightEntry {
    abort: AbortHandle,
    cancelled: Arc<AtomicBool>,
}

/// Ensures any still-running tasks (and their `kill_on_drop(true)` verify
/// subprocesses) are aborted if the session runtime exits early or is dropped.
struct AbortAllOnDrop {
    in_flight: Arc<StdMutex<HashMap<RequestId, InFlightEntry>>>,
}

impl Drop for AbortAllOnDrop {
    fn drop(&mut self) {
        if let Ok(mut map) = self.in_flight.lock() {
            for (_, entry) in map.drain() {
                entry.cancelled.store(true, Ordering::SeqCst);
                entry.abort.abort();
            }
        }
    }
}

/// Run the async MCP session runtime over arbitrary async reader/writer streams.
pub async fn serve_io<R, W>(
    reader: R,
    mut writer: W,
    client: Client,
    base: RunOptions,
    budgets: SessionBudgets,
) -> Result<()>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin + Send + 'static,
{
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<Value>();
    let writer_handle = tokio::spawn(async move {
        while let Some(reply) = out_rx.recv().await {
            let mut frame = serde_json::to_string(&reply)?;
            frame.push('\n');
            writer.write_all(frame.as_bytes()).await?;
            writer.flush().await?;
        }
        Ok::<(), anyhow::Error>(())
    });

    let sem = Arc::new(Semaphore::new(base.concurrency.max(1)));
    let state = Arc::new(SessionState::new(client, base, budgets));
    let in_flight: Arc<StdMutex<HashMap<RequestId, InFlightEntry>>> =
        Arc::new(StdMutex::new(HashMap::new()));
    let _abort_guard = AbortAllOnDrop {
        in_flight: Arc::clone(&in_flight),
    };
    let mut tasks = JoinSet::new();

    let mut lines = reader.lines();
    while let Some(line) = lines.next_line().await? {
        while tasks.try_join_next().is_some() {}
        if line.trim().is_empty() {
            continue;
        }
        let msg = match serde_json::from_str::<Value>(&line) {
            Ok(v) => v,
            Err(e) => {
                let _ = out_tx.send(error(Value::Null, -32700, format!("parse error: {e}")));
                continue;
            }
        };

        let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
        if method == "notifications/cancelled" {
            if let Some(req_id) = msg
                .get("params")
                .and_then(|p| p.get("requestId"))
                .and_then(RequestId::from_value)
            {
                let entry = {
                    let mut map = in_flight.lock().expect("in_flight lock poisoned");
                    map.remove(&req_id)
                };
                if let Some(entry) = entry {
                    entry.cancelled.store(true, Ordering::SeqCst);
                    entry.abort.abort();
                }
            }
            continue;
        }

        let Some(id) = msg.get("id").cloned() else {
            // Notifications (no id) get no response.
            continue;
        };

        if method != "tools/call" {
            let _ = out_tx.send(handle_control(method, id, &msg));
            continue;
        }

        let req_id = RequestId::from_value(&id);
        let name = msg["params"]["name"].as_str().unwrap_or("").to_string();
        let args = msg["params"].get("arguments").cloned().unwrap_or(json!({}));
        let cancelled = Arc::new(AtomicBool::new(false));

        let mut map = in_flight.lock().expect("in_flight lock poisoned");
        if let Some(ref rid) = req_id {
            if map.contains_key(rid) {
                drop(map);
                let _ = out_tx.send(error(
                    id,
                    -32600,
                    "duplicate request id is already in flight",
                ));
                continue;
            }
        }

        let task_state = Arc::clone(&state);
        let task_sem = Arc::clone(&sem);
        let task_in_flight = Arc::clone(&in_flight);
        let task_cancelled = Arc::clone(&cancelled);
        let task_out = out_tx.clone();
        let task_req_id = req_id.clone();

        let abort = tasks.spawn(async move {
            let _permit = task_sem.acquire_owned().await.expect("semaphore open");
            let outcome = call_tool_with_state(&task_state, &name, &args).await;
            let reply = tool_call_response(id, outcome);

            let should_send = {
                let mut map = task_in_flight.lock().expect("in_flight lock poisoned");
                if task_cancelled.load(Ordering::SeqCst) {
                    false
                } else if let Some(ref rid) = task_req_id {
                    map.remove(rid).is_some()
                } else {
                    true
                }
            };
            if should_send {
                let _ = task_out.send(reply);
            }
        });

        if let Some(rid) = req_id {
            map.insert(rid, InFlightEntry { abort, cancelled });
        }
    }

    // Drain all remaining active tasks cleanly when stdin reaches EOF.
    while tasks.join_next().await.is_some() {}

    drop(out_tx);
    writer_handle.await??;
    Ok(())
}

/// Serve MCP over stdio with explicit per-call and optional session budgets.
pub async fn serve_with_budgets(
    client: Client,
    base: RunOptions,
    budgets: SessionBudgets,
) -> Result<()> {
    serve_io(
        BufReader::new(tokio::io::stdin()),
        tokio::io::stdout(),
        client,
        base,
        budgets,
    )
    .await
}

/// Serve MCP over stdio using `client.ledger.limit_usd` as the per-call budget.
pub async fn serve(client: Client, base: RunOptions) -> Result<()> {
    let budgets = SessionBudgets {
        max_call_cost_usd: client.ledger.limit_usd,
        max_session_cost_usd: None,
    };
    serve_with_budgets(client, base, budgets).await
}

/// Defaults for tool calls made through MCP.
pub fn default_options(concurrency: usize) -> RunOptions {
    RunOptions {
        concurrency,
        verify_timeout: Duration::from_secs(600),
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[tokio::test]
    async fn workspace_locks_allow_disjoint_files_and_serialize_overlap_and_verify() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.txt");
        let b = dir.path().join("b.txt");
        std::fs::write(&a, "a").unwrap();
        std::fs::write(&b, "b").unwrap();

        let locks = Arc::new(WorkspaceLocks::new());
        let active = Arc::new(AtomicUsize::new(0));
        let max_active = Arc::new(AtomicUsize::new(0));

        // Disjoint files run concurrently.
        let l1 = Arc::clone(&locks);
        let a1 = Arc::clone(&active);
        let m1 = Arc::clone(&max_active);
        let pa = a.clone();
        let t1 = tokio::spawn(async move {
            let _g = l1.acquire_files(&[pa]).await;
            let cur = a1.fetch_add(1, Ordering::SeqCst) + 1;
            m1.fetch_max(cur, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(80)).await;
            a1.fetch_sub(1, Ordering::SeqCst);
        });

        let l2 = Arc::clone(&locks);
        let a2 = Arc::clone(&active);
        let m2 = Arc::clone(&max_active);
        let pb = b.clone();
        let t2 = tokio::spawn(async move {
            let _g = l2.acquire_files(&[pb]).await;
            let cur = a2.fetch_add(1, Ordering::SeqCst) + 1;
            m2.fetch_max(cur, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(80)).await;
            a2.fetch_sub(1, Ordering::SeqCst);
        });

        t1.await.unwrap();
        t2.await.unwrap();
        assert_eq!(max_active.load(Ordering::SeqCst), 2);

        // Multi-file overlapping locks acquired in opposite orders never deadlock and serialize.
        let active_overlap = Arc::new(AtomicUsize::new(0));
        let max_overlap = Arc::new(AtomicUsize::new(0));

        let l1 = Arc::clone(&locks);
        let ao1 = Arc::clone(&active_overlap);
        let mo1 = Arc::clone(&max_overlap);
        let (pa1, pb1) = (a.clone(), b.clone());
        let t1 = tokio::spawn(async move {
            let _g = l1.acquire_files(&[pa1, pb1]).await;
            let cur = ao1.fetch_add(1, Ordering::SeqCst) + 1;
            mo1.fetch_max(cur, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(40)).await;
            ao1.fetch_sub(1, Ordering::SeqCst);
        });

        let l2 = Arc::clone(&locks);
        let ao2 = Arc::clone(&active_overlap);
        let mo2 = Arc::clone(&max_overlap);
        let (pa2, pb2) = (b.clone(), a.clone());
        let t2 = tokio::spawn(async move {
            let _g = l2.acquire_files(&[pa2, pb2]).await;
            let cur = ao2.fetch_add(1, Ordering::SeqCst) + 1;
            mo2.fetch_max(cur, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(40)).await;
            ao2.fetch_sub(1, Ordering::SeqCst);
        });

        t1.await.unwrap();
        t2.await.unwrap();
        assert_eq!(max_overlap.load(Ordering::SeqCst), 1);

        // Exclusive lock blocks plain file lock until released.
        let ex = locks.acquire_exclusive().await;
        let l3 = Arc::clone(&locks);
        let pa3 = a.clone();
        let acquired = Arc::new(AtomicBool::new(false));
        let acq_clone = Arc::clone(&acquired);
        let t3 = tokio::spawn(async move {
            let _g = l3.acquire_files(&[pa3]).await;
            acq_clone.store(true, Ordering::SeqCst);
        });
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert!(!acquired.load(Ordering::SeqCst));
        drop(ex);
        t3.await.unwrap();
        assert!(acquired.load(Ordering::SeqCst));
    }
}
