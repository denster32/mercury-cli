//! Minimal Model Context Protocol server over stdio (newline-delimited
//! JSON-RPC 2.0), so agents such as Claude Code, Codex or Cursor can call
//! Mercury as native tools:
//!
//! ```text
//! claude mcp add mercury -- mercury mcp
//! ```

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

use anyhow::Result;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{
    mpsc, Mutex, OwnedMutexGuard, OwnedRwLockReadGuard, OwnedRwLockWriteGuard, RwLock, Semaphore,
};
use tokio::task::{AbortHandle, JoinSet};

use crate::batch;
use crate::ops::{self, FileJob, FileTask, RunOptions};
use crate::provider::Client;
use crate::tasks::{self, GenRequest};

const PROTOCOL_VERSION: &str = "2025-06-18";

#[derive(Default)]
struct WriteLocks {
    verify: Arc<RwLock<()>>,
    paths: std::sync::Mutex<HashMap<PathBuf, Weak<Mutex<()>>>>,
}

#[derive(Default)]
struct WriteGuard {
    _verify_write: Option<OwnedRwLockWriteGuard<()>>,
    _verify_read: Option<OwnedRwLockReadGuard<()>>,
    _paths: Vec<OwnedMutexGuard<()>>,
}

impl WriteLocks {
    fn path_mutex(&self, path: PathBuf) -> Arc<Mutex<()>> {
        let mut map = self.paths.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(&path).and_then(Weak::upgrade) {
            return existing;
        }
        map.retain(|_, v| v.strong_count() > 0);
        let lock = Arc::new(Mutex::new(()));
        map.insert(path, Arc::downgrade(&lock));
        lock
    }

    async fn acquire(&self, write: bool, has_verify: bool, paths: &[PathBuf]) -> WriteGuard {
        if !write && !has_verify {
            return WriteGuard::default();
        }
        if has_verify {
            return WriteGuard {
                _verify_write: Some(Arc::clone(&self.verify).write_owned().await),
                ..Default::default()
            };
        }
        if paths.is_empty() {
            return WriteGuard::default();
        }
        let verify_read = Arc::clone(&self.verify).read_owned().await;
        let mut canonical: Vec<PathBuf> = paths
            .iter()
            .map(|p| ops::normalize_target_path(p))
            .collect();
        canonical.sort();
        canonical.dedup();
        let mut path_guards = Vec::with_capacity(canonical.len());
        for path in canonical {
            let lock = self.path_mutex(path);
            path_guards.push(lock.lock_owned().await);
        }
        WriteGuard {
            _verify_read: Some(verify_read),
            _paths: path_guards,
            ..Default::default()
        }
    }
}

struct AbortOnDrop(Option<AbortHandle>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            handle.abort();
        }
    }
}

fn tool_list() -> Value {
    let usage_schema = json!({
        "type": "object",
        "properties": {
            "prompt_tokens": {"type": "integer"},
            "completion_tokens": {"type": "integer"},
            "cost_usd": {"type": "number"}
        },
        "required": ["prompt_tokens", "completion_tokens"]
    });
    let meta_schema = json!({
        "type": "object",
        "properties": {
            "provider": {"type": "string"},
            "model": {"type": "string"},
            "diffusion": {"type": "boolean"},
            "latency_ms": {"type": "integer"},
            "tokens_per_sec": {"type": "number"},
            "usage": usage_schema,
            "fell_back_from": {"type": "array", "items": {"type": "string"}}
        },
        "required": ["provider", "model", "diffusion", "latency_ms", "usage"]
    });
    let verify_schema = json!({
        "type": "object",
        "properties": {
            "command": {"type": "string"},
            "passed": {"type": "boolean"},
            "exit_code": {"type": ["integer", "null"]},
            "duration_ms": {"type": "integer"},
            "output_tail": {"type": "string"}
        },
        "required": ["command", "passed", "exit_code", "duration_ms", "output_tail"]
    });
    let file_report_schema = json!({
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "ok": {"type": "boolean"},
            "changed": {"type": "boolean"},
            "written": {"type": "boolean"},
            "reverted": {"type": "boolean"},
            "diff": {"type": "string"},
            "error": {"type": "string"},
            "meta": meta_schema
        },
        "required": ["path", "ok", "changed", "written"]
    });
    let run_report_schema = json!({
        "type": "object",
        "properties": {
            "ok": {"type": "boolean"},
            "files": {"type": "array", "items": file_report_schema},
            "verify": verify_schema,
            "usage": usage_schema,
            "wall_ms": {"type": "integer"}
        },
        "required": ["ok", "files", "usage", "wall_ms"]
    });
    let write_annotations = json!({
        "readOnlyHint": false,
        "destructiveHint": true,
        "idempotentHint": false,
        "openWorldHint": true
    });
    json!([
        {
            "name": "mercury_edit",
            "description": "Delegate a mechanical code edit to a fast, cheap diffusion LLM worker. \
    Applies one instruction to each listed file in parallel. Returns unified diffs. Best for \
    well-specified, local changes (renames, signature changes, adding fields, boilerplate, \
    converting styles, adding docs/tests) where you already know what to do and want it done fast \
    and cheaply. Set write=true to apply; add verify (a shell command such as `cargo check`) to \
    roll back all files automatically if it fails (implies write=true).",
            "annotations": write_annotations,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "files": {"type": "array", "items": {"type": "string"}, "description": "Paths to edit (relative to the server's working directory)."},
                    "instruction": {"type": "string", "description": "Precise description of the change."},
                    "lines": {"type": "string", "description": "Optional 1-based inclusive START:END range; only that region is rewritten (cheaper and safer for big files)."},
                    "context_files": {"type": "array", "items": {"type": "string"}, "description": "Read-only reference files to include."},
                    "write": {"type": "boolean", "default": false},
                    "verify": {"type": "string", "description": "Shell command run after writing; non-zero exit reverts every file. Implies write=true."}
                },
                "required": ["files", "instruction"]
            },
            "outputSchema": run_report_schema
        },
        {
            "name": "mercury_fill",
            "description": "Infill a hole in a file. Put a line containing MERCURY:FILL (optionally \
    followed by a hint, e.g. `// MERCURY:FILL validate the input and return errors`) where code \
    should go; the worker writes the code for that line using the surrounding file as context. \
    Set write=true to apply; add verify (a shell command such as `cargo check`) to roll back \
    automatically if it fails (implies write=true).",
            "annotations": write_annotations,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "file": {"type": "string"},
                    "hint": {"type": "string"},
                    "marker": {"type": "string", "default": "MERCURY:FILL"},
                    "context_files": {"type": "array", "items": {"type": "string"}, "description": "Read-only reference files to include."},
                    "max_tokens": {"type": "integer", "description": "Maximum completion tokens for the fill."},
                    "write": {"type": "boolean", "default": false},
                    "verify": {"type": "string", "description": "Shell command run after writing; non-zero exit reverts the file. Implies write=true."}
                },
                "required": ["file"]
            },
            "outputSchema": run_report_schema
        },
        {
            "name": "mercury_generate",
            "description": "Generate text or code with a fast, cheap diffusion LLM worker \
    (boilerplate, fixtures, test data, docstrings, first drafts). Not for hard reasoning.",
            "annotations": {
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": false,
                "openWorldHint": true
            },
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
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "output": {"type": "string"},
                    "truncated": {"type": "boolean"},
                    "meta": meta_schema
                },
                "required": ["output", "truncated", "meta"]
            }
        },
        {
            "name": "mercury_batch",
            "description": "Run many independent edit/fill/gen jobs concurrently. Each job is an \
    object like {\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"...\"}, \
    {\"op\":\"fill\",\"file\":\"b.rs\"} or {\"op\":\"gen\",\"prompt\":\"...\"}.",
            "annotations": write_annotations,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "jobs": {"type": "array", "items": {"type": "object"}},
                    "write": {"type": "boolean", "default": false},
                    "verify": {"type": "string", "description": "Shell command run after writing; non-zero exit reverts every written file. Implies write=true."}
                },
                "required": ["jobs"]
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "results": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {},
                                "ok": {"type": "boolean"},
                                "path": {"type": "string"},
                                "changed": {"type": "boolean"},
                                "written": {"type": "boolean"},
                                "reverted": {"type": "boolean"},
                                "diff": {"type": "string"},
                                "output": {"type": "string"},
                                "truncated": {"type": "boolean"},
                                "error": {"type": "string"},
                                "meta": meta_schema
                            },
                            "required": ["id", "ok"]
                        }
                    },
                    "verify": verify_schema
                },
                "required": ["results"]
            }
        }
    ])
}

fn str_arg<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key).and_then(Value::as_str)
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

async fn call_tool(
    client: &Client,
    base: &RunOptions,
    locks: &WriteLocks,
    stdout: Option<&Arc<Mutex<tokio::io::Stdout>>>,
    progress_token: Option<&Value>,
    name: &str,
    args: &Value,
) -> Result<(Value, bool)> {
    let verify = str_arg(args, "verify").map(String::from);
    let write = args.get("write").and_then(Value::as_bool).unwrap_or(false) || verify.is_some();
    match name {
        "mercury_edit" => {
            let instruction = str_arg(args, "instruction")
                .ok_or_else(|| anyhow::anyhow!("`instruction` is required"))?;
            let files = paths_arg(args, "files");
            if files.is_empty() {
                anyhow::bail!("`files` must list at least one path");
            }
            let lines = str_arg(args, "lines").map(String::from);
            if lines.is_some() && files.len() > 1 {
                anyhow::bail!("`lines` applies to a single file");
            }
            let _guard = locks.acquire(write, verify.is_some(), &files).await;
            let jobs: Vec<FileJob> = files
                .into_iter()
                .map(|path| FileJob {
                    path,
                    task: FileTask::Edit {
                        instruction: instruction.to_string(),
                        lines: lines.clone(),
                    },
                })
                .collect();
            let opts = RunOptions {
                write,
                verify,
                context: ops::read_context(&paths_arg(args, "context_files"))?,
                ..base.clone()
            };
            let report = ops::run_jobs(client, &jobs, &opts).await;
            Ok((serde_json::to_value(&report)?, report.ok))
        }
        "mercury_fill" => {
            let file =
                str_arg(args, "file").ok_or_else(|| anyhow::anyhow!("`file` is required"))?;
            let path = PathBuf::from(file);
            let _guard = locks
                .acquire(write, verify.is_some(), std::slice::from_ref(&path))
                .await;
            let job = FileJob {
                path,
                task: FileTask::Fill {
                    marker: str_arg(args, "marker").map(String::from),
                    hint: str_arg(args, "hint").map(String::from),
                },
            };
            let opts = RunOptions {
                write,
                verify,
                context: ops::read_context(&paths_arg(args, "context_files"))?,
                max_tokens: u32_arg(args, "max_tokens").or(base.max_tokens),
                ..base.clone()
            };
            let report = ops::run_jobs(client, &[job], &opts).await;
            Ok((serde_json::to_value(&report)?, report.ok))
        }
        "mercury_generate" => {
            let prompt =
                str_arg(args, "prompt").ok_or_else(|| anyhow::anyhow!("`prompt` is required"))?;
            let req = GenRequest {
                prompt: prompt.to_string(),
                system: str_arg(args, "system").map(String::from),
                context: ops::read_context(&paths_arg(args, "context_files"))?,
                code_only: args
                    .get("code_only")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                max_tokens: u32_arg(args, "max_tokens").or(base.max_tokens),
                temperature: base.temperature,
            };
            let r = if let (Some(stdout), Some(token)) = (stdout, progress_token) {
                let (tx, mut rx) = mpsc::unbounded_channel::<String>();
                let writer_stdout = Arc::clone(stdout);
                let writer_token = token.clone();
                let writer = tokio::spawn(async move {
                    let mut progress = 0u64;
                    while let Some(delta) = rx.recv().await {
                        progress += delta.chars().count() as u64;
                        let notif = json!({
                            "jsonrpc": "2.0",
                            "method": "notifications/progress",
                            "params": {
                                "progressToken": writer_token,
                                "progress": progress,
                                "message": delta
                            }
                        });
                        let _ = write_reply(&writer_stdout, &notif).await;
                    }
                });
                let mut writer_guard = AbortOnDrop(Some(writer.abort_handle()));
                let mut sink = |delta: &str| {
                    let _ = tx.send(delta.to_string());
                };
                let result = tasks::generate_stream(client, &req, &mut sink).await;
                drop(tx);
                writer_guard.0 = None;
                let _ = writer.await;
                let mut r = result?;
                r.output = if req.code_only {
                    tasks::extract_code(&r.output)
                } else {
                    r.output.trim().to_string()
                };
                r
            } else {
                tasks::generate(client, &req).await?
            };
            let ok = !r.truncated;
            Ok((serde_json::to_value(&r)?, ok))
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
            let file_paths: Vec<PathBuf> = parsed
                .iter()
                .filter_map(|j| match j {
                    batch::Job::File { job, .. } => Some(job.path.clone()),
                    batch::Job::Gen { .. } => None,
                })
                .collect();
            let _guard = locks.acquire(write, verify.is_some(), &file_paths).await;
            let opts = RunOptions {
                write,
                verify,
                ..base.clone()
            };
            let report = batch::run_with_report(client, parsed, &opts).await;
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
            Ok((body, ok))
        }
        other => anyhow::bail!("unknown tool `{other}`"),
    }
}

fn response(id: Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

fn error(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message.into() } })
}

pub async fn handle(client: &Client, base: &RunOptions, msg: &Value) -> Option<Value> {
    let locks = WriteLocks::default();
    handle_with(client, base, &locks, None, msg).await
}

async fn handle_with(
    client: &Client,
    base: &RunOptions,
    locks: &WriteLocks,
    stdout: Option<&Arc<Mutex<tokio::io::Stdout>>>,
    msg: &Value,
) -> Option<Value> {
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
    // Notifications (no id) get no response.
    let id = msg.get("id").cloned()?;
    Some(match method {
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
        "tools/call" => {
            let name = msg["params"]["name"].as_str().unwrap_or("");
            let args = msg["params"].get("arguments").cloned().unwrap_or(json!({}));
            let progress_token = msg["params"]
                .get("_meta")
                .and_then(|m| m.get("progressToken"))
                .filter(|v| v.is_string() || v.is_number())
                .cloned();
            let call_client = client.with_fresh_ledger();
            match call_tool(
                &call_client,
                base,
                locks,
                stdout,
                progress_token.as_ref(),
                name,
                &args,
            )
            .await
            {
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
        other => error(id, -32601, format!("method not found: {other}")),
    })
}

async fn write_reply(stdout: &Mutex<tokio::io::Stdout>, reply: &Value) -> Result<()> {
    let mut bytes = serde_json::to_vec(reply)?;
    bytes.push(b'\n');
    let mut out = stdout.lock().await;
    out.write_all(&bytes).await?;
    out.flush().await?;
    Ok(())
}

type InFlight = Arc<std::sync::Mutex<HashMap<String, (Arc<AtomicBool>, AbortHandle)>>>;

struct InFlightGuard {
    in_flight: InFlight,
    key: Option<String>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if let Some(key) = self.key.take() {
            self.in_flight
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&key);
        }
    }
}

fn handle_join(res: std::result::Result<Result<()>, tokio::task::JoinError>) -> Result<()> {
    match res {
        Ok(inner) => inner,
        Err(e) if e.is_cancelled() => Ok(()),
        Err(e) => Err(e.into()),
    }
}

pub async fn serve(client: Client, base: RunOptions) -> Result<()> {
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    let stdout = Arc::new(Mutex::new(tokio::io::stdout()));
    let client = Arc::new(client);
    let base = Arc::new(base);
    let locks = Arc::new(WriteLocks::default());
    let in_flight: InFlight = Arc::new(std::sync::Mutex::new(HashMap::new()));
    let sem = Arc::new(Semaphore::new(base.concurrency.max(1)));
    let mut tasks = JoinSet::new();

    while let Some(line) = lines.next_line().await? {
        while let Some(res) = tasks.try_join_next() {
            handle_join(res)?;
        }
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<Value>(&line) {
            Ok(msg) => {
                if msg.get("method").and_then(Value::as_str) == Some("notifications/cancelled") {
                    if let Some(req_id) = msg.get("params").and_then(|p| p.get("requestId")) {
                        let key = req_id.to_string();
                        let handle = {
                            let mut map = in_flight.lock().unwrap_or_else(|e| e.into_inner());
                            map.remove(&key).map(|(flag, handle)| {
                                flag.store(true, Ordering::SeqCst);
                                handle
                            })
                        };
                        if let Some(handle) = handle {
                            handle.abort();
                        }
                    }
                    continue;
                }
                let is_tool_call = msg.get("method").and_then(Value::as_str) == Some("tools/call")
                    && msg.get("id").is_some();
                let req_key = msg.get("id").map(Value::to_string);
                let cancel_flag = Arc::new(AtomicBool::new(false));
                let client = Arc::clone(&client);
                let mut task_base = (*base).clone();
                task_base.cancel = Some(Arc::clone(&cancel_flag));
                let locks = Arc::clone(&locks);
                let stdout = Arc::clone(&stdout);
                let sem = Arc::clone(&sem);
                let task_in_flight = Arc::clone(&in_flight);
                let task_key = req_key.clone();
                let task_flag = Arc::clone(&cancel_flag);
                let mut map = in_flight.lock().unwrap_or_else(|e| e.into_inner());
                let handle = tasks.spawn(async move {
                    let mut guard = InFlightGuard {
                        in_flight: Arc::clone(&task_in_flight),
                        key: task_key.clone(),
                    };
                    let _permit = if is_tool_call {
                        Some(sem.acquire_owned().await.expect("semaphore open"))
                    } else {
                        None
                    };
                    if let Some(reply) =
                        handle_with(&client, &task_base, &locks, Some(&stdout), &msg).await
                    {
                        let should_send = {
                            let mut map = task_in_flight.lock().unwrap_or_else(|e| e.into_inner());
                            if let Some(key) = guard.key.take() {
                                map.remove(&key);
                            }
                            !task_flag.load(Ordering::SeqCst)
                        };
                        if should_send {
                            write_reply(&stdout, &reply).await?;
                        }
                    }
                    Ok::<(), anyhow::Error>(())
                });
                if let Some(key) = req_key {
                    map.insert(key, (cancel_flag, handle));
                }
            }
            Err(e) => {
                let reply = error(Value::Null, -32700, format!("parse error: {e}"));
                write_reply(&stdout, &reply).await?;
            }
        }
    }

    while let Some(res) = tasks.join_next().await {
        handle_join(res)?;
    }
    Ok(())
}

/// Defaults for tool calls made through MCP.
pub fn default_options(concurrency: usize) -> RunOptions {
    RunOptions {
        concurrency,
        verify_timeout: Duration::from_secs(600),
        ..Default::default()
    }
}
