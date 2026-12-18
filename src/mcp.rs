//! Minimal Model Context Protocol server over stdio (newline-delimited
//! JSON-RPC 2.0), so agents such as Claude Code, Codex or Cursor can call
//! Mercury as native tools:
//!
//! ```text
//! claude mcp add mercury -- mercury mcp
//! ```

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use anyhow::Result;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{mpsc, Semaphore};
use tokio::task::JoinSet;

use crate::batch;
use crate::ops::{self, CancelHandle, CancelSignal, FileJob, FileTask, ProgressSink, RunOptions};
use crate::provider::Client;
use crate::tasks::{self, GenRequest};

const PROTOCOL_VERSION: &str = "2025-06-18";

fn tool_list() -> Value {
    json!([
        {
            "name": "mercury_edit",
            "description": "Delegate a mechanical code edit to a fast, cheap diffusion LLM worker. \
    Applies one instruction to each listed file in parallel. Returns unified diffs. Best for \
    well-specified, local changes (renames, signature changes, adding fields, boilerplate, \
    converting styles, adding docs/tests) where you already know what to do and want it done fast \
    and cheaply. Set write=true to apply; add verify (a shell command such as `cargo check`) to \
    roll back all files automatically if it fails (implies write=true).",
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
            }
        },
        {
            "name": "mercury_fill",
            "description": "Infill a hole in a file. Put a line containing MERCURY:FILL (optionally \
    followed by a hint, e.g. `// MERCURY:FILL validate the input and return errors`) where code \
    should go; the worker writes the code for that line using the surrounding file as context. \
    Set write=true to apply; add verify (a shell command such as `cargo check`) to roll back \
    automatically if it fails (implies write=true).",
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

type ActiveMap = Arc<StdMutex<HashMap<String, (u64, CancelHandle)>>>;

fn request_id_key(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(format!("s:{s}")),
        Value::Number(n) => Some(format!("n:{n}")),
        _ => None,
    }
}

fn extract_progress_token(msg: &Value) -> Option<Value> {
    let token = msg.get("params")?.get("_meta")?.get("progressToken")?;
    (token.is_string() || token.is_number()).then(|| token.clone())
}

fn progress_notification(
    token: &Value,
    progress: u64,
    total: Option<u64>,
    message: Option<&str>,
) -> Value {
    let mut params = json!({ "progressToken": token, "progress": progress });
    if let Some(t) = total {
        params["total"] = json!(t);
    }
    if let Some(m) = message {
        params["message"] = json!(m);
    }
    json!({ "jsonrpc": "2.0", "method": "notifications/progress", "params": params })
}

#[derive(Default)]
struct CallContext {
    out: Option<mpsc::UnboundedSender<Value>>,
    progress_token: Option<Value>,
    cancel: Option<CancelSignal>,
}

impl CallContext {
    fn is_cancelled(&self) -> bool {
        self.cancel.as_ref().is_some_and(CancelSignal::is_cancelled)
    }

    fn progress_sink(&self) -> Option<ProgressSink> {
        let token = self.progress_token.clone()?;
        let out = self.out.clone()?;
        let cancel = self.cancel.clone();
        Some(ProgressSink::new(move |progress, total, message| {
            if cancel.as_ref().is_some_and(CancelSignal::is_cancelled) {
                return;
            }
            let _ = out.send(progress_notification(
                &token,
                progress,
                total,
                Some(&message),
            ));
        }))
    }
}

async fn call_tool(
    client: &Client,
    base: &RunOptions,
    name: &str,
    args: &Value,
    ctx: &CallContext,
) -> Result<Option<(Value, bool)>> {
    if ctx.is_cancelled() {
        return Ok(None);
    }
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
            let jobs: Vec<FileJob> = files
                .into_iter()
                .map(|path| FileJob {
                    path,
                    task: FileTask::Edit {
                        instruction: instruction.to_string(),
                        lines: str_arg(args, "lines").map(String::from),
                    },
                })
                .collect();
            let opts = RunOptions {
                write,
                verify,
                context: ops::read_context(&paths_arg(args, "context_files"))?,
                progress: ctx.progress_sink(),
                cancel: ctx.cancel.clone(),
                ..base.clone()
            };
            let report = ops::run_jobs(client, &jobs, &opts).await;
            if ctx.is_cancelled() {
                return Ok(None);
            }
            Ok(Some((serde_json::to_value(&report)?, report.ok)))
        }
        "mercury_fill" => {
            let file =
                str_arg(args, "file").ok_or_else(|| anyhow::anyhow!("`file` is required"))?;
            let job = FileJob {
                path: PathBuf::from(file),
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
                progress: ctx.progress_sink(),
                cancel: ctx.cancel.clone(),
                ..base.clone()
            };
            let report = ops::run_jobs(client, &[job], &opts).await;
            if ctx.is_cancelled() {
                return Ok(None);
            }
            Ok(Some((serde_json::to_value(&report)?, report.ok)))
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
            let r = if let (Some(token), Some(out)) = (&ctx.progress_token, &ctx.out) {
                let token = token.clone();
                let out = out.clone();
                let cancel_sink = ctx.cancel.clone();
                let mut step = 0u64;
                let mut sink = |delta: &str| {
                    if cancel_sink.as_ref().is_some_and(CancelSignal::is_cancelled) {
                        return;
                    }
                    step += 1;
                    let _ = out.send(progress_notification(&token, step, None, Some(delta)));
                };
                let mut r = tokio::select! {
                    biased;
                    _ = ops::wait_cancelled(ctx.cancel.as_ref()) => return Ok(None),
                    res = tasks::generate_stream(client, &req, &mut sink) => res?,
                };
                r.output = if req.code_only {
                    tasks::extract_code(&r.output)
                } else {
                    r.output.trim().to_string()
                };
                r
            } else {
                tokio::select! {
                    biased;
                    _ = ops::wait_cancelled(ctx.cancel.as_ref()) => return Ok(None),
                    res = tasks::generate(client, &req) => res?,
                }
            };
            if ctx.is_cancelled() {
                return Ok(None);
            }
            let ok = !r.truncated;
            Ok(Some((serde_json::to_value(&r)?, ok)))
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
            let opts = RunOptions {
                write,
                verify,
                progress: ctx.progress_sink(),
                cancel: ctx.cancel.clone(),
                ..base.clone()
            };
            let report = batch::run_with_report(client, parsed, &opts).await;
            if ctx.is_cancelled() {
                return Ok(None);
            }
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
            Ok(Some((body, ok)))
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
    handle_with_ctx(client, base, msg, CallContext::default()).await
}

async fn handle_with_ctx(
    client: &Client,
    base: &RunOptions,
    msg: &Value,
    ctx: CallContext,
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
            let call_client = client.with_fresh_ledger();
            match call_tool(&call_client, base, name, &args, &ctx).await {
                Ok(None) => return None,
                Ok(Some((value, ok))) => response(
                    id,
                    json!({
                        "content": [{ "type": "text", "text": serde_json::to_string_pretty(&value).unwrap_or_default() }],
                        "structuredContent": value,
                        "isError": !ok
                    }),
                ),
                Err(_) if ctx.is_cancelled() => return None,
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

struct ActiveGuard {
    active: ActiveMap,
    id: String,
    generation: u64,
}

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        let mut map = self.active.lock().unwrap_or_else(|e| e.into_inner());
        if map
            .get(&self.id)
            .is_some_and(|(g, _)| *g == self.generation)
        {
            map.remove(&self.id);
        }
    }
}

fn handle_join_result(res: std::result::Result<Result<()>, tokio::task::JoinError>) -> Result<()> {
    match res {
        Ok(Ok(())) => Ok(()),
        Ok(Err(e)) => Err(e),
        Err(e) if e.is_cancelled() => Ok(()),
        Err(e) => Err(e.into()),
    }
}

pub async fn serve(client: Client, base: RunOptions) -> Result<()> {
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<Value>();
    let writer_task = tokio::spawn(async move {
        let mut stdout = tokio::io::stdout();
        while let Some(msg) = out_rx.recv().await {
            let mut bytes = serde_json::to_vec(&msg)?;
            bytes.push(b'\n');
            stdout.write_all(&bytes).await?;
            stdout.flush().await?;
        }
        Ok::<(), anyhow::Error>(())
    });

    let client = Arc::new(client);
    let base = Arc::new(base);
    let sem = Arc::new(Semaphore::new(base.concurrency.max(1)));
    let active: ActiveMap = Arc::new(StdMutex::new(HashMap::new()));
    let mut next_gen = 0u64;
    let mut tasks = JoinSet::new();

    loop {
        let line = tokio::select! {
            line = lines.next_line() => match line? {
                Some(line) => line,
                None => break,
            },
            Some(res) = tasks.join_next(), if !tasks.is_empty() => {
                handle_join_result(res)?;
                continue;
            }
        };
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<Value>(&line) {
            Ok(msg) => {
                let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
                if method == "notifications/cancelled" {
                    if let Some(key) = msg
                        .get("params")
                        .and_then(|p| p.get("requestId"))
                        .and_then(request_id_key)
                    {
                        if let Some((_, h)) =
                            active.lock().unwrap_or_else(|e| e.into_inner()).get(&key)
                        {
                            h.cancel();
                        }
                    }
                    continue;
                }
                let is_tool_call = method == "tools/call" && msg.get("id").is_some();
                let (cancel, guard) = is_tool_call
                    .then(|| msg.get("id").and_then(request_id_key))
                    .flatten()
                    .map(|id| {
                        let (handle, signal) = ops::cancel_pair();
                        next_gen += 1;
                        active
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(id.clone(), (next_gen, handle));
                        (
                            Some(signal),
                            Some(ActiveGuard {
                                active: Arc::clone(&active),
                                id,
                                generation: next_gen,
                            }),
                        )
                    })
                    .unwrap_or((None, None));
                let progress_token = is_tool_call.then(|| extract_progress_token(&msg)).flatten();
                let (client, base, out_tx, sem) = (
                    Arc::clone(&client),
                    Arc::clone(&base),
                    out_tx.clone(),
                    Arc::clone(&sem),
                );
                tasks.spawn(async move {
                    let _guard = guard;
                    let _permit = if is_tool_call {
                        tokio::select! {
                            biased;
                            _ = ops::wait_cancelled(cancel.as_ref()) => return Ok(()),
                            permit = sem.acquire_owned() => Some(permit.expect("semaphore open")),
                        }
                    } else {
                        None
                    };
                    let ctx = CallContext {
                        out: Some(out_tx.clone()),
                        progress_token,
                        cancel: cancel.clone(),
                    };
                    if let Some(reply) = handle_with_ctx(&client, &base, &msg, ctx).await {
                        if !cancel.as_ref().is_some_and(CancelSignal::is_cancelled) {
                            let _ = out_tx.send(reply);
                        }
                    }
                    Ok::<(), anyhow::Error>(())
                });
            }
            Err(e) => {
                let _ = out_tx.send(error(Value::Null, -32700, format!("parse error: {e}")));
            }
        }
    }

    while let Some(res) = tasks.join_next().await {
        handle_join_result(res)?;
    }
    drop(out_tx);
    writer_task.await??;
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
