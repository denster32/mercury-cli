//! Minimal Model Context Protocol server over stdio (newline-delimited
//! JSON-RPC 2.0), so agents such as Claude Code, Codex or Cursor can call
//! Mercury as native tools:
//!
//! ```text
//! claude mcp add mercury -- mercury mcp
//! ```

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{mpsc, Mutex};
use tokio::task::JoinSet;

use crate::batch;
use crate::ops::{self, FileJob, FileTask, RunOptions};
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
    write and verify changes, rolling back all files automatically if it fails (verify implies write=true).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "files": {"type": "array", "items": {"type": "string"}, "description": "Paths to edit (relative to the server's working directory)."},
                    "instruction": {"type": "string", "description": "Precise description of the change."},
                    "lines": {"type": "string", "description": "Optional 1-based inclusive START:END range; applies to a single file only (cheaper and safer for big files)."},
                    "context_files": {"type": "array", "items": {"type": "string"}, "description": "Read-only reference files to include."},
                    "write": {"type": "boolean", "default": false, "description": "Write changes to disk (implied when verify is set)."},
                    "verify": {"type": "string", "description": "Shell command run after writing (implies write=true); non-zero exit reverts every file."}
                },
                "required": ["files", "instruction"]
            }
        },
        {
            "name": "mercury_fill",
            "description": "Infill a hole in a file. Put a line containing MERCURY:FILL (optionally \
    followed by a hint, e.g. `// MERCURY:FILL validate the input and return errors`) where code \
    should go; the worker writes the code for that line using the surrounding file as context.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "file": {"type": "string"},
                    "hint": {"type": "string"},
                    "marker": {"type": "string", "default": "MERCURY:FILL"},
                    "write": {"type": "boolean", "default": false}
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
                    "code_only": {"type": "boolean", "default": false}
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
                    "write": {"type": "boolean", "default": false}
                },
                "required": ["jobs"]
            }
        }
    ])
}

fn str_arg<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key).and_then(Value::as_str)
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
    name: &str,
    args: &Value,
    write_lock: Option<&Arc<Mutex<()>>>,
) -> Result<(Value, bool)> {
    let write = args.get("write").and_then(Value::as_bool).unwrap_or(false);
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
            let verify = str_arg(args, "verify").map(String::from);
            let write = write || verify.is_some();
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
            let _guard = if write {
                match write_lock {
                    Some(lock) => Some(lock.lock().await),
                    None => None,
                }
            } else {
                None
            };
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
            let job = FileJob {
                path: PathBuf::from(file),
                task: FileTask::Fill {
                    marker: str_arg(args, "marker").map(String::from),
                    hint: str_arg(args, "hint").map(String::from),
                },
            };
            let _guard = if write {
                match write_lock {
                    Some(lock) => Some(lock.lock().await),
                    None => None,
                }
            } else {
                None
            };
            let opts = RunOptions {
                write,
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
                max_tokens: base.max_tokens,
                temperature: base.temperature,
            };
            let r = tasks::generate(client, &req).await?;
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
            let _guard = if write {
                match write_lock {
                    Some(lock) => Some(lock.lock().await),
                    None => None,
                }
            } else {
                None
            };
            let opts = RunOptions {
                write,
                ..base.clone()
            };
            let results = batch::run(client, parsed, &opts).await;
            let ok = results.iter().all(|r| r["ok"].as_bool().unwrap_or(false));
            Ok((json!({ "results": results }), ok))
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
    handle_inner(client, base, msg, None).await
}

async fn handle_inner(
    client: &Client,
    base: &RunOptions,
    msg: &Value,
    write_lock: Option<&Arc<Mutex<()>>>,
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
            match call_tool(&call_client, base, name, &args, write_lock).await {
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

pub async fn serve(client: Client, base: RunOptions) -> Result<()> {
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    let (tx, mut rx) = mpsc::unbounded_channel::<Value>();
    let writer = tokio::spawn(async move {
        let mut stdout = tokio::io::stdout();
        while let Some(reply) = rx.recv().await {
            let mut frame = reply.to_string();
            frame.push('\n');
            stdout.write_all(frame.as_bytes()).await?;
            stdout.flush().await?;
        }
        Ok::<(), std::io::Error>(())
    });

    let base = Arc::new(base);
    let write_lock = Arc::new(Mutex::new(()));
    let mut tasks = JoinSet::new();

    while let Some(line) = lines.next_line().await? {
        while let Some(res) = tasks.try_join_next() {
            res.map_err(|e| anyhow::anyhow!("mcp request task failed: {e}"))?;
        }
        if line.trim().is_empty() {
            continue;
        }
        let msg = match serde_json::from_str::<Value>(&line) {
            Ok(msg) => msg,
            Err(e) => {
                let _ = tx.send(error(Value::Null, -32700, format!("parse error: {e}")));
                continue;
            }
        };
        let client = client.clone();
        let base = Arc::clone(&base);
        let write_lock = Arc::clone(&write_lock);
        let tx = tx.clone();
        tasks.spawn(async move {
            if let Some(reply) = handle_inner(&client, &base, &msg, Some(&write_lock)).await {
                let _ = tx.send(reply);
            }
        });
    }

    while let Some(res) = tasks.join_next().await {
        res.map_err(|e| anyhow::anyhow!("mcp request task failed: {e}"))?;
    }
    drop(tx);
    writer.await??;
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
