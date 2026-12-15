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
use tokio::sync::{mpsc, Mutex, Semaphore};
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
    roll back all files automatically if it fails.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "files": {"type": "array", "items": {"type": "string"}, "description": "Paths to edit (relative to the server's working directory)."},
                    "instruction": {"type": "string", "description": "Precise description of the change."},
                    "lines": {"type": "string", "description": "Optional 1-based inclusive START:END range; only that region is rewritten (cheaper and safer for big files)."},
                    "context_files": {"type": "array", "items": {"type": "string"}, "description": "Read-only reference files to include."},
                    "write": {"type": "boolean", "default": false},
                    "verify": {"type": "string", "description": "Shell command run after writing; non-zero exit reverts every file."}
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
    automatically if it fails.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "file": {"type": "string"},
                    "hint": {"type": "string"},
                    "marker": {"type": "string", "default": "MERCURY:FILL"},
                    "context_files": {"type": "array", "items": {"type": "string"}, "description": "Read-only reference files to include."},
                    "max_tokens": {"type": "integer", "description": "Maximum completion tokens for the fill."},
                    "write": {"type": "boolean", "default": false},
                    "verify": {"type": "string", "description": "Shell command run after writing; non-zero exit reverts every file."}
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
) -> Result<(Value, bool)> {
    let verify = matches!(name, "mercury_edit" | "mercury_fill")
        .then(|| str_arg(args, "verify").map(String::from))
        .flatten();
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
            let max_tokens = args
                .get("max_tokens")
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .or(base.max_tokens);
            let opts = RunOptions {
                write,
                verify,
                context: ops::read_context(&paths_arg(args, "context_files"))?,
                max_tokens,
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
            match call_tool(client, base, name, &args).await {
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

fn is_mutating_call(msg: &Value) -> bool {
    if msg.get("method").and_then(Value::as_str) != Some("tools/call") {
        return false;
    }
    let name = msg["params"]["name"].as_str().unwrap_or("");
    if name == "mercury_generate" {
        return false;
    }
    let args = msg["params"].get("arguments");
    let write = args
        .and_then(|a| a.get("write"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let has_verify = matches!(name, "mercury_edit" | "mercury_fill")
        && args
            .and_then(|a| a.get("verify"))
            .and_then(Value::as_str)
            .is_some();
    write || has_verify
}

pub async fn serve(client: Client, mut base: RunOptions) -> Result<()> {
    base.write_lock = Some(Arc::new(Mutex::new(())));
    let base = Arc::new(base);
    let mutating_permits = Arc::new(Semaphore::new(base.concurrency.max(1)));

    let (tx, mut rx) = mpsc::channel::<Value>(64);
    let writer_handle = tokio::spawn(async move {
        let mut stdout = tokio::io::stdout();
        while let Some(reply) = rx.recv().await {
            stdout.write_all(reply.to_string().as_bytes()).await?;
            stdout.write_all(b"\n").await?;
            stdout.flush().await?;
        }
        Ok::<(), std::io::Error>(())
    });

    let mut in_flight: JoinSet<()> = JoinSet::new();
    let mut lines = BufReader::new(tokio::io::stdin()).lines();

    while let Some(line) = lines.next_line().await? {
        if line.trim().is_empty() {
            continue;
        }
        while in_flight.try_join_next().is_some() {}

        let msg = match serde_json::from_str::<Value>(&line) {
            Ok(msg) => msg,
            Err(e) => {
                let _ = tx
                    .send(error(Value::Null, -32700, format!("parse error: {e}")))
                    .await;
                continue;
            }
        };
        if msg.get("id").is_none() {
            continue;
        }

        if is_mutating_call(&msg) {
            let call_client = client.with_fresh_ledger();
            let base = Arc::clone(&base);
            let permits = Arc::clone(&mutating_permits);
            let tx = tx.clone();
            in_flight.spawn(async move {
                let Ok(_permit) = permits.acquire_owned().await else {
                    return;
                };
                if let Some(reply) = handle(&call_client, &base, &msg).await {
                    let _ = tx.send(reply).await;
                }
            });
        } else if msg.get("method").and_then(Value::as_str) == Some("tools/call") {
            let call_client = client.with_fresh_ledger();
            let base = Arc::clone(&base);
            let tx = tx.clone();
            in_flight.spawn(async move {
                if let Some(reply) = handle(&call_client, &base, &msg).await {
                    let _ = tx.send(reply).await;
                }
            });
        } else if let Some(reply) = handle(&client, &base, &msg).await {
            let _ = tx.send(reply).await;
        }
    }

    while in_flight.join_next().await.is_some() {}
    drop(tx);
    writer_handle.await??;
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
