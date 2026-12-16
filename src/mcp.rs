//! Minimal Model Context Protocol server over stdio (newline-delimited
//! JSON-RPC 2.0), so agents such as Claude Code, Codex or Cursor can call
//! Mercury as native tools:
//!
//! ```text
//! claude mcp add mercury -- mercury mcp
//! ```

use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{Mutex, Semaphore};
use tokio::task::JoinSet;

use crate::batch;
use crate::contract::{
    BatchRequestSpec, EditRequestSpec, FillRequestSpec, GenRequestSpec, DEFAULT_VERIFY_TIMEOUT_SECS,
};
use crate::ops::{self, RunOptions};
use crate::provider::Client;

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
    write and roll back all files automatically if it fails (verify implies write=true).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "files": {"type": "array", "items": {"type": "string"}, "description": "Paths to edit (relative to the server's working directory)."},
                    "instruction": {"type": "string", "description": "Precise description of the change."},
                    "lines": {"type": "string", "description": "Optional 1-based inclusive START:END range; only that region is rewritten (cheaper and safer for big files)."},
                    "context_files": {"type": "array", "items": {"type": "string"}, "description": "Read-only reference files to include."},
                    "max_tokens": {"type": "integer", "minimum": 1, "description": "Optional maximum completion tokens."},
                    "temperature": {"type": "number", "description": "Optional sampling temperature."},
                    "write": {"type": "boolean", "default": false},
                    "verify": {"type": "string", "description": "Shell command run after writing; non-zero exit reverts every file. Implies write=true."},
                    "verify_timeout": {"type": "integer", "minimum": 1, "default": 600, "description": "Seconds before the verify command is killed."}
                },
                "required": ["files", "instruction"]
            }
        },
        {
            "name": "mercury_fill",
            "description": "Infill a hole in a file. Put a line containing MERCURY:FILL (optionally \
    followed by a hint, e.g. `// MERCURY:FILL validate the input and return errors`) where code \
    should go; the worker writes the code for that line using the surrounding file as context. \
    Set write=true to apply; add verify to write and roll back automatically if it fails (verify implies write=true).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "file": {"type": "string"},
                    "hint": {"type": "string"},
                    "marker": {"type": "string", "default": "MERCURY:FILL"},
                    "context_files": {"type": "array", "items": {"type": "string"}, "description": "Read-only reference files to include."},
                    "max_tokens": {"type": "integer", "minimum": 1, "description": "Optional maximum completion tokens."},
                    "temperature": {"type": "number", "description": "Optional sampling temperature."},
                    "write": {"type": "boolean", "default": false},
                    "verify": {"type": "string", "description": "Shell command run after writing; non-zero exit reverts the file. Implies write=true."},
                    "verify_timeout": {"type": "integer", "minimum": 1, "default": 600, "description": "Seconds before the verify command is killed."}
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
                    "max_tokens": {"type": "integer", "minimum": 1, "description": "Optional maximum completion tokens."},
                    "temperature": {"type": "number", "description": "Optional sampling temperature."}
                },
                "required": ["prompt"]
            }
        },
        {
            "name": "mercury_batch",
            "description": "Run many independent edit/fill/gen jobs concurrently. Each job is an \
    object like {\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"...\"}, \
    {\"op\":\"fill\",\"file\":\"b.rs\"} or {\"op\":\"gen\",\"prompt\":\"...\"}, and may include \
    per-job context_files (or context), max_tokens, and temperature. Add verify to write and \
    roll back every written file if the check fails (verify implies write=true).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "jobs": {"type": "array", "items": {"type": "object"}},
                    "write": {"type": "boolean", "default": false},
                    "verify": {"type": "string", "description": "Shell command run once after writing; non-zero exit reverts every written file. Implies write=true."},
                    "verify_timeout": {"type": "integer", "minimum": 1, "default": 600, "description": "Seconds before the verify command is killed."}
                },
                "required": ["jobs"]
            }
        }
    ])
}

async fn call_tool(
    client: &Client,
    base: &RunOptions,
    name: &str,
    args: &Value,
) -> Result<(Value, bool)> {
    match name {
        "mercury_edit" => {
            let spec: EditRequestSpec = serde_json::from_value(args.clone())
                .context("invalid arguments for `mercury_edit`")?;
            let report = ops::dispatch_edit(client, &spec, base).await?;
            Ok((serde_json::to_value(&report)?, report.ok))
        }
        "mercury_fill" => {
            let spec: FillRequestSpec = serde_json::from_value(args.clone())
                .context("invalid arguments for `mercury_fill`")?;
            let report = ops::dispatch_fill(client, &spec, base).await?;
            Ok((serde_json::to_value(&report)?, report.ok))
        }
        "mercury_generate" => {
            let spec: GenRequestSpec = serde_json::from_value(args.clone())
                .context("invalid arguments for `mercury_generate`")?;
            let r = ops::dispatch_generate(client, &spec, base).await?;
            let ok = !r.truncated;
            Ok((serde_json::to_value(&r)?, ok))
        }
        "mercury_batch" => {
            let spec: BatchRequestSpec = serde_json::from_value(args.clone())
                .context("invalid arguments for `mercury_batch`")?;
            let report = batch::dispatch_batch(client, spec, base).await;
            let ok = report.ok;
            Ok((serde_json::to_value(&report)?, ok))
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
            let call_client = client.with_fresh_ledger();
            match call_tool(&call_client, base, name, &args).await {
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

pub async fn serve(client: Client, base: RunOptions) -> Result<()> {
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    let stdout = Arc::new(Mutex::new(tokio::io::stdout()));
    let client = Arc::new(client);
    let base = Arc::new(base);
    let sem = Arc::new(Semaphore::new(base.concurrency.max(1)));
    let mut tasks = JoinSet::new();

    while let Some(line) = lines.next_line().await? {
        while let Some(res) = tasks.try_join_next() {
            res??;
        }
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<Value>(&line) {
            Ok(msg) => {
                let is_tool_call = msg.get("method").and_then(Value::as_str) == Some("tools/call")
                    && msg.get("id").is_some();
                let client = Arc::clone(&client);
                let base = Arc::clone(&base);
                let stdout = Arc::clone(&stdout);
                let sem = Arc::clone(&sem);
                tasks.spawn(async move {
                    let _permit = if is_tool_call {
                        Some(sem.acquire_owned().await.expect("semaphore open"))
                    } else {
                        None
                    };
                    if let Some(reply) = handle(&client, &base, &msg).await {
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

    while let Some(res) = tasks.join_next().await {
        res??;
    }
    Ok(())
}

/// Defaults for tool calls made through MCP.
pub fn default_options(concurrency: usize) -> RunOptions {
    RunOptions {
        concurrency,
        verify_timeout: Duration::from_secs(DEFAULT_VERIFY_TIMEOUT_SECS),
        ..Default::default()
    }
}
