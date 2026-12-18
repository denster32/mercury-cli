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

use anyhow::{Context, Result};
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{Mutex, Semaphore};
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
    roll back all files automatically if it fails (implies write=true).",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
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
                "additionalProperties": false,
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
                "additionalProperties": false,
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
                "additionalProperties": false,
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

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct EditArgs {
    files: Vec<PathBuf>,
    instruction: String,
    #[serde(default)]
    lines: Option<String>,
    #[serde(default, alias = "context")]
    context_files: Vec<PathBuf>,
    #[serde(default)]
    write: bool,
    #[serde(default)]
    verify: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FillArgs {
    file: PathBuf,
    #[serde(default)]
    hint: Option<String>,
    #[serde(default)]
    marker: Option<String>,
    #[serde(default, alias = "context")]
    context_files: Vec<PathBuf>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    write: bool,
    #[serde(default)]
    verify: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GenerateArgs {
    prompt: String,
    #[serde(default)]
    system: Option<String>,
    #[serde(default, alias = "context")]
    context_files: Vec<PathBuf>,
    #[serde(default, alias = "code")]
    code_only: bool,
    #[serde(default)]
    max_tokens: Option<u32>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BatchArgs {
    jobs: Vec<Value>,
    #[serde(default)]
    write: bool,
    #[serde(default)]
    verify: Option<String>,
}

fn parse_args<T: DeserializeOwned>(tool: &str, args: &Value) -> Result<T> {
    serde_json::from_value(args.clone()).with_context(|| format!("invalid arguments for `{tool}`"))
}

async fn call_tool(
    client: &Client,
    base: &RunOptions,
    name: &str,
    args: &Value,
) -> Result<(Value, bool)> {
    match name {
        "mercury_edit" => {
            let parsed: EditArgs = parse_args(name, args)?;
            if parsed.files.is_empty() {
                anyhow::bail!("`files` must list at least one path");
            }
            let write = parsed.write || parsed.verify.is_some();
            let jobs: Vec<FileJob> = parsed
                .files
                .into_iter()
                .map(|path| FileJob {
                    path,
                    task: FileTask::Edit {
                        instruction: parsed.instruction.clone(),
                        lines: parsed.lines.clone(),
                    },
                })
                .collect();
            let opts = RunOptions {
                write,
                verify: parsed.verify,
                context: ops::read_context(&parsed.context_files)?,
                ..base.clone()
            };
            let report = ops::run_jobs(client, &jobs, &opts).await;
            Ok((serde_json::to_value(&report)?, report.ok))
        }
        "mercury_fill" => {
            let parsed: FillArgs = parse_args(name, args)?;
            let write = parsed.write || parsed.verify.is_some();
            let job = FileJob {
                path: parsed.file,
                task: FileTask::Fill {
                    marker: parsed.marker,
                    hint: parsed.hint,
                },
            };
            let opts = RunOptions {
                write,
                verify: parsed.verify,
                context: ops::read_context(&parsed.context_files)?,
                max_tokens: parsed.max_tokens.or(base.max_tokens),
                ..base.clone()
            };
            let report = ops::run_jobs(client, &[job], &opts).await;
            Ok((serde_json::to_value(&report)?, report.ok))
        }
        "mercury_generate" => {
            let parsed: GenerateArgs = parse_args(name, args)?;
            let req = GenRequest {
                prompt: parsed.prompt,
                system: parsed.system,
                context: ops::read_context(&parsed.context_files)?,
                code_only: parsed.code_only,
                max_tokens: parsed.max_tokens.or(base.max_tokens),
                temperature: base.temperature,
            };
            let r = tasks::generate(client, &req).await?;
            let ok = !r.truncated;
            Ok((serde_json::to_value(&r)?, ok))
        }
        "mercury_batch" => {
            let parsed: BatchArgs = parse_args(name, args)?;
            let write = parsed.write || parsed.verify.is_some();
            let jsonl = parsed
                .jobs
                .iter()
                .map(|j| j.to_string())
                .collect::<Vec<_>>()
                .join("\n");
            let jobs = batch::parse(&jsonl)?;
            let opts = RunOptions {
                write,
                verify: parsed.verify,
                ..base.clone()
            };
            let report = batch::run_with_report(client, jobs, &opts).await;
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
            let args_res = match msg["params"].get("arguments") {
                None => Ok(json!({})),
                Some(v) if v.is_object() => Ok(v.clone()),
                Some(_) => Err(anyhow::anyhow!("`arguments` must be a JSON object")),
            };
            let call_client = client.with_fresh_ledger();
            let outcome = match args_res {
                Ok(args) => call_tool(&call_client, base, name, &args).await,
                Err(e) => Err(e),
            };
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
        verify_timeout: Duration::from_secs(600),
        ..Default::default()
    }
}
