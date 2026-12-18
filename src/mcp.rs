//! Minimal Model Context Protocol server over stdio (newline-delimited
//! JSON-RPC 2.0), so agents such as Claude Code, Codex or Cursor can call
//! Mercury as native tools:
//!
//! ```text
//! claude mcp add mercury -- mercury mcp
//! ```

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex as StdMutex, Weak};
use std::time::Duration;

use anyhow::{Context, Result};
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{
    Mutex, OwnedMutexGuard, OwnedRwLockReadGuard, OwnedRwLockWriteGuard, RwLock, Semaphore,
};
use tokio::task::JoinSet;

use crate::batch;
use crate::ops::{self, FileJob, FileTask, RunOptions};
use crate::provider::Client;
use crate::tasks::{self, GenRequest};

const PROTOCOL_VERSION: &str = "2025-06-18";

/// Coordinates concurrent mutating MCP tool calls within a single `mercury mcp`
/// server process during commit:
/// - Calls with `verify` hold an exclusive workspace write lock across
///   staleness check, atomic write, verify, and rollback.
/// - Mutating calls without `verify` hold a shared workspace read lock plus
///   per-path mutexes acquired in sorted canonical path order during commit.
/// - Read-only calls (`mercury_generate`, dry-run or no-op edits/fills/batches)
///   and all remote LLM inference bypass these locks entirely.
#[derive(Default)]
struct WorkspaceLocks {
    workspace: Arc<RwLock<()>>,
    paths: StdMutex<HashMap<PathBuf, Weak<Mutex<()>>>>,
}

enum LockGuard {
    Verify(#[allow(dead_code)] OwnedRwLockWriteGuard<()>),
    Write {
        // Drop per-path guards before releasing the shared workspace guard.
        _paths: Vec<OwnedMutexGuard<()>>,
        _workspace: OwnedRwLockReadGuard<()>,
    },
}

impl WorkspaceLocks {
    async fn acquire(&self, verify: bool, paths: &[PathBuf]) -> Option<LockGuard> {
        if verify {
            let guard = Arc::clone(&self.workspace).write_owned().await;
            return Some(LockGuard::Verify(guard));
        }
        if paths.is_empty() {
            return None;
        }

        let workspace = Arc::clone(&self.workspace).read_owned().await;
        let mut canonical: Vec<PathBuf> = paths
            .iter()
            .map(|p| ops::normalize_target_path(p))
            .collect();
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

        Some(LockGuard::Write {
            _paths: guards,
            _workspace: workspace,
        })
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
    let gen_schema = json!({
        "type": "object",
        "properties": {
            "output": {"type": "string"},
            "truncated": {"type": "boolean"},
            "meta": meta_schema
        },
        "required": ["output", "truncated", "meta"]
    });
    let batch_schema = json!({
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
    });
    // Edits, fills and batches may write files; generation only reads context.
    let write_annotations = json!({
        "readOnlyHint": false,
        "destructiveHint": true,
        "idempotentHint": false,
        "openWorldHint": true
    });
    let read_annotations = json!({
        "readOnlyHint": true,
        "destructiveHint": false,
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
                "additionalProperties": false,
                "properties": {
                    "files": {"type": "array", "items": {"type": "string"}, "description": "Paths to edit (relative to the server's working directory)."},
                    "instruction": {"type": "string", "description": "Precise description of the change."},
                    "lines": {"type": "string", "description": "Optional 1-based inclusive START:END range; only that region is rewritten (cheaper and safer for big files)."},
                    "regex": {"type": "string", "description": "Optional regular expression; rewrites the lines enclosing the unique match (conflicts with lines and symbol)."},
                    "symbol": {"type": "string", "description": "Optional symbol name (function, struct, class, etc.); rewrites its declaration block (conflicts with lines and regex)."},
                    "context_files": {"type": "array", "items": {"type": "string"}, "description": "Read-only reference files to include."},
                    "max_tokens": {"type": "integer", "description": "Maximum completion tokens per file for the edit."},
                    "write": {"type": "boolean", "default": false},
                    "verify": {"type": "string", "description": "Shell command run after writing; non-zero exit reverts every file. Implies write=true."},
                    "profile": {"type": "string", "description": "Optional sampler profile name defined under [providers.NAME.profiles.PROFILE]."}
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
                "additionalProperties": false,
                "properties": {
                    "file": {"type": "string"},
                    "hint": {"type": "string"},
                    "marker": {"type": "string", "default": "MERCURY:FILL"},
                    "context_files": {"type": "array", "items": {"type": "string"}, "description": "Read-only reference files to include."},
                    "max_tokens": {"type": "integer", "description": "Maximum completion tokens for the fill."},
                    "write": {"type": "boolean", "default": false},
                    "verify": {"type": "string", "description": "Shell command run after writing; non-zero exit reverts the file. Implies write=true."},
                    "profile": {"type": "string", "description": "Optional sampler profile name defined under [providers.NAME.profiles.PROFILE]."}
                },
                "required": ["file"]
            },
            "outputSchema": run_report_schema
        },
        {
            "name": "mercury_generate",
            "description": "Generate text or code with a fast, cheap diffusion LLM worker \
    (boilerplate, fixtures, test data, docstrings, first drafts). Not for hard reasoning.",
            "annotations": read_annotations,
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "prompt": {"type": "string"},
                    "system": {"type": "string"},
                    "context_files": {"type": "array", "items": {"type": "string"}},
                    "code_only": {"type": "boolean", "default": false},
                    "max_tokens": {"type": "integer", "description": "Maximum completion tokens."},
                    "profile": {"type": "string", "description": "Optional sampler profile name defined under [providers.NAME.profiles.PROFILE]."}
                },
                "required": ["prompt"]
            },
            "outputSchema": gen_schema
        },
        {
            "name": "mercury_batch",
            "description": "Run many independent edit/fill/gen jobs concurrently. Each job is an \
    object like {\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"...\"}, \
    {\"op\":\"fill\",\"file\":\"b.rs\"} or {\"op\":\"gen\",\"prompt\":\"...\"}.",
            "annotations": write_annotations,
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "jobs": {"type": "array", "items": {"type": "object"}},
                    "write": {"type": "boolean", "default": false},
                    "verify": {"type": "string", "description": "Shell command run after writing; non-zero exit reverts every written file. Implies write=true."},
                    "profile": {"type": "string", "description": "Optional default sampler profile name for jobs in this batch (overridden by a per-job profile)."}
                },
                "required": ["jobs"]
            },
            "outputSchema": batch_schema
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
    #[serde(default)]
    regex: Option<String>,
    #[serde(default)]
    symbol: Option<String>,
    #[serde(default, alias = "context")]
    context_files: Vec<PathBuf>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    write: bool,
    #[serde(default)]
    verify: Option<String>,
    #[serde(default)]
    profile: Option<String>,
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
    #[serde(default)]
    profile: Option<String>,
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
    #[serde(default)]
    profile: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BatchArgs {
    jobs: Vec<Value>,
    #[serde(default)]
    write: bool,
    #[serde(default)]
    verify: Option<String>,
    #[serde(default)]
    profile: Option<String>,
}

/// A client scoped to `profile`, or `None` to keep the caller's client.
fn scoped_client(client: &Client, profile: Option<&str>) -> Result<Option<Client>> {
    match profile.filter(|p| !p.is_empty()) {
        Some(p) => Ok(Some(client.with_profile(p)?)),
        None => Ok(None),
    }
}

fn parse_args<T: DeserializeOwned>(tool: &str, args: &Value) -> Result<T> {
    serde_json::from_value(args.clone()).with_context(|| format!("invalid arguments for `{tool}`"))
}

async fn call_tool(
    client: &Client,
    base: &RunOptions,
    locks: &WorkspaceLocks,
    sem: &Semaphore,
    name: &str,
    args: &Value,
) -> Result<(Value, bool)> {
    match name {
        "mercury_edit" => {
            let parsed: EditArgs = parse_args(name, args)?;
            let scoped = scoped_client(client, parsed.profile.as_deref())?;
            let client = scoped.as_ref().unwrap_or(client);
            if parsed.files.is_empty() {
                anyhow::bail!("`files` must list at least one path");
            }
            let selectors = usize::from(parsed.lines.is_some())
                + usize::from(parsed.regex.is_some())
                + usize::from(parsed.symbol.is_some());
            if selectors > 1 {
                anyhow::bail!("specify at most one of `lines`, `regex`, or `symbol`");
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
                        regex: parsed.regex.clone(),
                        symbol: parsed.symbol.clone(),
                    },
                })
                .collect();
            let (opts, prepared) = {
                let _permit = sem.acquire().await.expect("semaphore open");
                let opts = RunOptions {
                    write,
                    verify: parsed.verify,
                    context: ops::read_context(&parsed.context_files).await?,
                    max_tokens: parsed.max_tokens.or(base.max_tokens),
                    ..base.clone()
                };
                let prepared = ops::prepare_jobs(client, &jobs, &opts).await;
                (opts, prepared)
            };
            let report = if write && prepared.has_changes() {
                let changed_paths = prepared.changed_paths();
                let _guard = locks.acquire(opts.verify.is_some(), &changed_paths).await;
                ops::commit_jobs(prepared, &opts, true).await
            } else {
                prepared.into_report()
            };
            Ok((serde_json::to_value(&report)?, report.ok))
        }
        "mercury_fill" => {
            let parsed: FillArgs = parse_args(name, args)?;
            let scoped = scoped_client(client, parsed.profile.as_deref())?;
            let client = scoped.as_ref().unwrap_or(client);
            let write = parsed.write || parsed.verify.is_some();
            let job = FileJob {
                path: parsed.file,
                task: FileTask::Fill {
                    marker: parsed.marker,
                    hint: parsed.hint,
                },
            };
            let (opts, prepared) = {
                let _permit = sem.acquire().await.expect("semaphore open");
                let opts = RunOptions {
                    write,
                    verify: parsed.verify,
                    context: ops::read_context(&parsed.context_files).await?,
                    max_tokens: parsed.max_tokens.or(base.max_tokens),
                    ..base.clone()
                };
                let prepared = ops::prepare_jobs(client, &[job], &opts).await;
                (opts, prepared)
            };
            let report = if write && prepared.has_changes() {
                let changed_paths = prepared.changed_paths();
                let _guard = locks.acquire(opts.verify.is_some(), &changed_paths).await;
                ops::commit_jobs(prepared, &opts, true).await
            } else {
                prepared.into_report()
            };
            Ok((serde_json::to_value(&report)?, report.ok))
        }
        "mercury_generate" => {
            let parsed: GenerateArgs = parse_args(name, args)?;
            let scoped = scoped_client(client, parsed.profile.as_deref())?;
            let client = scoped.as_ref().unwrap_or(client);
            let _permit = sem.acquire().await.expect("semaphore open");
            let req = GenRequest {
                prompt: parsed.prompt,
                system: parsed.system,
                context: ops::read_context(&parsed.context_files).await?,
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
            let scoped = scoped_client(client, parsed.profile.as_deref())?;
            let client = scoped.as_ref().unwrap_or(client);
            let write = parsed.write || parsed.verify.is_some();
            let jsonl = parsed
                .jobs
                .iter()
                .map(|j| j.to_string())
                .collect::<Vec<_>>()
                .join("\n");
            let jobs = batch::parse(&jsonl).await?;
            let opts = RunOptions {
                write,
                verify: parsed.verify,
                ..base.clone()
            };
            let prepared = {
                let _permit = sem.acquire().await.expect("semaphore open");
                batch::prepare(client, jobs, &opts).await
            };
            let report = if write && prepared.has_changes() {
                let changed_paths = prepared.changed_paths();
                let _guard = locks.acquire(opts.verify.is_some(), &changed_paths).await;
                batch::commit(prepared, &opts, true).await
            } else {
                prepared.into_report()
            };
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
    let locks = WorkspaceLocks::default();
    let sem = Semaphore::new(base.concurrency.max(1));
    handle_with_locks(client, base, &locks, &sem, msg).await
}

async fn handle_with_locks(
    client: &Client,
    base: &RunOptions,
    locks: &WorkspaceLocks,
    sem: &Semaphore,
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
            let args_res = match msg["params"].get("arguments") {
                None => Ok(json!({})),
                Some(v) if v.is_object() => Ok(v.clone()),
                Some(_) => Err(anyhow::anyhow!("`arguments` must be a JSON object")),
            };
            let call_client = client.with_fresh_ledger();
            let outcome = match args_res {
                Ok(args) => call_tool(&call_client, base, locks, sem, name, &args).await,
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
    let locks = Arc::new(WorkspaceLocks::default());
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
                let client = Arc::clone(&client);
                let base = Arc::clone(&base);
                let locks = Arc::clone(&locks);
                let stdout = Arc::clone(&stdout);
                let sem = Arc::clone(&sem);
                tasks.spawn(async move {
                    if let Some(reply) = handle_with_locks(&client, &base, &locks, &sem, &msg).await
                    {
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::config::Provider;
    use crate::provider::Ledger;

    fn test_client() -> Arc<Client> {
        let provider = Provider {
            base_url: "http://127.0.0.1:1/v1".into(),
            model: "stub".into(),
            api_key_env: None,
            diffusion: true,
            price_in_per_mtok: None,
            price_out_per_mtok: None,
            extra: BTreeMap::new(),
            profiles: BTreeMap::new(),
            timeout_secs: Some(1),
            request_usage_cost: false,
        };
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

    #[tokio::test]
    async fn workspace_locks_prunes_dropped_entries() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.txt");
        let b = dir.path().join("b.txt");
        std::fs::write(&a, "a").unwrap();
        std::fs::write(&b, "b").unwrap();

        let locks = WorkspaceLocks::default();
        {
            let _g = locks.acquire(false, std::slice::from_ref(&a)).await;
            assert_eq!(locks.paths.lock().unwrap().len(), 1);
        }
        // After dropping the first guard, acquiring a different path prunes the dead entry.
        let _g2 = locks.acquire(false, std::slice::from_ref(&b)).await;
        assert_eq!(locks.paths.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn workspace_locks_allows_disjoint_and_serializes_same_or_verify() {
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
        let guard_a = locks.acquire(false, std::slice::from_ref(&a)).await;

        // Disjoint write lock on b.txt succeeds immediately.
        let guard_b = tokio::time::timeout(
            Duration::from_millis(200),
            locks.acquire(false, std::slice::from_ref(&b)),
        )
        .await
        .expect("disjoint path should not block");

        // Same canonical path via `sub/../a.txt` must block while guard_a is held.
        assert!(tokio::time::timeout(
            Duration::from_millis(50),
            locks.acquire(false, std::slice::from_ref(&a_alias)),
        )
        .await
        .is_err());

        // Verify lock must block while write locks are held.
        assert!(
            tokio::time::timeout(Duration::from_millis(50), locks.acquire(true, &[]))
                .await
                .is_err()
        );

        drop(guard_a);
        drop(guard_b);

        // Verify lock now succeeds and blocks both writes and other verifies.
        let verify_guard =
            tokio::time::timeout(Duration::from_millis(200), locks.acquire(true, &[]))
                .await
                .expect("verify lock should succeed after writes drop");

        assert!(tokio::time::timeout(
            Duration::from_millis(50),
            locks.acquire(false, std::slice::from_ref(&a)),
        )
        .await
        .is_err());
        assert!(
            tokio::time::timeout(Duration::from_millis(50), locks.acquire(true, &[]))
                .await
                .is_err()
        );

        drop(verify_guard);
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
                let _g = l1.acquire(false, &[a1.clone(), b1.clone()]).await;
                tokio::task::yield_now().await;
            }
        });
        let t2 = tokio::spawn(async move {
            for _ in 0..20 {
                let _g = l2.acquire(false, &[b2.clone(), a2.clone()]).await;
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

    #[tokio::test]
    async fn queued_verify_calls_do_not_starve_generate() {
        let dir = tempfile::tempdir().unwrap();
        let f1 = dir.path().join("f1.txt");
        let f2 = dir.path().join("f2.txt");
        std::fs::write(&f1, "orig1\n").unwrap();
        std::fs::write(&f2, "orig2\n").unwrap();

        let (client, recorded) = crate::test_support::mock_client("updated\n");
        let client = Arc::new(client);
        let base = Arc::new(default_options(2));
        let locks = Arc::new(WorkspaceLocks::default());
        let sem = Arc::new(Semaphore::new(base.concurrency));

        // Simulate an active verify commit holding the exclusive workspace lock.
        let active_verify_guard = locks.acquire(true, &[]).await;

        // Spawn `base.concurrency` (2) verified edits; both complete inference,
        // drop their semaphore permits, and queue on `WorkspaceLocks`.
        let mut verify_tasks = Vec::new();
        for (id, file) in [(1, f1), (2, f2)] {
            let msg = json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": {
                    "name": "mercury_edit",
                    "arguments": {
                        "files": [file.to_string_lossy()],
                        "instruction": "update",
                        "verify": "exit 0"
                    }
                }
            });
            let c = Arc::clone(&client);
            let b = Arc::clone(&base);
            let l = Arc::clone(&locks);
            let s = Arc::clone(&sem);
            verify_tasks.push(tokio::spawn(async move {
                handle_with_locks(&c, &b, &l, &s, &msg).await
            }));
        }

        // Wait until both verified calls have finished LLM inference and released permits.
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let done = recorded.lock().unwrap().len();
                if done >= 2 && sem.available_permits() == base.concurrency {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("queued verify calls should release semaphore permits while waiting on locks");

        // A concurrent mercury_generate must complete immediately while both verify calls are queued.
        let gen_msg = json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "mercury_generate",
                "arguments": { "prompt": "hello" }
            }
        });
        let gen_reply = tokio::time::timeout(
            Duration::from_secs(2),
            handle_with_locks(&client, &base, &locks, &sem, &gen_msg),
        )
        .await
        .expect("mercury_generate must not be starved by queued verify calls")
        .expect("mercury_generate should return a response");
        assert_eq!(gen_reply["id"], 3);
        assert_eq!(gen_reply["result"]["isError"], false);

        // Release the active verify lock so queued edits finish cleanly.
        drop(active_verify_guard);
        for t in verify_tasks {
            let reply = tokio::time::timeout(Duration::from_secs(5), t)
                .await
                .expect("queued verify edit should complete after lock release")
                .unwrap()
                .unwrap();
            assert_eq!(reply["result"]["isError"], false);
        }
    }
}
