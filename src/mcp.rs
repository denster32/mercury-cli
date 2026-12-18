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
    mpsc, Mutex, OwnedMutexGuard, OwnedRwLockReadGuard, OwnedRwLockWriteGuard, RwLock, Semaphore,
};
use tokio::task::JoinSet;

use crate::batch;
use crate::ops::{self, CancelHandle, CancelSignal, FileJob, FileTask, ProgressSink, RunOptions};
use crate::provider::Client;
use crate::tasks::{self, GenRequest};

const PROTOCOL_VERSION: &str = "2025-06-18";

#[cfg(test)]
type PathNormalizer = Arc<dyn Fn(&std::path::Path) -> PathBuf + Send + Sync>;

/// Coordinates concurrent mutating MCP tool calls within a single `mercury mcp`
/// server process:
/// - Calls with `verify` hold an exclusive workspace write lock across read,
///   model call, write, verify, and rollback.
/// - Mutating calls without `verify` hold a shared workspace read lock plus
///   per-path mutexes acquired in sorted canonical path order.
/// - Read-only calls (`mercury_generate`, dry-run edits/fills/batches) bypass
///   these locks entirely.
#[derive(Default)]
struct WorkspaceLocks {
    workspace: Arc<RwLock<()>>,
    paths: StdMutex<HashMap<PathBuf, Weak<Mutex<()>>>>,
    #[cfg(test)]
    normalizer: Option<PathNormalizer>,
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

    async fn acquire(
        &self,
        verify: bool,
        paths: &[PathBuf],
    ) -> (Option<LockGuard>, Option<Vec<PathBuf>>) {
        if verify {
            let guard = Arc::clone(&self.workspace).write_owned().await;
            return (Some(LockGuard::Verify(guard)), None);
        }
        if paths.is_empty() {
            return (None, None);
        }

        // Offload blocking canonicalization before acquiring the workspace read lock so
        // Tokio workers and waiting verify locks are never stalled by filesystem syscalls.
        let normalized = self.normalize_paths(paths.to_vec()).await;
        let mut canonical = normalized.clone();
        canonical.sort();
        canonical.dedup();

        let workspace = Arc::clone(&self.workspace).read_owned().await;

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

        (
            Some(LockGuard::Write {
                _paths: guards,
                _workspace: workspace,
            }),
            Some(normalized),
        )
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
                    "context_files": {"type": "array", "items": {"type": "string"}, "description": "Read-only reference files, directories, or glob patterns to include."},
                    "max_tokens": {"type": "integer", "description": "Maximum completion tokens per file for the edit."},
                    "write": {"type": "boolean", "default": false},
                    "verify": {"type": "string", "description": "Shell command run after writing; non-zero exit reverts every file. Implies write=true."},
                    "profile": {"type": "string", "description": "Optional sampler profile name defined under [providers.NAME.profiles.PROFILE]."},
                    "skip_safety_guards": {"type": "boolean", "default": false, "description": "Bypass post-merge edit safety guards (placeholder markers, severe truncation, dropped imports) for intentional large deletions."}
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
                    "context_files": {"type": "array", "items": {"type": "string"}, "description": "Read-only reference files, directories, or glob patterns to include."},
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
                    "context_files": {"type": "array", "items": {"type": "string"}, "description": "Read-only reference files, directories, or glob patterns to include."},
                    "code_only": {"type": "boolean", "default": false},
                    "schema": {"type": "object", "description": "Optional JSON Schema object for structured JSON output (conflicts with code_only)."},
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
    #[serde(default)]
    skip_safety_guards: bool,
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
    schema: Option<serde_json::Map<String, Value>>,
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

fn parse_args<T: DeserializeOwned>(tool: &str, args: &Value) -> Result<T> {
    serde_json::from_value(args.clone()).with_context(|| format!("invalid arguments for `{tool}`"))
}

type ActiveMap = Arc<StdMutex<HashMap<String, (u64, CancelHandle)>>>;

fn request_id_key(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(format!("s:{s}")),
        Value::Number(n) => Some(format!("n:{n}")),
        _ => None,
    }
}

fn extract_progress_token(params: &Value) -> Option<Value> {
    params
        .get("_meta")
        .and_then(|meta| meta.get("progressToken"))
        .filter(|tok| tok.is_string() || tok.is_number())
        .cloned()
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
    locks: &WorkspaceLocks,
    name: &str,
    args: &Value,
    ctx: &CallContext,
) -> Result<Option<(Value, bool)>> {
    if ctx.is_cancelled() {
        return Ok(None);
    }
    match name {
        "mercury_edit" => {
            let parsed: EditArgs = parse_args(name, args)?;
            let client = client.with_optional_profile(parsed.profile.as_deref())?;
            if parsed.files.is_empty() {
                anyhow::bail!("`files` must list at least one path");
            }
            tasks::validate_edit_selectors(
                parsed.lines.as_deref(),
                parsed.regex.as_deref(),
                parsed.symbol.as_deref(),
            )?;
            let write = parsed.write || parsed.verify.is_some();
            let (_guard, normalized_paths) = if write {
                tokio::select! {
                    biased;
                    _ = ops::wait_cancelled(ctx.cancel.as_ref()) => return Ok(None),
                    g = locks.acquire(parsed.verify.is_some(), &parsed.files) => g,
                }
            } else {
                (None, None)
            };
            let jobs: Vec<FileJob> = parsed
                .files
                .iter()
                .cloned()
                .map(|path| FileJob {
                    path,
                    task: FileTask::Edit {
                        instruction: parsed.instruction.clone(),
                        lines: parsed.lines.clone(),
                        regex: parsed.regex.clone(),
                        symbol: parsed.symbol.clone(),
                        skip_safety_guards: parsed.skip_safety_guards,
                    },
                })
                .collect();
            let opts = RunOptions {
                write,
                verify: parsed.verify,
                context: ops::read_context(&parsed.context_files).await?,
                max_tokens: parsed.max_tokens.or(base.max_tokens),
                progress: ctx.progress_sink(),
                cancel: ctx.cancel.clone(),
                ..base.clone()
            };
            let report =
                ops::run_jobs_with_normalized(&client, &jobs, &opts, normalized_paths.as_deref())
                    .await;
            if ctx.is_cancelled() {
                return Ok(None);
            }
            Ok(Some((serde_json::to_value(&report)?, report.ok)))
        }
        "mercury_fill" => {
            let parsed: FillArgs = parse_args(name, args)?;
            let client = client.with_optional_profile(parsed.profile.as_deref())?;
            let write = parsed.write || parsed.verify.is_some();
            let (_guard, normalized_paths) = if write {
                tokio::select! {
                    biased;
                    _ = ops::wait_cancelled(ctx.cancel.as_ref()) => return Ok(None),
                    g = locks.acquire(parsed.verify.is_some(), std::slice::from_ref(&parsed.file)) => g,
                }
            } else {
                (None, None)
            };
            let job = FileJob {
                path: parsed.file.clone(),
                task: FileTask::Fill {
                    marker: parsed.marker,
                    hint: parsed.hint,
                },
            };
            let opts = RunOptions {
                write,
                verify: parsed.verify,
                context: ops::read_context(&parsed.context_files).await?,
                max_tokens: parsed.max_tokens.or(base.max_tokens),
                progress: ctx.progress_sink(),
                cancel: ctx.cancel.clone(),
                ..base.clone()
            };
            let report =
                ops::run_jobs_with_normalized(&client, &[job], &opts, normalized_paths.as_deref())
                    .await;
            if ctx.is_cancelled() {
                return Ok(None);
            }
            Ok(Some((serde_json::to_value(&report)?, report.ok)))
        }
        "mercury_generate" => {
            let parsed: GenerateArgs = parse_args(name, args)?;
            if parsed.code_only && parsed.schema.is_some() {
                anyhow::bail!("`schema` cannot be combined with `code_only`");
            }
            let client = client.with_optional_profile(parsed.profile.as_deref())?;
            let req = GenRequest {
                prompt: parsed.prompt,
                system: parsed.system,
                context: ops::read_context(&parsed.context_files).await?,
                code_only: parsed.code_only,
                schema: parsed.schema.map(Value::Object),
                max_tokens: parsed.max_tokens.or(base.max_tokens),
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
                    res = tasks::generate_stream(&client, &req, &mut sink) => res?,
                };
                if req.schema.is_some() {
                    // Same contract as `tasks::generate`: structured output must be complete, valid JSON.
                    if r.truncated {
                        anyhow::bail!(
                            "model output was cut off (finish_reason=length); refusing truncated JSON"
                        );
                    }
                    r.output = tasks::extract_json(&r.output)?;
                } else if req.code_only {
                    r.output = tasks::extract_code(&r.output);
                } else {
                    r.output = r.output.trim().to_string();
                }
                r
            } else {
                tokio::select! {
                    biased;
                    _ = ops::wait_cancelled(ctx.cancel.as_ref()) => return Ok(None),
                    res = tasks::generate(&client, &req) => res?,
                }
            };
            if ctx.is_cancelled() {
                return Ok(None);
            }
            let ok = !r.truncated;
            Ok(Some((serde_json::to_value(&r)?, ok)))
        }
        "mercury_batch" => {
            let parsed: BatchArgs = parse_args(name, args)?;
            let client = client.with_optional_profile(parsed.profile.as_deref())?;
            let write = parsed.write || parsed.verify.is_some();
            let jsonl = parsed
                .jobs
                .iter()
                .map(|j| j.to_string())
                .collect::<Vec<_>>()
                .join("\n");
            let jobs = batch::parse(&jsonl).await?;
            let (_guard, normalized_paths) = if write {
                let target_paths: Vec<PathBuf> = jobs
                    .iter()
                    .filter_map(|j| match j {
                        batch::Job::File { job, .. } => Some(job.path.clone()),
                        batch::Job::Gen { .. } => None,
                    })
                    .collect();
                tokio::select! {
                    biased;
                    _ = ops::wait_cancelled(ctx.cancel.as_ref()) => return Ok(None),
                    g = locks.acquire(parsed.verify.is_some(), &target_paths) => g,
                }
            } else {
                (None, None)
            };
            let opts = RunOptions {
                write,
                verify: parsed.verify,
                progress: ctx.progress_sink(),
                cancel: ctx.cancel.clone(),
                ..base.clone()
            };
            let report = batch::run_with_report_and_normalized(
                &client,
                jobs,
                &opts,
                normalized_paths.as_deref(),
            )
            .await;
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
    let locks = WorkspaceLocks::default();
    handle_with_ctx(client, base, &locks, msg, CallContext::default()).await
}

async fn handle_with_ctx(
    client: &Client,
    base: &RunOptions,
    locks: &WorkspaceLocks,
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
            let args_res = match msg["params"].get("arguments") {
                None => Ok(json!({})),
                Some(v) if v.is_object() => Ok(v.clone()),
                Some(_) => Err(anyhow::anyhow!("`arguments` must be a JSON object")),
            };
            let call_client = client.with_fresh_ledger();
            let outcome = match args_res {
                Ok(args) => call_tool(&call_client, base, locks, name, &args, &ctx).await,
                Err(e) => Err(e),
            };
            match outcome {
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
    let locks = Arc::new(WorkspaceLocks::default());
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
                let progress_token = is_tool_call
                    .then(|| msg.get("params").and_then(extract_progress_token))
                    .flatten();
                let (client, base, locks, out_tx, sem) = (
                    Arc::clone(&client),
                    Arc::clone(&base),
                    Arc::clone(&locks),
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
                    if let Some(reply) = handle_with_ctx(&client, &base, &locks, &msg, ctx).await {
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
        let edit_task = tokio::spawn(async move {
            handle_with_ctx(&c, &b, &l, &edit_msg, CallContext::default()).await
        });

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
            handle_with_ctx(&client, &base, &locks, &ping_msg, CallContext::default()),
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
            "object"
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
        assert_eq!(conflict["result"]["isError"], true);
        assert!(conflict["result"]["content"][0]["text"]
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
        assert_eq!(bad_type["result"]["isError"], true);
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
        let _guard = locks.acquire(false, std::slice::from_ref(&file)).await;

        let reply = tokio::time::timeout(
            Duration::from_millis(200),
            handle_with_ctx(
                &client,
                &base,
                &locks,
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
                CallContext::default(),
            ),
        )
        .await
        .expect("conflicting selectors must fail fast before acquiring locks")
        .unwrap();

        assert_eq!(reply["result"]["isError"], true);
        let text = reply["result"]["content"][0]["text"].as_str().unwrap_or("");
        assert!(
            text.contains("specify at most one of `lines`, `regex`, or `symbol`"),
            "got: {text}"
        );
    }
}
