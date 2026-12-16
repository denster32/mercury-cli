//! Minimal Model Context Protocol server over stdio (newline-delimited
//! JSON-RPC 2.0), so agents such as Claude Code, Codex or Cursor can call
//! Mercury as native tools:
//!
//! ```text
//! claude mcp add mercury -- mercury mcp
//! ```

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use anyhow::Result;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{
    mpsc, Mutex as AsyncMutex, OwnedMutexGuard, OwnedRwLockReadGuard, OwnedRwLockWriteGuard,
    RwLock, Semaphore,
};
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

/// Lexically normalize `path` relative to `cwd` so equivalent spellings
/// (`./a.txt`, `sub/../a.txt`, `a.txt`) map to the same lock key without
/// requiring the file to exist on disk.
fn normalize_path(cwd: &Path, path: &Path) -> PathBuf {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd.join(path)
    };
    let mut out = PathBuf::new();
    for comp in joined.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                } else if !matches!(
                    out.components().next_back(),
                    Some(Component::RootDir | Component::Prefix(_))
                ) {
                    out.push(comp.as_os_str());
                }
            }
            Component::Normal(c) => out.push(c),
        }
    }
    out
}

/// Coordinates concurrent mutating tool calls within one MCP server session:
/// - Non-verify mutating calls take a shared read guard on `verify` and then
///   lock their target paths in sorted normalized order.
/// - Verified mutating calls take an exclusive write guard on `verify` so
///   `run_verify` and rollback never race with concurrent disk mutations.
struct WorkspaceLocks {
    cwd: PathBuf,
    verify: Arc<RwLock<()>>,
    files: StdMutex<HashMap<PathBuf, Arc<AsyncMutex<()>>>>,
}

enum WriteGuard {
    None,
    Shared {
        // Released before `_verify` (Rust drops fields in declaration order).
        _files: Vec<OwnedMutexGuard<()>>,
        _verify: OwnedRwLockReadGuard<()>,
    },
    Exclusive {
        _verify: OwnedRwLockWriteGuard<()>,
    },
}

impl WorkspaceLocks {
    fn new(cwd: PathBuf) -> Self {
        Self {
            cwd,
            verify: Arc::new(RwLock::new(())),
            files: StdMutex::new(HashMap::new()),
        }
    }

    async fn acquire(&self, paths: &[PathBuf], exclusive_verify: bool) -> WriteGuard {
        if exclusive_verify {
            let guard = Arc::clone(&self.verify).write_owned().await;
            return WriteGuard::Exclusive { _verify: guard };
        }
        let verify_guard = Arc::clone(&self.verify).read_owned().await;
        let mut normalized: Vec<PathBuf> =
            paths.iter().map(|p| normalize_path(&self.cwd, p)).collect();
        normalized.sort();
        normalized.dedup();

        let mutexes: Vec<Arc<AsyncMutex<()>>> = {
            let mut map = self.files.lock().expect("workspace lock map poisoned");
            normalized
                .into_iter()
                .map(|p| {
                    Arc::clone(
                        map.entry(p)
                            .or_insert_with(|| Arc::new(AsyncMutex::new(()))),
                    )
                })
                .collect()
        };

        let mut file_guards = Vec::with_capacity(mutexes.len());
        for m in mutexes {
            file_guards.push(m.lock_owned().await);
        }

        WriteGuard::Shared {
            _files: file_guards,
            _verify: verify_guard,
        }
    }
}

async fn call_tool(
    client: &Client,
    base: &RunOptions,
    locks: &WorkspaceLocks,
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
            let _guard = if write {
                locks.acquire(&files, verify.is_some()).await
            } else {
                WriteGuard::None
            };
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
            let path = PathBuf::from(file);
            let _guard = if write {
                locks
                    .acquire(std::slice::from_ref(&path), verify.is_some())
                    .await
            } else {
                WriteGuard::None
            };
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
            let _permit = match &base.permits {
                Some(sem) => Some(
                    sem.acquire()
                        .await
                        .expect("shared concurrency semaphore closed"),
                ),
                None => None,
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
                let paths: Vec<PathBuf> = parsed
                    .iter()
                    .filter_map(|j| match j {
                        batch::Job::File { job, .. } => Some(job.path.clone()),
                        batch::Job::Gen { .. } => None,
                    })
                    .collect();
                if paths.is_empty() {
                    WriteGuard::None
                } else {
                    locks.acquire(&paths, verify.is_some()).await
                }
            } else {
                WriteGuard::None
            };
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

async fn handle_tool_call(
    client: &Client,
    base: &RunOptions,
    locks: &WorkspaceLocks,
    id: Value,
    msg: &Value,
) -> Value {
    let name = msg["params"]["name"].as_str().unwrap_or("");
    let args = msg["params"].get("arguments").cloned().unwrap_or(json!({}));
    let call_client = client.with_fresh_ledger();
    match call_tool(&call_client, base, locks, name, &args).await {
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

pub async fn handle(client: &Client, base: &RunOptions, msg: &Value) -> Option<Value> {
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
    // Notifications (no id) get no response.
    let id = msg.get("id").cloned()?;
    Some(match method {
        "tools/call" => {
            let locks = WorkspaceLocks::new(std::env::current_dir().unwrap_or_default());
            handle_tool_call(client, base, &locks, id, msg).await
        }
        other => handle_control(other, id, msg),
    })
}

pub async fn serve(client: Client, mut base: RunOptions) -> Result<()> {
    let concurrency = base.concurrency.max(1);
    base.permits
        .get_or_insert_with(|| Arc::new(Semaphore::new(concurrency)));

    let locks = Arc::new(WorkspaceLocks::new(
        std::env::current_dir().unwrap_or_default(),
    ));
    let (tx, mut rx) = mpsc::channel::<Value>(64.max(concurrency.saturating_mul(4)));

    let writer = tokio::spawn(async move {
        let mut stdout = tokio::io::stdout();
        while let Some(reply) = rx.recv().await {
            stdout.write_all(reply.to_string().as_bytes()).await?;
            stdout.write_all(b"\n").await?;
            stdout.flush().await?;
        }
        Ok::<(), std::io::Error>(())
    });

    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    let mut tasks = JoinSet::new();

    while let Some(line) = lines.next_line().await? {
        while let Some(res) = tasks.try_join_next() {
            res.map_err(|e| anyhow::anyhow!("mcp tool task failed: {e}"))?;
        }
        if line.trim().is_empty() {
            continue;
        }
        let msg = match serde_json::from_str::<Value>(&line) {
            Ok(msg) => msg,
            Err(e) => {
                let reply = error(Value::Null, -32700, format!("parse error: {e}"));
                if tx.send(reply).await.is_err() {
                    break;
                }
                continue;
            }
        };
        // Notifications (no id) get no response.
        let Some(id) = msg.get("id").cloned() else {
            continue;
        };
        let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
        if method == "tools/call" {
            let client = client.clone();
            let base = base.clone();
            let locks = Arc::clone(&locks);
            let tx = tx.clone();
            tasks.spawn(async move {
                let reply = handle_tool_call(&client, &base, &locks, id, &msg).await;
                let _ = tx.send(reply).await;
            });
        } else {
            let reply = handle_control(method, id, &msg);
            if tx.send(reply).await.is_err() {
                break;
            }
        }
    }

    while let Some(res) = tasks.join_next().await {
        res.map_err(|e| anyhow::anyhow!("mcp tool task failed: {e}"))?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_path_handles_curdir_and_parent() {
        let cwd = Path::new("/workspace/proj");
        assert_eq!(
            normalize_path(cwd, Path::new("a.txt")),
            normalize_path(cwd, Path::new("./a.txt"))
        );
        assert_eq!(
            normalize_path(cwd, Path::new("a.txt")),
            normalize_path(cwd, Path::new("sub/../a.txt"))
        );
        assert_eq!(
            normalize_path(cwd, Path::new("a.txt")),
            normalize_path(cwd, Path::new("/workspace/proj/a.txt"))
        );
    }

    #[tokio::test]
    async fn workspace_locks_allow_disjoint_and_serialize_same_file() {
        let locks = Arc::new(WorkspaceLocks::new(PathBuf::from("/workspace")));
        let g1 = locks.acquire(&[PathBuf::from("a.txt")], false).await;
        // Disjoint file acquires immediately without blocking.
        let g2 = tokio::time::timeout(
            Duration::from_millis(200),
            locks.acquire(&[PathBuf::from("b.txt")], false),
        )
        .await
        .expect("disjoint file should not block");

        // Equivalent path spelling `./a.txt` must block until g1 is released.
        let locks_clone = Arc::clone(&locks);
        let waiter = tokio::spawn(async move {
            locks_clone
                .acquire(&[PathBuf::from("./a.txt")], false)
                .await
        });
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert!(!waiter.is_finished(), "same file lock must wait");
        drop(g1);
        let g3 = tokio::time::timeout(Duration::from_millis(200), waiter)
            .await
            .expect("same file lock should acquire after release")
            .unwrap();
        drop(g2);
        drop(g3);
    }

    #[tokio::test]
    async fn workspace_verify_lock_is_exclusive() {
        let locks = Arc::new(WorkspaceLocks::new(PathBuf::from("/workspace")));
        let g_shared = locks.acquire(&[PathBuf::from("a.txt")], false).await;

        let locks_verify = Arc::clone(&locks);
        let verify_waiter =
            tokio::spawn(
                async move { locks_verify.acquire(&[PathBuf::from("b.txt")], true).await },
            );
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert!(
            !verify_waiter.is_finished(),
            "exclusive verify lock must wait for shared write"
        );

        drop(g_shared);
        let g_verify = tokio::time::timeout(Duration::from_millis(200), verify_waiter)
            .await
            .expect("verify lock should acquire after shared write finishes")
            .unwrap();

        let locks_after = Arc::clone(&locks);
        let after_waiter =
            tokio::spawn(
                async move { locks_after.acquire(&[PathBuf::from("c.txt")], false).await },
            );
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert!(
            !after_waiter.is_finished(),
            "shared write must wait while exclusive verify lock is held"
        );
        drop(g_verify);
        let _g_after = tokio::time::timeout(Duration::from_millis(200), after_waiter)
            .await
            .expect("shared write should proceed after verify lock drops")
            .unwrap();
    }
}
