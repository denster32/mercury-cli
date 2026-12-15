//! File-level operations shared by the CLI, `batch` and the MCP server:
//! run edit/fill jobs concurrently, optionally write them, optionally verify
//! with a shell command, and roll every write back if verification fails.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tokio::process::Command;

use crate::pool::{format_join_error, WorkerPool};
use crate::provider::{Client, Usage};
use crate::tasks::{self, EditRequest, FillRequest, LineRange, Meta};

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "op", rename_all = "lowercase")]
pub enum FileTask {
    Edit {
        instruction: String,
        #[serde(default)]
        lines: Option<String>,
    },
    Fill {
        #[serde(default)]
        marker: Option<String>,
        #[serde(default)]
        hint: Option<String>,
    },
}

#[derive(Debug, Clone)]
pub struct FileJob {
    pub path: PathBuf,
    pub task: FileTask,
}

#[derive(Debug, Clone, Default)]
pub struct RunOptions {
    pub write: bool,
    pub verify: Option<String>,
    pub verify_timeout: Duration,
    pub concurrency: usize,
    pub context: Vec<(String, String)>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
}

/// Lightweight, `Arc`-backed options shared across spawned worker tasks so
/// `--context` files are not cloned per job.
#[derive(Debug, Clone)]
pub(crate) struct SharedRunOptions {
    pub context: Arc<[(String, String)]>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
}

impl From<&RunOptions> for SharedRunOptions {
    fn from(opts: &RunOptions) -> Self {
        Self {
            context: Arc::from(opts.context.as_slice()),
            temperature: opts.temperature,
            max_tokens: opts.max_tokens,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct FileReport {
    pub path: String,
    pub ok: bool,
    pub changed: bool,
    pub written: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub reverted: bool,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub diff: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub meta: Option<Meta>,
    #[serde(skip)]
    pub new_content: Option<String>,
    #[serde(skip)]
    original: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct VerifyReport {
    pub command: String,
    pub passed: bool,
    pub exit_code: Option<i32>,
    pub duration_ms: u64,
    /// Last lines of combined stdout/stderr.
    pub output_tail: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct RunReport {
    pub ok: bool,
    pub files: Vec<FileReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verify: Option<VerifyReport>,
    pub usage: Usage,
    pub wall_ms: u64,
}

impl RunReport {
    pub fn any_changed(&self) -> bool {
        self.files.iter().any(|f| f.changed)
    }
}

fn failed(path: &Path, err: impl std::fmt::Display) -> FileReport {
    FileReport {
        path: path.display().to_string(),
        ok: false,
        changed: false,
        written: false,
        reverted: false,
        diff: String::new(),
        error: Some(err.to_string()),
        meta: None,
        new_content: None,
        original: None,
    }
}

async fn run_one(client: &Client, job: &FileJob, opts: &SharedRunOptions) -> FileReport {
    let original = match tokio::fs::read_to_string(&job.path).await {
        Ok(s) => s,
        Err(e) => return failed(&job.path, format!("{}: {e}", job.path.display())),
    };
    let result = match &job.task {
        FileTask::Edit { instruction, lines } => {
            let range = match lines.as_deref().map(str::parse::<LineRange>).transpose() {
                Ok(r) => r,
                Err(e) => return failed(&job.path, format!("bad line range: {e}")),
            };
            tasks::edit(
                client,
                &EditRequest {
                    path: &job.path,
                    original: &original,
                    instruction,
                    range,
                    context: &opts.context,
                    temperature: opts.temperature,
                },
            )
            .await
            .map(|o| (o.new_content, o.meta))
        }
        FileTask::Fill { marker, hint } => tasks::fill(
            client,
            &FillRequest {
                path: &job.path,
                original: &original,
                marker: marker.as_deref().unwrap_or(tasks::DEFAULT_FILL_MARKER),
                hint: hint.as_deref(),
                temperature: opts.temperature,
                max_tokens: opts.max_tokens,
            },
        )
        .await
        .map(|o| (o.new_content, o.meta)),
    };
    match result {
        Err(e) => failed(&job.path, format!("{e:#}")),
        Ok((new_content, meta)) => {
            let display = job.path.display().to_string();
            let changed = new_content != original;
            FileReport {
                diff: if changed {
                    tasks::unified_diff(&display, &original, &new_content)
                } else {
                    String::new()
                },
                path: display,
                ok: true,
                changed,
                written: false,
                reverted: false,
                error: None,
                meta: Some(meta),
                new_content: Some(new_content),
                original: Some(original),
            }
        }
    }
}

/// Run a single file job and optionally write its change atomically. Used by
/// `batch` so each file job runs directly inside the shared batch worker pool.
pub(crate) async fn run_file_job(
    client: &Client,
    job: &FileJob,
    opts: &SharedRunOptions,
    write: bool,
) -> FileReport {
    let mut report = run_one(client, job, opts).await;
    if write && report.ok && report.changed {
        let content = report.new_content.as_deref().unwrap_or_default();
        match write_atomic(Path::new(&report.path), content).await {
            Ok(()) => report.written = true,
            Err(e) => {
                report.ok = false;
                report.error = Some(format!("{e:#}"));
            }
        }
    }
    report
}

fn report_from_join_result(
    path: &Path,
    result: std::result::Result<FileReport, tokio::task::JoinError>,
) -> FileReport {
    match result {
        Ok(report) => report,
        Err(err) => failed(path, format_join_error(&err)),
    }
}

/// Write atomically: temp file in the same directory, then rename.
async fn write_atomic(path: &Path, content: &str) -> Result<()> {
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty());
    let name = path
        .file_name()
        .context("path has no file name")?
        .to_string_lossy();
    let tmp = dir
        .map(Path::to_path_buf)
        .unwrap_or_default()
        .join(format!(".{name}.mercury-tmp"));
    tokio::fs::write(&tmp, content).await?;
    if let Ok(meta) = tokio::fs::metadata(path).await {
        let _ = tokio::fs::set_permissions(&tmp, meta.permissions()).await;
    }
    tokio::fs::rename(&tmp, path)
        .await
        .with_context(|| format!("writing {}", path.display()))
}

pub async fn run_verify(command: &str, timeout: Duration) -> VerifyReport {
    let started = Instant::now();
    let mut cmd = if cfg!(windows) {
        let mut c = Command::new("cmd");
        c.arg("/C").arg(command);
        c
    } else {
        let mut c = Command::new("sh");
        c.arg("-c").arg(command);
        c
    };
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let out = match cmd.spawn() {
        Err(e) => {
            return VerifyReport {
                command: command.into(),
                passed: false,
                exit_code: None,
                duration_ms: 0,
                output_tail: format!("failed to start: {e}"),
            }
        }
        Ok(child) => tokio::time::timeout(timeout, child.wait_with_output()).await,
    };
    let duration_ms = started.elapsed().as_millis() as u64;
    match out {
        Err(_) => VerifyReport {
            command: command.into(),
            passed: false,
            exit_code: None,
            duration_ms,
            output_tail: format!("timed out after {}s", timeout.as_secs()),
        },
        Ok(Err(e)) => VerifyReport {
            command: command.into(),
            passed: false,
            exit_code: None,
            duration_ms,
            output_tail: e.to_string(),
        },
        Ok(Ok(o)) => {
            let mut all = String::from_utf8_lossy(&o.stdout).to_string();
            all.push_str(&String::from_utf8_lossy(&o.stderr));
            let lines: Vec<&str> = all.lines().collect();
            let tail = lines[lines.len().saturating_sub(40)..].join("\n");
            VerifyReport {
                command: command.into(),
                passed: o.status.success(),
                exit_code: o.status.code(),
                duration_ms,
                output_tail: tail,
            }
        }
    }
}

/// Run every job concurrently, then (if asked) write all changes, verify once,
/// and roll every write back on verification failure.
pub async fn run_jobs(client: &Client, jobs: &[FileJob], opts: &RunOptions) -> RunReport {
    let started = Instant::now();
    let shared_opts = SharedRunOptions::from(opts);
    let mut slots: Vec<Option<FileReport>> = vec![None; jobs.len()];
    let mut pool = WorkerPool::new(jobs.iter().cloned(), opts.concurrency, {
        let client = client.clone();
        let shared_opts = shared_opts.clone();
        move |_idx, job| {
            let client = client.clone();
            let shared_opts = shared_opts.clone();
            async move { run_one(&client, &job, &shared_opts).await }
        }
    });
    while let Some((idx, result)) = pool.next().await {
        slots[idx] = Some(report_from_join_result(&jobs[idx].path, result));
    }
    let mut files: Vec<FileReport> = slots
        .into_iter()
        .enumerate()
        .map(|(idx, slot)| {
            slot.unwrap_or_else(|| failed(&jobs[idx].path, "worker task did not produce a report"))
        })
        .collect();

    let mut usage = Usage::default();
    for f in &files {
        if let Some(m) = &f.meta {
            usage.add(&m.usage);
        }
    }

    let mut verify = None;
    if opts.write {
        for f in files.iter_mut().filter(|f| f.ok && f.changed) {
            let content = f.new_content.as_deref().unwrap_or_default();
            match write_atomic(Path::new(&f.path), content).await {
                Ok(()) => f.written = true,
                Err(e) => {
                    f.ok = false;
                    f.error = Some(format!("{e:#}"));
                }
            }
        }
        if let Some(cmd) = &opts.verify {
            if files.iter().any(|f| f.written) {
                let report = run_verify(cmd, opts.verify_timeout).await;
                if !report.passed {
                    for f in files.iter_mut().filter(|f| f.written) {
                        let original = f.original.as_deref().unwrap_or_default();
                        if write_atomic(Path::new(&f.path), original).await.is_ok() {
                            f.written = false;
                            f.reverted = true;
                        }
                    }
                }
                verify = Some(report);
            }
        }
    }

    let ok = files.iter().all(|f| f.ok) && verify.as_ref().is_none_or(|v| v.passed);
    RunReport {
        ok,
        files,
        verify,
        usage,
        wall_ms: started.elapsed().as_millis() as u64,
    }
}

/// Read `--context` files as (path, body) pairs.
pub fn read_context(paths: &[PathBuf]) -> Result<Vec<(String, String)>> {
    paths
        .iter()
        .map(|p| {
            std::fs::read_to_string(p)
                .map(|s| (p.display().to_string(), s))
                .with_context(|| format!("reading context file {}", p.display()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn verify_reports_exit_status() {
        let ok = run_verify("exit 0", Duration::from_secs(10)).await;
        assert!(ok.passed);
        let bad = run_verify("echo boom && exit 3", Duration::from_secs(10)).await;
        assert!(!bad.passed);
        assert_eq!(bad.exit_code, Some(3));
        assert!(bad.output_tail.contains("boom"));
    }

    #[tokio::test]
    async fn atomic_write_replaces_content() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("f.txt");
        std::fs::write(&p, "old").unwrap();
        write_atomic(&p, "new").await.unwrap();
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "new");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[tokio::test]
    async fn report_from_join_result_converts_panic() {
        let handle: tokio::task::JoinHandle<FileReport> = tokio::spawn(async {
            panic!("simulated worker panic");
        });
        let err = handle.await.unwrap_err();
        let report = report_from_join_result(Path::new("broken.rs"), Err(err));
        assert!(!report.ok);
        assert_eq!(report.path, "broken.rs");
        assert!(report
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("simulated worker panic"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn run_jobs_straggler_preserves_order_and_throughput() {
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let (read_half, mut write_half) = stream.into_split();
                    let mut reader = BufReader::new(read_half);
                    let mut len = 0usize;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
                            break;
                        }
                        if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                            len = v.trim().parse().unwrap_or(0);
                        }
                        if line == "\r\n" {
                            break;
                        }
                    }
                    let mut body = vec![0u8; len];
                    let _ = reader.read_exact(&mut body).await;
                    let text = String::from_utf8_lossy(&body);
                    // Job 0 is a 250ms straggler; jobs 1..19 take 15ms each.
                    let is_straggler = text.contains("f00.txt");
                    tokio::time::sleep(Duration::from_millis(if is_straggler { 250 } else { 15 }))
                        .await;
                    let reply = serde_json::json!({
                        "model": "stub",
                        "choices": [{
                            "message": { "role": "assistant", "content": "```\nupdated\n```" },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 10, "completion_tokens": 5 }
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{reply}",
                        reply.len()
                    );
                    let _ = write_half.write_all(resp.as_bytes()).await;
                });
            }
        });

        let dir = tempfile::tempdir().unwrap();
        let mut jobs = Vec::new();
        for i in 0..20 {
            let p = dir.path().join(format!("f{i:02}.txt"));
            std::fs::write(&p, format!("old-{i}\n")).unwrap();
            jobs.push(FileJob {
                path: p,
                task: FileTask::Edit {
                    instruction: "update".into(),
                    lines: None,
                },
            });
        }

        let provider = crate::config::Provider {
            base_url: format!("http://{addr}/v1"),
            model: "stub".into(),
            api_key_env: None,
            diffusion: true,
            price_in_per_mtok: None,
            price_out_per_mtok: None,
            extra: Default::default(),
            timeout_secs: Some(10),
            request_usage_cost: false,
        };
        let client = Client::new(
            vec![("stub".into(), provider)],
            crate::provider::Ledger::new(None),
        );
        let opts = RunOptions {
            concurrency: 4,
            ..Default::default()
        };

        let report = run_jobs(&client, &jobs, &opts).await;
        server.abort();

        assert!(report.ok);
        assert_eq!(report.files.len(), 20);
        for (i, f) in report.files.iter().enumerate() {
            assert!(
                f.path.ends_with(&format!("f{i:02}.txt")),
                "expected index {i} to be f{i:02}.txt, got {}",
                f.path
            );
            assert!(f.changed);
            assert!(!f.diff.is_empty());
        }
        // With concurrency 4, jobs 1..19 finish in ~105ms across 3 worker slots
        // while job 0 runs for 250ms. Total wall time stays near the 250ms floor.
        assert!(
            report.wall_ms < 400,
            "straggler stalled workers: wall_ms={}",
            report.wall_ms
        );
    }
}
