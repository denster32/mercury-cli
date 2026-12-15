//! File-level operations shared by the CLI, `batch` and the MCP server:
//! run edit/fill jobs concurrently, optionally write them, optionally verify
//! with a shell command, and roll every write back if verification fails.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use futures::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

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

async fn run_one(client: &Client, job: &FileJob, opts: &RunOptions) -> FileReport {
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

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Write atomically: unique temp file in the same directory, then rename.
async fn write_atomic(path: &Path, content: &str) -> Result<()> {
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty());
    let name = path
        .file_name()
        .context("path has no file name")?
        .to_string_lossy();
    let pid = std::process::id();
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let rand_suffix: u64 = rand::random();
    let tmp = dir.map(Path::to_path_buf).unwrap_or_default().join(format!(
        ".{name}.mercury-tmp.{pid}.{seq}.{rand_suffix:016x}"
    ));

    let file = tokio::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .await
        .with_context(|| format!("writing {}", path.display()))?;

    let write_res: Result<()> = async {
        {
            let mut file = file;
            file.write_all(content.as_bytes()).await?;
            file.flush().await?;
        }
        if let Ok(meta) = tokio::fs::metadata(path).await {
            tokio::fs::set_permissions(&tmp, meta.permissions()).await?;
        }
        tokio::fs::rename(&tmp, path).await?;
        Ok(())
    }
    .await;

    if let Err(e) = write_res {
        let _ = tokio::fs::remove_file(&tmp).await;
        return Err(e).with_context(|| format!("writing {}", path.display()));
    }
    Ok(())
}

async fn rollback_written(files: &mut [FileReport]) {
    for f in files.iter_mut().filter(|f| f.written) {
        let original = f.original.as_deref().unwrap_or_default();
        match write_atomic(Path::new(&f.path), original).await {
            Ok(()) => {
                f.written = false;
                f.reverted = true;
            }
            Err(e) => {
                f.ok = false;
                f.written = true;
                f.reverted = false;
                f.error = Some(format!("rollback failed: {e:#}"));
            }
        }
    }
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
    let mut files: Vec<FileReport> = stream::iter(jobs.iter())
        .map(|job| run_one(client, job, opts))
        .buffered(opts.concurrency.max(1))
        .collect()
        .await;

    let mut usage = Usage::default();
    for f in &files {
        if let Some(m) = &f.meta {
            usage.add(&m.usage);
        }
    }

    let mut verify = None;
    if opts.write && files.iter().all(|f| f.ok) {
        let mut write_failed = false;
        for f in files.iter_mut().filter(|f| f.changed) {
            let content = f.new_content.as_deref().unwrap_or_default();
            match write_atomic(Path::new(&f.path), content).await {
                Ok(()) => f.written = true,
                Err(e) => {
                    f.ok = false;
                    f.error = Some(format!("{e:#}"));
                    write_failed = true;
                    break;
                }
            }
        }
        if write_failed {
            rollback_written(&mut files).await;
        } else if let Some(cmd) = &opts.verify {
            if files.iter().any(|f| f.written) {
                let report = run_verify(cmd, opts.verify_timeout).await;
                if !report.passed {
                    rollback_written(&mut files).await;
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
    use crate::config::Provider;
    use crate::provider::Ledger;
    use std::sync::Arc;
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;

    async fn spawn_stub(
        handler: impl Fn(String) -> (u16, String) + Send + Sync + 'static,
    ) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let handler = Arc::new(handler);
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let handler = handler.clone();
                tokio::spawn(async move {
                    let (read_half, mut write_half) = stream.into_split();
                    let mut reader = BufReader::new(read_half);
                    let mut content_len = 0usize;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
                            return;
                        }
                        if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                        if line == "\r\n" {
                            break;
                        }
                    }
                    let mut body = vec![0u8; content_len];
                    let _ = reader.read_exact(&mut body).await;
                    let req = String::from_utf8_lossy(&body).to_string();
                    let (status, resp) = handler(req);
                    let header = format!(
                        "HTTP/1.1 {status} OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        resp.len()
                    );
                    let _ = write_half.write_all(header.as_bytes()).await;
                    let _ = write_half.write_all(resp.as_bytes()).await;
                });
            }
        });
        url
    }

    fn stub_client(url: String) -> Client {
        let provider = Provider {
            base_url: url,
            model: "stub".into(),
            api_key_env: None,
            diffusion: true,
            price_in_per_mtok: None,
            price_out_per_mtok: None,
            extra: Default::default(),
            timeout_secs: Some(10),
            request_usage_cost: false,
        };
        Client::new(vec![("stub".into(), provider)], Ledger::new(None))
    }

    fn chat_reply(content: &str) -> String {
        serde_json::json!({
            "model": "stub",
            "choices": [{
                "message": { "role": "assistant", "content": content },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 10, "completion_tokens": 10 }
        })
        .to_string()
    }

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
    async fn atomic_write_concurrent_same_path_has_no_corruption_or_orphans() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("shared.txt");
        std::fs::write(&p, "initial\n").unwrap();

        let payloads: Vec<String> = (0..16)
            .map(|i| format!("writer-{i:02}\n").repeat(100))
            .collect();
        let mut handles = Vec::new();
        for payload in payloads.clone() {
            let path = p.clone();
            handles.push(tokio::spawn(
                async move { write_atomic(&path, &payload).await },
            ));
        }
        for h in handles {
            h.await.unwrap().unwrap();
        }
        let final_content = std::fs::read_to_string(&p).unwrap();
        assert!(
            payloads.contains(&final_content),
            "final content must match one complete writer payload"
        );
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[tokio::test]
    async fn atomic_write_cleans_up_temp_file_on_rename_error() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target_dir");
        std::fs::create_dir(&target).unwrap();

        let err = write_atomic(&target, "hello").await.unwrap_err();
        assert!(format!("{err:#}").contains("writing"));
        assert_eq!(
            std::fs::read_dir(dir.path()).unwrap().count(),
            1,
            "orphan temp file should be deleted on rename failure"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn atomic_write_fails_cleanly_in_readonly_dir() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("f.txt");
        std::fs::write(&target, "old").unwrap();

        let ro = std::fs::Permissions::from_mode(0o555);
        std::fs::set_permissions(dir.path(), ro).unwrap();
        let is_writable = std::fs::write(dir.path().join("probe"), "x").is_ok();
        if is_writable {
            // Running as root bypasses directory mode bits; restore and skip.
            let _ = std::fs::remove_file(dir.path().join("probe"));
            std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
            return;
        }

        let res = write_atomic(&target, "new").await;
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o755)).unwrap();

        assert!(res.is_err());
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "old");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[tokio::test]
    async fn rollback_written_propagates_errors_in_file_report() {
        let dir = tempfile::tempdir().unwrap();
        let ok_path = dir.path().join("ok.txt");
        let bad_path = dir.path().join("bad.txt");
        std::fs::write(&ok_path, "modified_ok").unwrap();
        // Make bad_path a directory so rollback rename fails.
        std::fs::create_dir(&bad_path).unwrap();

        let mut files = vec![
            FileReport {
                path: ok_path.display().to_string(),
                ok: true,
                changed: true,
                written: true,
                reverted: false,
                diff: String::new(),
                error: None,
                meta: None,
                new_content: Some("modified_ok".into()),
                original: Some("original_ok".into()),
            },
            FileReport {
                path: bad_path.display().to_string(),
                ok: true,
                changed: true,
                written: true,
                reverted: false,
                diff: String::new(),
                error: None,
                meta: None,
                new_content: Some("modified_bad".into()),
                original: Some("original_bad".into()),
            },
        ];

        rollback_written(&mut files).await;

        assert!(files[0].ok);
        assert!(!files[0].written);
        assert!(files[0].reverted);
        assert!(files[0].error.is_none());
        assert_eq!(std::fs::read_to_string(&ok_path).unwrap(), "original_ok");

        assert!(!files[1].ok);
        assert!(files[1].written);
        assert!(!files[1].reverted);
        assert!(files[1]
            .error
            .as_deref()
            .is_some_and(|e| e.starts_with("rollback failed:")));
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
    }

    #[tokio::test]
    async fn run_jobs_skips_all_writes_when_any_job_fails() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.txt");
        let missing = dir.path().join("missing.txt");
        std::fs::write(&a, "original\n").unwrap();

        let url = spawn_stub(|_| (200, chat_reply("```\nupdated\n```"))).await;
        let client = stub_client(url);
        let jobs = vec![
            FileJob {
                path: a.clone(),
                task: FileTask::Edit {
                    instruction: "update".into(),
                    lines: None,
                },
            },
            FileJob {
                path: missing,
                task: FileTask::Edit {
                    instruction: "update".into(),
                    lines: None,
                },
            },
        ];
        let opts = RunOptions {
            write: true,
            verify: Some("exit 0".into()),
            verify_timeout: Duration::from_secs(10),
            concurrency: 2,
            ..Default::default()
        };

        let report = run_jobs(&client, &jobs, &opts).await;
        assert!(!report.ok);
        assert!(report.verify.is_none());
        assert!(report.files[0].ok);
        assert!(!report.files[0].written);
        assert!(!report.files[1].ok);
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "original\n");
    }

    #[tokio::test]
    async fn run_jobs_rolls_back_and_skips_verify_on_mid_loop_write_error() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.txt");
        let b = dir.path().join("b.txt");
        std::fs::write(&a, "old_a\n").unwrap();
        std::fs::write(&b, "old_b\n").unwrap();

        let b_for_stub = b.clone();
        let url = spawn_stub(move |req| {
            if req.contains("b.txt") && b_for_stub.is_file() {
                // Replace b.txt with a directory after run_one has read it so
                // write_atomic fails on the second file in the write loop.
                let _ = std::fs::remove_file(&b_for_stub);
                let _ = std::fs::create_dir(&b_for_stub);
            }
            (200, chat_reply("```\nnew_content\n```"))
        })
        .await;
        let client = stub_client(url);
        let jobs = vec![
            FileJob {
                path: a.clone(),
                task: FileTask::Edit {
                    instruction: "update".into(),
                    lines: None,
                },
            },
            FileJob {
                path: b,
                task: FileTask::Edit {
                    instruction: "update".into(),
                    lines: None,
                },
            },
        ];
        let opts = RunOptions {
            write: true,
            verify: Some("exit 0".into()),
            verify_timeout: Duration::from_secs(10),
            concurrency: 2,
            ..Default::default()
        };

        let report = run_jobs(&client, &jobs, &opts).await;
        assert!(!report.ok);
        assert!(
            report.verify.is_none(),
            "verify must be skipped when writes do not complete"
        );
        assert!(report.files[0].reverted);
        assert!(!report.files[0].written);
        assert!(!report.files[1].ok);
        assert!(report.files[1].error.is_some());
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "old_a\n");
    }
}
