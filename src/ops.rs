//! File-level operations shared by the CLI, `batch` and the MCP server:
//! run edit/fill jobs concurrently, optionally write them, optionally verify
//! with a shell command, and roll every write back if verification fails.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use futures::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::process::Command;

use crate::provider::{Client, Usage};
use crate::tasks::{self, EditRequest, FillRequest, LineRange, Meta};
use crate::tx::{self, Transaction, TransactionReport};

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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revert_error: Option<String>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub diff: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub meta: Option<Meta>,
    #[serde(skip)]
    pub new_content: Option<String>,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transaction: Option<TransactionReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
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
        revert_error: None,
        diff: String::new(),
        error: Some(err.to_string()),
        meta: None,
        new_content: None,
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
                revert_error: None,
                error: None,
                meta: Some(meta),
                new_content: Some(new_content),
            }
        }
    }
}

/// Write atomically: resolve symlinks, unique temp file in resolved target's
/// parent directory, preserve permissions, rename, and clean up on error.
pub async fn write_atomic(path: &Path, content: &str) -> Result<()> {
    tx::write_atomic(path, content).await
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

/// Run every job concurrently, then (if asked) back up originals to a durable
/// transaction journal, write all changes atomically, verify once, and roll
/// every write back from the journal on verification failure.
pub async fn run_jobs(client: &Client, jobs: &[FileJob], opts: &RunOptions) -> RunReport {
    let started = Instant::now();

    // Validate and deduplicate canonical target paths before issuing any writes
    // (or LLM calls when writing).
    if opts.write {
        let paths: Vec<PathBuf> = jobs.iter().map(|j| j.path.clone()).collect();
        if let Err(e) = tx::check_duplicate_targets(&paths).await {
            let msg = format!("{e:#}");
            let files = jobs.iter().map(|j| failed(&j.path, &msg)).collect();
            return RunReport {
                ok: false,
                files,
                verify: None,
                transaction: None,
                error: Some(msg),
                usage: Usage::default(),
                wall_ms: started.elapsed().as_millis() as u64,
            };
        }
    }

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
    let mut transaction = None;
    let mut tx_error = None;

    if opts.write {
        let changed_indices: Vec<usize> = files
            .iter()
            .enumerate()
            .filter(|(_, f)| f.ok && f.changed)
            .map(|(i, _)| i)
            .collect();

        if !changed_indices.is_empty() {
            let mut targets = Vec::with_capacity(changed_indices.len());
            let mut resolve_err = None;
            for &idx in &changed_indices {
                let orig = PathBuf::from(&files[idx].path);
                match tokio::fs::canonicalize(&orig).await {
                    Ok(canon) => targets.push((orig, canon)),
                    Err(e) => {
                        resolve_err = Some(format!("resolving {}: {e}", orig.display()));
                        break;
                    }
                }
            }

            if let Some(msg) = resolve_err {
                for &idx in &changed_indices {
                    files[idx].ok = false;
                    files[idx].error = Some(msg.clone());
                }
                tx_error = Some(msg);
            } else {
                match Transaction::begin(&targets).await {
                    Err(e) => {
                        let msg = format!("{e:#}");
                        for &idx in &changed_indices {
                            files[idx].ok = false;
                            files[idx].error = Some(msg.clone());
                        }
                        tx_error = Some(msg);
                    }
                    Ok(mut tx) => {
                        if let Err(e) = tx.mark_applying().await {
                            let msg = format!("{e:#}");
                            tx.cleanup().await;
                            for &idx in &changed_indices {
                                files[idx].ok = false;
                                files[idx].error = Some(msg.clone());
                            }
                            tx_error = Some(msg);
                        } else {
                            let mut all_writes_ok = true;
                            for (entry_idx, &file_idx) in changed_indices.iter().enumerate() {
                                let content =
                                    files[file_idx].new_content.as_deref().unwrap_or_default();
                                match tx.write_entry(entry_idx, content).await {
                                    Ok(()) => files[file_idx].written = true,
                                    Err(e) => {
                                        all_writes_ok = false;
                                        files[file_idx].ok = false;
                                        files[file_idx].error = Some(format!("{e:#}"));
                                    }
                                }
                            }

                            let any_written = files.iter().any(|f| f.written);
                            if let Some(cmd) = &opts.verify {
                                if any_written {
                                    let report = run_verify(cmd, opts.verify_timeout).await;
                                    if !report.passed {
                                        let outcomes = tx.rollback().await;
                                        for (entry_idx, res) in outcomes {
                                            let file_idx = changed_indices[entry_idx];
                                            match res {
                                                Ok(()) => {
                                                    files[file_idx].written = false;
                                                    files[file_idx].reverted = true;
                                                }
                                                Err(err_msg) => {
                                                    files[file_idx].written = true;
                                                    files[file_idx].reverted = false;
                                                    files[file_idx].ok = false;
                                                    files[file_idx].revert_error =
                                                        Some(err_msg.clone());
                                                    files[file_idx].error =
                                                        Some(format!("rollback failed: {err_msg}"));
                                                }
                                            }
                                        }
                                        let tx_report = tx.report();
                                        if !tx_report.rollback_incomplete {
                                            tx.cleanup().await;
                                        }
                                        transaction = Some(tx_report);
                                    } else {
                                        if all_writes_ok {
                                            tx.commit_and_cleanup().await;
                                        }
                                        transaction = Some(tx.report());
                                    }
                                    verify = Some(report);
                                } else {
                                    tx.cleanup().await;
                                }
                            } else if all_writes_ok {
                                tx.commit_and_cleanup().await;
                                transaction = Some(tx.report());
                            } else if !any_written {
                                tx.cleanup().await;
                            } else {
                                // Retain journal for partial write failure so written files can be recovered.
                                transaction = Some(tx.report());
                            }
                        }
                    }
                }
            }
        }
    }

    let rollback_incomplete = transaction.as_ref().is_some_and(|t| t.rollback_incomplete);
    let ok = tx_error.is_none()
        && !rollback_incomplete
        && files.iter().all(|f| f.ok)
        && verify.as_ref().is_none_or(|v| v.passed);
    RunReport {
        ok,
        files,
        verify,
        transaction,
        error: tx_error,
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
}
