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

/// Normalized write/verify settings shared by CLI (`mercury edit`/`fill`) and
/// MCP (`mercury_edit`/`mercury_fill`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedApply {
    pub write: bool,
    pub verify: Option<String>,
}

/// Validate and normalize `write` + `verify` flags.
///
/// - Setting `verify` with `write` omitted (`None`) implies `write = true`.
/// - Explicitly setting `write = Some(false)` together with `verify` is rejected.
/// - Empty or whitespace-only `verify` commands are rejected.
pub fn normalize_apply(write: Option<bool>, verify: Option<String>) -> Result<NormalizedApply> {
    let verify = match verify {
        Some(v) if v.trim().is_empty() => anyhow::bail!("`verify` command must not be empty"),
        other => other,
    };
    let effective_write = match (write, &verify) {
        (Some(false), Some(_)) => anyhow::bail!(
            "conflicting options: `write=false` cannot be combined with `verify` (verification requires writing files)"
        ),
        (Some(w), _) => w,
        (None, Some(_)) => true,
        (None, None) => false,
    };
    Ok(NormalizedApply {
        write: effective_write,
        verify,
    })
}

/// Validate and build edit jobs (shared by CLI `mercury edit` and MCP `mercury_edit`).
pub fn prepare_edit_jobs(
    files: Vec<PathBuf>,
    instruction: String,
    lines: Option<String>,
) -> Result<Vec<FileJob>> {
    if files.is_empty() {
        anyhow::bail!("`files` must list at least one path");
    }
    if lines.is_some() && files.len() > 1 {
        anyhow::bail!(
            "`lines` applies to a single file (got {} files)",
            files.len()
        );
    }
    if let Some(ref raw) = lines {
        raw.parse::<LineRange>()
            .map_err(|e| anyhow::anyhow!("bad `lines` range `{raw}`: {e}"))?;
    }
    Ok(files
        .into_iter()
        .map(|path| FileJob {
            path,
            task: FileTask::Edit {
                instruction: instruction.clone(),
                lines: lines.clone(),
            },
        })
        .collect())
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
    let futs: Vec<_> = jobs.iter().map(|job| run_one(client, job, opts)).collect();
    let mut files: Vec<FileReport> = stream::iter(futs)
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

    #[test]
    fn normalize_apply_implies_write_and_rejects_conflicts() {
        assert_eq!(
            normalize_apply(None, None).unwrap(),
            NormalizedApply {
                write: false,
                verify: None
            }
        );
        assert_eq!(
            normalize_apply(None, Some("cargo check".into())).unwrap(),
            NormalizedApply {
                write: true,
                verify: Some("cargo check".into())
            }
        );
        assert_eq!(
            normalize_apply(Some(true), Some("cargo check".into())).unwrap(),
            NormalizedApply {
                write: true,
                verify: Some("cargo check".into())
            }
        );
        let err = normalize_apply(Some(false), Some("cargo check".into()))
            .unwrap_err()
            .to_string();
        assert!(err.contains("conflicting"));
        assert!(normalize_apply(None, Some("   ".into())).is_err());
    }

    #[test]
    fn prepare_edit_jobs_enforces_single_file_lines() {
        assert!(prepare_edit_jobs(vec![], "x".into(), None).is_err());
        let err = prepare_edit_jobs(
            vec![PathBuf::from("a.rs"), PathBuf::from("b.rs")],
            "x".into(),
            Some("1:2".into()),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("single file"));
        assert!(
            prepare_edit_jobs(vec![PathBuf::from("a.rs")], "x".into(), Some("bad".into()),)
                .is_err()
        );
        let jobs =
            prepare_edit_jobs(vec![PathBuf::from("a.rs")], "x".into(), Some("1:2".into())).unwrap();
        assert_eq!(jobs.len(), 1);
    }
}
