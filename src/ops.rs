//! File-level operations shared by the CLI, `batch` and the MCP server:
//! run edit/fill jobs concurrently, optionally write them, optionally verify
//! with a shell command, and roll every write back if verification fails.

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use futures::stream::{self, StreamExt};
use rand::Rng;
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
    pub rollback_error: Option<String>,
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
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub rollback_incomplete: bool,
    pub usage: Usage,
    pub wall_ms: u64,
}

impl RunReport {
    pub fn any_changed(&self) -> bool {
        self.files.iter().any(|f| f.changed)
    }

    pub fn has_rollback_failures(&self) -> bool {
        self.rollback_incomplete || self.files.iter().any(|f| f.rollback_error.is_some())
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
        rollback_error: None,
        meta: None,
        new_content: None,
    }
}

async fn run_one_with_content(
    client: &Client,
    job: &FileJob,
    original: String,
    opts: &RunOptions,
) -> FileReport {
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
                rollback_error: None,
                meta: Some(meta),
                new_content: Some(new_content),
            }
        }
    }
}

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Canonicalize a target path for per-path serialization so aliases and symlinks
/// targeting the same file share a single sequential execution chain.
pub(crate) async fn canonical_key(path: &Path) -> PathBuf {
    if let Ok(resolved) = tokio::fs::canonicalize(path).await {
        return resolved;
    }
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_default().join(path)
    };
    let normalized = normalize_lexical(&abs);
    let mut suffix = Vec::new();
    let mut cur = normalized.as_path();
    while let Some(parent) = cur.parent() {
        if let Some(name) = cur.file_name() {
            suffix.push(name.to_os_string());
        }
        if let Ok(canon_parent) = tokio::fs::canonicalize(parent).await {
            let mut out = canon_parent;
            for part in suffix.into_iter().rev() {
                out.push(part);
            }
            return out;
        }
        cur = parent;
    }
    normalized
}

async fn resolve_write_target(path: &Path) -> PathBuf {
    if let Ok(resolved) = tokio::fs::canonicalize(path).await {
        return resolved;
    }
    // Fallback for dangling symlinks or not-yet-existing files: follow symlink hops manually.
    let mut current = path.to_path_buf();
    for _ in 0..40 {
        match tokio::fs::read_link(&current).await {
            Ok(target) => {
                current = if target.is_absolute() {
                    target
                } else {
                    current
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .unwrap_or_else(|| Path::new("."))
                        .join(target)
                };
            }
            Err(_) => break,
        }
    }
    current
}

/// Write atomically: resolve symlinks to their target path, write to a unique
/// temporary file in the target parent directory, preserve permissions, and
/// rename into place. Cleans up temporary files on any failure.
async fn write_atomic(path: &Path, content: &str) -> Result<()> {
    let target = resolve_write_target(path).await;
    let dir = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = target
        .file_name()
        .context("path has no file name")?
        .to_string_lossy();

    let existing_perms = tokio::fs::metadata(&target)
        .await
        .ok()
        .map(|m| m.permissions());

    let pid = std::process::id();
    let mut created = None;
    for _ in 0..16 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let rand_bits: u64 = rand::thread_rng().gen();
        let candidate = dir.join(format!(".{name}.mercury-tmp.{pid}.{seq}.{rand_bits:016x}"));
        match tokio::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
            .await
        {
            Ok(file) => {
                created = Some((candidate, file));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(e).with_context(|| {
                    format!(
                        "creating temp file in {} for {}",
                        dir.display(),
                        path.display()
                    )
                });
            }
        }
    }

    let (tmp_path, mut file) = created
        .ok_or_else(|| anyhow!("failed to create unique temp file for {}", path.display()))?;
    let mut guard = TempFileGuard::new(tmp_path.clone());

    if let Err(e) = async {
        file.write_all(content.as_bytes()).await?;
        file.flush().await?;
        Ok::<(), std::io::Error>(())
    }
    .await
    {
        drop(file);
        let _ = tokio::fs::remove_file(&tmp_path).await;
        guard.disarm();
        return Err(e).with_context(|| format!("writing temp file for {}", path.display()));
    }
    // Close handle before setting permissions and renaming (required on Windows).
    drop(file);

    if let Some(perms) = existing_perms {
        let _ = tokio::fs::set_permissions(&tmp_path, perms).await;
    }

    if let Err(e) = tokio::fs::rename(&tmp_path, &target).await {
        let _ = tokio::fs::remove_file(&tmp_path).await;
        guard.disarm();
        return Err(e).with_context(|| format!("writing {}", path.display()));
    }

    guard.disarm();
    Ok(())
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

struct PathSnapshot {
    target: PathBuf,
    original: String,
    written_indices: Vec<usize>,
}

struct ChainOutcome {
    reports: Vec<(usize, FileReport)>,
    snapshot: Option<PathSnapshot>,
}

async fn run_chain(
    client: &Client,
    canonical_path: PathBuf,
    indexed_jobs: Vec<(usize, FileJob)>,
    opts: &RunOptions,
) -> ChainOutcome {
    let mut reports = Vec::with_capacity(indexed_jobs.len());
    let mut prior_failure: Option<String> = None;
    let mut initial_original: Option<String> = None;
    let mut dry_run_content: Option<String> = None;
    let mut written_indices: Vec<usize> = Vec::new();
    let mut target_for_rollback: Option<PathBuf> = None;

    for (idx, job) in indexed_jobs {
        if let Some(reason) = &prior_failure {
            reports.push((
                idx,
                failed(
                    &job.path,
                    format!(
                        "skipped: prior job for {} failed ({reason})",
                        job.path.display()
                    ),
                ),
            ));
            continue;
        }

        let current_content = if !opts.write {
            if let Some(prev) = dry_run_content.clone() {
                prev
            } else {
                match tokio::fs::read_to_string(&job.path).await {
                    Ok(s) => s,
                    Err(e) => {
                        let msg = format!("{}: {e}", job.path.display());
                        prior_failure = Some(msg.clone());
                        reports.push((idx, failed(&job.path, msg)));
                        continue;
                    }
                }
            }
        } else {
            // In --write mode, read from disk after any prior job on this path finished writing.
            match tokio::fs::read_to_string(&job.path).await {
                Ok(s) => {
                    if initial_original.is_none() {
                        initial_original = Some(s.clone());
                        target_for_rollback = Some(job.path.clone());
                    }
                    s
                }
                Err(e) => {
                    let msg = format!("{}: {e}", job.path.display());
                    prior_failure = Some(msg.clone());
                    reports.push((idx, failed(&job.path, msg)));
                    continue;
                }
            }
        };

        let mut report = run_one_with_content(client, &job, current_content, opts).await;
        if !report.ok {
            prior_failure = Some(
                report
                    .error
                    .clone()
                    .unwrap_or_else(|| "unknown error".to_string()),
            );
            reports.push((idx, report));
            continue;
        }

        if opts.write {
            if report.changed {
                let content = report.new_content.as_deref().unwrap_or_default();
                match write_atomic(&job.path, content).await {
                    Ok(()) => {
                        report.written = true;
                        written_indices.push(idx);
                    }
                    Err(e) => {
                        let msg = format!("{e:#}");
                        report.ok = false;
                        report.error = Some(msg.clone());
                        prior_failure = Some(msg);
                    }
                }
            }
        } else {
            dry_run_content = report.new_content.clone();
        }

        reports.push((idx, report));
    }

    let snapshot = if !written_indices.is_empty() {
        initial_original.map(|original| PathSnapshot {
            target: target_for_rollback.unwrap_or(canonical_path),
            original,
            written_indices,
        })
    } else {
        None
    };

    ChainOutcome { reports, snapshot }
}

/// Run jobs concurrently across distinct canonical paths while serializing jobs
/// that share a canonical path in input order. Optionally write changes, verify
/// once, and roll every modified file back to its initial pre-run snapshot on
/// verification failure.
pub async fn run_jobs(client: &Client, jobs: &[FileJob], opts: &RunOptions) -> RunReport {
    let started = Instant::now();

    let mut groups: Vec<(PathBuf, Vec<(usize, FileJob)>)> = Vec::new();
    let mut group_idx_by_key: HashMap<PathBuf, usize> = HashMap::new();
    for (idx, job) in jobs.iter().enumerate() {
        let key = canonical_key(&job.path).await;
        if let Some(&g_idx) = group_idx_by_key.get(&key) {
            groups[g_idx].1.push((idx, job.clone()));
        } else {
            let g_idx = groups.len();
            group_idx_by_key.insert(key.clone(), g_idx);
            groups.push((key, vec![(idx, job.clone())]));
        }
    }

    let outcomes: Vec<ChainOutcome> = stream::iter(groups)
        .map(|(key, indexed_jobs)| run_chain(client, key, indexed_jobs, opts))
        .buffer_unordered(opts.concurrency.max(1))
        .collect()
        .await;

    let mut ordered: Vec<Option<FileReport>> = vec![None; jobs.len()];
    let mut snapshots: Vec<PathSnapshot> = Vec::new();
    for outcome in outcomes {
        for (idx, report) in outcome.reports {
            ordered[idx] = Some(report);
        }
        if let Some(snap) = outcome.snapshot {
            snapshots.push(snap);
        }
    }
    let mut files: Vec<FileReport> = ordered.into_iter().map(Option::unwrap).collect();

    let mut usage = Usage::default();
    for f in &files {
        if let Some(m) = &f.meta {
            usage.add(&m.usage);
        }
    }

    let mut verify = None;
    if opts.write {
        if let Some(cmd) = &opts.verify {
            if !snapshots.is_empty() {
                let report = run_verify(cmd, opts.verify_timeout).await;
                if !report.passed {
                    for snap in &snapshots {
                        match write_atomic(&snap.target, &snap.original).await {
                            Ok(()) => {
                                for &idx in &snap.written_indices {
                                    files[idx].written = false;
                                    files[idx].reverted = true;
                                }
                            }
                            Err(e) => {
                                let err_msg = format!("{e:#}");
                                for &idx in &snap.written_indices {
                                    let f = &mut files[idx];
                                    f.ok = false;
                                    f.reverted = false;
                                    f.rollback_error = Some(err_msg.clone());
                                    let rollback_note =
                                        format!("rollback failed for {}: {err_msg}", f.path);
                                    f.error = match f.error.take() {
                                        Some(prev) => Some(format!("{prev}; {rollback_note}")),
                                        None => Some(rollback_note),
                                    };
                                }
                            }
                        }
                    }
                }
                verify = Some(report);
            }
        }
    }

    let rollback_incomplete = files.iter().any(|f| f.rollback_error.is_some());
    let ok = !rollback_incomplete
        && files.iter().all(|f| f.ok)
        && verify.as_ref().is_none_or(|v| v.passed);
    RunReport {
        ok,
        files,
        verify,
        rollback_incomplete,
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
    async fn atomic_write_concurrent_writers_do_not_collide_or_leak() {
        let dir = tempfile::tempdir().unwrap();
        let mut handles = Vec::new();
        for i in 0..16 {
            let p = dir.path().join(format!("f{i}.txt"));
            std::fs::write(&p, "init").unwrap();
            handles.push(tokio::spawn(async move {
                write_atomic(&p, &format!("val-{i}")).await.unwrap();
            }));
        }
        for h in handles {
            h.await.unwrap();
        }
        for i in 0..16 {
            let p = dir.path().join(format!("f{i}.txt"));
            assert_eq!(std::fs::read_to_string(&p).unwrap(), format!("val-{i}"));
        }
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 16);
    }

    #[tokio::test]
    async fn atomic_write_cleans_up_temp_file_on_rename_failure() {
        let dir = tempfile::tempdir().unwrap();
        let target_dir = dir.path().join("cannot-overwrite-dir");
        std::fs::create_dir(&target_dir).unwrap();
        let err = write_atomic(&target_dir, "data").await;
        assert!(err.is_err(), "renaming a file over a directory must fail");
        let entries: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(
            entries.len(),
            1,
            "no leftover temp files should remain: {entries:?}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn atomic_write_preserves_symlink_and_permissions() {
        use std::os::unix::fs::{symlink, PermissionsExt};

        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("real.txt");
        std::fs::write(&target, "before").unwrap();
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o751)).unwrap();

        let sub = dir.path().join("sub");
        std::fs::create_dir(&sub).unwrap();
        let link = sub.join("alias.txt");
        symlink(&target, &link).unwrap();

        write_atomic(&link, "after").await.unwrap();

        assert!(
            std::fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink(),
            "symlink must remain a symlink"
        );
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "after");
        assert_eq!(std::fs::read_to_string(&link).unwrap(), "after");
        let mode = std::fs::metadata(&target).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o751, "target file permissions must be preserved");
        // No leftover temp files in either directory.
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
        assert_eq!(std::fs::read_dir(&sub).unwrap().count(), 1);
    }
}
