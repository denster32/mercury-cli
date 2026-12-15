//! File-level operations shared by the CLI, `batch` and the MCP server:
//! run edit/fill jobs concurrently, optionally write them, optionally verify
//! with a shell command, and roll every write back if verification fails.

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use futures::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

use crate::provider::{Client, Usage};
use crate::tasks::{self, EditRequest, FillRequest, LineRange, Meta};

#[derive(Debug, Clone, thiserror::Error)]
#[error(
    "duplicate target path `{canonical}` (from `{first}` and `{second}`)",
    canonical = canonical.display(),
    first = first.display(),
    second = second.display()
)]
pub struct DuplicateTargetError {
    pub canonical: PathBuf,
    pub first: PathBuf,
    pub second: PathBuf,
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(comp.as_os_str());
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn normalize_target_path(path: &Path) -> PathBuf {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return canon;
    }
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    };
    let normalized = normalize_lexical(&abs);

    // Canonicalize the deepest existing ancestor so symlinks in parent directories
    // are resolved even when the leaf file does not exist yet.
    let mut tail = Vec::new();
    let mut cursor = normalized.as_path();
    while let Some(parent) = cursor.parent() {
        if let Some(name) = cursor.file_name() {
            tail.push(name.to_os_string());
        }
        if let Ok(canon_parent) = std::fs::canonicalize(parent) {
            let mut resolved = canon_parent;
            for part in tail.into_iter().rev() {
                resolved.push(part);
            }
            return resolved;
        }
        cursor = parent;
    }
    normalized
}

/// Canonicalize and validate that every target path refers to a distinct file.
pub fn validate_unique_targets<'a>(paths: impl IntoIterator<Item = &'a Path>) -> Result<()> {
    let mut seen: HashMap<PathBuf, PathBuf> = HashMap::new();
    for path in paths {
        let canonical = normalize_target_path(path);
        if let Some(first) = seen.get(&canonical) {
            return Err(DuplicateTargetError {
                canonical,
                first: first.clone(),
                second: path.to_path_buf(),
            }
            .into());
        }
        seen.insert(canonical, path.to_path_buf());
    }
    Ok(())
}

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
    #[serde(skip)]
    original: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RollbackError {
    pub path: String,
    pub error: String,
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
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub rollback_errors: Vec<RollbackError>,
    pub usage: Usage,
    pub wall_ms: u64,
}

impl RunReport {
    pub fn any_changed(&self) -> bool {
        self.files.iter().any(|f| f.changed)
    }

    pub fn has_rollback_errors(&self) -> bool {
        !self.rollback_errors.is_empty() || self.files.iter().any(|f| f.rollback_error.is_some())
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
                rollback_error: None,
                meta: Some(meta),
                new_content: Some(new_content),
                original: Some(original),
            }
        }
    }
}

struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn path(&self) -> &Path {
        self.path.as_deref().expect("temp file guard still armed")
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = std::fs::remove_file(&path);
        }
    }
}

async fn create_unique_temp(dir: &Path, name: &str) -> Result<(PathBuf, tokio::fs::File)> {
    let pid = std::process::id();
    for _ in 0..64 {
        let suffix: u64 = rand::random();
        let tmp = dir.join(format!(".{name}.mercury-tmp.{pid}.{suffix:016x}"));
        match tokio::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
            .await
        {
            Ok(file) => return Ok((tmp, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(e).with_context(|| format!("creating temp file in {}", dir.display()));
            }
        }
    }
    bail!(
        "failed to allocate unique temporary filename in {}",
        dir.display()
    )
}

/// Write atomically: resolve symlinks, write to a unique exclusive temp file
/// in the resolved target directory, sync, preserve permissions, then rename.
async fn write_atomic(path: &Path, content: &str) -> Result<()> {
    let target = match tokio::fs::canonicalize(path).await {
        Ok(resolved) => resolved,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => path.to_path_buf(),
        Err(e) => return Err(e).with_context(|| format!("resolving {}", path.display())),
    };
    let dir = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = target
        .file_name()
        .context("path has no file name")?
        .to_string_lossy();

    let (tmp_path, file) = create_unique_temp(dir, &name).await?;
    let mut guard = TempFileGuard::new(tmp_path);

    let write_result = async {
        let mut file = file;
        file.write_all(content.as_bytes()).await?;
        file.flush().await?;
        file.sync_all().await?;
        Ok::<(), std::io::Error>(())
    }
    .await;
    write_result.with_context(|| format!("writing temp file for {}", target.display()))?;

    if let Ok(meta) = tokio::fs::metadata(&target).await {
        if meta.is_file() {
            tokio::fs::set_permissions(guard.path(), meta.permissions())
                .await
                .with_context(|| {
                    format!("setting permissions on temp file for {}", target.display())
                })?;
        }
    }

    tokio::fs::rename(guard.path(), &target)
        .await
        .with_context(|| format!("writing {}", target.display()))?;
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

/// Run every job concurrently, then (if asked) write all changes, verify once,
/// and roll every write back on verification failure.
pub async fn run_jobs(client: &Client, jobs: &[FileJob], opts: &RunOptions) -> Result<RunReport> {
    validate_unique_targets(jobs.iter().map(|j| j.path.as_path()))?;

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
    let mut rollback_errors = Vec::new();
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
                        match write_atomic(Path::new(&f.path), original).await {
                            Ok(()) => {
                                f.written = false;
                                f.reverted = true;
                            }
                            Err(e) => {
                                let msg = format!("{e:#}");
                                f.ok = false;
                                f.rollback_error = Some(msg.clone());
                                f.error = Some(format!("rollback failed: {msg}"));
                                rollback_errors.push(RollbackError {
                                    path: f.path.clone(),
                                    error: msg,
                                });
                            }
                        }
                    }
                }
                verify = Some(report);
            }
        }
    }

    let ok = files.iter().all(|f| f.ok)
        && rollback_errors.is_empty()
        && verify.as_ref().is_none_or(|v| v.passed);
    Ok(RunReport {
        ok,
        files,
        verify,
        rollback_errors,
        usage,
        wall_ms: started.elapsed().as_millis() as u64,
    })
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

    fn dummy_client() -> Client {
        Client::new(
            vec![(
                "dummy".into(),
                Provider {
                    base_url: "http://127.0.0.1:1/v1".into(),
                    model: "dummy".into(),
                    api_key_env: None,
                    diffusion: false,
                    timeout_secs: Some(2),
                    price_in_per_mtok: None,
                    price_out_per_mtok: None,
                    request_usage_cost: false,
                    extra: Default::default(),
                },
            )],
            Ledger::new(None),
        )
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
    async fn atomic_write_concurrent_same_dir_no_collisions_or_orphans() {
        let dir = tempfile::tempdir().unwrap();
        let mut handles = Vec::new();
        for i in 0..16 {
            let p = dir.path().join(format!("file_{i}.txt"));
            std::fs::write(&p, "initial").unwrap();
            handles.push(tokio::spawn(async move {
                write_atomic(&p, &format!("updated-{i}")).await
            }));
        }
        for h in handles {
            h.await.unwrap().unwrap();
        }
        let entries: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        assert_eq!(entries.len(), 16);
        assert!(
            entries.iter().all(|name| !name.contains(".mercury-tmp")),
            "found orphan temp files: {entries:?}"
        );
        for i in 0..16 {
            let p = dir.path().join(format!("file_{i}.txt"));
            assert_eq!(std::fs::read_to_string(&p).unwrap(), format!("updated-{i}"));
        }
    }

    #[tokio::test]
    async fn atomic_write_cleans_up_temp_on_rename_failure() {
        let dir = tempfile::tempdir().unwrap();
        let target_dir = dir.path().join("is_a_dir");
        std::fs::create_dir(&target_dir).unwrap();

        let err = write_atomic(&target_dir, "data").await.unwrap_err();
        assert!(
            err.to_string().contains("writing"),
            "unexpected error: {err:#}"
        );

        let entries: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        assert_eq!(
            entries,
            vec!["is_a_dir".to_string()],
            "orphan temp file left behind: {entries:?}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn atomic_write_preserves_symlink_and_permissions() {
        use std::os::unix::fs::{symlink, PermissionsExt};

        let target_dir = tempfile::tempdir().unwrap();
        let link_dir = tempfile::tempdir().unwrap();
        let real_path = target_dir.path().join("real.txt");
        let link_path = link_dir.path().join("link.txt");

        std::fs::write(&real_path, "old").unwrap();
        std::fs::set_permissions(&real_path, std::fs::Permissions::from_mode(0o600)).unwrap();
        symlink(&real_path, &link_path).unwrap();

        write_atomic(&link_path, "new").await.unwrap();

        assert!(
            std::fs::symlink_metadata(&link_path)
                .unwrap()
                .file_type()
                .is_symlink(),
            "symlink was replaced instead of preserved"
        );
        assert_eq!(std::fs::read_to_string(&real_path).unwrap(), "new");
        assert_eq!(std::fs::read_to_string(&link_path).unwrap(), "new");
        let mode = std::fs::metadata(&real_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        assert_eq!(std::fs::read_dir(target_dir.path()).unwrap().count(), 1);
        assert_eq!(std::fs::read_dir(link_dir.path()).unwrap().count(), 1);
    }

    #[tokio::test]
    async fn run_jobs_rejects_duplicate_paths_upfront() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("a.txt");
        std::fs::write(&file, "hello\n").unwrap();

        let jobs = vec![
            FileJob {
                path: file.clone(),
                task: FileTask::Edit {
                    instruction: "one".into(),
                    lines: None,
                },
            },
            FileJob {
                path: dir.path().join(".").join("a.txt"),
                task: FileTask::Edit {
                    instruction: "two".into(),
                    lines: None,
                },
            },
        ];

        for write in [false, true] {
            let opts = RunOptions {
                write,
                concurrency: 2,
                ..Default::default()
            };
            let err = run_jobs(&dummy_client(), &jobs, &opts).await.unwrap_err();
            let dup = err
                .downcast_ref::<DuplicateTargetError>()
                .expect("expected DuplicateTargetError");
            assert!(dup.to_string().contains("a.txt"));
        }
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "hello\n");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn run_jobs_rejects_symlink_alias_upfront() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("real.txt");
        let alias = dir.path().join("alias.txt");
        std::fs::write(&real, "hello\n").unwrap();
        symlink(&real, &alias).unwrap();

        let jobs = vec![
            FileJob {
                path: real.clone(),
                task: FileTask::Edit {
                    instruction: "one".into(),
                    lines: None,
                },
            },
            FileJob {
                path: alias,
                task: FileTask::Edit {
                    instruction: "two".into(),
                    lines: None,
                },
            },
        ];

        let err = run_jobs(&dummy_client(), &jobs, &RunOptions::default())
            .await
            .unwrap_err();
        assert!(err.downcast_ref::<DuplicateTargetError>().is_some());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn run_jobs_records_rollback_write_failure() {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut len = 0usize;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        len = v.trim().parse().unwrap_or(0);
                    }
                }
                let mut body = vec![0; len];
                let _ = reader.read_exact(&mut body);
                let resp = serde_json::json!({
                    "model": "stub",
                    "choices": [{ "message": { "role": "assistant", "content": "```\nchanged\n```" }, "finish_reason": "stop" }],
                    "usage": { "prompt_tokens": 10, "completion_tokens": 5 }
                })
                .to_string();
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{resp}",
                    resp.len()
                );
            }
        });

        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("a.txt");
        std::fs::write(&file, "original\n").unwrap();

        let client = Client::new(
            vec![(
                "stub".into(),
                Provider {
                    base_url: url,
                    model: "stub".into(),
                    api_key_env: None,
                    diffusion: false,
                    timeout_secs: Some(10),
                    price_in_per_mtok: None,
                    price_out_per_mtok: None,
                    request_usage_cost: false,
                    extra: Default::default(),
                },
            )],
            Ledger::new(None),
        );

        let jobs = vec![FileJob {
            path: file.clone(),
            task: FileTask::Edit {
                instruction: "change".into(),
                lines: None,
            },
        }];
        let verify_cmd = format!(
            "rm '{}' && mkdir '{}' && exit 1",
            file.display(),
            file.display()
        );
        let opts = RunOptions {
            write: true,
            verify: Some(verify_cmd),
            verify_timeout: Duration::from_secs(10),
            concurrency: 1,
            ..Default::default()
        };

        let report = run_jobs(&client, &jobs, &opts).await.unwrap();
        assert!(!report.ok);
        assert!(report.has_rollback_errors());
        assert_eq!(report.rollback_errors.len(), 1);
        assert_eq!(report.files.len(), 1);
        let f = &report.files[0];
        assert!(!f.ok);
        assert!(f.written);
        assert!(!f.reverted);
        assert!(f.error.as_deref().unwrap_or("").contains("rollback failed"));
        assert!(f.rollback_error.is_some());
    }
}
