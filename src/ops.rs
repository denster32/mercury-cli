//! File-level operations shared by the CLI, `batch` and the MCP server:
//! run edit/fill jobs concurrently, optionally write them, optionally verify
//! with a shell command, and roll every write back if verification fails.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use futures::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};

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

/// For each path, the duplicate-target error if an earlier path in the list
/// resolves to the same file (relative aliases, `..`, symlinks). Two jobs
/// writing one file would race and the later write would silently win.
pub fn duplicate_targets<'a>(
    paths: impl IntoIterator<Item = &'a Path>,
) -> Vec<Option<DuplicateTargetError>> {
    let mut seen: HashMap<PathBuf, PathBuf> = HashMap::new();
    paths
        .into_iter()
        .map(|path| {
            let canonical = normalize_target_path(path);
            if let Some(first) = seen.get(&canonical) {
                Some(DuplicateTargetError {
                    canonical,
                    first: first.clone(),
                    second: path.to_path_buf(),
                })
            } else {
                seen.insert(canonical, path.to_path_buf());
                None
            }
        })
        .collect()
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
    pub meta: Option<Meta>,
    #[serde(skip)]
    pub new_content: Option<String>,
    #[serde(skip)]
    original: Option<String>,
}

impl FileReport {
    pub(crate) fn original(&self) -> Option<&str> {
        self.original.as_deref()
    }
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
                context: &opts.context,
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
pub(crate) async fn write_atomic(path: &Path, content: &str) -> Result<()> {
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

#[cfg(unix)]
const VERIFY_TERM_GRACE: Duration = Duration::from_secs(2);

#[cfg(unix)]
fn valid_pgid(pid: Option<u32>) -> Option<libc::pid_t> {
    let pid = pid?;
    if pid == 0 {
        return None;
    }
    let pgid = libc::pid_t::try_from(pid).ok()?;
    if pgid <= 0 {
        return None;
    }
    Some(pgid)
}

#[cfg(unix)]
fn send_signal_to_group(pgid: libc::pid_t, sig: libc::c_int) -> std::io::Result<()> {
    // SAFETY: `pgid` is validated to be > 0 and refers to the dedicated
    // process group created for the verify child via `process_group(0)`.
    let rc = unsafe { libc::killpg(pgid, sig) };
    if rc == 0 {
        Ok(())
    } else {
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ESRCH) {
            Ok(())
        } else {
            Err(err)
        }
    }
}

#[cfg(unix)]
fn process_group_alive(pgid: libc::pid_t) -> bool {
    // SAFETY: `pgid` is validated to be > 0; signal 0 only checks existence.
    let rc = unsafe { libc::killpg(pgid, 0) };
    if rc == 0 {
        true
    } else {
        std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
    }
}

#[cfg(unix)]
async fn terminate_process_group(child: &mut Child) {
    let Some(pgid) = valid_pgid(child.id()) else {
        let _ = child.kill().await;
        let _ = child.wait().await;
        return;
    };

    let _ = send_signal_to_group(pgid, libc::SIGTERM);

    let deadline = tokio::time::Instant::now() + VERIFY_TERM_GRACE;
    let mut child_reaped = tokio::time::timeout_at(deadline, child.wait())
        .await
        .is_ok();

    if child_reaped {
        while process_group_alive(pgid) && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }

    if !child_reaped || process_group_alive(pgid) {
        let _ = send_signal_to_group(pgid, libc::SIGKILL);
        if !child_reaped {
            let _ = child.wait().await;
            child_reaped = true;
        }
        let kill_deadline = tokio::time::Instant::now() + Duration::from_millis(500);
        while process_group_alive(pgid) && tokio::time::Instant::now() < kill_deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    if !child_reaped {
        let _ = child.wait().await;
    }
}

#[cfg(windows)]
async fn terminate_process_group(child: &mut Child) {
    if let Some(pid) = child.id() {
        if pid > 0 {
            let _ = Command::new("taskkill")
                .args(["/PID", &pid.to_string(), "/T", "/F"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await;
        }
    }
    let _ = child.kill().await;
    let _ = child.wait().await;
}

const VERIFY_TAIL_LINES: usize = 40;
const MAX_VERIFY_LINE_BYTES: usize = 8 * 1024;

fn push_tail_line(lines: &mut VecDeque<String>, raw: &[u8], max_lines: usize) {
    if max_lines == 0 {
        return;
    }
    if lines.len() == max_lines {
        lines.pop_front();
    }
    lines.push_back(String::from_utf8_lossy(raw).into_owned());
}

async fn read_tail_lines<R: AsyncRead + Unpin>(
    reader: R,
    max_lines: usize,
    max_line_bytes: usize,
) -> std::io::Result<VecDeque<String>> {
    let mut reader = BufReader::new(reader);
    let mut lines = VecDeque::with_capacity(max_lines);
    let mut current = Vec::new();
    let mut has_data = false;
    let mut truncated = false;

    loop {
        let buf = reader.fill_buf().await?;
        if buf.is_empty() {
            break;
        }
        if let Some(nl_pos) = buf.iter().position(|&b| b == b'\n') {
            let chunk = &buf[..nl_pos];
            if !truncated {
                let remaining = max_line_bytes.saturating_sub(current.len());
                let take = chunk.len().min(remaining);
                current.extend_from_slice(&chunk[..take]);
                if chunk.len() > remaining {
                    truncated = true;
                }
            }
            if !truncated && current.last() == Some(&b'\r') {
                current.pop();
            }
            push_tail_line(&mut lines, &current, max_lines);
            current.clear();
            has_data = false;
            truncated = false;
            reader.consume(nl_pos + 1);
        } else {
            if !truncated {
                let remaining = max_line_bytes.saturating_sub(current.len());
                let take = buf.len().min(remaining);
                current.extend_from_slice(&buf[..take]);
                if buf.len() > remaining {
                    truncated = true;
                }
            }
            has_data = true;
            let len = buf.len();
            reader.consume(len);
        }
    }

    if has_data {
        push_tail_line(&mut lines, &current, max_lines);
    }

    Ok(lines)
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
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.as_std_mut().process_group(0);
    }

    let mut child = match cmd.spawn() {
        Err(e) => {
            return VerifyReport {
                command: command.into(),
                passed: false,
                exit_code: None,
                duration_ms: 0,
                output_tail: format!("failed to start: {e}"),
            }
        }
        Ok(child) => child,
    };

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    // Stream both pipes into bounded ring buffers so a chatty build cannot
    // balloon memory; only the tail is ever reported.
    let stdout_task = tokio::spawn(async move {
        match stdout {
            Some(out) => read_tail_lines(out, VERIFY_TAIL_LINES, MAX_VERIFY_LINE_BYTES)
                .await
                .unwrap_or_default(),
            None => VecDeque::new(),
        }
    });
    let stderr_task = tokio::spawn(async move {
        match stderr {
            Some(err) => read_tail_lines(err, VERIFY_TAIL_LINES, MAX_VERIFY_LINE_BYTES)
                .await
                .unwrap_or_default(),
            None => VecDeque::new(),
        }
    });

    match tokio::time::timeout(timeout, child.wait()).await {
        Err(_) => {
            terminate_process_group(&mut child).await;
            stdout_task.abort();
            stderr_task.abort();
            VerifyReport {
                command: command.into(),
                passed: false,
                exit_code: None,
                duration_ms: started.elapsed().as_millis() as u64,
                output_tail: format!("timed out after {}s", timeout.as_secs()),
            }
        }
        Ok(Err(e)) => {
            stdout_task.abort();
            stderr_task.abort();
            VerifyReport {
                command: command.into(),
                passed: false,
                exit_code: None,
                duration_ms: started.elapsed().as_millis() as u64,
                output_tail: e.to_string(),
            }
        }
        Ok(Ok(status)) => {
            let mut lines = stdout_task.await.unwrap_or_default();
            let stderr_lines = stderr_task.await.unwrap_or_default();
            let duration_ms = started.elapsed().as_millis() as u64;
            for line in stderr_lines {
                if lines.len() == VERIFY_TAIL_LINES {
                    lines.pop_front();
                }
                lines.push_back(line);
            }
            let tail = lines.make_contiguous().join("\n");
            VerifyReport {
                command: command.into(),
                passed: status.success(),
                exit_code: status.code(),
                duration_ms,
                output_tail: tail,
            }
        }
    }
}

/// Poll futures with `buffer_unordered` up to `concurrency.max(1)` in-flight
/// slots and restore results to their exact input order before returning.
/// Unlike `buffered`, a slow early job doesn't stop later slots from refilling.
pub(crate) async fn run_unordered_in_order<I, T, Fut, F>(
    items: I,
    concurrency: usize,
    mut f: F,
) -> Vec<T>
where
    I: IntoIterator,
    F: FnMut(I::Item) -> Fut,
    Fut: std::future::Future<Output = T>,
{
    let mut indexed: Vec<(usize, T)> = stream::iter(items.into_iter().enumerate())
        .map(move |(idx, item)| {
            let fut = f(item);
            async move { (idx, fut.await) }
        })
        .buffer_unordered(concurrency.max(1))
        .collect()
        .await;
    indexed.sort_unstable_by_key(|(idx, _)| *idx);
    indexed.into_iter().map(|(_, value)| value).collect()
}

/// Run post-write verification when `opts.write` and `opts.verify` are enabled
/// and at least one file was written. On verification failure, restore every
/// written file atomically in input order and return the set of successfully
/// reverted paths.
pub(crate) async fn verify_and_rollback(
    opts: &RunOptions,
    written: &[(&Path, &str)],
) -> Option<(VerifyReport, HashSet<PathBuf>)> {
    if !opts.write || written.is_empty() {
        return None;
    }
    let cmd = opts.verify.as_deref()?;
    let report = run_verify(cmd, opts.verify_timeout).await;
    let mut reverted = HashSet::new();
    if !report.passed {
        for (path, original) in written {
            if write_atomic(path, original).await.is_ok() {
                reverted.insert(path.to_path_buf());
            }
        }
    }
    Some((report, reverted))
}

/// Run every job concurrently, then (if asked) write all changes, verify once,
/// and roll every write back on verification failure.
pub async fn run_jobs(client: &Client, jobs: &[FileJob], opts: &RunOptions) -> RunReport {
    let started = Instant::now();
    // Writing one file from two jobs would race; refuse the later duplicates.
    let dups = if opts.write {
        duplicate_targets(jobs.iter().map(|j| j.path.as_path()))
    } else {
        vec![None; jobs.len()]
    };
    let mut files: Vec<FileReport> = run_unordered_in_order(0..jobs.len(), opts.concurrency, |i| {
        let dup = dups[i].clone();
        async move {
            match dup {
                Some(e) => failed(&jobs[i].path, e),
                None => run_one(client, &jobs[i], opts).await,
            }
        }
    })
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
        let verify_outcome = {
            let written: Vec<(&Path, &str)> = files
                .iter()
                .filter(|f| f.written)
                .map(|f| {
                    (
                        Path::new(&f.path),
                        f.original.as_deref().unwrap_or_default(),
                    )
                })
                .collect();
            verify_and_rollback(opts, &written).await
        };
        if let Some((report, reverted)) = verify_outcome {
            for f in files.iter_mut().filter(|f| f.written) {
                if reverted.contains(Path::new(&f.path)) {
                    f.written = false;
                    f.reverted = true;
                }
            }
            verify = Some(report);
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

    #[cfg(unix)]
    #[test]
    fn valid_pgid_rejects_invalid_pids() {
        assert_eq!(valid_pgid(None), None);
        assert_eq!(valid_pgid(Some(0)), None);
        assert_eq!(valid_pgid(Some(u32::MAX)), None);
        assert_eq!(valid_pgid(Some(4242)), Some(4242));
    }

    /// A killed descendant can linger as a zombie until init reaps it (slow in
    /// some containers); treat zombies as dead.
    #[cfg(unix)]
    fn pid_alive(pid: libc::pid_t) -> bool {
        // SAFETY: signal 0 only probes for existence.
        if unsafe { libc::kill(pid, 0) } != 0 {
            return false;
        }
        match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
            Ok(stat) => stat
                .rsplit_once(") ")
                .map(|(_, rest)| !rest.starts_with('Z'))
                .unwrap_or(true),
            Err(_) => !cfg!(target_os = "linux"),
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn verify_timeout_kills_descendant_processes() {
        let dir = tempfile::tempdir().unwrap();
        let pid_file = dir.path().join("child.pid");
        let cmd = format!("sleep 30 & echo $! > '{}'; wait", pid_file.display());
        let report = run_verify(&cmd, Duration::from_millis(300)).await;
        assert!(!report.passed);
        assert_eq!(report.exit_code, None);
        assert!(report.output_tail.contains("timed out"));

        let pid_str = std::fs::read_to_string(&pid_file)
            .expect("descendant should have written its PID before timeout");
        let pid: libc::pid_t = pid_str.trim().parse().expect("valid descendant PID");
        assert!(!pid_alive(pid), "descendant process {pid} should be dead");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn verify_timeout_sigkills_sigterm_ignoring_descendant() {
        let dir = tempfile::tempdir().unwrap();
        let pid_file = dir.path().join("stubborn.pid");
        let cmd = format!(
            "sh -c 'trap \"\" TERM; sleep 30' & echo $! > '{}'; wait",
            pid_file.display()
        );
        let report = run_verify(&cmd, Duration::from_millis(300)).await;
        assert!(!report.passed);
        assert_eq!(report.exit_code, None);
        assert!(report.output_tail.contains("timed out"));

        let pid_str = std::fs::read_to_string(&pid_file)
            .expect("stubborn descendant should have written its PID before timeout");
        let pid: libc::pid_t = pid_str.trim().parse().expect("valid descendant PID");
        assert!(
            !pid_alive(pid),
            "SIGTERM-ignoring descendant {pid} should be SIGKILLed"
        );
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn verify_timeout_reports_timeout() {
        let report = run_verify("ping -n 10 127.0.0.1 >nul", Duration::from_millis(300)).await;
        assert!(!report.passed);
        assert_eq!(report.exit_code, None);
        assert!(report.output_tail.contains("timed out"));
    }

    #[tokio::test]
    async fn read_tail_lines_truncates_to_last_n_lines() {
        let input = (1..=60).map(|i| format!("line-{i}\n")).collect::<String>();
        let lines = read_tail_lines(input.as_bytes(), VERIFY_TAIL_LINES, MAX_VERIFY_LINE_BYTES)
            .await
            .unwrap();
        assert_eq!(lines.len(), VERIFY_TAIL_LINES);
        assert_eq!(lines.front().map(String::as_str), Some("line-21"));
        assert_eq!(lines.back().map(String::as_str), Some("line-60"));
    }

    #[tokio::test]
    async fn read_tail_lines_caps_oversized_lines_and_keeps_following() {
        let mut input = vec![b'a'; 20];
        input.push(b'\n');
        input.extend_from_slice(b"short\r\n");
        input.extend_from_slice(&[b'b'; 15]);
        let lines = read_tail_lines(input.as_slice(), VERIFY_TAIL_LINES, 8)
            .await
            .unwrap();
        assert_eq!(
            lines.into_iter().collect::<Vec<_>>(),
            vec!["aaaaaaaa", "short", "bbbbbbbb"]
        );
    }

    #[tokio::test]
    async fn read_tail_lines_handles_crlf_and_invalid_utf8() {
        let input: &[u8] = b"first\r\nsecond \xff\xfe end\r\nthird";
        let lines = read_tail_lines(input, VERIFY_TAIL_LINES, MAX_VERIFY_LINE_BYTES)
            .await
            .unwrap();
        assert_eq!(
            lines.into_iter().collect::<Vec<_>>(),
            vec!["first", "second \u{FFFD}\u{FFFD} end", "third"]
        );
    }

    #[tokio::test]
    async fn verify_truncates_output_to_40_lines() {
        let cmd = if cfg!(windows) {
            "for /L %i in (1,1,60) do @echo line-%i"
        } else {
            "i=1; while [ $i -le 60 ]; do echo \"line-$i\"; i=$((i+1)); done"
        };
        let report = run_verify(cmd, Duration::from_secs(10)).await;
        assert!(report.passed);
        let lines: Vec<&str> = report.output_tail.lines().collect();
        assert_eq!(lines.len(), VERIFY_TAIL_LINES);
        assert_eq!(lines.first().copied(), Some("line-21"));
        assert_eq!(lines.last().copied(), Some("line-60"));
    }

    #[tokio::test]
    async fn verify_combines_stdout_and_stderr_on_nonzero_exit() {
        let cmd = "echo out-line && echo err-line 1>&2 && exit 5";
        let report = run_verify(cmd, Duration::from_secs(10)).await;
        assert!(!report.passed);
        assert_eq!(report.exit_code, Some(5));
        let lines: Vec<&str> = report.output_tail.lines().map(str::trim).collect();
        assert_eq!(lines, vec!["out-line", "err-line"]);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn verify_handles_oversized_line_and_invalid_utf8() {
        let cmd = format!(
            "head -c {} /dev/zero | tr '\\0' 'x'; printf '\\nhello \\377\\376 world\\n'",
            MAX_VERIFY_LINE_BYTES + 4096
        );
        let report = run_verify(&cmd, Duration::from_secs(10)).await;
        assert!(report.passed);
        let lines: Vec<&str> = report.output_tail.lines().collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].len(), MAX_VERIFY_LINE_BYTES);
        assert!(lines[0].bytes().all(|b| b == b'x'));
        assert_eq!(lines[1], "hello \u{FFFD}\u{FFFD} world");
    }

    #[tokio::test]
    async fn verify_and_rollback_respects_guards() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.txt");
        std::fs::write(&p, "modified").unwrap();

        let no_write = RunOptions {
            write: false,
            verify: Some("exit 1".into()),
            verify_timeout: Duration::from_secs(10),
            ..Default::default()
        };
        assert!(verify_and_rollback(&no_write, &[(p.as_path(), "orig")])
            .await
            .is_none());

        let no_verify = RunOptions {
            write: true,
            verify: None,
            verify_timeout: Duration::from_secs(10),
            ..Default::default()
        };
        assert!(verify_and_rollback(&no_verify, &[(p.as_path(), "orig")])
            .await
            .is_none());

        let with_verify = RunOptions {
            write: true,
            verify: Some("exit 1".into()),
            verify_timeout: Duration::from_secs(10),
            ..Default::default()
        };
        assert!(verify_and_rollback(&with_verify, &[]).await.is_none());
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "modified");
    }

    #[tokio::test]
    async fn verify_and_rollback_pass_leaves_files_modified() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.txt");
        std::fs::write(&p, "modified").unwrap();
        let opts = RunOptions {
            write: true,
            verify: Some("exit 0".into()),
            verify_timeout: Duration::from_secs(10),
            ..Default::default()
        };

        let (report, reverted) = verify_and_rollback(&opts, &[(p.as_path(), "original")])
            .await
            .expect("verify should run");
        assert!(report.passed);
        assert!(reverted.is_empty());
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "modified");
    }

    #[tokio::test]
    async fn verify_and_rollback_fail_reverts_all_written_files() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.txt");
        let b = dir.path().join("b.txt");
        std::fs::write(&a, "new-a").unwrap();
        std::fs::write(&b, "new-b").unwrap();
        let opts = RunOptions {
            write: true,
            verify: Some("exit 2".into()),
            verify_timeout: Duration::from_secs(10),
            ..Default::default()
        };

        let (report, reverted) =
            verify_and_rollback(&opts, &[(a.as_path(), "orig-a"), (b.as_path(), "orig-b")])
                .await
                .expect("verify should run");
        assert!(!report.passed);
        assert_eq!(report.exit_code, Some(2));
        assert_eq!(reverted.len(), 2);
        assert!(reverted.contains(&a));
        assert!(reverted.contains(&b));
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "orig-a");
        assert_eq!(std::fs::read_to_string(&b).unwrap(), "orig-b");
    }

    #[tokio::test]
    async fn verify_and_rollback_partial_revert_failure_reports_only_restored() {
        let dir = tempfile::tempdir().unwrap();
        let good = dir.path().join("good.txt");
        let missing = dir.path().join("no_such_dir").join("bad.txt");
        std::fs::write(&good, "new-good").unwrap();
        let opts = RunOptions {
            write: true,
            verify: Some("exit 1".into()),
            verify_timeout: Duration::from_secs(10),
            ..Default::default()
        };

        let (report, reverted) = verify_and_rollback(
            &opts,
            &[
                (missing.as_path(), "orig-bad"),
                (good.as_path(), "orig-good"),
            ],
        )
        .await
        .expect("verify should run");
        assert!(!report.passed);
        assert_eq!(reverted.len(), 1);
        assert!(reverted.contains(&good));
        assert!(!reverted.contains(&missing));
        assert_eq!(std::fs::read_to_string(&good).unwrap(), "orig-good");
    }
}

#[cfg(test)]
mod order_tests {
    use super::*;

    #[tokio::test]
    async fn unordered_completion_is_returned_in_input_order() {
        let delays = [60u64, 5, 30, 1];
        let out = run_unordered_in_order(delays.iter().enumerate(), 4, |(i, &ms)| async move {
            tokio::time::sleep(Duration::from_millis(ms)).await;
            i
        })
        .await;
        assert_eq!(out, vec![0, 1, 2, 3]);
    }

    #[tokio::test]
    async fn slow_head_does_not_block_other_slots() {
        // One slow job plus many fast ones with 2 slots: with `buffered` the fast
        // jobs would wait behind the slow head; here they finish around it.
        let started = Instant::now();
        let out = run_unordered_in_order(0..9usize, 2, |i| async move {
            let ms = if i == 0 { 200 } else { 20 };
            tokio::time::sleep(Duration::from_millis(ms)).await;
            i
        })
        .await;
        assert_eq!(out, (0..9).collect::<Vec<_>>());
        assert!(started.elapsed() < Duration::from_millis(330));
    }
}
